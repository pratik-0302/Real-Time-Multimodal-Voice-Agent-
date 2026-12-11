"""Phase 3.5 full pipeline integration, cancellation, and concurrent-session regression tests."""

import asyncio
from io import BytesIO
import os
import struct
import sys
import threading
import time
from pathlib import Path
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.inference.audio_framing import parse_tts_audio_frame
from app.inference.config import InferenceConfig, InferenceLimitsConfig, TTSConfig, VLMConfig
from app.inference.pipeline import QueuedBinaryAudio, SessionInferenceCoordinator
from app.inference.tts import PiperTTSProvider, TTSRequest, clear_piper_voice_cache
from app.inference.vlm import MockVLMProvider, VLMChunk, VLMProvider, VLMRequest
from app.main import OutgoingEventQueue, _dispatch_outgoing, app, session_manager
from app.session import AudioPacket, CompletedUtterance, SessionManager
from app.video.frame_buffer import VideoFrame


def _make_jpeg(rgb: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), color=rgb).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _make_dummy_audio_pkt(seq: int = 0, ts_us: int = 100_000) -> AudioPacket:
    arr = np.full(512, 256, dtype=np.int16)
    return AudioPacket(
        sequence=seq,
        timestamp_us=ts_us,
        pcm_bytes=arr.tobytes(),
        samples_int16=arr,
        samples_float32=arr.astype(np.float32) / 32768.0,
    )


def _make_audio_packet(seq: int, ts_us: int, amp: int) -> bytes:
    sample = struct.pack("<h", amp) * 512
    return struct.pack(">IQII", seq, ts_us, len(sample), 0)[:16] + sample


def _make_video_packet(seq: int, ts_us: int, jpeg_bytes: bytes) -> bytes:
    # 22-byte header: seq(4) + ts(8) + width(2) + height(2) + fmt(1=jpeg) + reserved(1) + len(4)
    return struct.pack(">IQHHBB I".replace(" ", ""), seq, ts_us, 64, 64, 1, 0, len(jpeg_bytes)) + jpeg_bytes


def test_piper_cold_load_cancellation_and_late_thread_isolation() -> None:
    clear_piper_voice_cache()

    class _FakeChunk:
        def __init__(self, pcm: bytes) -> None:
            self.audio_int16_bytes = pcm
            self.sample_rate = 22050
            self.sample_channels = 1

    class _SlowVoice:
        def __init__(self, synth_started: threading.Event, release_synth: threading.Event) -> None:
            self._synth_started = synth_started
            self._release_synth = release_synth

        def synthesize(self, text: str):
            self._synth_started.set()
            self._release_synth.wait(timeout=2.0)
            yield _FakeChunk(b"\x10\x00\x20\x00\x30\x00\x40\x00")

    async def _run() -> None:
        # 1. Cancel during cold model load
        load_started = threading.Event()
        release_load = threading.Event()

        def _slow_loader(model_path: str, config_path: str | None):
            load_started.set()
            release_load.wait(timeout=2.0)
            return _SlowVoice(threading.Event(), threading.Event())

        cfg = TTSConfig(provider="piper", piper_model_path="models/piper/fake.onnx", piper_chunk_bytes=4)
        slow_load_provider = PiperTTSProvider(cfg, voice_loader=_slow_loader)
        cancel_ev = asyncio.Event()

        async def _cancel_when_loading() -> None:
            while not load_started.is_set():
                await asyncio.sleep(0.005)
            cancel_ev.set()

        t0 = time.perf_counter()
        canceller = asyncio.create_task(_cancel_when_loading())
        chunks = [
            c
            async for c in slow_load_provider.stream_audio(
                TTSRequest("s1", "t1", "r1", ["Hello."], cancel_event=cancel_ev)
            )
        ]
        await canceller
        release_load.set()
        assert chunks == []
        assert (time.perf_counter() - t0) < 0.4

        # 2. Cancel while worker thread is blocked in Piper synthesize(); late output must not enqueue
        synth_started = threading.Event()
        release_synth = threading.Event()
        mgr = SessionManager()
        session = mgr.create_session()
        outgoing = OutgoingEventQueue()
        dispatched_json: list[dict[str, object]] = []
        enqueued_audio: list[QueuedBinaryAudio] = []

        async def _enqueue(item: QueuedBinaryAudio, ce: asyncio.Event, timeout_s: float) -> bool:
            if ce.is_set() or not session.playback.is_turn_valid(item.turn_id):
                return False
            enqueued_audio.append(item)
            return await outgoing.put_binary_audio(item, session, cancel_event=ce, timeout_s=timeout_s)

        piper = PiperTTSProvider(
            cfg,
            voice_loader=lambda m, c: _SlowVoice(synth_started, release_synth),
        )
        coord = SessionInferenceCoordinator(
            session=session,
            vlm_provider=MockVLMProvider(),
            tts_provider=piper,
            dispatch_json=dispatched_json.append,
            enqueue_binary_audio=_enqueue,
            purge_turn_audio=lambda tseq: outgoing.purge_turn_audio_nowait(tseq, session),
        )
        coord.start()
        utt = CompletedUtterance(
            utterance_id=1,
            session_id=session.session_id,
            start_timestamp_us=100_000,
            end_timestamp_us=500_000,
            preroll_frames=0,
            start_sequence=0,
            end_sequence=0,
            frames=[_make_dummy_audio_pkt(0, 100_000)],
            reason="hangover_complete",
            incomplete=False,
        )
        await coord.handle_utterance(utt)
        while not synth_started.is_set():
            await asyncio.sleep(0.005)

        assert coord.cancel_active_turn(reason="user_interruption") is True
        release_synth.set()
        await asyncio.sleep(0.05)

        assert enqueued_audio == []
        assert session.metrics.binary_audio_queue_depth == 0
        assert any(ev.get("type") == "stop_playback" for ev in dispatched_json)
        assert any(ev.get("type") == "inference_cancelled" for ev in dispatched_json)
        await coord.stop()
        mgr.delete_session(session.session_id)

    asyncio.run(_run())


def test_concurrent_sessions_piper_isolation_and_teardown() -> None:
    clear_piper_voice_cache()
    load_calls = 0

    class _FakeChunk:
        def __init__(self, pcm: bytes) -> None:
            self.audio_int16_bytes = pcm
            self.sample_rate = 22050
            self.sample_channels = 1

    class _TaggingVoice:
        def synthesize(self, text: str):
            tag = b"\x11\x00" if "ALPHA" in text else b"\x22\x00"
            yield _FakeChunk(tag * 8)

    class _EchoFrameVLM(VLMProvider):
        async def stream_response(self, request: VLMRequest):
            if request.session_id == "sess-a":
                assert len(request.frames) == 1
                assert request.frames[0].payload.startswith(b"\xff\xd8")
                yield VLMChunk(delta="ALPHA scene.", seq=0, is_final=True, finish_reason="STOP")
            else:
                assert len(request.frames) == 1
                assert request.frames[0].payload.startswith(b"\xff\xd8")
                yield VLMChunk(delta="BETA scene.", seq=0, is_final=True, finish_reason="STOP")

    def _loader(model_path: str, config_path: str | None):
        nonlocal load_calls
        load_calls += 1
        return _TaggingVoice()

    async def _run() -> None:
        mgr = SessionManager()
        sess_a = mgr.create_session()
        sess_b = mgr.create_session()
        sess_a.session_id = "sess-a"  # deterministic assertion in _EchoFrameVLM
        sess_b.session_id = "sess-b"
        mgr._sessions = {"sess-a": sess_a, "sess-b": sess_b}

        sess_a.video_buffer.push(
            VideoFrame(
                sequence=1,
                timestamp_us=1_000_000,
                payload=_make_jpeg((0, 0, 255)),
                width=64,
                height=64,
                encoding="jpeg",
            )
        )
        sess_b.video_buffer.push(
            VideoFrame(
                sequence=1,
                timestamp_us=1_000_000,
                payload=_make_jpeg((255, 0, 0)),
                width=64,
                height=64,
                encoding="jpeg",
            )
        )

        cfg = TTSConfig(provider="piper", piper_model_path="models/piper/fake.onnx", piper_chunk_bytes=8)
        shared_piper = PiperTTSProvider(cfg, voice_loader=_loader)

        out_a = OutgoingEventQueue()
        out_b = OutgoingEventQueue()
        audio_a: list[QueuedBinaryAudio] = []
        audio_b: list[QueuedBinaryAudio] = []

        async def _run_session(sess, out_q: OutgoingEventQueue, sink: list[QueuedBinaryAudio]) -> None:
            async def _enqueue(item: QueuedBinaryAudio, ce: asyncio.Event, t: float) -> bool:
                sink.append(item)
                return True

            coord = SessionInferenceCoordinator(
                session=sess,
                vlm_provider=_EchoFrameVLM(),
                tts_provider=shared_piper,
                dispatch_json=lambda ev: _dispatch_outgoing(out_q, ev, sess),
                enqueue_binary_audio=_enqueue,
                purge_turn_audio=lambda tseq: out_q.purge_turn_audio_nowait(tseq, sess),
            )
            coord.start()
            utt = CompletedUtterance(
                utterance_id=1,
                session_id=sess.session_id,
                start_timestamp_us=1_000_000,
                end_timestamp_us=1_200_000,
                preroll_frames=0,
                start_sequence=0,
                end_sequence=0,
                frames=[_make_dummy_audio_pkt(0, 1_000_000)],
                reason="hangover_complete",
                incomplete=False,
            )
            await coord.handle_utterance(utt)
            deadline = time.monotonic() + 2.0
            while sess.metrics.inference_turns_completed < 1 and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            await coord.stop()

        await asyncio.gather(
            _run_session(sess_a, out_a, audio_a),
            _run_session(sess_b, out_b, audio_b),
        )

        assert load_calls == 1
        assert sess_a.metrics.inference_turns_completed == 1
        assert sess_b.metrics.inference_turns_completed == 1

        frames_a = [parse_tts_audio_frame(item.raw_bytes) for item in audio_a]
        frames_b = [parse_tts_audio_frame(item.raw_bytes) for item in audio_b]
        assert frames_a[-1].is_final is True and all(not f.is_final for f in frames_a[:-1])
        assert frames_b[-1].is_final is True and all(not f.is_final for f in frames_b[:-1])
        assert all(f.payload[:2] == b"\x11\x00" for f in frames_a[:-1])
        assert all(f.payload[:2] == b"\x22\x00" for f in frames_b[:-1])

        mgr.delete_session("sess-a")
        mgr.delete_session("sess-b")
        assert mgr.active_count == 0

    asyncio.run(_run())


def test_end_to_end_websocket_piper_video_audio_integration(monkeypatch) -> None:
    clear_piper_voice_cache()

    class _FakeChunk:
        def __init__(self, pcm: bytes) -> None:
            self.audio_int16_bytes = pcm
            self.sample_rate = 22050
            self.sample_channels = 1

    class _FakeVoice:
        def synthesize(self, text: str):
            yield _FakeChunk(b"\x01\x00\x02\x00" * 16)

    def _build_test_providers():
        cfg = InferenceConfig(
            vlm=VLMConfig(provider="mock"),
            tts=TTSConfig(provider="piper", piper_model_path="models/piper/fake.onnx", piper_chunk_bytes=32),
            limits=InferenceLimitsConfig(),
        )
        return MockVLMProvider(), PiperTTSProvider(cfg.tts, voice_loader=lambda m, c: _FakeVoice()), cfg

    monkeypatch.setattr("app.main._build_inference_providers", _build_test_providers)

    with TestClient(app) as client:
        resp = client.post("/api/session")
        assert resp.status_code == 201
        sid = resp.json()["session_id"]

        with client.websocket_connect(f"/ws/video/{sid}") as vws:
            vws.send_bytes(_make_video_packet(0, 1_000_000, _make_jpeg((10, 120, 220))))
            # Allow backend video consumer to ingest frame before audio utterance finishes
            time.sleep(0.05)

        with client.websocket_connect(f"/ws/audio/{sid}?inference=1") as aws:
            ts = 1_000_000
            seq = 0
            for _ in range(12):
                aws.send_bytes(_make_audio_packet(seq, ts, 9000))
                seq += 1
                ts += 32_000
            for _ in range(12):
                aws.send_bytes(_make_audio_packet(seq, ts, 0))
                seq += 1
                ts += 32_000

            json_events = []
            binary_frames = []
            saw_tts_completed = False
            saw_final_marker = False
            while not (saw_tts_completed and saw_final_marker):
                msg = aws.receive()
                if "text" in msg and msg["text"]:
                    ev = __import__("json").loads(msg["text"])
                    json_events.append(ev)
                    if ev.get("type") == "tts_completed":
                        saw_tts_completed = True
                    elif ev.get("type") == "inference_error":
                        raise AssertionError(f"Unexpected inference_error: {ev}")
                elif "bytes" in msg and msg["bytes"]:
                    frame = parse_tts_audio_frame(msg["bytes"])
                    binary_frames.append(frame)
                    if frame.is_final:
                        saw_final_marker = True

        started = next(e for e in json_events if e.get("type") == "inference_started")
        assert started["selected_frames"] == 1
        tts_started = next(e for e in json_events if e.get("type") == "tts_started")
        assert tts_started["sample_rate"] == 22050
        assert tts_started["encoding"] == "pcm_s16le"
        assert len(binary_frames) >= 2
        assert binary_frames[-1].is_final is True
        assert all(not f.is_final and len(f.payload) > 0 for f in binary_frames[:-1])

        del_resp = client.delete(f"/api/session/{sid}")
        assert del_resp.status_code == 200


_PIPER_MODEL = Path(__file__).resolve().parents[1] / "models/piper/en_US-ljspeech-medium.onnx"


@pytest.mark.skipif(
    not (os.getenv("RUN_LIVE_TTS_TESTS") == "1" and _PIPER_MODEL.is_file()),
    reason="RUN_LIVE_TTS_TESTS=1 and local Piper model required",
)
def test_live_piper_end_to_end_optional(monkeypatch) -> None:
    clear_piper_voice_cache()

    def _build_live_piper():
        cfg = InferenceConfig(
            vlm=VLMConfig(provider="mock"),
            tts=TTSConfig(provider="piper", piper_model_path=str(_PIPER_MODEL), piper_chunk_bytes=8192),
            limits=InferenceLimitsConfig(),
        )
        return MockVLMProvider(), PiperTTSProvider(cfg.tts), cfg

    monkeypatch.setattr("app.main._build_inference_providers", _build_live_piper)

    with TestClient(app) as client:
        sid = client.post("/api/session").json()["session_id"]
        with client.websocket_connect(f"/ws/audio/{sid}?inference=1") as aws:
            ts = 1_000_000
            seq = 0
            for _ in range(12):
                aws.send_bytes(_make_audio_packet(seq, ts, 9000))
                seq += 1
                ts += 32_000
            for _ in range(12):
                aws.send_bytes(_make_audio_packet(seq, ts, 0))
                seq += 1
                ts += 32_000

            frames = []
            for _ in range(80):
                msg = aws.receive()
                if "bytes" in msg and msg["bytes"]:
                    frame = parse_tts_audio_frame(msg["bytes"])
                    frames.append(frame)
                    if frame.is_final:
                        break
            assert len(frames) >= 2
            assert frames[-1].is_final is True
            assert all(f.sample_rate == 22050 for f in frames)
        assert client.delete(f"/api/session/{sid}").status_code == 200


def test_phase3_6_audit_regressions(monkeypatch) -> None:
    from app.audio.packet_parser import SequenceValidator
    from app.inference.config import ProviderConfigError
    from app.video.frame_signature import FrameSignatureError, compute_frame_signature

    # 1. InferenceLimitsConfig validates max_tts_binary_payload_bytes > 0
    with pytest.raises(ProviderConfigError, match="max_tts_binary_payload_bytes"):
        InferenceLimitsConfig(max_tts_binary_payload_bytes=0)

    # 2. SequenceValidator preserves timestamp high-water mark on backwards timestamps
    sv = SequenceValidator()
    assert sv.validate(_make_dummy_audio_pkt(0, 1_000_000)).timestamp_status == "ok"
    assert sv.validate(_make_dummy_audio_pkt(1, 500_000)).timestamp_status == "backwards"
    assert sv.last_timestamp_us == 1_000_000
    assert sv.validate(_make_dummy_audio_pkt(2, 800_000)).timestamp_status == "backwards"

    # 3. compute_frame_signature wraps DecompressionBombError into FrameSignatureError
    def _raise_bomb(*_a, **_kw):
        raise Image.DecompressionBombError("bomb")

    monkeypatch.setattr(Image, "open", _raise_bomb)
    with pytest.raises(FrameSignatureError, match="Corrupted or invalid JPEG"):
        compute_frame_signature(b"\xff\xd8\xff\xe0", "jpeg")

    # 4. Audio WebSocket atomic claim/release and non-object JSON control message guard
    mgr = SessionManager()
    sess = mgr.create_session()
    owner_a = object()
    owner_b = object()
    assert sess.try_claim_audio_ws(owner_a) is True
    assert sess.try_claim_audio_ws(owner_b) is False
    sess.release_audio_ws(owner_b)  # non-owner cannot release
    assert sess.audio_ws_active is True
    sess.release_audio_ws(owner_a)
    assert sess.audio_ws_active is False

    with TestClient(app) as client:
        sid = client.post("/api/session").json()["session_id"]
        with client.websocket_connect(f"/ws/audio/{sid}") as aws:
            aws.send_text('"ping"')
            err_ev = aws.receive_json()
            assert err_ev["type"] == "session_error"
            assert "JSON object" in err_ev["error"]
        assert client.delete(f"/api/session/{sid}").status_code == 200
