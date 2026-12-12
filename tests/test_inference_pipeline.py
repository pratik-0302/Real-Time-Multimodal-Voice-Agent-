"""Integration and unit tests for Phase 3 inference pipeline, binary framing, and cancellation."""

import asyncio
from io import BytesIO
import json
import struct
import sys
import time
import uuid
from pathlib import Path
from fastapi.testclient import TestClient
import httpx
import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.inference.audio_framing import (
    AUDIO_FRAME_HEADER_FORMAT,
    AUDIO_FRAME_MAGIC,
    BinaryAudioFrame,
    BinaryAudioFrameError,
    parse_tts_audio_frame,
    serialize_tts_audio_frame,
)
from app.inference.config import InferenceLimitsConfig, TTSConfig, VLMConfig
from app.inference.pipeline import (
    QueuedBinaryAudio,
    SentenceClauseChunker,
    SessionInferenceCoordinator,
)
from app.inference.tts import ElevenLabsTTSProvider, MockTTSProvider, TTSRequest
from app.inference.vlm import GeminiVLMProvider, MockVLMProvider, VLMRequest
from app.main import OutgoingEventQueue, app, session_manager
from app.session import CompletedUtterance, SessionManager
from app.audio.packet_parser import AudioPacket


def _make_audio_pkt(seq: int, ts_us: int, amplitude: int = 4000) -> bytes:
    header = struct.pack(">IQI", seq, ts_us, 1024)
    pcm = struct.pack("<512h", *([amplitude] * 512))
    return header + pcm


def _make_video_pkt(seq: int, ts_us: int) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (32, 32), color=(80, 120, 200)).save(buf, format="JPEG", quality=80)
    payload = buf.getvalue()
    return struct.pack(">IQHHBBI", seq, ts_us, 32, 32, 1, 0, len(payload)) + payload


def _make_completed_utterance(session_id: str, utt_id: int) -> CompletedUtterance:
    samples = np.full(512, 4000, dtype=np.int16)
    pkt = AudioPacket(
        sequence=0,
        timestamp_us=1_000_000,
        pcm_bytes=samples.tobytes(),
        samples_int16=samples,
        samples_float32=(samples.astype(np.float32) / 32768.0),
    )
    return CompletedUtterance(
        session_id=session_id,
        utterance_id=utt_id,
        frames=[pkt],
        preroll_frames=0,
        start_timestamp_us=1_000_000,
        end_timestamp_us=1_032_000,
        start_sequence=0,
        end_sequence=0,
        reason="hangover_complete",
        incomplete=False,
    )


def test_binary_audio_framing_roundtrip_and_malformed_headers() -> None:
    req_id = uuid.uuid4()
    frame = BinaryAudioFrame(
        turn_seq=3,
        request_id=req_id,
        chunk_seq=0,
        timestamp_us=123456,
        sample_rate=24000,
        channels=1,
        encoding="pcm_s16le",
        is_final=False,
        payload=b"\x01\x00\x02\x00" * 40,
    )
    raw = serialize_tts_audio_frame(frame)
    parsed = parse_tts_audio_frame(raw)
    assert parsed == frame

    final_frame = BinaryAudioFrame(
        turn_seq=3,
        request_id=req_id,
        chunk_seq=1,
        timestamp_us=123999,
        sample_rate=24000,
        channels=1,
        encoding="pcm_s16le",
        is_final=True,
        payload=b"",
    )
    parsed_final = parse_tts_audio_frame(serialize_tts_audio_frame(final_frame))
    assert parsed_final.is_final is True
    assert parsed_final.chunk_seq == 1
    assert parsed_final.payload == b""

    # Truncated header
    with pytest.raises(BinaryAudioFrameError, match="too short"):
        parse_tts_audio_frame(raw[:20])

    # Bad magic
    with pytest.raises(BinaryAudioFrameError, match="magic"):
        parse_tts_audio_frame(b"XX" + raw[2:])

    # Unsupported version
    with pytest.raises(BinaryAudioFrameError, match="version"):
        parse_tts_audio_frame(raw[:2] + b"\x02" + raw[3:])

    # Payload length mismatch
    with pytest.raises(BinaryAudioFrameError, match="payload_len mismatch"):
        parse_tts_audio_frame(raw[:-2])

    # Unaligned PCM16
    bad_hdr = struct.pack(
        AUDIO_FRAME_HEADER_FORMAT,
        AUDIO_FRAME_MAGIC,
        1,
        0,
        1,
        req_id.bytes,
        0,
        100,
        24000,
        1,
        1,
        3,
    )
    with pytest.raises(BinaryAudioFrameError, match="aligned"):
        parse_tts_audio_frame(bad_hdr + b"\x00\x01\x02")


def test_end_to_end_mock_vlm_tts_websocket_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PIPELINE_MODE", "multimodal")
    monkeypatch.setenv("VLM_PROVIDER", "mock")
    monkeypatch.setenv("TTS_PROVIDER", "mock")
    client = TestClient(app)
    sid = client.post("/api/session").json()["session_id"]

    try:
        with client.websocket_connect(f"/ws/video/{sid}") as vws:
            vws.send_bytes(_make_video_pkt(0, 100_000))

        with client.websocket_connect(f"/ws/audio/{sid}?inference=1") as ws:
            for seq in range(7):
                ws.send_bytes(_make_audio_pkt(seq, (seq + 1) * 32_000, amplitude=4000))
            for seq in range(7, 15):
                ws.send_bytes(_make_audio_pkt(seq, (seq + 1) * 32_000, amplitude=0))

            json_events: list[dict[str, object]] = []
            binary_frames: list[BinaryAudioFrame] = []
            saw_tts_completed = False
            saw_final_marker = False

            while not (saw_tts_completed and saw_final_marker):
                msg = ws.receive()
                if "text" in msg and msg["text"] is not None:
                    ev = json.loads(msg["text"])
                    json_events.append(ev)
                    if ev["type"] == "tts_completed":
                        saw_tts_completed = True
                elif "bytes" in msg and msg["bytes"] is not None:
                    bf = parse_tts_audio_frame(msg["bytes"])
                    binary_frames.append(bf)
                    if bf.is_final:
                        saw_final_marker = True

            types = [e["type"] for e in json_events]
            assert "speech_start" in types
            assert "speech_end" in types
            assert "inference_started" in types
            assert "vlm_text_delta" in types
            assert "vlm_completed" in types
            assert "tts_started" in types
            assert "tts_completed" in types

            inf_started = next(e for e in json_events if e["type"] == "inference_started")
            assert inf_started["selected_frames"] == 1
            assert inf_started["turn_seq"] == 1
            assert len(binary_frames) >= 2
            assert binary_frames[-1].is_final is True
            assert binary_frames[-1].chunk_seq == len(binary_frames) - 1
            assert binary_frames[-1].payload == b""
            assert all(
                bf.request_id == uuid.UUID(str(inf_started["request_id"]))
                for bf in binary_frames
            )
    finally:
        assert client.delete(f"/api/session/{sid}").status_code == 200


def test_incremental_tts_starts_before_vlm_completion() -> None:
    async def _run() -> None:
        mgr = SessionManager(vad_mode="energy")
        session = mgr.create_session()
        events: list[tuple[str, float]] = []
        tts_first_chunk_t: float | None = None
        vlm_done_t: float | None = None

        class _StagedVLM(MockVLMProvider):
            async def stream_response(self, request: VLMRequest):
                yield_chunks = ["First sentence is ready. ", "Second sentence later."]
                from app.inference.vlm import VLMChunk

                yield VLMChunk(delta=yield_chunks[0], seq=0, is_final=False)
                await asyncio.sleep(0.08)
                yield VLMChunk(delta=yield_chunks[1], seq=1, is_final=False)
                yield VLMChunk(delta="", seq=2, is_final=True, finish_reason="STOP")

        async def _enqueue(item: QueuedBinaryAudio, _ev, _t):
            nonlocal tts_first_chunk_t
            if tts_first_chunk_t is None and not item.is_final:
                tts_first_chunk_t = time.perf_counter()
            return True

        def _dispatch(ev: dict[str, object]) -> bool:
            nonlocal vlm_done_t
            events.append((str(ev["type"]), time.perf_counter()))
            if ev["type"] == "vlm_completed":
                vlm_done_t = time.perf_counter()
            return True

        coord = SessionInferenceCoordinator(
            session=session,
            vlm_provider=_StagedVLM(),
            tts_provider=MockTTSProvider(),
            dispatch_json=_dispatch,
            enqueue_binary_audio=_enqueue,
            purge_turn_audio=lambda _ts: 0,
        )
        await coord.handle_utterance(_make_completed_utterance(session.session_id, 1))
        await asyncio.sleep(0.15)
        await coord.stop()
        assert tts_first_chunk_t is not None
        assert vlm_done_t is not None
        assert tts_first_chunk_t < vlm_done_t
        mgr.delete_session(session.session_id)

    asyncio.run(_run())


def test_new_utterance_supersedes_active_turn_and_purges_audio() -> None:
    async def _run() -> None:
        mgr = SessionManager(vad_mode="energy")
        session = mgr.create_session()
        outgoing = OutgoingEventQueue()
        dispatched: list[dict[str, object]] = []

        coord = SessionInferenceCoordinator(
            session=session,
            vlm_provider=MockVLMProvider(tokens=("One. ", "Two. ", "Three."), token_delay_s=0.05),
            tts_provider=MockTTSProvider(),
            dispatch_json=lambda ev: (dispatched.append(ev), outgoing.put_nowait(ev, session))[1],
            enqueue_binary_audio=lambda item, ev, t: outgoing.put_binary_audio(item, session, ev, t),
            purge_turn_audio=lambda ts: outgoing.purge_turn_audio_nowait(ts, session),
        )

        turn1 = await coord.handle_utterance(_make_completed_utterance(session.session_id, 1))
        await asyncio.sleep(0.07)
        turn2 = await coord.handle_utterance(_make_completed_utterance(session.session_id, 2))
        assert turn1 != turn2
        await asyncio.sleep(0.22)
        await coord.stop()

        cancelled = [e for e in dispatched if e["type"] == "inference_cancelled"]
        assert any(e["turn_id"] == turn1 and e["reason"] == "superseded_by_new_utterance" for e in cancelled)
        assert not any(b.turn_seq == 1 for b in outgoing.binary_audio)
        mgr.delete_session(session.session_id)

    asyncio.run(_run())


def test_gemini_cancellation_closes_blocked_sse_promptly() -> None:
    class _BlockedSSEStream(httpx.AsyncByteStream):
        def __init__(self) -> None:
            self.closed = False

        async def __aiter__(self):
            yield b'data: {"candidates":[{"content":{"parts":[{"text":"Start "}]}}]}\n\n'
            await asyncio.sleep(10.0)

        async def aclose(self) -> None:
            self.closed = True

    stream = _BlockedSSEStream()

    async def _handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

    async def _run() -> None:
        cfg = VLMConfig(provider="gemini", gemini_api_key="test-key", timeout_s=5.0)
        cancel_ev = asyncio.Event()

        async def _cancel_soon() -> None:
            await asyncio.sleep(0.03)
            cancel_ev.set()

        t0 = time.perf_counter()
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            provider = GeminiVLMProvider(cfg, client=client)
            req = VLMRequest(
                session_id="s1",
                turn_id="turn_001",
                request_id="req-gem-cancel",
                pcm_audio=b"\x00\x00" * 400,
                utterance_start_us=0,
                utterance_end_us=25_000,
                cancel_event=cancel_ev,
            )
            trig = asyncio.create_task(_cancel_soon())
            chunks = [c async for c in provider.stream_response(req)]
            await trig

        elapsed = time.perf_counter() - t0
        assert len(chunks) == 1
        assert elapsed < 0.3
        assert stream.closed is True

    asyncio.run(_run())


def test_stalled_elevenlabs_text_producer_does_not_block_completion() -> None:
    class _EarlyFinalWS:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return None

        async def send(self, _raw: str) -> None:
            return None

        async def recv(self) -> str:
            await asyncio.sleep(0.02)
            return json.dumps({"isFinal": True})

    async def _stalled_text():
        yield "First chunk."
        await asyncio.sleep(10.0)  # stalled producer

    async def _run() -> None:
        cfg = TTSConfig(provider="elevenlabs", elevenlabs_api_key="el-key", timeout_s=5.0)
        provider = ElevenLabsTTSProvider(cfg, connect_fn=lambda *_a, **_kw: _EarlyFinalWS())
        t0 = time.perf_counter()
        chunks = [
            c
            async for c in provider.stream_audio(
                TTSRequest("s1", "t1", "r1", _stalled_text())
            )
        ]
        elapsed = time.perf_counter() - t0
        assert len(chunks) == 1 and chunks[0].is_final is True
        assert elapsed < 0.3

    asyncio.run(_run())


def test_binary_audio_queue_bounds_and_saturation_cancels_turn() -> None:
    async def _run() -> None:
        mgr = SessionManager(vad_mode="energy")
        session = mgr.create_session()
        # Tight bounds: max 2 chunks, max 200 bytes, max 50 ms
        outgoing = OutgoingEventQueue(
            binary_audio_max_chunks=2,
            binary_audio_max_bytes=200,
            binary_audio_max_duration_ms=50.0,
        )
        limits = InferenceLimitsConfig(
            binary_audio_max_chunks=2,
            binary_audio_max_bytes=200,
            binary_audio_max_duration_ms=50.0,
            audio_backpressure_timeout_s=0.05,
        )
        dispatched: list[dict[str, object]] = []
        coord = SessionInferenceCoordinator(
            session=session,
            vlm_provider=MockVLMProvider(tokens=("One. ", "Two. ", "Three. ", "Four.")),
            tts_provider=MockTTSProvider(chunk_duration_ms=20),
            dispatch_json=lambda ev: (dispatched.append(ev), outgoing.put_nowait(ev, session))[1],
            enqueue_binary_audio=lambda item, ev, t: outgoing.put_binary_audio(item, session, ev, t),
            purge_turn_audio=lambda ts: outgoing.purge_turn_audio_nowait(ts, session),
            limits=limits,
        )
        # Never drain outgoing -> binary_audio saturates and cancels entire turn after 50 ms
        await coord.handle_utterance(_make_completed_utterance(session.session_id, 1))
        await asyncio.sleep(0.18)
        await coord.stop()

        assert session.metrics.binary_audio_saturation_cancellations >= 1
        assert any(
            e["type"] == "inference_cancelled" and e["reason"] == "audio_queue_saturated"
            for e in dispatched
        )
        assert len(outgoing.binary_audio) == 0
        mgr.delete_session(session.session_id)

    asyncio.run(_run())


def test_stale_turn_audio_suppressed_by_writer_and_session_delete_cleanup() -> None:
    mgr = SessionManager(vad_mode="energy")
    session = mgr.create_session()
    turn1 = session.playback.start_turn()
    assert session.playback.cancel_active_turn("user_interruption") is not None
    assert session.playback.is_turn_valid(turn1) is False
    mgr.delete_session(session.session_id)
    assert mgr.active_count == 0


def test_small_text_queue_always_delivers_termination_sentinel() -> None:
    async def _run() -> None:
        mgr = SessionManager(vad_mode="energy")
        session = mgr.create_session()
        dispatched: list[dict[str, object]] = []
        audio_chunks: list[QueuedBinaryAudio] = []

        async def _enqueue(item: QueuedBinaryAudio, _ev, _t):
            audio_chunks.append(item)
            return True

        # text_queue_maxsize=1 with 6 sentences -> fills queue repeatedly before completing
        coord = SessionInferenceCoordinator(
            session=session,
            vlm_provider=MockVLMProvider(
                tokens=(
                    "One. ",
                    "Two. ",
                    "Three. ",
                    "Four. ",
                    "Five. ",
                    "Six.",
                )
            ),
            tts_provider=MockTTSProvider(chunk_delay_s=0.01),
            dispatch_json=lambda ev: (dispatched.append(ev), True)[1],
            enqueue_binary_audio=_enqueue,
            purge_turn_audio=lambda _ts: 0,
            text_queue_maxsize=1,
        )
        await asyncio.wait_for(
            coord.handle_utterance(_make_completed_utterance(session.session_id, 1)),
            timeout=1.0,
        )
        await asyncio.wait_for(
            asyncio.gather(*list(coord._turn_tasks)),
            timeout=2.0,
        )
        await coord.stop()

        assert any(e["type"] == "vlm_completed" for e in dispatched)
        assert any(e["type"] == "tts_completed" for e in dispatched)
        assert any(c.is_final for c in audio_chunks)
        assert session.metrics.inference_turns_completed == 1
        mgr.delete_session(session.session_id)

    asyncio.run(_run())


def test_text_queue_errors_and_cancellation_never_deadlock() -> None:
    async def _run() -> None:
        from app.inference.tts import TTSError
        from app.inference.vlm import VLMChunk, VLMError

        # 1. VLM exception with text_queue_maxsize=1
        mgr = SessionManager(vad_mode="energy")
        s1 = mgr.create_session()
        d1: list[dict[str, object]] = []

        class _FailMidVLM(MockVLMProvider):
            async def stream_response(self, request: VLMRequest):
                yield VLMChunk(delta="First sentence. ", seq=0, is_final=False)
                raise VLMError("simulated vlm failure")

        async def _noop_enq(_item, _ev, _t):
            return True

        c1 = SessionInferenceCoordinator(
            session=s1,
            vlm_provider=_FailMidVLM(),
            tts_provider=MockTTSProvider(),
            dispatch_json=lambda ev: (d1.append(ev), True)[1],
            enqueue_binary_audio=_noop_enq,
            purge_turn_audio=lambda _ts: 0,
            text_queue_maxsize=1,
        )
        await c1.handle_utterance(_make_completed_utterance(s1.session_id, 1))
        await asyncio.wait_for(asyncio.gather(*list(c1._turn_tasks)), timeout=1.0)
        await c1.stop()
        assert any(e["type"] == "inference_error" and e["stage"] == "vlm" for e in d1)
        mgr.delete_session(s1.session_id)

        # 2. TTS exception while text_queue is full (maxsize=1)
        s2 = mgr.create_session()
        d2: list[dict[str, object]] = []
        c2 = SessionInferenceCoordinator(
            session=s2,
            vlm_provider=MockVLMProvider(tokens=("One. ", "Two. ", "Three. ", "Four.")),
            tts_provider=MockTTSProvider(fail_with=TTSError("simulated tts failure")),
            dispatch_json=lambda ev: (d2.append(ev), True)[1],
            enqueue_binary_audio=_noop_enq,
            purge_turn_audio=lambda _ts: 0,
            text_queue_maxsize=1,
        )
        await c2.handle_utterance(_make_completed_utterance(s2.session_id, 1))
        await asyncio.wait_for(asyncio.gather(*list(c2._turn_tasks)), timeout=1.0)
        await c2.stop()
        assert any(e["type"] == "inference_error" and e["stage"] == "tts" for e in d2)
        mgr.delete_session(s2.session_id)

        # 3. Cancellation while queue is full & while TTS waits for next text item, plus shutdown
        s3 = mgr.create_session()
        c3 = SessionInferenceCoordinator(
            session=s3,
            vlm_provider=MockVLMProvider(
                tokens=("One. ", "Two. ", "Three. ", "Four."),
                token_delay_s=0.05,
            ),
            tts_provider=MockTTSProvider(chunk_delay_s=0.2),
            dispatch_json=lambda _ev: True,
            enqueue_binary_audio=_noop_enq,
            purge_turn_audio=lambda _ts: 0,
            text_queue_maxsize=1,
        )
        await c3.handle_utterance(_make_completed_utterance(s3.session_id, 1))
        await asyncio.sleep(0.03)
        t0 = time.perf_counter()
        await asyncio.wait_for(c3.stop(), timeout=1.0)
        assert (time.perf_counter() - t0) < 0.3
        assert len(c3._turn_tasks) == 0
        mgr.delete_session(s3.session_id)

    asyncio.run(_run())


def test_cancellable_queue_helpers_cleanup_and_task_done_accounting() -> None:
    from app.inference.pipeline import (
        get_queue_item_cancellable,
        put_queue_item_cancellable,
    )

    async def _run() -> None:
        me = asyncio.current_task()

        # 1. Cancel put_queue_item_cancellable while queue is full
        q_full: asyncio.Queue[str | None] = asyncio.Queue(maxsize=1)
        q_full.put_nowait("existing")
        cancel_ev1 = asyncio.Event()
        exit_ev1 = asyncio.Event()
        put_parent = asyncio.create_task(
            put_queue_item_cancellable(q_full, "blocked", cancel_ev1, exit_ev1)
        )
        # Let put_parent enter asyncio.wait
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        put_parent.cancel()
        with pytest.raises(asyncio.CancelledError):
            await put_parent

        # Verify zero orphaned helper tasks remain
        assert [t for t in asyncio.all_tasks() if t is not me and not t.done()] == []

        # Drain existing item and verify cancelled put_task did NOT leave a pending put
        assert q_full.get_nowait() == "existing"
        q_full.task_done()
        assert q_full.empty()
        assert await put_queue_item_cancellable(q_full, "after_cancel", cancel_ev1, exit_ev1) is True
        assert q_full.get_nowait() == "after_cancel"
        q_full.task_done()
        await asyncio.wait_for(q_full.join(), timeout=0.5)

        # 2. Cancel get_queue_item_cancellable while queue is empty
        q_empty: asyncio.Queue[str | None] = asyncio.Queue(maxsize=2)
        cancel_ev2 = asyncio.Event()
        get_parent = asyncio.create_task(get_queue_item_cancellable(q_empty, cancel_ev2))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        get_parent.cancel()
        with pytest.raises(asyncio.CancelledError):
            await get_parent

        assert [t for t in asyncio.all_tasks() if t is not me and not t.done()] == []

        # Subsequent put + get works cleanly without cancelled helper stealing item
        q_empty.put_nowait("fresh")
        ok, val = await get_queue_item_cancellable(q_empty, cancel_ev2)
        assert ok is True and val == "fresh"
        q_empty.task_done()
        await asyncio.wait_for(q_empty.join(), timeout=0.5)

        # 3. Simultaneous get_task completion and cancel_event.set() in same event-loop window
        q_race: asyncio.Queue[str | None] = asyncio.Queue(maxsize=2)
        cancel_ev3 = asyncio.Event()
        race_task = asyncio.create_task(get_queue_item_cancellable(q_race, cancel_ev3))
        await asyncio.sleep(0)
        # Put item and set cancel in the same event-loop turn
        q_race.put_nowait("raced_item")
        cancel_ev3.set()
        ok_race, val_race = await race_task
        if ok_race:
            q_race.task_done()
        # task_done() accounting must be balanced so join() returns immediately
        await asyncio.wait_for(q_race.join(), timeout=0.5)
        assert val_race in ("raced_item", None)
        assert [t for t in asyncio.all_tasks() if t is not me and not t.done()] == []

    asyncio.run(_run())
