"""Unit, safety, cancellation, and scene-change tests for Phase 4.2.3 text-first architecture."""

import asyncio
from io import BytesIO
import json
from pathlib import Path
import struct
import sys
import time
from fastapi.testclient import TestClient
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.inference.asr import ASRError, ASRRequest, ASRValidationError, GeminiASRProvider, MockASRProvider
from app.inference.audio_framing import parse_tts_audio_frame
from app.inference.config import InferenceConfig
from app.inference.pipeline import QueuedBinaryAudio
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import (
    GeminiTextLLMProvider,
    MockTextLLMProvider,
    TextLLMError,
    TextLLMRequest,
    TextLLMValidationError,
)
from app.inference.tts import MockTTSProvider
from app.inference.visual_context import VisualContextManager
from app.inference.vlm import MockVLMProvider, VLMChunk, VLMProvider, VLMRequest
from app.main import OutgoingEventQueue, _dispatch_outgoing, app
from app.session import AudioPacket, CompletedUtterance, SessionManager
from app.video.frame_buffer import VideoFrame
import numpy as np


def _make_jpeg(rgb: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), color=rgb).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _make_dummy_pkt(seq: int = 0, ts_us: int = 100_000) -> AudioPacket:
    arr = np.full(512, 256, dtype=np.int16)
    return AudioPacket(
        sequence=seq,
        timestamp_us=ts_us,
        pcm_bytes=arr.tobytes(),
        samples_int16=arr,
        samples_float32=arr.astype(np.float32) / 32768.0,
    )


def _make_audio_wire_pkt(seq: int, ts_us: int, amp: int) -> bytes:
    sample = struct.pack("<h", amp) * 512
    return struct.pack(">IQII", seq, ts_us, len(sample), 0)[:16] + sample


def test_asr_and_text_llm_providers_contracts() -> None:
    async def _run() -> None:
        with pytest.raises(ASRValidationError):
            _ = [e async for e in MockASRProvider().transcribe_stream(ASRRequest("s", "t", "r", b""))]
        with pytest.raises(TextLLMValidationError):
            _ = [c async for c in MockTextLLMProvider().stream_response(TextLLMRequest("s", "t", "r", "   "))]

        # MockASRProvider partial + final
        events = [
            e
            async for e in MockASRProvider("What is on the desk?").transcribe_stream(
                ASRRequest("s1", "t1", "r1", b"\x01\x00" * 512)
            )
        ]
        assert len(events) == 2
        assert events[0].is_final is False
        assert events[1].is_final is True
        assert events[1].text == "What is on the desk?"

        # GeminiASRProvider + GeminiTextLLMProvider with mocked httpx client
        class _FakeSSE:
            def __init__(self, lines: list[str], status_code: int = 200) -> None:
                self._lines = lines
                self.status_code = status_code
                self.closed = False

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_a):
                return False

            async def aread(self) -> bytes:
                return b"err"

            async def aclose(self) -> None:
                self.closed = True

            async def aiter_lines(self):
                for ln in self._lines:
                    yield ln

        class _FakeClient:
            def __init__(self, lines: list[str], status_code: int = 200) -> None:
                self._lines = lines
                self._status = status_code

            def stream(self, *_a, **_kw):
                return _FakeSSE(self._lines, self._status)

        asr_lines = [
            "data: " + json.dumps({"candidates": [{"content": {"parts": [{"text": "Hello "}]}}]}),
            "data: " + json.dumps({"candidates": [{"content": {"parts": [{"text": "world"}]}}]}),
        ]
        g_asr = GeminiASRProvider("k", client=_FakeClient(asr_lines))
        g_evs = [e async for e in g_asr.transcribe_stream(ASRRequest("s", "t", "r", b"\x01\x00" * 512))]
        assert g_evs[-1].is_final is True
        assert g_evs[-1].text == "Hello world"

        g_asr_err = GeminiASRProvider("k", client=_FakeClient([], status_code=429))
        with pytest.raises(ASRError, match="429"):
            _ = [e async for e in g_asr_err.transcribe_stream(ASRRequest("s", "t", "r", b"\x01\x00" * 512))]

        llm_lines = [
            "data: " + json.dumps({"candidates": [{"content": {"parts": [{"text": "I see a cup."}]}}]})
        ]
        g_llm = GeminiTextLLMProvider("k", client=_FakeClient(llm_lines))
        llm_chunks = [
            c
            async for c in g_llm.stream_response(
                TextLLMRequest("s", "t", "r", "What is this?", visual_context_text="A red cup", visual_context_is_fresh=True, visual_context_age_ms=100.0)
            )
        ]
        assert llm_chunks[0].delta == "I see a cup."
        assert llm_chunks[-1].is_final is True

        g_llm_err = GeminiTextLLMProvider("k", client=_FakeClient([], status_code=500))
        with pytest.raises(TextLLMError, match="500"):
            _ = [c async for c in g_llm_err.stream_response(TextLLMRequest("s", "t", "r", "Hi"))]

    asyncio.run(_run())


def test_visual_context_manager_monotonic_expiry_and_scene_change() -> None:
    async def _run() -> None:
        vcm = VisualContextManager(max_age_us=2_000_000, max_description_chars=40)
        assert vcm.update_context("  A   blue   mug   on a wooden desk with extra trailing words  ", 2_000_000, frame_sequence=2) is True
        assert len(vcm.latest.description) <= 40

        # Older timestamp cannot overwrite newer scene context
        assert vcm.update_context("Old red ball", 1_000_000, frame_sequence=1) is False
        assert "blue mug" in vcm.latest.description

        # Freshness window check
        entry, is_fresh, age_ms = vcm.get_latest_valid_context(reference_timestamp_us=3_000_000)
        assert entry is not None and is_fresh is True and age_ms == 1000.0
        entry2, is_fresh2, age_ms2 = vcm.get_latest_valid_context(reference_timestamp_us=6_000_000)
        assert entry2 is not None and is_fresh2 is False and age_ms2 == 4000.0

        # Scene-change refresh updates context via VLMProvider
        class _SceneVLM(VLMProvider):
            async def stream_response(self, request: VLMRequest):
                yield VLMChunk(delta="A green notebook appeared.", seq=0, is_final=True)

        mgr = SessionManager()
        sess = mgr.create_session()
        sess.video_buffer.push(
            VideoFrame(sequence=0, timestamp_us=1_000_000, payload=_make_jpeg((0, 0, 255)), width=64, height=64, encoding="jpeg")
        )
        sess.video_buffer.push(
            VideoFrame(sequence=1, timestamp_us=5_000_000, payload=_make_jpeg((0, 255, 0)), width=64, height=64, encoding="jpeg")
        )
        refreshed = await vcm.refresh_now(sess, _SceneVLM(), end_timestamp_us=5_000_000)
        assert refreshed is not None
        assert "green notebook" in refreshed.description
        assert refreshed.captured_timestamp_us == 5_000_000
        mgr.delete_session(sess.session_id)

    asyncio.run(_run())


def test_text_first_coordinator_barge_in_and_session_isolation() -> None:
    async def _run() -> None:
        mgr = SessionManager()
        sess_a = mgr.create_session()
        sess_b = mgr.create_session()
        out_a = OutgoingEventQueue()
        out_b = OutgoingEventQueue()
        audio_a: list[QueuedBinaryAudio] = []
        audio_b: list[QueuedBinaryAudio] = []

        async def _enq_a(item: QueuedBinaryAudio, ce: asyncio.Event, _t: float) -> bool:
            if ce.is_set() or not sess_a.playback.is_turn_valid(item.turn_id):
                return False
            audio_a.append(item)
            return True

        async def _enq_b(item: QueuedBinaryAudio, ce: asyncio.Event, _t: float) -> bool:
            if ce.is_set() or not sess_b.playback.is_turn_valid(item.turn_id):
                return False
            audio_b.append(item)
            return True

        vcm_a = VisualContextManager()
        vcm_a.update_context("Blue keyboard", 1_000_000, 1)
        vcm_b = VisualContextManager()
        vcm_b.update_context("Red apple", 1_000_000, 1)

        events_a: list[dict[str, object]] = []
        events_b: list[dict[str, object]] = []
        coord_a = TextFirstInferenceCoordinator(
            session=sess_a,
            asr_provider=MockASRProvider("What do you see?"),
            text_llm_provider=MockTextLLMProvider(),
            tts_provider=MockTTSProvider(),
            vlm_provider=MockVLMProvider(),
            dispatch_json=lambda ev: events_a.append(ev),
            enqueue_binary_audio=_enq_a,
            purge_turn_audio=lambda tseq: out_a.purge_turn_audio_nowait(tseq, sess_a),
            visual_context=vcm_a,
        )
        coord_b = TextFirstInferenceCoordinator(
            session=sess_b,
            asr_provider=MockASRProvider("What do you see?"),
            text_llm_provider=MockTextLLMProvider(),
            tts_provider=MockTTSProvider(),
            vlm_provider=MockVLMProvider(),
            dispatch_json=lambda ev: events_b.append(ev),
            enqueue_binary_audio=_enq_b,
            purge_turn_audio=lambda tseq: out_b.purge_turn_audio_nowait(tseq, sess_b),
            visual_context=vcm_b,
        )
        coord_a.start()
        coord_b.start()

        utt_a = CompletedUtterance(sess_a.session_id, 1, [_make_dummy_pkt(0, 1_500_000)], 0, 1_000_000, 1_500_000, 0, 0, "hangover_complete", False)
        utt_b = CompletedUtterance(sess_b.session_id, 1, [_make_dummy_pkt(0, 1_500_000)], 0, 1_000_000, 1_500_000, 0, 0, "hangover_complete", False)
        await asyncio.gather(coord_a.handle_utterance(utt_a), coord_b.handle_utterance(utt_b))
        deadline = time.monotonic() + 2.0
        while (sess_a.metrics.inference_turns_completed < 1 or sess_b.metrics.inference_turns_completed < 1) and time.monotonic() < deadline:
            await asyncio.sleep(0.01)

        text_a = next(e["text"] for e in events_a if e.get("type") == "vlm_completed")
        text_b = next(e["text"] for e in events_b if e.get("type") == "vlm_completed")
        assert "Blue keyboard" in text_a and "Red apple" not in text_a
        assert "Red apple" in text_b and "Blue keyboard" not in text_b

        # Cancellation during slow ASR prevents LLM/TTS/stale audio
        audio_a.clear()
        slow_coord = TextFirstInferenceCoordinator(
            session=sess_a,
            asr_provider=MockASRProvider("Slow", delay_s=1.0),
            text_llm_provider=MockTextLLMProvider(),
            tts_provider=MockTTSProvider(),
            vlm_provider=MockVLMProvider(),
            dispatch_json=lambda ev: events_a.append(ev),
            enqueue_binary_audio=_enq_a,
            purge_turn_audio=lambda tseq: out_a.purge_turn_audio_nowait(tseq, sess_a),
            visual_context=vcm_a,
        )
        slow_coord.start()
        utt_slow = CompletedUtterance(sess_a.session_id, 2, [_make_dummy_pkt(1, 2_500_000)], 0, 2_000_000, 2_500_000, 1, 1, "hangover_complete", False)
        await slow_coord.handle_utterance(utt_slow)
        await asyncio.sleep(0.02)
        assert slow_coord.cancel_active_turn("barge_in") is True
        await asyncio.sleep(0.05)
        assert audio_a == []

        await coord_a.stop()
        await coord_b.stop()
        await slow_coord.stop()
        mgr.delete_session(sess_a.session_id)
        mgr.delete_session(sess_b.session_id)

    asyncio.run(_run())


def test_pipeline_mode_text_first_feature_flag_websocket(monkeypatch) -> None:
    monkeypatch.setenv("PIPELINE_MODE", "text_first")
    monkeypatch.setenv("VLM_PROVIDER", "mock")
    monkeypatch.setenv("ASR_PROVIDER", "mock")
    monkeypatch.setenv("TEXT_LLM_PROVIDER", "mock")
    monkeypatch.setenv("TTS_PROVIDER", "mock")
    cfg = InferenceConfig.from_env()
    assert cfg.pipeline_mode == "text_first"

    with TestClient(app) as client:
        sid = client.post("/api/session").json()["session_id"]
        with client.websocket_connect(f"/ws/audio/{sid}?inference=1") as aws:
            ts = 1_000_000
            seq = 0
            for _ in range(12):
                aws.send_bytes(_make_audio_wire_pkt(seq, ts, 9000))
                seq += 1
                ts += 32_000
            for _ in range(12):
                aws.send_bytes(_make_audio_wire_pkt(seq, ts, 0))
                seq += 1
                ts += 32_000

            started = None
            saw_final = False
            saw_done = False
            while not (saw_final and saw_done):
                msg = aws.receive()
                if "text" in msg and msg["text"]:
                    ev = json.loads(msg["text"])
                    if ev.get("type") == "inference_started":
                        started = ev
                    elif ev.get("type") == "tts_completed":
                        saw_done = True
                elif "bytes" in msg and msg["bytes"]:
                    bf = parse_tts_audio_frame(msg["bytes"])
                    if bf.is_final:
                        saw_final = True
            assert started is not None
            assert started.get("pipeline_mode") == "text_first"
        assert client.delete(f"/api/session/{sid}").status_code == 200
