"""Phase 4.3.4 regression tests: pre-warming, visual refresh, stage timings, and isolation."""

import asyncio
from io import BytesIO
import struct
import sys
import time
import uuid
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.inference.asr import (
    MockASRProvider,
    MoonshineASRProvider,
    clear_moonshine_cache,
)
from app.inference.audio_framing import BinaryAudioFrame, serialize_tts_audio_frame
from app.inference.config import InferenceConfig, ProviderConfigError
from app.inference.pipeline import QueuedBinaryAudio
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import MockTextLLMProvider
from app.inference.tts import MockTTSProvider, clear_piper_voice_cache
from app.inference.visual_context import VisualContextManager
from app.inference.vlm import MockVLMProvider
import app.main as main_mod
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


def test_phase4_3_4_config_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PIPELINE_MODE", "text_first")
    monkeypatch.setenv("VLM_PROVIDER", "mock")
    monkeypatch.setenv("TTS_PROVIDER", "mock")
    monkeypatch.setenv("ASR_PROVIDER", "mock")
    monkeypatch.setenv("TEXT_LLM_PROVIDER", "mock")
    monkeypatch.setenv("PREWARM_ASR", "true")
    monkeypatch.setenv("PREWARM_TTS", "false")
    monkeypatch.setenv("VISUAL_CONTEXT_REFRESH_ENABLED", "true")
    monkeypatch.setenv("VISUAL_CONTEXT_REFRESH_INTERVAL_MS", "2000")
    monkeypatch.setenv("VISUAL_CONTEXT_MAX_AGE_MS", "10000")

    cfg = InferenceConfig.from_env()
    assert cfg.prewarm_asr is True
    assert cfg.prewarm_tts is False
    assert cfg.visual_context_refresh_enabled is True
    assert cfg.visual_context_refresh_interval_ms == 2000
    assert cfg.visual_context_max_age_ms == 10000

    monkeypatch.setenv("VISUAL_CONTEXT_MAX_AGE_MS", "0")
    with pytest.raises(ProviderConfigError, match="VISUAL_CONTEXT_MAX_AGE_MS"):
        InferenceConfig.from_env()


def test_lifespan_prewarm_success_failure_and_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_moonshine_cache()
    clear_piper_voice_cache()

    calls = {"asr": 0, "tts": 0}

    async def _fake_asr_prewarm(self) -> None:
        calls["asr"] += 1

    async def _fake_tts_prewarm(self) -> None:
        calls["tts"] += 1

    monkeypatch.setenv("PIPELINE_MODE", "text_first")
    monkeypatch.setenv("VLM_PROVIDER", "mock")
    monkeypatch.setenv("ASR_PROVIDER", "moonshine")
    monkeypatch.setenv("TEXT_LLM_PROVIDER", "mock")
    monkeypatch.setenv("TTS_PROVIDER", "piper")
    monkeypatch.setenv("PIPER_MODEL_PATH", "models/piper/en_US-ljspeech-medium.onnx")
    monkeypatch.setenv("PREWARM_ASR", "true")
    monkeypatch.setenv("PREWARM_TTS", "true")
    monkeypatch.setattr(MoonshineASRProvider, "prewarm", _fake_asr_prewarm)
    monkeypatch.setattr(main_mod.PiperTTSProvider, "prewarm", _fake_tts_prewarm)

    with TestClient(main_mod.app) as client:
        h = client.get("/health").json()
        assert h["status"] == "ok"
        assert h["prewarm_stats"]["asr_prewarmed"] is True
        assert h["prewarm_stats"]["tts_prewarmed"] is True
    assert calls == {"asr": 1, "tts": 1}

    # Startup failure must raise explicit actionable RuntimeError
    async def _failing_tts_prewarm(self) -> None:
        raise FileNotFoundError("missing onnx")

    monkeypatch.setattr(main_mod.PiperTTSProvider, "prewarm", _failing_tts_prewarm)
    with pytest.raises(RuntimeError, match="Startup pre-warming failed for Piper TTS"):
        with TestClient(main_mod.app):
            pass


def test_concurrent_moonshine_prewarm_loads_once() -> None:
    load_count = 0

    class _FakeTr:
        def close(self) -> None:
            pass

    def _factory(_p: str, _a: str, _l: str):
        nonlocal load_count
        time.sleep(0.05)
        load_count += 1
        return _FakeTr()

    async def _run() -> None:
        provider = MoonshineASRProvider(transcriber_factory=_factory)
        await asyncio.gather(provider.prewarm(), provider.prewarm(), provider.prewarm())
        assert load_count == 1
        await provider.aclose()

    asyncio.run(_run())


def test_visual_context_refresh_retained_entries_isolation_and_cancellation() -> None:
    async def _run() -> None:
        sm = SessionManager()
        s1 = sm.create_session()
        s2 = sm.create_session()

        s1.video_buffer.push(
            VideoFrame(1, 1_000_000, 64, 64, "image/jpeg", _make_jpeg((10, 40, 200)))
        )

        # 1. Disabled refresh returns False
        vcm_off = VisualContextManager(refresh_enabled=False)
        assert vcm_off.schedule_background_refresh(s1, MockVLMProvider(["Desk"])) is False

        # 2. Enabled refresh reads retained_entries() and populates s1 only
        vcm1 = VisualContextManager(max_age_us=10_000_000, refresh_enabled=True, refresh_interval_us=2_000_000)
        vcm2 = VisualContextManager(max_age_us=10_000_000, refresh_enabled=True, refresh_interval_us=2_000_000)
        assert vcm1.schedule_background_refresh(s1, MockVLMProvider(["A blue desk."])) is True
        for _ in range(50):
            if vcm1.latest is not None:
                break
            await asyncio.sleep(0.01)
        assert vcm1.latest is not None
        assert "blue desk" in vcm1.latest.description.lower()
        assert vcm2.latest is None

        # 3. Stale update rejection (older timestamp_us rejected)
        assert vcm1.update_context("Older scene", captured_timestamp_us=500_000, frame_sequence=0) is False
        assert "blue desk" in vcm1.latest.description.lower()

        # 4. Refresh cancellation stops task cleanly
        s2.video_buffer.push(
            VideoFrame(1, 1_000_000, 64, 64, "image/jpeg", _make_jpeg((200, 20, 20)))
        )
        vcm_slow = VisualContextManager(refresh_enabled=True)
        assert vcm_slow.schedule_background_refresh(s2, MockVLMProvider(["Slow"], token_delay_s=2.0)) is True
        await asyncio.sleep(0.01)
        await vcm_slow.stop()
        assert vcm_slow._refresh_task is None

    asyncio.run(_run())


def test_text_first_stage_timings_and_46_byte_header_layout() -> None:
    async def _run() -> None:
        sm = SessionManager()
        sess = sm.create_session()
        events: list[dict[str, object]] = []
        frames: list[bytes] = []

        async def _enq(item: QueuedBinaryAudio, ce: asyncio.Event, _t: float) -> bool:
            if ce.is_set() or not sess.playback.is_turn_valid(item.turn_id):
                return False
            frames.append(item.raw_bytes)
            return True

        coord = TextFirstInferenceCoordinator(
            session=sess,
            asr_provider=MockASRProvider("What is here?"),
            text_llm_provider=MockTextLLMProvider(),
            tts_provider=MockTTSProvider(chunk_delay_s=0.0),
            vlm_provider=MockVLMProvider(["Desk"]),
            dispatch_json=lambda ev: events.append(ev),
            enqueue_binary_audio=_enq,
            purge_turn_audio=lambda _s: 0,
        )
        coord.start()
        try:
            utt = CompletedUtterance(
                sess.session_id,
                1,
                [_make_dummy_pkt(0, 100_000)],
                0,
                100_000,
                132_000,
                0,
                0,
                "hangover_complete",
                False,
            )
            await coord.handle_utterance(utt)
            for _ in range(100):
                if any(e.get("type") == "tts_completed" for e in events):
                    break
                await asyncio.sleep(0.01)

            done_ev = next(e for e in events if e.get("type") == "tts_completed")
            st = done_ev["stage_timings_ms"]
            assert isinstance(st, dict)
            for key in (
                "asr_first_partial_ms",
                "asr_final_ms",
                "llm_ttft_ms",
                "llm_first_sentence_ms",
                "llm_total_ms",
                "tts_synthesis_ttfb_ms",
                "backend_first_enqueue_ms",
            ):
                assert key in st

            # Verify exact 46-byte binary header layout matching streamingAudioPlayer.ts
            raw = frames[0]
            assert raw[:2] == b"VA"
            assert raw[2] == 1  # version
            sample_rate = struct.unpack(">I", raw[36:40])[0]
            channels = raw[40]
            encoding_code = raw[41]
            payload_len = struct.unpack(">I", raw[42:46])[0]
            assert sample_rate == 24000
            assert channels == 1
            assert encoding_code == 1
            assert payload_len == len(raw) - 46
        finally:
            await coord.stop()

    asyncio.run(_run())
