"""Phase 4.3.7 regression tests: visual context freshness, Turn 27 fix, and LLM timings."""

import asyncio
from io import BytesIO
import json
import sys
import time
from pathlib import Path
import httpx
import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.inference.asr import MockASRProvider
from app.inference.config import InferenceConfig
from app.inference.pipeline import QueuedBinaryAudio
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import (
    OpenAICompatibleTextLLMProvider,
    TextLLMRequest,
)
from app.inference.tts import MockTTSProvider
from app.inference.visual_context import VisualContextEntry, VisualContextManager
from app.inference.vlm import MockVLMProvider
from app.session import AudioPacket, CompletedUtterance, SessionManager
from app.video.frame_buffer import VideoFrame


def _make_jpeg(rgb: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), color=rgb).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _make_pkt(seq: int = 0, ts_us: int = 100_000) -> AudioPacket:
    arr = np.full(512, 256, dtype=np.int16)
    return AudioPacket(
        sequence=seq,
        timestamp_us=ts_us,
        pcm_bytes=arr.tobytes(),
        samples_int16=arr,
        samples_float32=arr.astype(np.float32) / 32768.0,
    )


def test_visual_context_default_max_age_5000ms(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VISUAL_CONTEXT_MAX_AGE_MS", raising=False)
    monkeypatch.setenv("VLM_PROVIDER", "mock")
    monkeypatch.setenv("TTS_PROVIDER", "mock")
    monkeypatch.setenv("PIPELINE_MODE", "text_first")
    monkeypatch.setenv("ASR_PROVIDER", "mock")
    monkeypatch.setenv("TEXT_LLM_PROVIDER", "mock")
    cfg = InferenceConfig.from_env()
    assert cfg.visual_context_max_age_ms == 5000


def test_stale_visual_context_excluded_and_non_visual_followup_safe() -> None:
    async def _run() -> None:
        sm = SessionManager()
        s1 = sm.create_session()
        s2 = sm.create_session()

        prompts_seen: list[list[dict[str, str]]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            prompts_seen.append(body["messages"])
            user_msg = body["messages"][-1]["content"]
            if "planet is closest" in user_msg:
                ans = "Mercury is the planet closest to the Sun."
            elif "hotter than Earth" in user_msg:
                ans = "Yes, Mercury's daytime surface is much hotter than Earth."
            else:
                ans = "I see a solid red image."
            sse = (
                f'data: {{"choices":[{{"delta":{{"content":{json.dumps(ans)}}},"finish_reason":"stop"}}]}}\n\n'
                "data: [DONE]\n\n"
            ).encode("utf-8")
            return httpx.Response(200, content=sse)

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            llm = OpenAICompatibleTextLLMProvider(
                base_url="https://api.groq.com/openai/v1",
                api_key="test-key",
                client=client,
            )

            # 5000 ms max age; stale red image from 20s ago must NEVER enter prompt
            vc1 = VisualContextManager(max_age_us=5_000_000)
            vc1._latest = VisualContextEntry(
                description="A solid red image.",
                captured_timestamp_us=1_000_000,
                updated_at_ns=time.perf_counter_ns() - 20_000_000_000,
                frame_sequence=1,
            )

            ev1: list[dict[str, object]] = []

            async def _enq(_item: QueuedBinaryAudio, _ce: asyncio.Event, _t: float) -> bool:
                return True

            # Session 1: Turn 1 "What planet is closest to the Sun?", Turn 2 "Is it hotter than Earth?"
            asr_answers = iter(["What planet is closest to the Sun?", "Is it hotter than Earth?"])

            class _SeqASR(MockASRProvider):
                async def transcribe_stream(self, request):
                    self._transcript = next(asr_answers)
                    async for ev in super().transcribe_stream(request):
                        yield ev

            c1 = TextFirstInferenceCoordinator(
                session=s1,
                asr_provider=_SeqASR(),
                text_llm_provider=llm,
                tts_provider=MockTTSProvider(chunk_delay_s=0.0),
                vlm_provider=MockVLMProvider(["Unused"]),
                dispatch_json=lambda e: ev1.append(e),
                enqueue_binary_audio=_enq,
                purge_turn_audio=lambda _t: 0,
                visual_context=vc1,
            )
            c1.start()

            try:
                u1 = CompletedUtterance(s1.session_id, 1, [_make_pkt(0, 20_000_000)], 0, 20_000_000, 20_032_000, 0, 0, "hangover", False)
                await c1.handle_utterance(u1)
                for _ in range(100):
                    if s1.metrics.inference_turns_completed >= 1:
                        break
                    await asyncio.sleep(0.01)

                u2 = CompletedUtterance(s1.session_id, 2, [_make_pkt(1, 22_000_000)], 0, 22_000_000, 22_032_000, 1, 1, "hangover", False)
                await c1.handle_utterance(u2)
                for _ in range(100):
                    if s1.metrics.inference_turns_completed >= 2:
                        break
                    await asyncio.sleep(0.01)

                # Verify expired red image never entered either turn's current visual context
                for msgs in prompts_seen:
                    assert "A solid red image." not in msgs[-1]["content"]
                    assert "Visual context: unavailable or expired." in msgs[-1]["content"]
                # Verify Turn 2 still received Turn 1 historical conversation cleanly
                assert any(m["role"] == "assistant" and "Mercury" in m["content"] for m in prompts_seen[1])
                # Verify s2 remained completely isolated
                assert s2.metrics.inference_turns_completed == 0
            finally:
                await c1.stop()

    asyncio.run(_run())


def test_scene_change_invalidates_stale_context_and_fresh_context_included() -> None:
    async def _run() -> None:
        sm = SessionManager()
        sess = sm.create_session()
        vc = VisualContextManager(max_age_us=5_000_000, refresh_enabled=True, refresh_interval_us=2_000_000)

        # Frame 1 (blue) -> populate fresh context
        sess.video_buffer.push(VideoFrame(1, 1_000_000, 64, 64, "image/jpeg", _make_jpeg((10, 40, 220))))
        assert vc.schedule_background_refresh(sess, MockVLMProvider(["A blue desk."])) is True
        for _ in range(50):
            if vc.latest is not None:
                break
            await asyncio.sleep(0.01)
        assert vc.latest is not None
        entry, is_fresh, _ = vc.get_latest_valid_context(reference_timestamp_us=2_000_000)
        assert is_fresh is True and entry is not None and "blue desk" in entry.description.lower()

        # Frame 2 (red) -> genuine scene change invalidates old blue description immediately
        sess.video_buffer.push(VideoFrame(2, 3_000_000, 64, 64, "image/jpeg", _make_jpeg((220, 20, 20))))
        assert vc.schedule_background_refresh(sess, MockVLMProvider(["A red mug."], token_delay_s=0.05)) is True
        assert vc.latest is None  # invalidated while refresh is in flight
        for _ in range(50):
            if vc.latest is not None:
                break
            await asyncio.sleep(0.01)
        assert vc.latest is not None
        assert "red mug" in vc.latest.description.lower()
        await vc.stop()

    asyncio.run(_run())


def test_openai_compatible_llm_stage_timings_instrumentation() -> None:
    async def _run() -> None:
        sse = (
            'data: {"choices":[{"delta":{"content":"First "},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"delta":{"content":"second."},"finish_reason":"stop"}],"x_groq":{"usage":{"prompt_tokens":30,"completion_tokens":4}}}\n\n'
            "data: [DONE]\n\n"
        ).encode("utf-8")
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=sse))
        ) as client:
            llm = OpenAICompatibleTextLLMProvider(
                base_url="https://api.groq.com/openai/v1",
                api_key="test-key",
                client=client,
            )
            req = TextLLMRequest(
                "s",
                "t",
                "r",
                "What do you see?",
                visual_context_text="A silver laptop.",
                visual_context_is_fresh=True,
                visual_context_age_ms=120.0,
            )
            prompt = llm.build_user_prompt(req)
            assert "Visual context (fresh, 120 ms ago): A silver laptop." in prompt
            stale_prompt = llm.build_user_prompt(
                TextLLMRequest("s", "t", "r", "Hi", visual_context_text="Old", visual_context_is_fresh=False)
            )
            assert "Old" not in stale_prompt
            assert "unavailable or expired" in stale_prompt

            chunks = [c async for c in llm.stream_response(req)]
            final = chunks[-1]
            assert final.is_final is True
            assert final.timings_ms is not None
            for key in ("headers_ms", "first_byte_ms", "ttft_ms", "total_ms", "inter_token_max_ms", "retry_delay_ms"):
                assert key in final.timings_ms
                assert final.timings_ms[key] >= 0.0

    asyncio.run(_run())
