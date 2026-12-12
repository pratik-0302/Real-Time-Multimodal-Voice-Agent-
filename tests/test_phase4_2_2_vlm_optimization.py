"""Unit and reliability tests for Phase 4.2.2 PersistentGeminiVLMProvider and early clause emission."""

import asyncio
import json
from pathlib import Path
import sys
import time
import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.inference.config import ProviderConfigError, VLMConfig
from app.inference.pipeline import SentenceClauseChunker
from app.inference.vlm import PersistentGeminiVLMProvider, VLMError, VLMRequest


def test_sentence_clause_chunker_fast_first_clause() -> None:
    chunker = SentenceClauseChunker(
        min_clause_chars=20,
        max_buffer_chars=80,
        min_first_clause_chars=12,
        max_first_clause_chars=36,
    )
    # 13 chars ending in ',' -> emits immediately on first clause
    assert chunker.push("Hello there, ") == ["Hello there,"]
    # Subsequent 13-char clause with ',' waits for >= 20 chars
    assert chunker.push("short phrase, ") == []
    assert chunker.push("and more.") == ["short phrase, and more."]

    # Long first clause with no punctuation emits on word boundary at >= 36 chars
    chunker2 = SentenceClauseChunker(
        min_clause_chars=20,
        max_buffer_chars=80,
        min_first_clause_chars=12,
        max_first_clause_chars=36,
    )
    first = chunker2.push("I can see a bright blue coffee mug sitting ")
    assert len(first) == 1
    assert first[0].startswith("I can see a bright blue")


def test_persistent_gemini_vlm_reuse_reconnect_cancel_and_close(monkeypatch) -> None:
    async def _run() -> None:
        with pytest.raises(ProviderConfigError):
            VLMConfig(provider="gemini_persistent", gemini_api_key="")

        cfg = VLMConfig(provider="gemini_persistent", gemini_api_key="secret-k")
        assert "secret-k" not in str(cfg.to_safe_dict())

        provider = PersistentGeminiVLMProvider(cfg)
        c1, managed1 = provider._get_or_create_client()
        c2, managed2 = provider._get_or_create_client()
        assert managed1 is True and managed2 is True
        assert c1 is c2
        await provider.aclose()
        assert provider._persistent_client is None

        # Stale keep-alive RemoteProtocolError on attempt 0 retries once and succeeds
        sse_ok = [
            "data: " + json.dumps({"candidates": [{"content": {"parts": [{"text": "Hi there."}]}}]}),
            "data: " + json.dumps({"candidates": [{"finishReason": "STOP"}]}),
        ]

        class _FakeResp:
            def __init__(self, lines: list[str], delay_after_first: float = 0.0) -> None:
                self._lines = lines
                self._delay = delay_after_first
                self.status_code = 200
                self.headers = {}
                self.closed = False

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_a):
                return False

            async def aclose(self) -> None:
                self.closed = True

            async def aiter_lines(self):
                for idx, ln in enumerate(self._lines):
                    if idx == 1 and self._delay > 0:
                        await asyncio.sleep(self._delay)
                    yield ln

        calls = 0

        class _FakeClient:
            def stream(self, *_a, **_kw):
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise httpx.RemoteProtocolError("stale keepalive")
                return _FakeResp(sse_ok)

            async def aclose(self) -> None:
                return None

        monkeypatch.setattr(httpx, "AsyncClient", lambda **_kw: _FakeClient())
        p_retry = PersistentGeminiVLMProvider(cfg)

        req = VLMRequest(
            session_id="s1",
            turn_id="t1",
            request_id="r1",
            pcm_audio=b"\x01\x00" * 512,
            utterance_start_us=0,
            utterance_end_us=32_000,
        )
        chunks = [c async for c in p_retry.stream_response(req)]
        assert calls == 2
        assert chunks[0].delta == "Hi there."
        assert chunks[-1].is_final is True

        # Mid-stream cancellation closes response promptly
        blocked_resp = _FakeResp(sse_ok, delay_after_first=5.0)

        class _BlockedClient:
            def stream(self, *_a, **_kw):
                return blocked_resp

        p_cancel = PersistentGeminiVLMProvider(cfg, client=_BlockedClient())
        cancel_ev = asyncio.Event()
        req_cancel = VLMRequest(
            session_id="s1",
            turn_id="t2",
            request_id="r2",
            pcm_audio=b"\x01\x00" * 512,
            utterance_start_us=0,
            utterance_end_us=32_000,
            cancel_event=cancel_ev,
        )
        t0 = time.perf_counter()
        seen = []
        async for ch in p_cancel.stream_response(req_cancel):
            seen.append(ch)
            cancel_ev.set()
        assert len(seen) == 1
        assert blocked_resp.closed is True
        assert (time.perf_counter() - t0) < 0.3

    asyncio.run(_run())
