"""Streaming text-only LLM provider abstraction, MockTextLLMProvider, and GeminiTextLLMProvider."""

from abc import ABC, abstractmethod
import asyncio
from collections.abc import AsyncIterator
from contextlib import suppress
from dataclasses import dataclass, field
import json
import math
import random
import time
from urllib.parse import quote, urlparse

import httpx


class TextLLMError(RuntimeError):
    """Base error raised by text LLM providers."""


class TextLLMTimeoutError(TextLLMError):
    """Raised when a text LLM request times out."""


class TextLLMValidationError(TextLLMError):
    """Raised when a text LLM request or config is invalid."""


class TextLLMRateLimitError(TextLLMError):
    """Raised when a text LLM provider returns HTTP 429 rate limit."""

    def __init__(
        self,
        message: str,
        *,
        retry_after_s: float | None = None,
        recoverable: bool = True,
    ) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s
        self.recoverable = recoverable


def _parse_duration_header_s(raw: str | None) -> float | None:
    if not raw:
        return None
    val = raw.strip().lower()
    try:
        if val.endswith("ms"):
            return max(0.0, float(val[:-2]) / 1000.0)
        if val.endswith("s"):
            return max(0.0, float(val[:-1]))
        return max(0.0, float(val))
    except ValueError:
        return None


def _parse_retry_after_seconds(headers: httpx.Headers) -> float | None:
    for key in ("retry-after", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
        parsed = _parse_duration_header_s(headers.get(key))
        if parsed is not None:
            return parsed
    return None


@dataclass(frozen=True, slots=True)
class TextLLMRequest:
    """Streaming text-only LLM request with optional decoupled visual context."""

    session_id: str
    turn_id: str
    request_id: str
    transcript: str
    visual_context_text: str | None = None
    visual_context_is_fresh: bool = False
    visual_context_age_ms: float | None = None
    history: tuple[tuple[str, str], ...] = ()
    system_prompt: str = (
        "Concise real-time voice assistant. Reply in 1-2 short natural sentences "
        "using fresh visual context when relevant; if missing or stale on a visual question, say so briefly."
    )
    cancel_event: asyncio.Event | None = None


@dataclass(frozen=True, slots=True)
class TextLLMChunk:
    """Incremental or final text token delta emitted by TextLLMProvider."""

    delta: str
    seq: int
    is_final: bool = False
    finish_reason: str | None = None
    server_ns: int = field(default_factory=time.perf_counter_ns)
    input_tokens: int | None = None
    output_tokens: int | None = None
    timings_ms: dict[str, float] | None = None


class TextLLMProvider(ABC):
    """Provider-independent streaming text LLM interface."""

    @abstractmethod
    async def stream_response(
        self, request: TextLLMRequest
    ) -> AsyncIterator[TextLLMChunk]:
        """Yield incremental TextLLMChunk items."""
        raise NotImplementedError
        if False:  # pragma: no cover
            yield  # type: ignore[misc]


class MockTextLLMProvider(TextLLMProvider):
    """Deterministic offline streaming text LLM for tests and pipeline baselines."""

    def __init__(self, delay_s: float = 0.0) -> None:
        self._delay_s = delay_s

    async def stream_response(
        self, request: TextLLMRequest
    ) -> AsyncIterator[TextLLMChunk]:
        if not request.transcript.strip():
            raise TextLLMValidationError("Transcript must not be empty")
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        if request.visual_context_text and request.visual_context_is_fresh:
            deltas = ["I see ", f"{request.visual_context_text.strip()}."]
        elif request.visual_context_text:
            deltas = ["From earlier, ", f"I saw {request.visual_context_text.strip()}."]
        else:
            deltas = ["I don't have ", "a current camera view yet."]
        seq = 0
        for d in deltas:
            if request.cancel_event is not None and request.cancel_event.is_set():
                return
            yield TextLLMChunk(delta=d, seq=seq, is_final=False)
            seq += 1
        yield TextLLMChunk(delta="", seq=seq, is_final=True, finish_reason="STOP")


class GeminiTextLLMProvider(TextLLMProvider):
    """Persistent HTTP keep-alive Gemini text-only streaming LLM provider."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        timeout_s: float = 10.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key.strip():
            raise TextLLMValidationError("GEMINI_API_KEY is required for GeminiTextLLMProvider")
        self._api_key = api_key
        self._model = model
        self._timeout_s = timeout_s
        self._external_client = client
        self._persistent_client: httpx.AsyncClient | None = None
        self._loop_id: int | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        lid = id(asyncio.get_running_loop())
        if self._persistent_client is None or self._loop_id != lid:
            self._persistent_client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout_s),
                limits=httpx.Limits(max_connections=8, max_keepalive_connections=4, keepalive_expiry=60.0),
            )
            self._loop_id = lid
        return self._persistent_client

    async def aclose(self) -> None:
        if self._persistent_client is not None:
            c = self._persistent_client
            self._persistent_client = None
            self._loop_id = None
            await c.aclose()

    def build_prompt_text(self, request: TextLLMRequest) -> str:
        if request.visual_context_text and request.visual_context_is_fresh:
            age_str = (
                f"{int(round(request.visual_context_age_ms))} ms ago"
                if request.visual_context_age_ms is not None
                else "unknown age"
            )
            ctx = f"Visual context (fresh, {age_str}): {request.visual_context_text}"
        else:
            ctx = "Visual context: unavailable or expired."
        return f"{ctx}\nUser: {request.transcript.strip()}"

    async def stream_response(
        self, request: TextLLMRequest
    ) -> AsyncIterator[TextLLMChunk]:
        if not request.transcript.strip():
            raise TextLLMValidationError("Transcript must not be empty")
        url = f"{self.BASE_URL}/{quote(self._model, safe='')}:streamGenerateContent?alt=sse"
        headers = {"Content-Type": "application/json", "x-goog-api-key": self._api_key}
        body: dict[str, object] = {
            "contents": [{"role": "user", "parts": [{"text": self.build_prompt_text(request)}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 128},
        }
        if request.system_prompt.strip():
            body["systemInstruction"] = {"parts": [{"text": request.system_prompt}]}

        client = self._get_client()
        seq = 0
        last_finish = "STOP"
        try:
            async with client.stream("POST", url, headers=headers, json=body) as resp:
                if resp.status_code == 429:
                    retry_after_s = _parse_retry_after_seconds(resp.headers)
                    _ = await resp.aread()
                    raise TextLLMRateLimitError(
                        "Gemini TextLLM rate limit reached (HTTP 429).",
                        retry_after_s=retry_after_s,
                        recoverable=True,
                    )
                if resp.status_code >= 400:
                    err = (await resp.aread()).decode("utf-8", errors="replace")
                    raise TextLLMError(f"Gemini TextLLM HTTP {resp.status_code}: {err[:250]}")
                lines_iter = resp.aiter_lines().__aiter__()
                cancel_task = (
                    asyncio.create_task(request.cancel_event.wait())
                    if request.cancel_event is not None
                    else None
                )
                try:
                    while True:
                        if request.cancel_event is not None and request.cancel_event.is_set():
                            await resp.aclose()
                            return
                        next_task = asyncio.create_task(lines_iter.__anext__())
                        wait_set = (
                            {next_task, cancel_task}
                            if cancel_task is not None and not cancel_task.done()
                            else {next_task}
                        )
                        try:
                            done, _ = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
                        finally:
                            if not next_task.done():
                                next_task.cancel()
                                with suppress(asyncio.CancelledError, StopAsyncIteration, Exception):
                                    await next_task
                        if cancel_task is not None and cancel_task in done:
                            await resp.aclose()
                            return
                        try:
                            line = next_task.result()
                        except StopAsyncIteration:
                            break
                        if not line or not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if not raw or raw == "[DONE]":
                            continue
                        try:
                            ev = json.loads(raw)
                        except json.JSONDecodeError as exc:
                            raise TextLLMError(f"Gemini TextLLM malformed SSE JSON: {exc}") from exc
                        if not isinstance(ev, dict):
                            raise TextLLMError("Gemini TextLLM SSE payload is not a JSON object")
                        if "error" in ev and ev["error"]:
                            raise TextLLMError(f"Gemini TextLLM SSE error: {str(ev['error'])[:250]}")
                        cands = ev.get("candidates") or []
                        if cands and isinstance(cands[0], dict):
                            if isinstance(cands[0].get("finishReason"), str):
                                last_finish = cands[0]["finishReason"]
                            parts = (cands[0].get("content") or {}).get("parts") or []
                            for part in parts:
                                txt = part.get("text") if isinstance(part, dict) else None
                                if isinstance(txt, str) and txt:
                                    yield TextLLMChunk(delta=txt, seq=seq, is_final=False)
                                    seq += 1
                finally:
                    if cancel_task is not None and not cancel_task.done():
                        cancel_task.cancel()
                        with suppress(asyncio.CancelledError):
                            await cancel_task
        except httpx.TimeoutException as exc:
            raise TextLLMTimeoutError(f"Gemini TextLLM timed out after {self._timeout_s}s") from exc
        except httpx.HTTPError as exc:
            raise TextLLMError(f"Gemini TextLLM HTTP error: {type(exc).__name__}") from exc

        if request.cancel_event is not None and request.cancel_event.is_set():
            return
        yield TextLLMChunk(delta="", seq=seq, is_final=True, finish_reason=last_finish)


class OpenAICompatibleTextLLMProvider(TextLLMProvider):
    """Persistent HTTP keep-alive OpenAI-compatible streaming chat completions provider."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "llama-3.1-8b-instant",
        timeout_s: float = 10.0,
        max_tokens: int = 128,
        max_response_chars: int = 8192,
        max_retries: int = 2,
        retry_base_delay_ms: int = 500,
        retry_max_delay_ms: int = 3000,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url:
            raise TextLLMValidationError("TEXT_LLM_BASE_URL must not be empty")
        parsed_url = urlparse(cleaned_url)
        if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
            raise TextLLMValidationError("TEXT_LLM_BASE_URL must be a valid http:// or https:// URL")
        if not model.strip():
            raise TextLLMValidationError("TEXT_LLM_MODEL must not be empty")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise TextLLMValidationError("TEXT_LLM_TIMEOUT must be finite and positive")
        if max_tokens <= 0:
            raise TextLLMValidationError("TEXT_LLM_MAX_TOKENS must be positive")
        if max_response_chars <= 0:
            raise TextLLMValidationError("max_response_chars must be positive")
        if max_retries < 0:
            raise TextLLMValidationError("max_retries must be non-negative")
        if retry_base_delay_ms <= 0:
            raise TextLLMValidationError("retry_base_delay_ms must be positive")
        if retry_max_delay_ms < retry_base_delay_ms:
            raise TextLLMValidationError("retry_max_delay_ms must be >= retry_base_delay_ms")
        self._base_url = cleaned_url
        self._api_key = api_key
        self._model = model.strip()
        self._timeout_s = timeout_s
        self._max_tokens = max_tokens
        self._max_response_chars = max_response_chars
        self._max_retries = max_retries
        self._retry_base_delay_ms = retry_base_delay_ms
        self._retry_max_delay_ms = retry_max_delay_ms
        self._external_client = client
        self._persistent_client: httpx.AsyncClient | None = None
        self._loop_id: int | None = None

    def _get_or_create_client(self) -> tuple[httpx.AsyncClient, bool]:
        if self._external_client is not None:
            return self._external_client, False
        lid = id(asyncio.get_running_loop())
        if self._persistent_client is None or self._loop_id != lid:
            self._persistent_client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout_s),
                limits=httpx.Limits(
                    max_connections=8,
                    max_keepalive_connections=4,
                    keepalive_expiry=60.0,
                ),
            )
            self._loop_id = lid
        return self._persistent_client, True

    async def aclose(self) -> None:
        if self._persistent_client is not None:
            c = self._persistent_client
            self._persistent_client = None
            self._loop_id = None
            await c.aclose()

    def build_endpoint_url(self) -> str:
        if self._base_url.endswith("/chat/completions"):
            return self._base_url
        return f"{self._base_url}/chat/completions"

    def build_user_prompt(self, request: TextLLMRequest) -> str:
        if request.visual_context_text and request.visual_context_is_fresh:
            age_str = (
                f"{int(round(request.visual_context_age_ms))} ms ago"
                if request.visual_context_age_ms is not None
                else "unknown age"
            )
            ctx = f"Visual context (fresh, {age_str}): {request.visual_context_text}"
        else:
            ctx = "Visual context: unavailable or expired."
        return f"{ctx}\nUser: {request.transcript.strip()}"

    async def stream_response(
        self, request: TextLLMRequest
    ) -> AsyncIterator[TextLLMChunk]:
        if not request.transcript.strip():
            raise TextLLMValidationError("Transcript must not be empty")
        url = self.build_endpoint_url()
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key.strip():
            headers["Authorization"] = f"Bearer {self._api_key.strip()}"

        messages: list[dict[str, str]] = []
        if request.system_prompt.strip():
            messages.append({"role": "system", "content": request.system_prompt.strip()})
        for role, content in request.history:
            if role in ("user", "assistant") and content.strip():
                messages.append({"role": role, "content": content.strip()})
        messages.append({"role": "user", "content": self.build_user_prompt(request)})

        body = {
            "model": self._model,
            "messages": messages,
            "stream": True,
            "temperature": 0.2,
            "max_tokens": self._max_tokens,
        }

        rate_limit_retries = 0
        reconnect_retried = False
        total_retry_delay_ms = 0.0
        while True:
            client, managed = self._get_or_create_client()
            seq = 0
            total_chars = 0
            last_finish = "stop"
            input_tokens: int | None = None
            output_tokens: int | None = None
            t_req_start = time.perf_counter_ns()
            t_headers: int | None = None
            t_first_line: int | None = None
            t_first_tok: int | None = None
            prev_tok_ns: int | None = None
            inter_token_gaps_ms: list[float] = []
            try:
                async with client.stream("POST", url, headers=headers, json=body) as resp:
                    t_headers = time.perf_counter_ns()
                    if resp.status_code == 429:
                        retry_after_s = _parse_retry_after_seconds(resp.headers)
                        _ = await resp.aread()
                        if (
                            seq == 0
                            and rate_limit_retries < self._max_retries
                            and not (request.cancel_event is not None and request.cancel_event.is_set())
                        ):
                            base_s = (self._retry_base_delay_ms / 1000.0) * (2**rate_limit_retries)
                            max_s = self._retry_max_delay_ms / 1000.0
                            delay_s = retry_after_s if retry_after_s is not None else base_s
                            delay_s = min(max_s, delay_s) * random.uniform(0.8, 1.15)
                            rate_limit_retries += 1
                            total_retry_delay_ms += delay_s * 1000.0
                            if request.cancel_event is not None:
                                try:
                                    await asyncio.wait_for(
                                        request.cancel_event.wait(), timeout=max(0.01, delay_s)
                                    )
                                    return
                                except asyncio.TimeoutError:
                                    continue
                            else:
                                await asyncio.sleep(max(0.01, delay_s))
                                continue
                        raise TextLLMRateLimitError(
                            "Rate limit reached (HTTP 429). Please wait briefly and try again.",
                            retry_after_s=retry_after_s,
                            recoverable=True,
                        )
                    if resp.status_code >= 400:
                        err = (await resp.aread()).decode("utf-8", errors="replace")
                        raise TextLLMError(
                            f"OpenAI-compatible LLM HTTP {resp.status_code}: {err[:250]}"
                        )
                    lines_iter = resp.aiter_lines().__aiter__()
                    cancel_task = (
                        asyncio.create_task(request.cancel_event.wait())
                        if request.cancel_event is not None
                        else None
                    )
                    try:
                        while True:
                            if request.cancel_event is not None and request.cancel_event.is_set():
                                await resp.aclose()
                                return
                            next_task = asyncio.create_task(lines_iter.__anext__())
                            wait_set = (
                                {next_task, cancel_task}
                                if cancel_task is not None and not cancel_task.done()
                                else {next_task}
                            )
                            try:
                                done, _ = await asyncio.wait(
                                    wait_set, return_when=asyncio.FIRST_COMPLETED
                                )
                            finally:
                                if not next_task.done():
                                    next_task.cancel()
                                    with suppress(asyncio.CancelledError, StopAsyncIteration, Exception):
                                        await next_task
                            if cancel_task is not None and cancel_task in done:
                                await resp.aclose()
                                return
                            try:
                                line = next_task.result()
                            except StopAsyncIteration:
                                break
                            if not line or not line.startswith("data:"):
                                continue
                            if t_first_line is None:
                                t_first_line = time.perf_counter_ns()
                            raw = line[5:].strip()
                            if not raw:
                                continue
                            if raw == "[DONE]":
                                break
                            try:
                                ev = json.loads(raw)
                            except json.JSONDecodeError as exc:
                                raise TextLLMError(
                                    f"Malformed OpenAI-compatible SSE JSON: {exc}"
                                ) from exc
                            if not isinstance(ev, dict):
                                raise TextLLMError("OpenAI-compatible SSE event must be a JSON object")
                            if "error" in ev and ev["error"]:
                                raise TextLLMError(
                                    f"OpenAI-compatible SSE error: {str(ev['error'])[:250]}"
                                )
                            usage_obj = ev.get("usage")
                            if not isinstance(usage_obj, dict):
                                x_groq = ev.get("x_groq")
                                if isinstance(x_groq, dict) and isinstance(x_groq.get("usage"), dict):
                                    usage_obj = x_groq["usage"]
                            if isinstance(usage_obj, dict):
                                if isinstance(usage_obj.get("prompt_tokens"), int):
                                    input_tokens = usage_obj["prompt_tokens"]
                                if isinstance(usage_obj.get("completion_tokens"), int):
                                    output_tokens = usage_obj["completion_tokens"]
                            choices = ev.get("choices") or []
                            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                                c0 = choices[0]
                                if isinstance(c0.get("finish_reason"), str):
                                    last_finish = c0["finish_reason"]
                                delta_obj = c0.get("delta")
                                if isinstance(delta_obj, dict):
                                    content = delta_obj.get("content")
                                    if isinstance(content, str) and content:
                                        remaining = self._max_response_chars - total_chars
                                        if remaining <= 0:
                                            await resp.aclose()
                                            break
                                        piece = content[:remaining]
                                        total_chars += len(piece)
                                        now_tok_ns = time.perf_counter_ns()
                                        if t_first_tok is None:
                                            t_first_tok = now_tok_ns
                                        if prev_tok_ns is not None:
                                            inter_token_gaps_ms.append(
                                                (now_tok_ns - prev_tok_ns) / 1e6
                                            )
                                        prev_tok_ns = now_tok_ns
                                        yield TextLLMChunk(delta=piece, seq=seq, is_final=False)
                                        seq += 1
                    finally:
                        if cancel_task is not None and not cancel_task.done():
                            cancel_task.cancel()
                            with suppress(asyncio.CancelledError):
                                await cancel_task

                if request.cancel_event is not None and request.cancel_event.is_set():
                    return
                t_done = time.perf_counter_ns()
                timings_ms = {
                    "headers_ms": round(((t_headers or t_done) - t_req_start) / 1e6, 2),
                    "first_byte_ms": round(((t_first_line or t_done) - t_req_start) / 1e6, 2),
                    "ttft_ms": round(((t_first_tok or t_done) - t_req_start) / 1e6, 2),
                    "total_ms": round((t_done - t_req_start) / 1e6, 2),
                    "inter_token_max_ms": round(max(inter_token_gaps_ms), 2) if inter_token_gaps_ms else 0.0,
                    "retry_delay_ms": round(total_retry_delay_ms, 2),
                }
                yield TextLLMChunk(
                    delta="",
                    seq=seq,
                    is_final=True,
                    finish_reason=last_finish,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    timings_ms=timings_ms,
                )
                return
            except (httpx.RemoteProtocolError, httpx.ReadError) as exc:
                if (
                    managed
                    and not reconnect_retried
                    and seq == 0
                    and not (request.cancel_event is not None and request.cancel_event.is_set())
                ):
                    reconnect_retried = True
                    await self.aclose()
                    continue
                raise TextLLMError(
                    f"OpenAI-compatible LLM HTTP transport error: {type(exc).__name__}"
                ) from exc
            except httpx.TimeoutException as exc:
                raise TextLLMTimeoutError(
                    f"OpenAI-compatible LLM timed out after {self._timeout_s}s"
                ) from exc
            except httpx.HTTPError as exc:
                raise TextLLMError(
                    f"OpenAI-compatible LLM HTTP error: {type(exc).__name__}"
                ) from exc
