"""VLMProvider abstraction, Gemini SSE streaming implementation, and MockVLMProvider."""

from abc import ABC, abstractmethod
import asyncio
import base64
from collections.abc import AsyncIterator
from contextlib import suppress
from dataclasses import dataclass, field
import json
import math
import struct
import time
from typing import Literal
from urllib.parse import quote

import httpx

from app.inference.config import InferenceLimitsConfig, VLMConfig


class VLMError(RuntimeError):
    """Base error raised by VLM providers."""


class VLMTimeoutError(VLMError):
    """Raised when a VLM request times out."""


class VLMValidationError(VLMError):
    """Raised when VLM input audio/image payloads fail validation."""


@dataclass(frozen=True, slots=True)
class VLMImageInput:
    """Validated visual frame input passed to a VLM provider."""

    payload: bytes
    encoding: Literal["jpeg", "png", "webp"]
    timestamp_us: int
    is_scene_change: bool = False

    @property
    def mime_type(self) -> str:
        if self.encoding == "webp":
            return "image/webp"
        if self.encoding == "png":
            return "image/png"
        return "image/jpeg"


@dataclass(frozen=True, slots=True)
class VLMUsage:
    """Provider-reported token usage (never fabricated)."""

    prompt_tokens: int | None = None
    candidates_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class VLMRequest:
    """Multimodal inference request for a completed utterance + selected frames."""

    session_id: str
    turn_id: str
    request_id: str
    pcm_audio: bytes
    utterance_start_us: int
    utterance_end_us: int
    sample_rate: int = 16000
    channels: int = 1
    frames: tuple[VLMImageInput, ...] = ()
    prompt_text: str = "Respond concisely to the user's spoken request."
    cancel_event: asyncio.Event | None = None


@dataclass(frozen=True, slots=True)
class VLMChunk:
    """Incremental or final text chunk emitted by a VLM provider."""

    delta: str
    seq: int
    is_final: bool = False
    finish_reason: str | None = None
    usage: VLMUsage | None = None
    provider_request_id: str | None = None
    server_ns: int = field(default_factory=time.perf_counter_ns)


def reconstruct_pcm16_wav(
    pcm_bytes: bytes, sample_rate: int = 16000, channels: int = 1
) -> bytes:
    """Validate PCM16 alignment and wrap raw PCM16 bytes in a 44-byte RIFF/WAVE header."""
    if not pcm_bytes:
        raise VLMValidationError("PCM audio payload must not be empty")
    if sample_rate != 16000:
        raise VLMValidationError(
            f"Unsupported VLM input sample rate {sample_rate}; expected 16000 Hz"
        )
    if channels != 1:
        raise VLMValidationError(
            f"Unsupported VLM input channel count {channels}; expected 1 (mono)"
        )
    frame_bytes = 2 * channels
    if len(pcm_bytes) % frame_bytes != 0:
        raise VLMValidationError(
            f"PCM16 payload length ({len(pcm_bytes)}) is not a multiple of {frame_bytes} bytes"
        )

    byte_rate = sample_rate * frame_bytes
    block_align = frame_bytes
    data_size = len(pcm_bytes)
    riff_size = 36 + data_size
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        channels,
        sample_rate,
        byte_rate,
        block_align,
        16,  # bits per sample
        b"data",
        data_size,
    )
    return header + pcm_bytes


def build_gemini_request_body(
    request: VLMRequest,
    wav_bytes: bytes,
    frames: list[VLMImageInput],
    system_prompt: str = "",
) -> dict[str, object]:
    """Construct the Gemini generateContent JSON body from validated media inputs."""
    parts: list[dict[str, object]] = [{"text": request.prompt_text}]
    for frame in frames:
        parts.append(
            {
                "inlineData": {
                    "mimeType": frame.mime_type,
                    "data": base64.b64encode(frame.payload).decode("ascii"),
                }
            }
        )
    parts.append(
        {
            "inlineData": {
                "mimeType": "audio/wav",
                "data": base64.b64encode(wav_bytes).decode("ascii"),
            }
        }
    )
    body: dict[str, object] = {
        "contents": [{"role": "user", "parts": parts}],
    }
    if system_prompt.strip():
        body["systemInstruction"] = {
            "parts": [{"text": system_prompt}]
        }
    return body


def compute_serialized_request_bytes(
    request: VLMRequest,
    wav_bytes: bytes,
    frames: list[VLMImageInput],
    system_prompt: str = "",
) -> int:
    """Compute exact compact UTF-8 JSON serialized byte size of the request body."""
    body = build_gemini_request_body(
        request, wav_bytes, frames, system_prompt=system_prompt
    )
    return len(json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def validate_and_prepare_vlm_payload(
    request: VLMRequest,
    limits: InferenceLimitsConfig | None = None,
    system_prompt: str = "",
) -> tuple[bytes, list[VLMImageInput]]:
    """Validate PCM/WAV, image sizes, chronological ordering, and compact JSON request limits."""
    cfg = limits or InferenceLimitsConfig()
    if len(request.pcm_audio) > cfg.max_vlm_audio_bytes:
        raise VLMValidationError(
            f"PCM audio size ({len(request.pcm_audio)} bytes) exceeds limit "
            f"({cfg.max_vlm_audio_bytes} bytes)"
        )

    wav_bytes = reconstruct_pcm16_wav(
        request.pcm_audio, sample_rate=request.sample_rate, channels=request.channels
    )

    prev_ts: int | None = None
    validated_frames: list[VLMImageInput] = []
    for frame in request.frames:
        norm_enc = (
            "jpeg"
            if frame.encoding in ("jpeg", "image/jpeg")
            else "png"
            if frame.encoding in ("png", "image/png")
            else "webp"
            if frame.encoding in ("webp", "image/webp")
            else None
        )
        if norm_enc is None:
            raise VLMValidationError(f"Unsupported frame encoding: {frame.encoding!r}")
        if norm_enc != frame.encoding:
            frame = VLMImageInput(
                payload=frame.payload,
                encoding=norm_enc,  # type: ignore[arg-type]
                timestamp_us=frame.timestamp_us,
                is_scene_change=frame.is_scene_change,
            )
        if not frame.payload:
            raise VLMValidationError("Visual frame payload must not be empty")
        if len(frame.payload) > cfg.max_vlm_image_bytes:
            raise VLMValidationError(
                f"Visual frame size ({len(frame.payload)} bytes) exceeds limit "
                f"({cfg.max_vlm_image_bytes} bytes)"
            )
        if prev_ts is not None and frame.timestamp_us < prev_ts:
            raise VLMValidationError(
                f"Visual frames are not chronological ({frame.timestamp_us} < {prev_ts})"
            )
        prev_ts = frame.timestamp_us
        validated_frames.append(frame)

    def _raw_total(frames: list[VLMImageInput]) -> int:
        return len(wav_bytes) + sum(len(f.payload) for f in frames)

    def _serialized_total(frames: list[VLMImageInput]) -> int:
        return compute_serialized_request_bytes(
            request, wav_bytes, frames, system_prompt=system_prompt
        )

    # Trim ONLY non-scene-change frames when exceeding raw or serialized request limits.
    while (
        _raw_total(validated_frames) > cfg.max_vlm_total_raw_bytes
        or _serialized_total(validated_frames) > cfg.max_vlm_serialized_request_bytes
    ):
        drop_idx = next(
            (i for i, f in enumerate(validated_frames) if not f.is_scene_change),
            None,
        )
        if drop_idx is None:
            break
        validated_frames.pop(drop_idx)

    if _raw_total(validated_frames) > cfg.max_vlm_total_raw_bytes:
        raise VLMValidationError(
            f"Raw VLM payload ({_raw_total(validated_frames)} bytes) exceeds total raw limit "
            f"({cfg.max_vlm_total_raw_bytes} bytes) with no removable non-scene-change frames"
        )
    final_serialized = _serialized_total(validated_frames)
    if final_serialized > cfg.max_vlm_serialized_request_bytes:
        raise VLMValidationError(
            f"Serialized JSON request size ({final_serialized} bytes) "
            f"exceeds limit ({cfg.max_vlm_serialized_request_bytes} bytes) "
            "with no removable non-scene-change frames"
        )

    return wav_bytes, validated_frames


class VLMProvider(ABC):
    """Provider-independent multimodal VLM streaming interface."""

    @abstractmethod
    async def stream_response(self, request: VLMRequest) -> AsyncIterator[VLMChunk]:
        """Yield incremental VLMChunk items for a validated multimodal request."""
        raise NotImplementedError
        if False:  # pragma: no cover
            yield  # type: ignore[misc]


class GeminiVLMProvider(VLMProvider):
    """Google Gemini REST SSE streaming provider (audio/wav + images)."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        config: VLMConfig,
        limits: InferenceLimitsConfig | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not config.gemini_api_key.strip():
            raise VLMValidationError("GEMINI_API_KEY must be configured for GeminiVLMProvider")
        self._config = config
        self._limits = limits or InferenceLimitsConfig()
        self._external_client = client

    def build_request_body(
        self, request: VLMRequest, wav_bytes: bytes, frames: list[VLMImageInput]
    ) -> dict[str, object]:
        return build_gemini_request_body(
            request,
            wav_bytes,
            frames,
            system_prompt=self._config.system_prompt,
        )

    async def _stream_sse_once(
        self,
        client: httpx.AsyncClient,
        url: str,
        headers: dict[str, str],
        body: dict[str, object],
        request: VLMRequest,
    ) -> AsyncIterator[VLMChunk]:
        seq = 0
        last_usage: VLMUsage | None = None
        last_finish_reason: str | None = None
        provider_request_id: str | None = None

        async with client.stream("POST", url, headers=headers, json=body) as resp:
            provider_request_id = resp.headers.get("x-goog-request-id") or resp.headers.get(
                "x-request-id"
            )
            if resp.status_code >= 400:
                err_text = (await resp.aread()).decode("utf-8", errors="replace")
                raise VLMError(
                    f"Gemini API error HTTP {resp.status_code}: {err_text[:300]}"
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
                    wait_set: set[asyncio.Task[object]] = (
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
                    raw_json = line[5:].strip()
                    if not raw_json or raw_json == "[DONE]":
                        continue
                    try:
                        event = json.loads(raw_json)
                    except json.JSONDecodeError as exc:
                        raise VLMError(f"Malformed Gemini SSE JSON chunk: {exc}") from exc

                    if "error" in event and event["error"]:
                        err_obj = event["error"]
                        if isinstance(err_obj, dict):
                            code = err_obj.get("code", "unknown")
                            status = err_obj.get("status", "")
                            msg = str(err_obj.get("message", "Unknown Gemini SSE error"))
                            raise VLMError(
                                f"Gemini SSE error (code={code}, status={status}): {msg[:300]}"
                            )
                        raise VLMError(f"Gemini SSE error: {str(err_obj)[:300]}")

                    usage_meta = event.get("usageMetadata")
                    if isinstance(usage_meta, dict):
                        last_usage = VLMUsage(
                            prompt_tokens=usage_meta.get("promptTokenCount"),
                            candidates_tokens=usage_meta.get("candidatesTokenCount"),
                            total_tokens=usage_meta.get("totalTokenCount"),
                        )

                    candidates = event.get("candidates")
                    if isinstance(candidates, list) and candidates:
                        cand0 = candidates[0]
                        if isinstance(cand0, dict):
                            if isinstance(cand0.get("finishReason"), str):
                                last_finish_reason = cand0["finishReason"]
                            content = cand0.get("content")
                            if isinstance(content, dict):
                                parts = content.get("parts") or []
                                for part in parts:
                                    text = part.get("text") if isinstance(part, dict) else None
                                    if isinstance(text, str) and text:
                                        yield VLMChunk(
                                            delta=text,
                                            seq=seq,
                                            is_final=False,
                                            provider_request_id=provider_request_id,
                                        )
                                        seq += 1
            finally:
                if cancel_task is not None and not cancel_task.done():
                    cancel_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await cancel_task

        yield VLMChunk(
            delta="",
            seq=seq,
            is_final=True,
            finish_reason=last_finish_reason or "STOP",
            usage=last_usage,
            provider_request_id=provider_request_id,
        )

    async def stream_response(self, request: VLMRequest) -> AsyncIterator[VLMChunk]:
        wav_bytes, frames = validate_and_prepare_vlm_payload(
            request, self._limits, system_prompt=self._config.system_prompt
        )
        model_seg = quote(self._config.gemini_model, safe="")
        url = f"{self.BASE_URL}/{model_seg}:streamGenerateContent?alt=sse"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._config.gemini_api_key,
        }
        body = self.build_request_body(request, wav_bytes, frames)

        own_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self._config.timeout_s)
        )
        try:
            async for chunk in self._stream_sse_once(client, url, headers, body, request):
                yield chunk
        except httpx.TimeoutException as exc:
            raise VLMTimeoutError(
                f"Gemini VLM request timed out after {self._config.timeout_s}s"
            ) from exc
        except httpx.HTTPError as exc:
            raise VLMError(f"Gemini HTTP transport error: {type(exc).__name__}") from exc
        finally:
            if own_client:
                await client.aclose()


class PersistentGeminiVLMProvider(GeminiVLMProvider):
    """Persistent HTTP keep-alive Gemini SSE VLM provider reusing TCP/TLS across turns."""

    def __init__(
        self,
        config: VLMConfig,
        limits: InferenceLimitsConfig | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(config, limits=limits, client=client)
        self._persistent_client: httpx.AsyncClient | None = None
        self._client_loop_id: int | None = None

    def _get_or_create_client(self) -> tuple[httpx.AsyncClient, bool]:
        if self._external_client is not None:
            return self._external_client, False
        loop_id = id(asyncio.get_running_loop())
        if self._persistent_client is None or self._client_loop_id != loop_id:
            self._persistent_client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._config.timeout_s),
                limits=httpx.Limits(
                    max_connections=8,
                    max_keepalive_connections=4,
                    keepalive_expiry=60.0,
                ),
            )
            self._client_loop_id = loop_id
        return self._persistent_client, True

    async def aclose(self) -> None:
        if self._persistent_client is not None:
            client = self._persistent_client
            self._persistent_client = None
            self._client_loop_id = None
            await client.aclose()

    async def stream_response(self, request: VLMRequest) -> AsyncIterator[VLMChunk]:
        wav_bytes, frames = validate_and_prepare_vlm_payload(
            request, self._limits, system_prompt=self._config.system_prompt
        )
        model_seg = quote(self._config.gemini_model, safe="")
        url = f"{self.BASE_URL}/{model_seg}:streamGenerateContent?alt=sse"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._config.gemini_api_key,
        }
        body = self.build_request_body(request, wav_bytes, frames)

        for attempt in range(2):
            client, managed = self._get_or_create_client()
            emitted_any = False
            try:
                async for chunk in self._stream_sse_once(client, url, headers, body, request):
                    emitted_any = True
                    yield chunk
                return
            except (httpx.RemoteProtocolError, httpx.ReadError) as exc:
                if (
                    managed
                    and attempt == 0
                    and not emitted_any
                    and not (request.cancel_event is not None and request.cancel_event.is_set())
                ):
                    await self.aclose()
                    continue
                raise VLMError(f"Gemini HTTP transport error: {type(exc).__name__}") from exc
            except httpx.TimeoutException as exc:
                raise VLMTimeoutError(
                    f"Gemini VLM request timed out after {self._config.timeout_s}s"
                ) from exc
            except httpx.HTTPError as exc:
                raise VLMError(f"Gemini HTTP transport error: {type(exc).__name__}") from exc


class ZaiVLMProvider(VLMProvider):
    """Z.AI OpenAI-compatible streaming VLM provider (e.g., glm-4.6v-flash)."""

    def __init__(
        self,
        config: VLMConfig,
        limits: InferenceLimitsConfig | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not config.zai_api_key.strip():
            raise VLMValidationError("ZAI_API_KEY must be configured for ZaiVLMProvider")
        self._config = config
        self._limits = limits or InferenceLimitsConfig()
        self._external_client = client
        self._persistent_client: httpx.AsyncClient | None = None
        self._client_loop_id: int | None = None

    def _get_or_create_client(self) -> tuple[httpx.AsyncClient, bool]:
        if self._external_client is not None:
            return self._external_client, False
        loop_id = id(asyncio.get_running_loop())
        if self._persistent_client is None or self._client_loop_id != loop_id:
            self._persistent_client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._config.zai_timeout_s),
                limits=httpx.Limits(
                    max_connections=8,
                    max_keepalive_connections=4,
                    keepalive_expiry=60.0,
                ),
            )
            self._client_loop_id = loop_id
        return self._persistent_client, True

    async def aclose(self) -> None:
        if self._persistent_client is not None:
            client = self._persistent_client
            self._persistent_client = None
            self._client_loop_id = None
            await client.aclose()

    def build_request_body(
        self, request: VLMRequest, frames: list[VLMImageInput]
    ) -> dict[str, object]:
        user_content: list[dict[str, object]] = [
            {"type": "text", "text": request.prompt_text}
        ]
        for frame in frames:
            b64 = base64.b64encode(frame.payload).decode("ascii")
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{frame.mime_type};base64,{b64}"},
                }
            )
        messages: list[dict[str, object]] = []
        if self._config.system_prompt.strip():
            messages.append({"role": "system", "content": self._config.system_prompt.strip()})
        messages.append({"role": "user", "content": user_content})
        return {
            "model": self._config.zai_model,
            "messages": messages,
            "stream": True,
        }

    async def _sleep_cancellable(
        self, delay_s: float, cancel_event: asyncio.Event | None
    ) -> bool:
        if delay_s <= 0:
            return not (cancel_event is not None and cancel_event.is_set())
        if cancel_event is None:
            await asyncio.sleep(delay_s)
            return True
        if cancel_event.is_set():
            return False
        sleep_task = asyncio.create_task(asyncio.sleep(delay_s))
        cancel_task = asyncio.create_task(cancel_event.wait())
        try:
            done, _ = await asyncio.wait(
                {sleep_task, cancel_task}, return_when=asyncio.FIRST_COMPLETED
            )
            return cancel_task not in done
        finally:
            for t in (sleep_task, cancel_task):
                if not t.done():
                    t.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await t

    async def _stream_once(
        self,
        client: httpx.AsyncClient,
        url: str,
        headers: dict[str, str],
        body: dict[str, object],
        request: VLMRequest,
    ) -> tuple[bool, float | None, list[VLMChunk]]:
        """Stream one SSE attempt; returns (rate_limited, retry_after_s, [])."""
        chunks: list[VLMChunk] = []
        seq = 0
        last_usage: VLMUsage | None = None
        last_finish_reason: str | None = None
        provider_request_id: str | None = None

        async with client.stream("POST", url, headers=headers, json=body) as resp:
            provider_request_id = resp.headers.get("x-request-id")
            if resp.status_code == 429:
                ra_raw = resp.headers.get("retry-after")
                ra_s: float | None = None
                if ra_raw:
                    with suppress(ValueError):
                        ra_s = max(0.0, min(5.0, float(ra_raw.strip())))
                err_body = (await resp.aread()).decode("utf-8", errors="replace")
                detail = "rate limit exceeded"
                try:
                    parsed = json.loads(err_body)
                    err_obj = parsed.get("error") if isinstance(parsed, dict) else None
                    if isinstance(err_obj, dict):
                        code = str(err_obj.get("code", "")).strip()
                        msg = str(err_obj.get("message", "")).strip()
                        if code or msg:
                            detail = f"code={code} {msg}".strip()[:250]
                except ValueError:
                    if err_body.strip():
                        detail = err_body.strip()[:250]
                return True, ra_s, [VLMChunk(delta=detail, seq=0, is_final=False)]
            if resp.status_code in (401, 403):
                await resp.aread()
                raise VLMError(
                    f"Z.AI VLM authentication/permission error HTTP {resp.status_code}"
                )
            if resp.status_code >= 400:
                err_text = (await resp.aread()).decode("utf-8", errors="replace")
                raise VLMError(
                    f"Z.AI VLM API error HTTP {resp.status_code}: {err_text[:300]}"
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
                        return False, None, chunks
                    next_task = asyncio.create_task(lines_iter.__anext__())
                    wait_set: set[asyncio.Task[object]] = (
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
                        return False, None, chunks

                    try:
                        line = next_task.result()
                    except StopAsyncIteration:
                        break

                    if not line or not line.startswith("data:"):
                        continue
                    raw_json = line[5:].strip()
                    if not raw_json or raw_json == "[DONE]":
                        continue
                    try:
                        event = json.loads(raw_json)
                    except json.JSONDecodeError as exc:
                        raise VLMError(f"Malformed Z.AI SSE JSON chunk: {exc}") from exc

                    if "error" in event and event["error"]:
                        raise VLMError(f"Z.AI SSE error: {str(event['error'])[:300]}")

                    usage_meta = event.get("usage")
                    if isinstance(usage_meta, dict):
                        last_usage = VLMUsage(
                            prompt_tokens=usage_meta.get("prompt_tokens"),
                            candidates_tokens=usage_meta.get("completion_tokens"),
                            total_tokens=usage_meta.get("total_tokens"),
                        )

                    choices = event.get("choices")
                    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                        c0 = choices[0]
                        if isinstance(c0.get("finish_reason"), str):
                            last_finish_reason = c0["finish_reason"]
                        delta_obj = c0.get("delta")
                        if isinstance(delta_obj, dict):
                            txt = delta_obj.get("content")
                            if isinstance(txt, str) and txt:
                                chunks.append(
                                    VLMChunk(
                                        delta=txt,
                                        seq=seq,
                                        is_final=False,
                                        provider_request_id=provider_request_id,
                                    )
                                )
                                seq += 1
            finally:
                if cancel_task is not None and not cancel_task.done():
                    cancel_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await cancel_task

        if not chunks:
            raise VLMError("Z.AI VLM returned empty response")

        chunks.append(
            VLMChunk(
                delta="",
                seq=seq,
                is_final=True,
                finish_reason=last_finish_reason or "stop",
                usage=last_usage,
                provider_request_id=provider_request_id,
            )
        )
        return False, None, chunks

    async def stream_response(self, request: VLMRequest) -> AsyncIterator[VLMChunk]:
        _, frames = validate_and_prepare_vlm_payload(
            request, self._limits, system_prompt=self._config.system_prompt
        )
        base = self._config.zai_base_url.rstrip("/")
        url = f"{base}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._config.zai_api_key.strip()}",
        }
        body = self.build_request_body(request, frames)
        client, _ = self._get_or_create_client()

        max_attempts = 1 + self._config.zai_max_retries
        for attempt in range(max_attempts):
            if request.cancel_event is not None and request.cancel_event.is_set():
                return
            try:
                rate_limited, retry_after_s, chunks = await self._stream_once(
                    client, url, headers, body, request
                )
            except httpx.TimeoutException as exc:
                raise VLMTimeoutError(
                    f"Z.AI VLM request timed out after {self._config.zai_timeout_s}s"
                ) from exc
            except httpx.HTTPError as exc:
                raise VLMError(f"Z.AI HTTP transport error: {type(exc).__name__}") from exc

            if rate_limited:
                detail = chunks[0].delta if chunks else "rate limit exceeded"
                if attempt >= max_attempts - 1:
                    raise VLMError(f"Z.AI VLM API error HTTP 429: {detail}")
                delay_s = (
                    retry_after_s
                    if retry_after_s is not None
                    else min(5.0, 0.5 * (2**attempt))
                )
                if not await self._sleep_cancellable(delay_s, request.cancel_event):
                    return
                continue

            for ch in chunks:
                if request.cancel_event is not None and request.cancel_event.is_set():
                    return
                yield ch
            return


class MockVLMProvider(VLMProvider):
    """Deterministic async mock VLM provider for offline tests and validation."""

    def __init__(
        self,
        tokens: tuple[str, ...] = ("Hello ", "there. ", "I can see the frame."),
        token_delay_s: float = 0.0,
        usage: VLMUsage | None = None,
        fail_with: Exception | None = None,
        limits: InferenceLimitsConfig | None = None,
    ) -> None:
        self._tokens = tokens
        self._token_delay_s = token_delay_s
        self._usage = usage
        self._fail_with = fail_with
        self._limits = limits or InferenceLimitsConfig()

    async def stream_response(self, request: VLMRequest) -> AsyncIterator[VLMChunk]:
        validate_and_prepare_vlm_payload(request, self._limits)
        if self._fail_with is not None:
            raise self._fail_with

        seq = 0
        for tok in self._tokens:
            if request.cancel_event is not None and request.cancel_event.is_set():
                return
            if self._token_delay_s > 0:
                await asyncio.sleep(self._token_delay_s)
            if request.cancel_event is not None and request.cancel_event.is_set():
                return
            yield VLMChunk(
                delta=tok,
                seq=seq,
                is_final=False,
                provider_request_id=f"mock-vlm-{request.request_id}",
            )
            seq += 1

        yield VLMChunk(
            delta="",
            seq=seq,
            is_final=True,
            finish_reason="STOP",
            usage=self._usage,
            provider_request_id=f"mock-vlm-{request.request_id}",
        )
