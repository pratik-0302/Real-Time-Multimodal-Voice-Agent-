"""TTSProvider abstraction, ElevenLabs streaming WebSocket implementation, and MockTTSProvider."""

from abc import ABC, abstractmethod
import asyncio
import base64
import binascii
from collections.abc import AsyncIterator, Callable, Coroutine, Iterable
from contextlib import suppress
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import struct
import threading
import time
from typing import Any
from urllib.parse import quote, urlencode

import httpx
import websockets
from websockets.exceptions import WebSocketException

from app.inference.config import (
    ELEVENLABS_PCM_FORMATS,
    InferenceLimitsConfig,
    SUPPORTED_AUDIO_ENCODINGS,
    SUPPORTED_CHANNELS,
    SUPPORTED_SAMPLE_RATES,
    TTSConfig,
)


class TTSError(RuntimeError):
    """Base error raised by TTS providers."""


class TTSTimeoutError(TTSError):
    """Raised when a TTS provider stream times out."""


class TTSValidationError(TTSError):
    """Raised when TTS audio parameters, sequences, or payload alignment are invalid."""


@dataclass(frozen=True, slots=True)
class TTSRequest:
    """Streaming TTS synthesis request consuming incremental text deltas."""

    session_id: str
    turn_id: str
    request_id: str
    text_stream: AsyncIterator[str] | Iterable[str]
    cancel_event: asyncio.Event | None = None


@dataclass(frozen=True, slots=True)
class TTSAudioChunk:
    """Validated incremental audio chunk or final EOS marker emitted by TTSProvider."""

    audio: bytes
    seq: int
    sample_rate: int
    channels: int
    encoding: str
    is_final: bool = False
    timestamp_us: int = field(default_factory=lambda: time.perf_counter_ns() // 1000)
    server_ns: int = field(default_factory=time.perf_counter_ns)


def parse_elevenlabs_output_format(output_format: str) -> tuple[int, int, str]:
    """Resolve ElevenLabs PCM format string into (sample_rate, channels, encoding)."""
    parsed = ELEVENLABS_PCM_FORMATS.get(output_format)
    if parsed is None:
        raise TTSValidationError(f"Unsupported ElevenLabs PCM output format: {output_format!r}")
    return parsed


def validate_tts_audio_params(sample_rate: int, channels: int, encoding: str) -> None:
    """Validate supported sample rate, channel count, and audio encoding."""
    if sample_rate not in SUPPORTED_SAMPLE_RATES:
        raise TTSValidationError(
            f"Unsupported TTS sample rate {sample_rate}; supported={sorted(SUPPORTED_SAMPLE_RATES)}"
        )
    if channels not in SUPPORTED_CHANNELS:
        raise TTSValidationError(
            f"Unsupported TTS channel count {channels}; supported={sorted(SUPPORTED_CHANNELS)}"
        )
    if encoding not in SUPPORTED_AUDIO_ENCODINGS:
        raise TTSValidationError(
            f"Unsupported TTS encoding {encoding!r}; supported={sorted(SUPPORTED_AUDIO_ENCODINGS)}"
        )


def validate_tts_chunk(
    chunk: TTSAudioChunk,
    expected_seq: int,
    max_payload_bytes: int = 256 * 1024,
) -> None:
    """Validate contiguous sequence, final marker semantics, and encoding-specific alignment."""
    validate_tts_audio_params(chunk.sample_rate, chunk.channels, chunk.encoding)
    if chunk.seq != expected_seq:
        raise TTSValidationError(
            f"Non-contiguous TTS chunk sequence: got {chunk.seq}, expected {expected_seq}"
        )
    if chunk.is_final:
        if len(chunk.audio) != 0:
            raise TTSValidationError(
                f"Final TTS marker must have empty payload (got {len(chunk.audio)} bytes)"
            )
        return

    if len(chunk.audio) == 0:
        raise TTSValidationError("Non-final TTS chunk must have non-empty audio payload")
    if len(chunk.audio) > max_payload_bytes:
        raise TTSValidationError(
            f"TTS chunk size ({len(chunk.audio)} bytes) exceeds max ({max_payload_bytes} bytes)"
        )

    bytes_per_sample = 2 if chunk.encoding == "pcm_s16le" else 4
    frame_align = bytes_per_sample * chunk.channels
    if len(chunk.audio) % frame_align != 0:
        raise TTSValidationError(
            f"TTS payload length ({len(chunk.audio)}) is not aligned to {frame_align}-byte "
            f"{chunk.encoding} frames"
        )


async def _iter_text(text_stream: AsyncIterator[str] | Iterable[str]) -> AsyncIterator[str]:
    if isinstance(text_stream, AsyncIterator):
        async for item in text_stream:
            yield item
    else:
        for item in text_stream:
            yield item


class TTSProvider(ABC):
    """Provider-independent streaming TTS interface."""

    @abstractmethod
    async def stream_audio(self, request: TTSRequest) -> AsyncIterator[TTSAudioChunk]:
        """Yield contiguous TTSAudioChunk items ending with an is_final=True marker."""
        raise NotImplementedError
        if False:  # pragma: no cover
            yield  # type: ignore[misc]


class ElevenLabsTTSProvider(TTSProvider):
    """ElevenLabs WebSocket stream-input TTS provider returning raw PCM chunks."""

    WS_BASE_URL = "wss://api.elevenlabs.io/v1/text-to-speech"

    def __init__(
        self,
        config: TTSConfig,
        limits: InferenceLimitsConfig | None = None,
        connect_fn=None,
    ) -> None:
        if not config.elevenlabs_api_key.strip():
            raise TTSValidationError(
                "ELEVENLABS_API_KEY must be configured for ElevenLabsTTSProvider"
            )
        self._config = config
        self._limits = limits or InferenceLimitsConfig()
        self._connect_fn = connect_fn or websockets.connect
        self._sample_rate, self._channels, self._encoding = parse_elevenlabs_output_format(
            config.elevenlabs_output_format
        )

    def build_uri(self) -> str:
        voice_seg = quote(self._config.elevenlabs_voice_id, safe="")
        query = urlencode(
            {
                "model_id": self._config.elevenlabs_model_id,
                "output_format": self._config.elevenlabs_output_format,
            }
        )
        return f"{self.WS_BASE_URL}/{voice_seg}/stream-input?{query}"

    def build_bos_payload(self) -> dict[str, object]:
        """Required ElevenLabs BOS configuration frame sent before any text deltas."""
        return {
            "text": " ",
            "voice_settings": {
                "stability": self._config.stability,
                "similarity_boost": self._config.similarity_boost,
            },
            "xi_api_key": self._config.elevenlabs_api_key,
        }

    async def _run_cancellable(
        self,
        coro: Coroutine[Any, Any, Any],
        cancel_event: asyncio.Event | None,
        timeout_s: float,
    ) -> tuple[bool, Any]:
        """Run a coroutine raced against cancel_event and timeout_s."""
        if cancel_event is not None and cancel_event.is_set():
            coro.close()
            return True, None
        op_task = asyncio.create_task(coro)
        cancel_task = (
            asyncio.create_task(cancel_event.wait())
            if cancel_event is not None
            else None
        )
        wait_set: set[asyncio.Task[Any]] = (
            {op_task, cancel_task} if cancel_task is not None else {op_task}
        )
        try:
            done, pending = await asyncio.wait(
                wait_set,
                timeout=timeout_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await p
            if not done:
                raise TTSTimeoutError(
                    f"ElevenLabs TTS operation timed out after {timeout_s}s"
                )
            if cancel_task is not None and cancel_task in done:
                return True, None
            return False, op_task.result()
        except BaseException:
            if not op_task.done():
                op_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await op_task
            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await cancel_task
            raise

    async def stream_audio(self, request: TTSRequest) -> AsyncIterator[TTSAudioChunk]:
        uri = self.build_uri()
        headers = {"xi-api-key": self._config.elevenlabs_api_key}
        seq = 0
        sender_task: asyncio.Task[None] | None = None
        recv_task: asyncio.Task[Any] | None = None
        cancel_task: asyncio.Task[bool] | None = None
        saw_is_final = False
        cancelled = False

        try:
            async with self._connect_fn(
                uri,
                additional_headers=headers,
                open_timeout=self._config.timeout_s,
                close_timeout=2.0,
            ) as ws:
                # 1. Send required BOS configuration handshake before any text deltas.
                cancelled, _ = await self._run_cancellable(
                    ws.send(json.dumps(self.build_bos_payload())),
                    request.cancel_event,
                    self._config.timeout_s,
                )
                if cancelled:
                    return

                async def _send_text() -> None:
                    async for segment in _iter_text(request.text_stream):
                        if request.cancel_event is not None and request.cancel_event.is_set():
                            return
                        if segment:
                            c_flag, _ = await self._run_cancellable(
                                ws.send(
                                    json.dumps(
                                        {"text": segment, "try_trigger_generation": True}
                                    )
                                ),
                                request.cancel_event,
                                self._config.timeout_s,
                            )
                            if c_flag:
                                return
                    if request.cancel_event is None or not request.cancel_event.is_set():
                        await self._run_cancellable(
                            ws.send(json.dumps({"text": ""})),
                            request.cancel_event,
                            self._config.timeout_s,
                        )

                sender_task = asyncio.create_task(_send_text())
                if request.cancel_event is not None:
                    cancel_task = asyncio.create_task(request.cancel_event.wait())

                while True:
                    if request.cancel_event is not None and request.cancel_event.is_set():
                        cancelled = True
                        return

                    recv_task = asyncio.create_task(ws.recv())
                    wait_set: set[asyncio.Task[Any]] = {recv_task}
                    if not sender_task.done():
                        wait_set.add(sender_task)
                    if cancel_task is not None and not cancel_task.done():
                        wait_set.add(cancel_task)

                    done, _ = await asyncio.wait(
                        wait_set,
                        timeout=self._config.timeout_s,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if not done:
                        raise TTSTimeoutError(
                            f"ElevenLabs TTS timed out after {self._config.timeout_s}s"
                        )

                    if cancel_task is not None and cancel_task in done:
                        cancelled = True
                        return

                    if sender_task in done:
                        sender_exc = sender_task.exception()
                        if sender_exc is not None:
                            raise sender_exc
                        if recv_task not in done:
                            # Sender completed cleanly; continue awaiting recv_task (and cancel_task)
                            wait_recv: set[asyncio.Task[Any]] = {recv_task}
                            if cancel_task is not None and not cancel_task.done():
                                wait_recv.add(cancel_task)
                            done2, _ = await asyncio.wait(
                                wait_recv,
                                timeout=self._config.timeout_s,
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            if not done2:
                                raise TTSTimeoutError(
                                    f"ElevenLabs TTS timed out after {self._config.timeout_s}s"
                                )
                            if cancel_task is not None and cancel_task in done2:
                                cancelled = True
                                return

                    try:
                        raw_msg = recv_task.result()
                    except websockets.exceptions.ConnectionClosed:
                        break
                    finally:
                        recv_task = None

                    if isinstance(raw_msg, bytes):
                        raw_msg = raw_msg.decode("utf-8", errors="replace")

                    try:
                        payload = json.loads(raw_msg)
                    except json.JSONDecodeError as exc:
                        raise TTSError(f"Malformed ElevenLabs JSON frame: {exc}") from exc

                    if payload.get("error"):
                        raise TTSError(f"ElevenLabs API error: {payload['error']}")

                    audio_b64 = payload.get("audio")
                    if isinstance(audio_b64, str) and audio_b64:
                        try:
                            pcm_bytes = base64.b64decode(audio_b64, validate=True)
                        except (binascii.Error, ValueError) as exc:
                            raise TTSError(
                                f"Invalid Base64 audio payload from ElevenLabs: {exc}"
                            ) from exc
                        if pcm_bytes:
                            chunk = TTSAudioChunk(
                                audio=pcm_bytes,
                                seq=seq,
                                sample_rate=self._sample_rate,
                                channels=self._channels,
                                encoding=self._encoding,
                                is_final=False,
                            )
                            validate_tts_chunk(
                                chunk,
                                expected_seq=seq,
                                max_payload_bytes=self._limits.max_tts_binary_payload_bytes,
                            )
                            yield chunk
                            seq += 1

                    if payload.get("isFinal") is True:
                        saw_is_final = True
                        break

                if cancelled:
                    return

                if not sender_task.done():
                    with suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(asyncio.shield(sender_task), timeout=0.05)
                if not sender_task.done():
                    sender_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await sender_task
                else:
                    sender_exc = sender_task.exception()
                    if sender_exc is not None:
                        raise sender_exc

                if not saw_is_final:
                    raise TTSError(
                        "ElevenLabs WebSocket closed prematurely without isFinal: true"
                    )

                final_marker = TTSAudioChunk(
                    audio=b"",
                    seq=seq,
                    sample_rate=self._sample_rate,
                    channels=self._channels,
                    encoding=self._encoding,
                    is_final=True,
                )
                validate_tts_chunk(final_marker, expected_seq=seq)
                yield final_marker
        except asyncio.TimeoutError as exc:
            raise TTSTimeoutError(
                f"ElevenLabs TTS timed out after {self._config.timeout_s}s"
            ) from exc
        except WebSocketException as exc:
            raise TTSError(f"ElevenLabs WebSocket error: {type(exc).__name__}") from exc
        finally:
            for task in (recv_task, cancel_task, sender_task):
                if task is not None and not task.done():
                    task.cancel()
                if task is not None:
                    with suppress(asyncio.CancelledError, Exception):
                        await task


class MockTTSProvider(TTSProvider):
    """Deterministic async mock TTS provider emitting valid PCM chunks + final marker."""

    def __init__(
        self,
        sample_rate: int = 24000,
        channels: int = 1,
        encoding: str = "pcm_s16le",
        chunk_duration_ms: int = 20,
        chunk_delay_s: float = 0.0,
        fail_with: Exception | None = None,
        limits: InferenceLimitsConfig | None = None,
    ) -> None:
        validate_tts_audio_params(sample_rate, channels, encoding)
        self._sample_rate = sample_rate
        self._channels = channels
        self._encoding = encoding
        self._chunk_duration_ms = chunk_duration_ms
        self._chunk_delay_s = chunk_delay_s
        self._fail_with = fail_with
        self._limits = limits or InferenceLimitsConfig()

    def _synth_tone_chunk(self, freq_hz: float = 440.0) -> bytes:
        n_samples = max(1, (self._sample_rate * self._chunk_duration_ms) // 1000)
        if self._encoding == "pcm_s16le":
            samples = [
                int(6000 * math.sin(2.0 * math.pi * freq_hz * i / self._sample_rate))
                for i in range(n_samples)
                for _ in range(self._channels)
            ]
            return struct.pack(f"<{len(samples)}h", *samples)
        samples_f = [
            0.2 * math.sin(2.0 * math.pi * freq_hz * i / self._sample_rate)
            for i in range(n_samples)
            for _ in range(self._channels)
        ]
        return struct.pack(f"<{len(samples_f)}f", *samples_f)

    async def stream_audio(self, request: TTSRequest) -> AsyncIterator[TTSAudioChunk]:
        if self._fail_with is not None:
            raise self._fail_with

        seq = 0
        async for segment in _iter_text(request.text_stream):
            if request.cancel_event is not None and request.cancel_event.is_set():
                return
            if not segment.strip():
                continue
            if self._chunk_delay_s > 0:
                await asyncio.sleep(self._chunk_delay_s)
            if request.cancel_event is not None and request.cancel_event.is_set():
                return
            pcm = self._synth_tone_chunk()
            chunk = TTSAudioChunk(
                audio=pcm,
                seq=seq,
                sample_rate=self._sample_rate,
                channels=self._channels,
                encoding=self._encoding,
                is_final=False,
            )
            validate_tts_chunk(
                chunk,
                expected_seq=seq,
                max_payload_bytes=self._limits.max_tts_binary_payload_bytes,
            )
            yield chunk
            seq += 1

        final_marker = TTSAudioChunk(
            audio=b"",
            seq=seq,
            sample_rate=self._sample_rate,
            channels=self._channels,
            encoding=self._encoding,
            is_final=True,
        )
        validate_tts_chunk(final_marker, expected_seq=seq)
        yield final_marker


class GeminiTTSProvider(TTSProvider):
    """Google Gemini REST SSE streaming TTS provider (audio/l16 24 kHz mono PCM)."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
    _RATE_RE = re.compile(r"rate=(\d+)")
    _CH_RE = re.compile(r"channels=(\d+)")

    def __init__(
        self,
        config: TTSConfig,
        limits: InferenceLimitsConfig | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not config.gemini_api_key.strip():
            raise TTSValidationError(
                "GEMINI_API_KEY must be configured for GeminiTTSProvider"
            )
        self._config = config
        self._limits = limits or InferenceLimitsConfig()
        self._external_client = client

    def build_url(self) -> str:
        model_seg = quote(self._config.gemini_tts_model, safe="")
        return f"{self.BASE_URL}/{model_seg}:streamGenerateContent?alt=sse"

    def _parse_mime(self, mime_type: str | None) -> tuple[int, int, str]:
        sr = 24000
        ch = 1
        if mime_type:
            m_rate = self._RATE_RE.search(mime_type)
            if m_rate:
                sr = int(m_rate.group(1))
            m_ch = self._CH_RE.search(mime_type)
            if m_ch:
                ch = int(m_ch.group(1))
        return sr, ch, "pcm_s16le"

    async def stream_audio(self, request: TTSRequest) -> AsyncIterator[TTSAudioChunk]:
        url = self.build_url()
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._config.gemini_api_key,
        }
        own_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self._config.timeout_s)
        )
        seq = 0
        last_sr = 24000
        last_ch = 1
        last_enc = "pcm_s16le"

        try:
            async for segment in _iter_text(request.text_stream):
                if request.cancel_event is not None and request.cancel_event.is_set():
                    return
                if not segment.strip():
                    continue

                body = {
                    "contents": [{"role": "user", "parts": [{"text": segment}]}],
                    "generationConfig": {
                        "responseModalities": ["AUDIO"],
                        "speechConfig": {
                            "voiceConfig": {
                                "prebuiltVoiceConfig": {
                                    "voiceName": self._config.gemini_voice_name
                                }
                            }
                        },
                    },
                }

                async with client.stream("POST", url, headers=headers, json=body) as resp:
                    if resp.status_code >= 400:
                        err_text = (await resp.aread()).decode("utf-8", errors="replace")
                        raise TTSError(
                            f"Gemini TTS API error HTTP {resp.status_code}: {err_text[:300]}"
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
                            wait_set: set[asyncio.Task[Any]] = (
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
                                raise TTSError(f"Malformed Gemini TTS SSE JSON: {exc}") from exc

                            if "error" in event and event["error"]:
                                err_obj = event["error"]
                                if isinstance(err_obj, dict):
                                    msg = str(err_obj.get("message", "Unknown Gemini TTS SSE error"))
                                    raise TTSError(f"Gemini TTS SSE error: {msg[:300]}")
                                raise TTSError(f"Gemini TTS SSE error: {str(err_obj)[:300]}")

                            candidates = event.get("candidates")
                            if not isinstance(candidates, list) or not candidates:
                                continue
                            content = (
                                candidates[0].get("content")
                                if isinstance(candidates[0], dict)
                                else None
                            )
                            if not isinstance(content, dict):
                                continue
                            for part in content.get("parts") or []:
                                if not isinstance(part, dict):
                                    continue
                                inline = part.get("inlineData")
                                if not isinstance(inline, dict):
                                    continue
                                audio_b64 = inline.get("data")
                                if not isinstance(audio_b64, str) or not audio_b64:
                                    continue
                                try:
                                    pcm_bytes = base64.b64decode(audio_b64, validate=True)
                                except (binascii.Error, ValueError) as exc:
                                    raise TTSError(
                                        f"Invalid Base64 audio payload from Gemini TTS: {exc}"
                                    ) from exc
                                if not pcm_bytes:
                                    continue
                                sr, ch, enc = self._parse_mime(inline.get("mimeType"))
                                last_sr, last_ch, last_enc = sr, ch, enc
                                chunk = TTSAudioChunk(
                                    audio=pcm_bytes,
                                    seq=seq,
                                    sample_rate=sr,
                                    channels=ch,
                                    encoding=enc,
                                    is_final=False,
                                )
                                validate_tts_chunk(
                                    chunk,
                                    expected_seq=seq,
                                    max_payload_bytes=self._limits.max_tts_binary_payload_bytes,
                                )
                                yield chunk
                                seq += 1
                    finally:
                        if cancel_task is not None and not cancel_task.done():
                            cancel_task.cancel()
                            with suppress(asyncio.CancelledError):
                                await cancel_task

            if request.cancel_event is not None and request.cancel_event.is_set():
                return

            final_marker = TTSAudioChunk(
                audio=b"",
                seq=seq,
                sample_rate=last_sr,
                channels=last_ch,
                encoding=last_enc,
                is_final=True,
            )
            validate_tts_chunk(final_marker, expected_seq=seq)
            yield final_marker
        except httpx.TimeoutException as exc:
            raise TTSTimeoutError(
                f"Gemini TTS request timed out after {self._config.timeout_s}s"
            ) from exc
        except httpx.HTTPError as exc:
            raise TTSError(f"Gemini TTS HTTP error: {type(exc).__name__}") from exc
        finally:
            if own_client:
                await client.aclose()


_PIPER_CACHE_LOCK = threading.Lock()
_PIPER_SYNTH_LOCK = threading.Lock()
_PIPER_VOICE_CACHE: dict[tuple[str, str], Any] = {}
_PIPER_LOAD_LOCKS: dict[tuple[int, tuple[str, str]], asyncio.Lock] = {}


def clear_piper_voice_cache() -> None:
    """Clear cached PiperVoice instances (primarily for tests)."""
    with _PIPER_CACHE_LOCK:
        _PIPER_VOICE_CACHE.clear()
        _PIPER_LOAD_LOCKS.clear()


def _default_piper_voice_loader(model_path: str, config_path: str | None) -> Any:
    try:
        from piper_tts import PiperVoice
    except ImportError as exc:
        raise TTSError(
            "piper-tts is not installed; install piper-tts to use TTS_PROVIDER='piper'"
        ) from exc

    resolved_model = Path(model_path)
    if not resolved_model.is_file():
        raise TTSError(f"Piper ONNX model not found: {resolved_model}")
    resolved_cfg = Path(config_path) if config_path else Path(f"{model_path}.json")
    if not resolved_cfg.is_file():
        raise TTSError(f"Piper voice config not found: {resolved_cfg}")

    try:
        return PiperVoice.load(resolved_model, config_path=resolved_cfg, use_cuda=False)
    except Exception as exc:
        raise TTSError(f"Failed to load Piper voice model: {exc}") from exc


def _synthesize_piper_pcm(
    voice: Any,
    text: str,
    stop_flag: threading.Event | None = None,
) -> tuple[bytes, int, int]:
    """Run synchronous Piper ONNX synthesis and return (pcm16_bytes, sample_rate, channels)."""
    if stop_flag is not None and stop_flag.is_set():
        return b"", 22050, 1
    pcm_parts: list[bytes] = []
    sample_rate = 22050
    channels = 1
    with _PIPER_SYNTH_LOCK:
        if stop_flag is not None and stop_flag.is_set():
            return b"", sample_rate, channels
        for chunk in voice.synthesize(text):
            if stop_flag is not None and stop_flag.is_set():
                return b"", sample_rate, channels
            sample_rate = int(getattr(chunk, "sample_rate", sample_rate))
            channels = int(getattr(chunk, "sample_channels", channels))
            raw = getattr(chunk, "audio_int16_bytes", None)
            if raw is None:
                audio_f32 = getattr(chunk, "audio_float_array", None)
                if audio_f32 is not None:
                    import numpy as np

                    pcm16 = (np.clip(audio_f32, -1.0, 1.0) * 32767.0).astype("<i2")
                    raw = pcm16.tobytes()
                else:
                    raw = b""
            if raw:
                pcm_parts.append(bytes(raw))
    if stop_flag is not None and stop_flag.is_set():
        return b"", sample_rate, channels
    return b"".join(pcm_parts), sample_rate, channels


class PiperTTSProvider(TTSProvider):
    """Local CPU streaming TTS adapter backed by Piper ONNX (piper-tts)."""

    def __init__(
        self,
        config: TTSConfig,
        limits: InferenceLimitsConfig | None = None,
        voice_loader: Callable[[str, str | None], Any] | None = None,
    ) -> None:
        self._config = config
        self._limits = limits or InferenceLimitsConfig()
        self._voice_loader = voice_loader or _default_piper_voice_loader
        self._load_lock = asyncio.Lock()
        self._voice: Any | None = None

    async def prewarm(self) -> None:
        """Load and cache the Piper voice without blocking the event loop."""
        await self._get_or_load_voice()

    def _get_shared_load_lock(self, cache_key: tuple[str, str]) -> asyncio.Lock:
        if self._voice_loader is not _default_piper_voice_loader:
            return self._load_lock
        loop_id = id(asyncio.get_running_loop())
        lock_key = (loop_id, cache_key)
        with _PIPER_CACHE_LOCK:
            lock = _PIPER_LOAD_LOCKS.get(lock_key)
            if lock is None:
                lock = asyncio.Lock()
                _PIPER_LOAD_LOCKS[lock_key] = lock
            return lock

    async def _get_or_load_voice(self) -> Any:
        if self._voice is not None:
            return self._voice
        model_key = str(Path(self._config.piper_model_path).resolve())
        cfg_raw = self._config.piper_config_path.strip()
        cfg_key = str(Path(cfg_raw).resolve()) if cfg_raw else f"{model_key}.json"
        cache_key = (model_key, cfg_key)

        if self._voice_loader is _default_piper_voice_loader:
            with _PIPER_CACHE_LOCK:
                cached = _PIPER_VOICE_CACHE.get(cache_key)
            if cached is not None:
                self._voice = cached
                return cached

        async with self._get_shared_load_lock(cache_key):
            if self._voice is not None:
                return self._voice
            if self._voice_loader is _default_piper_voice_loader:
                with _PIPER_CACHE_LOCK:
                    cached = _PIPER_VOICE_CACHE.get(cache_key)
                if cached is not None:
                    self._voice = cached
                    return cached

            voice = await asyncio.to_thread(
                self._voice_loader,
                self._config.piper_model_path,
                cfg_raw or None,
            )
            self._voice = voice
            if self._voice_loader is _default_piper_voice_loader:
                with _PIPER_CACHE_LOCK:
                    _PIPER_VOICE_CACHE[cache_key] = voice
            return voice

    async def _run_cancellable_thread(
        self,
        fn: Callable[..., Any],
        *args: Any,
        cancel_event: asyncio.Event | None,
        stop_flag: threading.Event | None = None,
    ) -> tuple[bool, Any]:
        if cancel_event is not None and cancel_event.is_set():
            if stop_flag is not None:
                stop_flag.set()
            return True, None
        work_task = asyncio.create_task(asyncio.to_thread(fn, *args))
        if cancel_event is None:
            return False, await work_task
        cancel_task = asyncio.create_task(cancel_event.wait())
        try:
            done, pending = await asyncio.wait(
                {work_task, cancel_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_task in done and stop_flag is not None:
                stop_flag.set()
            for p in pending:
                p.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await p
            if cancel_task in done:
                return True, None
            return False, work_task.result()
        except BaseException:
            if stop_flag is not None:
                stop_flag.set()
            if not work_task.done():
                work_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await work_task
            if not cancel_task.done():
                cancel_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await cancel_task
            raise

    async def stream_audio(self, request: TTSRequest) -> AsyncIterator[TTSAudioChunk]:
        seq = 0
        last_sr = 22050
        last_ch = 1
        last_enc = "pcm_s16le"
        voice: Any | None = None

        max_sub_bytes = min(
            self._config.piper_chunk_bytes,
            self._limits.max_tts_binary_payload_bytes,
        )
        max_sub_bytes = max(2, max_sub_bytes - (max_sub_bytes % 2))

        async for segment in _iter_text(request.text_stream):
            if request.cancel_event is not None and request.cancel_event.is_set():
                return
            if not segment.strip():
                continue

            if voice is None:
                if request.cancel_event is None:
                    voice = await self._get_or_load_voice()
                else:
                    load_task = asyncio.create_task(self._get_or_load_voice())
                    cancel_task = asyncio.create_task(request.cancel_event.wait())
                    try:
                        done, pending = await asyncio.wait(
                            {load_task, cancel_task},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for p in pending:
                            p.cancel()
                            with suppress(asyncio.CancelledError, Exception):
                                await p
                        if cancel_task in done:
                            return
                        voice = load_task.result()
                    except BaseException:
                        if not load_task.done():
                            load_task.cancel()
                            with suppress(asyncio.CancelledError, Exception):
                                await load_task
                        if not cancel_task.done():
                            cancel_task.cancel()
                            with suppress(asyncio.CancelledError, Exception):
                                await cancel_task
                        raise

            stop_flag = threading.Event()
            cancelled, result = await self._run_cancellable_thread(
                _synthesize_piper_pcm,
                voice,
                segment,
                stop_flag,
                cancel_event=request.cancel_event,
                stop_flag=stop_flag,
            )
            if cancelled:
                return

            pcm_bytes, sr, ch = result
            if not pcm_bytes:
                continue
            last_sr = sr
            last_ch = ch

            for offset in range(0, len(pcm_bytes), max_sub_bytes):
                if request.cancel_event is not None and request.cancel_event.is_set():
                    return
                piece = pcm_bytes[offset : offset + max_sub_bytes]
                chunk = TTSAudioChunk(
                    audio=piece,
                    seq=seq,
                    sample_rate=sr,
                    channels=ch,
                    encoding=last_enc,
                    is_final=False,
                )
                validate_tts_chunk(
                    chunk,
                    expected_seq=seq,
                    max_payload_bytes=self._limits.max_tts_binary_payload_bytes,
                )
                yield chunk
                seq += 1

        if request.cancel_event is not None and request.cancel_event.is_set():
            return

        final_marker = TTSAudioChunk(
            audio=b"",
            seq=seq,
            sample_rate=last_sr,
            channels=last_ch,
            encoding=last_enc,
            is_final=True,
        )
        validate_tts_chunk(final_marker, expected_seq=seq)
        yield final_marker
