"""Streaming ASR provider abstraction, MockASRProvider, and GeminiASRProvider."""

from abc import ABC, abstractmethod
import asyncio
import base64
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from dataclasses import dataclass, field
import json
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import quote

import httpx
import numpy as np

from app.inference.vlm import reconstruct_pcm16_wav


class ASRError(RuntimeError):
    """Base error raised by ASR providers."""


class ASRTimeoutError(ASRError):
    """Raised when an ASR provider request times out."""


class ASRValidationError(ASRError):
    """Raised when ASR input or configuration is invalid."""


@dataclass(frozen=True, slots=True)
class ASRRequest:
    """Streaming ASR transcription request for a completed audio utterance."""

    session_id: str
    turn_id: str
    request_id: str
    pcm_audio: bytes
    sample_rate: int = 16000
    channels: int = 1
    language: str = "en"
    cancel_event: asyncio.Event | None = None


@dataclass(frozen=True, slots=True)
class ASRTranscriptEvent:
    """Incremental partial or final transcript emitted by ASRProvider."""

    text: str
    seq: int
    is_final: bool = False
    confidence: float | None = None
    server_ns: int = field(default_factory=time.perf_counter_ns)


@dataclass(frozen=True, slots=True)
class IncrementalASRResult:
    """Result and stage timings from an incremental streaming ASR session."""

    text: str
    first_partial_ns: int | None
    finalization_start_ns: int
    finalization_end_ns: int
    post_utterance_finalization_ms: float
    partials_count: int
    frames_ingested: int


class ASRProvider(ABC):
    """Provider-independent streaming ASR interface."""

    @abstractmethod
    async def transcribe_stream(
        self, request: ASRRequest
    ) -> AsyncIterator[ASRTranscriptEvent]:
        """Yield incremental partial/final ASRTranscriptEvent items."""
        raise NotImplementedError
        if False:  # pragma: no cover
            yield  # type: ignore[misc]


class MockASRProvider(ASRProvider):
    """Deterministic offline mock ASR provider for unit/integration tests."""

    def __init__(self, transcript: str = "What is on my desk?", delay_s: float = 0.0) -> None:
        self._transcript = transcript
        self._delay_s = delay_s

    async def transcribe_stream(
        self, request: ASRRequest
    ) -> AsyncIterator[ASRTranscriptEvent]:
        if not request.pcm_audio:
            raise ASRValidationError("Empty PCM audio for ASR")
        words = self._transcript.split()
        mid = max(1, len(words) // 2)
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        if request.cancel_event is not None and request.cancel_event.is_set():
            return
        yield ASRTranscriptEvent(
            text=" ".join(words[:mid]),
            seq=0,
            is_final=False,
            confidence=0.85,
        )
        if request.cancel_event is not None and request.cancel_event.is_set():
            return
        yield ASRTranscriptEvent(
            text=self._transcript,
            seq=1,
            is_final=True,
            confidence=0.95,
        )


class GeminiASRProvider(ASRProvider):
    """Persistent HTTP keep-alive Gemini audio-only transcription provider."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        timeout_s: float = 10.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key.strip():
            raise ASRValidationError("GEMINI_API_KEY is required for GeminiASRProvider")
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

    async def transcribe_stream(
        self, request: ASRRequest
    ) -> AsyncIterator[ASRTranscriptEvent]:
        if not request.pcm_audio:
            raise ASRValidationError("Empty PCM audio for ASR")
        wav_bytes = reconstruct_pcm16_wav(
            request.pcm_audio, sample_rate=request.sample_rate, channels=request.channels
        )
        url = f"{self.BASE_URL}/{quote(self._model, safe='')}:streamGenerateContent?alt=sse"
        headers = {"Content-Type": "application/json", "x-goog-api-key": self._api_key}
        body = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": (
                                f"Transcribe this {request.language} speech verbatim. "
                                "Output only the spoken words."
                            )
                        },
                        {
                            "inlineData": {
                                "mimeType": "audio/wav",
                                "data": base64.b64encode(wav_bytes).decode("ascii"),
                            }
                        },
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 128},
        }
        client = self._get_client()
        accum: list[str] = []
        seq = 0
        try:
            async with client.stream("POST", url, headers=headers, json=body) as resp:
                if resp.status_code >= 400:
                    err = (await resp.aread()).decode("utf-8", errors="replace")
                    raise ASRError(f"Gemini ASR HTTP {resp.status_code}: {err[:250]}")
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
                            raise ASRError(f"Gemini ASR malformed SSE JSON: {exc}") from exc
                        if not isinstance(ev, dict):
                            raise ASRError("Gemini ASR SSE payload is not a JSON object")
                        if "error" in ev and ev["error"]:
                            raise ASRError(f"Gemini ASR SSE error: {str(ev['error'])[:250]}")
                        cands = ev.get("candidates") or []
                        if cands and isinstance(cands[0], dict):
                            parts = (cands[0].get("content") or {}).get("parts") or []
                            for part in parts:
                                txt = part.get("text") if isinstance(part, dict) else None
                                if isinstance(txt, str) and txt:
                                    accum.append(txt)
                                    yield ASRTranscriptEvent(
                                        text="".join(accum).strip(),
                                        seq=seq,
                                        is_final=False,
                                    )
                                    seq += 1
                finally:
                    if cancel_task is not None and not cancel_task.done():
                        cancel_task.cancel()
                        with suppress(asyncio.CancelledError):
                            await cancel_task
        except httpx.TimeoutException as exc:
            raise ASRTimeoutError(f"Gemini ASR timed out after {self._timeout_s}s") from exc
        except httpx.HTTPError as exc:
            raise ASRError(f"Gemini ASR HTTP error: {type(exc).__name__}") from exc

        if request.cancel_event is not None and request.cancel_event.is_set():
            return
        yield ASRTranscriptEvent(
            text="".join(accum).strip(),
            seq=seq,
            is_final=True,
        )


_MOONSHINE_CACHE_LOCK = threading.Lock()
_MOONSHINE_SYNTH_LOCK = threading.Lock()
_MOONSHINE_CACHE: dict[tuple[str, str], Any] = {}


def clear_moonshine_cache() -> None:
    """Clear and close cached Moonshine Transcriber instances (for tests/shutdown)."""
    with _MOONSHINE_CACHE_LOCK:
        for tr in _MOONSHINE_CACHE.values():
            close_fn = getattr(tr, "close", None)
            if callable(close_fn):
                with suppress(Exception):
                    close_fn()
        _MOONSHINE_CACHE.clear()


def _default_moonshine_loader(model_path: str, model_arch: str, language: str) -> Any:
    try:
        import moonshine_voice as mv
    except ImportError as exc:
        raise ASRError(
            "moonshine-voice is not installed; install moonshine-voice to use ASR_PROVIDER='moonshine'"
        ) from exc

    arch_map = {
        "tiny": mv.ModelArch.TINY,
        "base": mv.ModelArch.BASE,
        "tiny_streaming": mv.ModelArch.TINY_STREAMING,
        "base_streaming": mv.ModelArch.BASE_STREAMING,
        "small_streaming": mv.ModelArch.SMALL_STREAMING,
        "medium_streaming": mv.ModelArch.MEDIUM_STREAMING,
    }
    arch_enum = arch_map.get(model_arch.strip().lower())
    if arch_enum is None:
        raise ASRValidationError(f"Unsupported Moonshine model_arch: {model_arch!r}")

    if model_path.strip():
        resolved = Path(model_path.strip())
        if not resolved.exists():
            raise ASRError(f"Moonshine model path not found: {resolved}")
        target_path = str(resolved)
    else:
        try:
            target_path, arch_enum = mv.get_model_for_language(language, arch_enum)
        except Exception as exc:
            raise ASRError(f"Failed to resolve Moonshine model for {language!r}: {exc}") from exc

    try:
        return mv.Transcriber(model_path=target_path, model_arch=arch_enum)
    except Exception as exc:
        raise ASRError(f"Failed to initialize Moonshine Transcriber: {exc}") from exc


class MoonshineStreamingSession:
    """Per-utterance incremental Moonshine Stream fed during SpeechState.SPEAKING."""

    def __init__(
        self,
        session_id: str,
        stream_id: str,
        get_transcriber: Callable[[], Any],
        sample_rate: int = 16000,
        max_audio_bytes: int = 2 * 1024 * 1024,
        max_queue_items: int = 512,
        update_interval: float = 0.25,
        on_partial: Callable[[str, int, int], None] | None = None,
    ) -> None:
        if sample_rate != 16000:
            raise ASRValidationError(f"Moonshine requires 16000 Hz mono audio, got {sample_rate}")
        self._session_id = session_id
        self._stream_id = stream_id
        self._get_transcriber = get_transcriber
        self._sample_rate = sample_rate
        self._max_audio_bytes = max_audio_bytes
        self._update_interval = update_interval
        self._on_partial = on_partial
        self._queue: asyncio.Queue[np.ndarray | None] = asyncio.Queue(maxsize=max_queue_items)
        self._cancel_event = asyncio.Event()
        self._task: asyncio.Task[IncrementalASRResult] | None = None
        self._total_bytes = 0
        self._frames_ingested = 0
        self._ending_sent = False
        self._finalization_start_ns: int | None = None

    def start(self) -> None:
        if self._task is None and not self._cancel_event.is_set():
            self._task = asyncio.create_task(self._run_loop())

    def push_pcm_float32(self, samples: np.ndarray) -> None:
        """Queue a mono float32 frame (-1..1) without blocking the audio consumer."""
        if self._cancel_event.is_set() or self._ending_sent:
            return
        byte_len = int(samples.size) * 2  # equivalent PCM16 byte budget
        if (self._total_bytes + byte_len) > self._max_audio_bytes:
            raise ASRValidationError(
                f"Incremental ASR audio exceeds max_audio_bytes {self._max_audio_bytes}"
            )
        self._total_bytes += byte_len
        self._frames_ingested += 1
        frame_copy = np.asarray(samples, dtype=np.float32).copy()
        try:
            self._queue.put_nowait(frame_copy)
        except asyncio.QueueFull as exc:
            raise ASRValidationError("Incremental ASR frame queue is full") from exc

    def _enqueue_eos_sentinel(self) -> None:
        """Guarantee EOS sentinel (None) is placed in the bounded queue."""
        try:
            self._queue.put_nowait(None)
        except asyncio.QueueFull:
            with suppress(asyncio.QueueEmpty):
                self._queue.get_nowait()
            with suppress(asyncio.QueueFull):
                self._queue.put_nowait(None)

    def mark_end_of_speech(self) -> None:
        """Signal end of utterance and record VAD utterance completion timestamp."""
        if self._ending_sent or self._cancel_event.is_set():
            return
        self._ending_sent = True
        self._finalization_start_ns = time.perf_counter_ns()
        self._enqueue_eos_sentinel()

    async def finish(self) -> IncrementalASRResult:
        """Drain remaining frames, call stream.stop(), and return finalized transcript."""
        if not self._ending_sent:
            self.mark_end_of_speech()
        if self._task is None:
            now_ns = time.perf_counter_ns()
            return IncrementalASRResult("", None, now_ns, now_ns, 0.0, 0, 0)
        return await self._task

    async def cancel(self) -> None:
        """Cancel recognition immediately and clean up stream resources."""
        self._cancel_event.set()
        if not self._ending_sent:
            self._ending_sent = True
            self._enqueue_eos_sentinel()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await self._task
        self._task = None

    async def _run_loop(self) -> IncrementalASRResult:
        transcriber = await self._get_transcriber()
        if self._cancel_event.is_set():
            now_ns = time.perf_counter_ns()
            return IncrementalASRResult("", None, now_ns, now_ns, 0.0, 0, 0)

        partials_count = 0
        first_partial_ns: int | None = None
        last_text = ""

        def _create_and_start() -> Any:
            with _MOONSHINE_SYNTH_LOCK:
                try:
                    st = transcriber.create_stream(update_interval=self._update_interval)
                except TypeError:
                    st = transcriber.create_stream()
                st.start()
                return st

        def _feed_and_poll(st: Any, chunks: list[np.ndarray]) -> str:
            merged = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
            samples_list = merged.tolist()
            with _MOONSHINE_SYNTH_LOCK:
                st.add_audio(samples_list, self._sample_rate)
                # Read current transcript lines if listener/stream updated
                res = st.update_transcription() if hasattr(st, "_last_update_time") and (
                    getattr(st, "_stream_time", 0.0) - getattr(st, "_last_update_time", 0.0) >= self._update_interval
                ) else None
                if res is None:
                    return ""
                return " ".join(ln.text for ln in res.lines).strip()

        def _stop_stream(st: Any) -> str:
            with _MOONSHINE_SYNTH_LOCK:
                res = st.stop()
                if res is not None and getattr(res, "lines", None) is not None:
                    return " ".join(ln.text for ln in res.lines).strip()
                res2 = st.update_transcription()
                return " ".join(ln.text for ln in res2.lines).strip()

        def _close_stream(st: Any) -> None:
            with _MOONSHINE_SYNTH_LOCK:
                with suppress(Exception):
                    st.close()

        stream = await asyncio.to_thread(_create_and_start)
        try:
            while not self._cancel_event.is_set():
                item = await self._queue.get()
                if item is None:
                    self._queue.task_done()
                    break
                batch = [item]
                self._queue.task_done()
                saw_end = False
                while not self._queue.empty():
                    nxt = self._queue.get_nowait()
                    self._queue.task_done()
                    if nxt is None:
                        saw_end = True
                        break
                    batch.append(nxt)

                if self._cancel_event.is_set():
                    return IncrementalASRResult("", first_partial_ns, time.perf_counter_ns(), time.perf_counter_ns(), 0.0, partials_count, self._frames_ingested)

                txt = await asyncio.to_thread(_feed_and_poll, stream, batch)
                if txt and txt != last_text and not self._cancel_event.is_set():
                    now_ns = time.perf_counter_ns()
                    if first_partial_ns is None:
                        first_partial_ns = now_ns
                    last_text = txt
                    if self._on_partial is not None:
                        self._on_partial(txt, partials_count, now_ns)
                    partials_count += 1
                if saw_end:
                    break

            if self._cancel_event.is_set():
                now_ns = time.perf_counter_ns()
                return IncrementalASRResult("", first_partial_ns, now_ns, now_ns, 0.0, partials_count, self._frames_ingested)

            fin_start = self._finalization_start_ns or time.perf_counter_ns()
            final_txt = await asyncio.to_thread(_stop_stream, stream)
            fin_end = time.perf_counter_ns()
            if self._cancel_event.is_set():
                return IncrementalASRResult("", first_partial_ns, fin_start, fin_end, 0.0, partials_count, self._frames_ingested)
            return IncrementalASRResult(
                text=final_txt or last_text,
                first_partial_ns=first_partial_ns,
                finalization_start_ns=fin_start,
                finalization_end_ns=fin_end,
                post_utterance_finalization_ms=round((fin_end - fin_start) / 1e6, 2),
                partials_count=partials_count,
                frames_ingested=self._frames_ingested,
            )
        finally:
            await asyncio.to_thread(_close_stream, stream)


class MoonshineASRProvider(ASRProvider):
    """Local CPU streaming ASR provider backed by Moonshine Voice ONNX."""

    def __init__(
        self,
        model_path: str = "",
        model_arch: str = "tiny_streaming",
        language: str = "en",
        chunk_samples: int = 1600,
        max_audio_bytes: int = 2 * 1024 * 1024,
        transcriber_factory: Callable[[str, str, str], Any] | None = None,
    ) -> None:
        if chunk_samples <= 0:
            raise ASRValidationError("chunk_samples must be positive")
        if max_audio_bytes <= 0:
            raise ASRValidationError("max_audio_bytes must be positive")
        self._model_path = model_path.strip()
        self._model_arch = model_arch.strip().lower()
        self._language = language.strip() or "en"
        self._chunk_samples = chunk_samples
        self._max_audio_bytes = max_audio_bytes
        self._factory = transcriber_factory or _default_moonshine_loader
        self._load_lock = asyncio.Lock()
        self._transcriber: Any | None = None

    async def _get_transcriber(self, language: str) -> Any:
        if self._transcriber is not None:
            return self._transcriber
        cache_key = (self._model_path or f"auto:{language}", self._model_arch)
        if self._factory is _default_moonshine_loader:
            with _MOONSHINE_CACHE_LOCK:
                cached = _MOONSHINE_CACHE.get(cache_key)
            if cached is not None:
                self._transcriber = cached
                return cached
        async with self._load_lock:
            if self._transcriber is not None:
                return self._transcriber
            if self._factory is _default_moonshine_loader:
                with _MOONSHINE_CACHE_LOCK:
                    cached = _MOONSHINE_CACHE.get(cache_key)
                if cached is not None:
                    self._transcriber = cached
                    return cached
            tr = await asyncio.to_thread(
                self._factory, self._model_path, self._model_arch, language
            )
            self._transcriber = tr
            if self._factory is _default_moonshine_loader:
                with _MOONSHINE_CACHE_LOCK:
                    _MOONSHINE_CACHE[cache_key] = tr
            return tr

    async def prewarm(self) -> None:
        """Load and cache the Moonshine ONNX transcriber without blocking the event loop."""
        await self._get_transcriber(self._language)

    async def prewarm(self) -> None:
        """Load and cache the Moonshine ONNX transcriber without blocking the event loop."""
        await self._get_transcriber(self._language)

    def create_streaming_session(
        self,
        session_id: str,
        stream_id: str,
        sample_rate: int = 16000,
        update_interval: float = 0.25,
        on_partial: Callable[[str, int, int], None] | None = None,
    ) -> MoonshineStreamingSession:
        """Create an isolated per-utterance incremental streaming ASR session."""
        return MoonshineStreamingSession(
            session_id=session_id,
            stream_id=stream_id,
            get_transcriber=lambda: self._get_transcriber(self._language),
            sample_rate=sample_rate,
            max_audio_bytes=self._max_audio_bytes,
            update_interval=update_interval,
            on_partial=on_partial,
        )

    async def aclose(self) -> None:
        if self._factory is not _default_moonshine_loader and self._transcriber is not None:
            close_fn = getattr(self._transcriber, "close", None)
            if callable(close_fn):
                with suppress(Exception):
                    close_fn()
            self._transcriber = None

    async def transcribe_stream(
        self, request: ASRRequest
    ) -> AsyncIterator[ASRTranscriptEvent]:
        if not request.pcm_audio:
            raise ASRValidationError("Empty PCM audio for ASR")
        if len(request.pcm_audio) > self._max_audio_bytes:
            raise ASRValidationError(
                f"PCM audio size {len(request.pcm_audio)} exceeds max_audio_bytes {self._max_audio_bytes}"
            )
        if len(request.pcm_audio) % 2 != 0:
            raise ASRValidationError("PCM16 audio must have even byte length")

        lang = request.language.strip() or self._language
        if request.cancel_event is not None:
            load_task = asyncio.create_task(self._get_transcriber(lang))
            cancel_task = asyncio.create_task(request.cancel_event.wait())
            try:
                done, pending = await asyncio.wait(
                    {load_task, cancel_task}, return_when=asyncio.FIRST_COMPLETED
                )
                for p in pending:
                    p.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await p
                if cancel_task in done:
                    return
                transcriber = load_task.result()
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
        else:
            transcriber = await self._get_transcriber(lang)

        pcm_f32 = (
            np.frombuffer(request.pcm_audio, dtype="<i2").astype(np.float32) / 32768.0
        )

        def _create_and_start() -> Any:
            with _MOONSHINE_SYNTH_LOCK:
                st = transcriber.create_stream()
                st.start()
                return st

        def _step_chunk(st: Any, chunk_list: list[float]) -> str:
            with _MOONSHINE_SYNTH_LOCK:
                st.add_audio(chunk_list, request.sample_rate)
                res = st.update_transcription()
                return " ".join(ln.text for ln in res.lines).strip()

        def _finish_stream(st: Any) -> str:
            with _MOONSHINE_SYNTH_LOCK:
                st.stop()
                res = st.update_transcription()
                return " ".join(ln.text for ln in res.lines).strip()

        stream = await asyncio.to_thread(_create_and_start)
        seq = 0
        last_text = ""
        try:
            for off in range(0, len(pcm_f32), self._chunk_samples):
                if request.cancel_event is not None and request.cancel_event.is_set():
                    return
                chunk_list = pcm_f32[off : off + self._chunk_samples].tolist()
                txt = await asyncio.to_thread(_step_chunk, stream, chunk_list)
                if request.cancel_event is not None and request.cancel_event.is_set():
                    return
                if txt and txt != last_text:
                    last_text = txt
                    yield ASRTranscriptEvent(text=txt, seq=seq, is_final=False)
                    seq += 1

            if request.cancel_event is not None and request.cancel_event.is_set():
                return
            final_txt = await asyncio.to_thread(_finish_stream, stream)
            if request.cancel_event is not None and request.cancel_event.is_set():
                return
            yield ASRTranscriptEvent(
                text=final_txt or last_text,
                seq=seq,
                is_final=True,
            )
        finally:
            with _MOONSHINE_SYNTH_LOCK:
                with suppress(Exception):
                    stream.close()


class GroqWhisperASRProvider(ASRProvider):
    """OpenAI-compatible batch Whisper ASR adapter (e.g., Groq whisper-large-v3-turbo)."""

    DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"

    def __init__(
        self,
        api_key: str,
        model: str = "whisper-large-v3-turbo",
        base_url: str = DEFAULT_BASE_URL,
        timeout_s: float = 10.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key.strip():
            raise ASRValidationError("API key must be configured for GroqWhisperASRProvider")
        self._api_key = api_key.strip()
        self._model = model.strip() or "whisper-large-v3-turbo"
        self._base_url = base_url.rstrip("/")
        self._timeout_s = float(timeout_s)
        self._external_client = client

    async def transcribe_stream(
        self, request: ASRRequest
    ) -> AsyncIterator[ASRTranscriptEvent]:
        if not request.pcm_audio:
            raise ASRValidationError("Empty PCM audio for ASR")
        if len(request.pcm_audio) % 2 != 0:
            raise ASRValidationError("PCM16 audio must have even byte length")
        if request.cancel_event is not None and request.cancel_event.is_set():
            return

        wav_bytes = reconstruct_pcm16_wav(
            request.pcm_audio, sample_rate=request.sample_rate, channels=request.channels
        )
        url = f"{self._base_url}/audio/transcriptions"
        headers = {"Authorization": f"Bearer {self._api_key}"}
        files = {"file": ("utterance.wav", wav_bytes, "audio/wav")}
        data = {
            "model": self._model,
            "language": request.language.strip() or "en",
            "response_format": "json",
        }
        own_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout_s)
        )
        try:
            resp = await client.post(url, headers=headers, files=files, data=data)
            if resp.status_code >= 400:
                raise ASRError(
                    f"Whisper ASR API error HTTP {resp.status_code}"
                )
            try:
                payload = resp.json()
            except ValueError as exc:
                raise ASRError(f"Malformed Whisper ASR JSON response: {exc}") from exc
            text = str(payload.get("text", "")).strip()
            yield ASRTranscriptEvent(text=text, seq=0, is_final=True)
        except httpx.TimeoutException as exc:
            raise ASRTimeoutError(
                f"Whisper ASR request timed out after {self._timeout_s}s"
            ) from exc
        except httpx.HTTPError as exc:
            raise ASRError(f"Whisper ASR transport error: {type(exc).__name__}") from exc
        finally:
            if own_client:
                await client.aclose()
