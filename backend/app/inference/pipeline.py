"""Phase 3 pipelined multimodal inference coordinator (VLM -> Chunker -> TTS -> WS)."""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from dataclasses import dataclass, field
import time
import uuid

from app.inference.audio_framing import (
    BinaryAudioFrame,
    estimate_chunk_duration_ms,
    serialize_tts_audio_frame,
)
from app.inference.config import InferenceLimitsConfig
from app.inference.tts import TTSError, TTSProvider, TTSRequest, validate_tts_chunk
from app.inference.vlm import (
    VLMError,
    VLMImageInput,
    VLMProvider,
    VLMRequest,
    VLMUsage,
)
from app.session import CompletedUtterance, SessionState


async def put_queue_item_cancellable(
    queue: asyncio.Queue[str | None],
    item: str | None,
    cancel_event: asyncio.Event,
    exit_event: asyncio.Event | None = None,
) -> bool:
    """Put an item into a bounded queue with cancellation-safe helper cleanup."""
    if cancel_event.is_set() or (exit_event is not None and exit_event.is_set()):
        return False
    try:
        queue.put_nowait(item)
        return True
    except asyncio.QueueFull:
        pass

    put_task = asyncio.create_task(queue.put(item))
    cancel_task = asyncio.create_task(cancel_event.wait())
    helpers: list[asyncio.Task[object]] = [put_task, cancel_task]
    if exit_event is not None:
        helpers.append(asyncio.create_task(exit_event.wait()))

    try:
        await asyncio.wait(helpers, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in helpers:
            if not task.done():
                task.cancel()
        for task in helpers:
            with suppress(asyncio.CancelledError):
                await task

    if put_task.done() and not put_task.cancelled():
        exc = put_task.exception()
        if exc is not None:
            raise exc
        return True
    return False


async def get_queue_item_cancellable(
    queue: asyncio.Queue[str | None],
    cancel_event: asyncio.Event,
) -> tuple[bool, str | None]:
    """Get an item from a queue with cancellation-safe cleanup and task_done() accounting."""
    if cancel_event.is_set():
        return False, None
    try:
        return True, queue.get_nowait()
    except asyncio.QueueEmpty:
        pass

    get_task = asyncio.create_task(queue.get())
    cancel_task = asyncio.create_task(cancel_event.wait())
    helpers: tuple[asyncio.Task[object], asyncio.Task[object]] = (get_task, cancel_task)

    try:
        await asyncio.wait(helpers, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in helpers:
            if not task.done():
                task.cancel()
        for task in helpers:
            with suppress(asyncio.CancelledError):
                await task

    if get_task.done() and not get_task.cancelled():
        exc = get_task.exception()
        if exc is not None:
            raise exc
        item = get_task.result()
        if cancel_event.is_set():
            # Item was already popped before cancellation took effect; keep task_done() balanced.
            queue.task_done()
            return False, None
        return True, item
    return False, None


class SentenceClauseChunker:
    """Accumulates streamed VLM text deltas and emits TTS-ready clauses early."""

    _HARD_DELIMS = frozenset({".", "!", "?", "\n", ";", ":"})

    def __init__(
        self,
        min_clause_chars: int = 20,
        max_buffer_chars: int = 80,
        min_first_clause_chars: int = 12,
        max_first_clause_chars: int = 36,
    ) -> None:
        self._min_clause_chars = min_clause_chars
        self._max_buffer_chars = max_buffer_chars
        self._min_first_clause_chars = min_first_clause_chars
        self._max_first_clause_chars = max_first_clause_chars
        self._emitted_any = False
        self._buf = ""

    def push(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        emitted: list[str] = []
        while self._buf:
            split_idx = -1
            comma_thresh = (
                self._min_first_clause_chars
                if not self._emitted_any
                else self._min_clause_chars
            )
            max_thresh = (
                self._max_first_clause_chars
                if not self._emitted_any
                else self._max_buffer_chars
            )
            for i, ch in enumerate(self._buf):
                if ch in self._HARD_DELIMS and (i + 1) >= 4:
                    split_idx = i + 1
                    break
                if ch == "," and (i + 1) >= comma_thresh:
                    split_idx = i + 1
                    break
            if split_idx == -1 and len(self._buf) >= max_thresh:
                ws = self._buf.rfind(" ", 0, max_thresh)
                if ws > 0:
                    split_idx = ws + 1
                elif len(self._buf) >= self._max_buffer_chars:
                    split_idx = self._max_buffer_chars
            if split_idx == -1:
                break
            chunk = self._buf[:split_idx].strip()
            self._buf = self._buf[split_idx:].lstrip()
            if chunk:
                self._emitted_any = True
                emitted.append(chunk)
        return emitted

    def flush(self) -> str | None:
        rem = self._buf.strip()
        self._buf = ""
        return rem if rem else None


@dataclass(frozen=True, slots=True)
class QueuedBinaryAudio:
    """Serialized binary TTS frame queued for the single outbound WS writer."""

    turn_id: str
    turn_seq: int
    request_id: str
    chunk_seq: int
    is_final: bool
    raw_bytes: bytes
    duration_ms: float
    enqueued_at_ns: int = field(default_factory=time.perf_counter_ns)


@dataclass
class _ActiveTurn:
    turn_id: str
    turn_seq: int
    request_id: str
    request_uuid: uuid.UUID
    cancel_event: asyncio.Event
    task: asyncio.Task[None] | None = None


class SessionInferenceCoordinator:
    """Per-session coordinator: consumes utterances, cancels/supersedes turns, pipelines VLM->TTS."""

    def __init__(
        self,
        session: SessionState,
        vlm_provider: VLMProvider,
        tts_provider: TTSProvider,
        dispatch_json: Callable[[dict[str, object]], bool],
        enqueue_binary_audio: Callable[[QueuedBinaryAudio, asyncio.Event, float], asyncio.Future[bool] | object],
        purge_turn_audio: Callable[[int], int],
        limits: InferenceLimitsConfig | None = None,
        text_queue_maxsize: int = 32,
        max_visual_frames: int = 4,
    ) -> None:
        self._session = session
        self._vlm = vlm_provider
        self._tts = tts_provider
        self._dispatch_json = dispatch_json
        self._enqueue_binary_audio = enqueue_binary_audio
        self._purge_turn_audio = purge_turn_audio
        self._limits = limits or InferenceLimitsConfig()
        self._text_queue_maxsize = text_queue_maxsize
        self._max_visual_frames = max_visual_frames

        self._turn_seq_counter = 0
        self._active_turn: _ActiveTurn | None = None
        self._turn_tasks: set[asyncio.Task[None]] = set()
        self._dispatch_task: asyncio.Task[None] | None = None
        self._stopped = False

    @property
    def active_turn_id(self) -> str | None:
        return self._active_turn.turn_id if self._active_turn else None

    def start(self) -> None:
        """Start the dedicated utterance-dispatch loop independent of inference tasks."""
        if self._dispatch_task is None or self._dispatch_task.done():
            self._stopped = False
            self._dispatch_task = asyncio.create_task(self._dispatch_loop())

    async def stop(self) -> None:
        """Cancel dispatch loop, active turn, queued audio, and await all turn tasks."""
        self._stopped = True
        if self._dispatch_task is not None and not self._dispatch_task.done():
            self._dispatch_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._dispatch_task
        self._dispatch_task = None

        self.cancel_active_turn(reason="session_shutdown")
        tasks = list(self._turn_tasks)
        for task in tasks:
            if not task.done():
                task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError, Exception):
                await task
        self._turn_tasks.clear()
        aclose = getattr(self._vlm, "aclose", None)
        if callable(aclose):
            with suppress(Exception):
                await aclose()

    def cancel_active_turn(self, reason: str = "user_interruption") -> bool:
        """Atomically cancel the currently active turn, purge audio, and emit critical events."""
        turn = self._active_turn
        if turn is None:
            return False

        self._active_turn = None
        turn.cancel_event.set()
        self._purge_turn_audio(turn.turn_seq)
        stop_ev = self._session.playback.cancel_active_turn(reason=reason)
        if stop_ev is not None:
            stop_ev["session_id"] = self._session.session_id
            stop_ev["turn_seq"] = turn.turn_seq
            stop_ev["request_id"] = turn.request_id
            self._dispatch_json(stop_ev)
        else:
            self._dispatch_json(
                {
                    "type": "stop_playback",
                    "session_id": self._session.session_id,
                    "turn_id": turn.turn_id,
                    "turn_seq": turn.turn_seq,
                    "request_id": turn.request_id,
                    "reason": reason,
                }
            )

        self._session.metrics.inference_turns_cancelled += 1
        self._dispatch_json(
            {
                "type": "inference_cancelled",
                "session_id": self._session.session_id,
                "turn_id": turn.turn_id,
                "turn_seq": turn.turn_seq,
                "request_id": turn.request_id,
                "reason": reason,
                "server_ns": time.perf_counter_ns(),
            }
        )
        if turn.task is not None and not turn.task.done():
            turn.task.cancel()
        return True

    async def _dispatch_loop(self) -> None:
        while not self._stopped and not self._session.closed_event.is_set():
            utterance = await self._session.consume_utterance()
            if self._stopped or self._session.closed_event.is_set():
                return
            await self.handle_utterance(utterance)

    async def handle_utterance(self, utterance: CompletedUtterance) -> str:
        """Supersede any active turn immediately and launch a new turn task."""
        if self._active_turn is not None:
            self.cancel_active_turn(reason="superseded_by_new_utterance")

        dispatch_wait_ns = max(0, time.perf_counter_ns() - utterance.completed_at_ns)
        self._session.metrics.utterance_dispatch_wait_ns.append(dispatch_wait_ns)

        self._turn_seq_counter += 1
        turn_seq = self._turn_seq_counter
        turn_id = self._session.playback.start_turn()
        request_uuid = uuid.uuid4()
        request_id = str(request_uuid)
        cancel_event = asyncio.Event()

        turn = _ActiveTurn(
            turn_id=turn_id,
            turn_seq=turn_seq,
            request_id=request_id,
            request_uuid=request_uuid,
            cancel_event=cancel_event,
        )
        self._active_turn = turn
        self._session.metrics.inference_turns_started += 1

        task = asyncio.create_task(self._run_turn(turn, utterance))
        turn.task = task
        self._turn_tasks.add(task)
        task.add_done_callback(self._turn_tasks.discard)
        return turn_id

    async def _run_turn(self, turn: _ActiveTurn, utterance: CompletedUtterance) -> None:
        sid = self._session.session_id
        turn_start_ns = time.perf_counter_ns()
        vlm_task: asyncio.Task[None] | None = None
        tts_task: asyncio.Task[None] | None = None

        try:
            selection = self._session.select_visual_context(
                start_timestamp_us=utterance.start_timestamp_us,
                end_timestamp_us=utterance.end_timestamp_us,
                max_frames=self._max_visual_frames,
            )
            visual_inputs = tuple(
                VLMImageInput(
                    payload=entry.frame.payload,
                    encoding=(
                        "webp"
                        if entry.frame.encoding in ("webp", "image/webp")
                        else "jpeg"
                        if entry.frame.encoding in ("jpeg", "image/jpeg")
                        else entry.frame.encoding  # type: ignore[arg-type]
                    ),
                    timestamp_us=entry.frame.timestamp_us,
                    is_scene_change=entry.is_scene_change,
                )
                for entry in selection.frames
            )
            visual_bytes = sum(len(v.payload) for v in visual_inputs)
            pcm_audio = b"".join(pkt.pcm_bytes for pkt in utterance.frames)

            if turn.cancel_event.is_set():
                return

            self._dispatch_json(
                {
                    "type": "inference_started",
                    "session_id": sid,
                    "turn_id": turn.turn_id,
                    "turn_seq": turn.turn_seq,
                    "request_id": turn.request_id,
                    "utterance_id": utterance.utterance_id,
                    "last_voiced_timestamp_us": utterance.end_timestamp_us,
                    "selected_frames": len(visual_inputs),
                    "visual_payload_bytes": visual_bytes,
                    "server_ns": time.perf_counter_ns(),
                }
            )

            vlm_req = VLMRequest(
                session_id=sid,
                turn_id=turn.turn_id,
                request_id=turn.request_id,
                pcm_audio=pcm_audio,
                utterance_start_us=utterance.start_timestamp_us,
                utterance_end_us=utterance.end_timestamp_us,
                sample_rate=utterance.sample_rate,
                channels=1,
                frames=visual_inputs,
                cancel_event=turn.cancel_event,
            )

            text_queue: asyncio.Queue[str | None] = asyncio.Queue(
                maxsize=self._text_queue_maxsize
            )
            tts_done_event = asyncio.Event()
            chunker = SentenceClauseChunker()
            stage_ts: dict[str, int] = {
                "turn_start_ns": turn_start_ns,
                "utterance_completed_ns": utterance.completed_at_ns,
            }

            async def _put_text_item(item: str | None) -> bool:
                """Put item into bounded text_queue without deadlocking on cancel or TTS exit."""
                return await put_queue_item_cancellable(
                    text_queue,
                    item,
                    turn.cancel_event,
                    exit_event=tts_done_event,
                )

            async def _vlm_producer() -> None:
                vlm_start_ns = time.perf_counter_ns()
                stage_ts["vlm_start_ns"] = vlm_start_ns
                first_token_recorded = False
                first_sentence_recorded = False
                full_text_parts: list[str] = []
                final_usage: VLMUsage | None = None
                finish_reason: str | None = None

                try:
                    async for chunk in self._vlm.stream_response(vlm_req):
                        if turn.cancel_event.is_set():
                            return
                        if chunk.delta:
                            if not first_token_recorded:
                                first_token_recorded = True
                                now_ns = time.perf_counter_ns()
                                stage_ts["vlm_first_token_ns"] = now_ns
                                self._session.metrics.vlm_ttft_ns.append(
                                    now_ns - vlm_start_ns
                                )
                            full_text_parts.append(chunk.delta)
                            self._dispatch_json(
                                {
                                    "type": "vlm_text_delta",
                                    "session_id": sid,
                                    "turn_id": turn.turn_id,
                                    "turn_seq": turn.turn_seq,
                                    "request_id": turn.request_id,
                                    "delta": chunk.delta,
                                    "seq": chunk.seq,
                                    "server_ns": chunk.server_ns,
                                }
                            )
                            for segment in chunker.push(chunk.delta):
                                if not first_sentence_recorded:
                                    first_sentence_recorded = True
                                    now_ns = time.perf_counter_ns()
                                    stage_ts["first_sentence_ns"] = now_ns
                                    self._session.metrics.vlm_first_sentence_ns.append(
                                        now_ns - vlm_start_ns
                                    )
                                if not await _put_text_item(segment):
                                    return
                        if chunk.is_final:
                            final_usage = chunk.usage
                            finish_reason = chunk.finish_reason

                    if turn.cancel_event.is_set():
                        return

                    rem = chunker.flush()
                    if rem:
                        if not first_sentence_recorded:
                            first_sentence_recorded = True
                            now_ns = time.perf_counter_ns()
                            stage_ts["first_sentence_ns"] = now_ns
                            self._session.metrics.vlm_first_sentence_ns.append(
                                now_ns - vlm_start_ns
                            )
                        if not await _put_text_item(rem):
                            return

                    usage_dict = (
                        {
                            "prompt_tokens": final_usage.prompt_tokens,
                            "candidates_tokens": final_usage.candidates_tokens,
                            "total_tokens": final_usage.total_tokens,
                        }
                        if final_usage is not None
                        else None
                    )
                    self._session.metrics.vlm_total_ns.append(
                        time.perf_counter_ns() - vlm_start_ns
                    )
                    self._dispatch_json(
                        {
                            "type": "vlm_completed",
                            "session_id": sid,
                            "turn_id": turn.turn_id,
                            "turn_seq": turn.turn_seq,
                            "request_id": turn.request_id,
                            "text": "".join(full_text_parts),
                            "finish_reason": finish_reason,
                            "usage": usage_dict,
                            "server_ns": time.perf_counter_ns(),
                        }
                    )
                finally:
                    # Guarantee termination sentinel delivery without silently dropping on full queue.
                    await _put_text_item(None)

            async def _text_iter() -> AsyncIterator[str]:
                first_sent = False
                while not turn.cancel_event.is_set():
                    ok, seg = await get_queue_item_cancellable(
                        text_queue, turn.cancel_event
                    )
                    if not ok:
                        return
                    text_queue.task_done()
                    if seg is None:
                        return
                    if not first_sent:
                        first_sent = True
                        stage_ts["tts_request_start_ns"] = time.perf_counter_ns()
                    yield seg

            async def _tts_consumer() -> None:
                tts_start_ns = time.perf_counter_ns()
                tts_started_emitted = False
                first_audio_enqueued = False
                expected_seq = 0
                total_audio_chunks = 0

                tts_req = TTSRequest(
                    session_id=sid,
                    turn_id=turn.turn_id,
                    request_id=turn.request_id,
                    text_stream=_text_iter(),
                    cancel_event=turn.cancel_event,
                )

                try:
                    async for chunk in self._tts.stream_audio(tts_req):
                        if turn.cancel_event.is_set() or not self._session.playback.is_turn_valid(turn.turn_id):
                            return
                        validate_tts_chunk(
                            chunk,
                            expected_seq=expected_seq,
                            max_payload_bytes=self._limits.max_tts_binary_payload_bytes,
                        )
                        expected_seq += 1

                        if not tts_started_emitted:
                            tts_started_emitted = True
                            first_tts_ns = time.perf_counter_ns()
                            stage_ts["tts_first_chunk_ns"] = first_tts_ns
                            self._session.metrics.tts_ttfb_ns.append(
                                first_tts_ns - tts_start_ns
                            )
                            if "tts_request_start_ns" in stage_ts:
                                self._session.metrics.tts_synthesis_ttfb_ns.append(
                                    max(0, first_tts_ns - stage_ts["tts_request_start_ns"])
                                )
                            self._dispatch_json(
                                {
                                    "type": "tts_started",
                                    "session_id": sid,
                                    "turn_id": turn.turn_id,
                                    "turn_seq": turn.turn_seq,
                                    "request_id": turn.request_id,
                                    "encoding": chunk.encoding,
                                    "sample_rate": chunk.sample_rate,
                                    "channels": chunk.channels,
                                    "server_ns": chunk.server_ns,
                                }
                            )

                        frame = BinaryAudioFrame(
                            turn_seq=turn.turn_seq,
                            request_id=turn.request_uuid,
                            chunk_seq=chunk.seq,
                            timestamp_us=chunk.timestamp_us,
                            sample_rate=chunk.sample_rate,
                            channels=chunk.channels,
                            encoding=chunk.encoding,
                            is_final=chunk.is_final,
                            payload=chunk.audio,
                        )
                        raw_bytes = serialize_tts_audio_frame(
                            frame,
                            max_payload_bytes=self._limits.max_tts_binary_payload_bytes,
                        )
                        dur_ms = (
                            0.0
                            if chunk.is_final
                            else estimate_chunk_duration_ms(
                                len(chunk.audio),
                                chunk.sample_rate,
                                chunk.channels,
                                chunk.encoding,
                            )
                        )
                        q_item = QueuedBinaryAudio(
                            turn_id=turn.turn_id,
                            turn_seq=turn.turn_seq,
                            request_id=turn.request_id,
                            chunk_seq=chunk.seq,
                            is_final=chunk.is_final,
                            raw_bytes=raw_bytes,
                            duration_ms=dur_ms,
                        )
                        enqueued = await self._enqueue_binary_audio(  # type: ignore[misc]
                            q_item,
                            turn.cancel_event,
                            self._limits.audio_backpressure_timeout_s,
                        )
                        if not enqueued:
                            if not turn.cancel_event.is_set():
                                self.cancel_active_turn(reason="audio_queue_saturated")
                            return
                        if not first_audio_enqueued and not chunk.is_final:
                            first_audio_enqueued = True
                            enq_ns = time.perf_counter_ns()
                            self._session.metrics.pipeline_first_audio_enqueue_ns.append(
                                enq_ns - turn_start_ns
                            )
                            redacted_sid = f"{sid[:10]}..." if len(sid) > 10 else sid
                            trace: dict[str, object] = {
                                "session_redacted": redacted_sid,
                                "turn_id": turn.turn_id,
                                "request_id": turn.request_id,
                                "selected_frames": len(visual_inputs),
                                "visual_payload_bytes": visual_bytes,
                                "dispatch_wait_ms": round(
                                    max(0, turn_start_ns - stage_ts["utterance_completed_ns"]) / 1e6, 3
                                ),
                                "first_enqueue_ms": round(
                                    max(0, enq_ns - turn_start_ns) / 1e6, 3
                                ),
                            }
                            if "vlm_start_ns" in stage_ts and "vlm_first_token_ns" in stage_ts:
                                trace["vlm_ttft_ms"] = round(
                                    (stage_ts["vlm_first_token_ns"] - stage_ts["vlm_start_ns"]) / 1e6, 3
                                )
                            if "vlm_start_ns" in stage_ts and "first_sentence_ns" in stage_ts:
                                trace["first_sentence_ms"] = round(
                                    (stage_ts["first_sentence_ns"] - stage_ts["vlm_start_ns"]) / 1e6, 3
                                )
                            if "tts_request_start_ns" in stage_ts and "tts_first_chunk_ns" in stage_ts:
                                trace["tts_synth_ttfb_ms"] = round(
                                    (stage_ts["tts_first_chunk_ns"] - stage_ts["tts_request_start_ns"]) / 1e6, 3
                                )
                            self._session.metrics.turn_stage_traces.append(trace)
                        if not chunk.is_final:
                            total_audio_chunks += 1
                finally:
                    tts_done_event.set()

                if not turn.cancel_event.is_set():
                    self._dispatch_json(
                        {
                            "type": "tts_completed",
                            "session_id": sid,
                            "turn_id": turn.turn_id,
                            "turn_seq": turn.turn_seq,
                            "request_id": turn.request_id,
                            "total_chunks": total_audio_chunks,
                            "server_ns": time.perf_counter_ns(),
                        }
                    )

            vlm_task = asyncio.create_task(_vlm_producer())
            tts_task = asyncio.create_task(_tts_consumer())
            done, pending = await asyncio.wait(
                {vlm_task, tts_task}, return_when=asyncio.FIRST_EXCEPTION
            )
            for d in done:
                exc = d.exception()
                if exc is not None:
                    for p in pending:
                        p.cancel()
                        with suppress(asyncio.CancelledError, Exception):
                            await p
                    raise exc
            for p in pending:
                await p

            if not turn.cancel_event.is_set():
                self._session.metrics.inference_turns_completed += 1
        except asyncio.CancelledError:
            raise
        except VLMError as exc:
            self._emit_error(turn, "vlm", str(exc))
        except TTSError as exc:
            self._emit_error(turn, "tts", str(exc))
        except Exception as exc:
            self._emit_error(turn, "pipeline", f"{type(exc).__name__}: {exc}")
        finally:
            utterance.frames.clear()
            for t in (vlm_task, tts_task):
                if t is not None and not t.done():
                    t.cancel()
                if t is not None:
                    with suppress(asyncio.CancelledError, Exception):
                        await t
            if self._active_turn is turn:
                self._active_turn = None

    def _emit_error(self, turn: _ActiveTurn, stage: str, error: str) -> None:
        if turn.cancel_event.is_set():
            return
        self._session.metrics.inference_errors += 1
        self._dispatch_json(
            {
                "type": "inference_error",
                "session_id": self._session.session_id,
                "turn_id": turn.turn_id,
                "turn_seq": turn.turn_seq,
                "request_id": turn.request_id,
                "stage": stage,
                "error": error[:400],
                "server_ns": time.perf_counter_ns(),
            }
        )
