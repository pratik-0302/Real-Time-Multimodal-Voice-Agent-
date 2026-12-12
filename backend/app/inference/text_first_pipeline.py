"""Experimental text-first inference coordinator (ASR -> TextLLM + VisualContext -> TTS)."""

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from dataclasses import dataclass
import re
import time
import uuid

from app.inference.asr import (
    ASRError,
    ASRProvider,
    ASRRequest,
    ASRValidationError,
    MoonshineStreamingSession,
)
from app.inference.audio_framing import (
    BinaryAudioFrame,
    estimate_chunk_duration_ms,
    serialize_tts_audio_frame,
)
from app.inference.config import InferenceLimitsConfig
from app.inference.pipeline import (
    QueuedBinaryAudio,
    SentenceClauseChunker,
    get_queue_item_cancellable,
    put_queue_item_cancellable,
)
from app.inference.text_llm import (
    TextLLMError,
    TextLLMProvider,
    TextLLMRateLimitError,
    TextLLMRequest,
    TextLLMTimeoutError,
)
from app.inference.tts import TTSError, TTSProvider, TTSRequest, validate_tts_chunk
from app.inference.transcript_guard import evaluate_transcript_quality
from app.inference.visual_context import VisualContextManager
from app.inference.vlm import VLMProvider
from app.session import CompletedUtterance, SessionState


@dataclass
class _ActiveTextTurn:
    turn_id: str
    turn_seq: int
    request_id: str
    request_uuid: uuid.UUID
    cancel_event: asyncio.Event
    task: asyncio.Task[None] | None = None


_VISUAL_QUERY_KEYWORDS = (
    "see",
    "look",
    "looking",
    "color",
    "colour",
    "wearing",
    "wear",
    "jacket",
    "shirt",
    "hoodie",
    "coat",
    "glasses",
    "hat",
    "finger",
    "fingers",
    "count",
    "counting",
    "how many",
    "holding",
    "hold",
    "hand",
    "hands",
    "camera",
    "show",
    "showing",
    "screen",
    "image",
    "picture",
    "photo",
    "object",
    "behind",
    "background",
    "front",
    "describe",
    "what am i",
    "what do i",
    "what is this",
    "what's this",
    "whats this",
    "what's in",
    "whats in",
)


_VISUAL_QUERY_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(kw) for kw in _VISUAL_QUERY_KEYWORDS) + r")\b",
    re.IGNORECASE,
)


def _is_visual_query(transcript: str) -> bool:
    return bool(_VISUAL_QUERY_RE.search(transcript))


class TextFirstInferenceCoordinator:
    """Experimental per-session coordinator: Audio -> ASR -> TextLLM(cached visual) -> TTS."""

    def __init__(
        self,
        session: SessionState,
        asr_provider: ASRProvider,
        text_llm_provider: TextLLMProvider,
        tts_provider: TTSProvider,
        vlm_provider: VLMProvider,
        dispatch_json: Callable[[dict[str, object]], object],
        enqueue_binary_audio: Callable[[QueuedBinaryAudio, asyncio.Event, float], object],
        purge_turn_audio: Callable[[int], int],
        limits: InferenceLimitsConfig | None = None,
        visual_context: VisualContextManager | None = None,
        text_queue_maxsize: int = 8,
        sync_refresh_if_missing: bool = False,
        turn_wait_timeout_ms: int = 100,
        visual_query_max_wait_ms: int = 3500,
    ) -> None:
        self._session = session
        self._asr = asr_provider
        self._llm = text_llm_provider
        self._tts = tts_provider
        self._vlm = vlm_provider
        self._dispatch_json = dispatch_json
        self._enqueue_binary_audio = enqueue_binary_audio
        self._purge_turn_audio = purge_turn_audio
        self._limits = limits or InferenceLimitsConfig()
        self._visual_context = visual_context or VisualContextManager()
        self._text_queue_maxsize = text_queue_maxsize
        self._sync_refresh_if_missing = sync_refresh_if_missing
        self._turn_wait_timeout_ms = turn_wait_timeout_ms
        self._visual_query_max_wait_ms = visual_query_max_wait_ms

        self._turn_seq_counter = 0
        self._active_turn: _ActiveTextTurn | None = None
        self._dispatch_task: asyncio.Task[None] | None = None
        self._turn_tasks: set[asyncio.Task[None]] = set()
        self._stopped = False
        self._asr_stream_seq = 0
        self._active_asr_stream: MoonshineStreamingSession | None = None
        self._pending_asr_streams: deque[MoonshineStreamingSession] = deque(maxlen=16)
        self._history: list[tuple[str, str]] = []
        self._max_history_messages = 20

    @property
    def active_turn_id(self) -> str | None:
        return self._active_turn.turn_id if self._active_turn is not None else None

    @property
    def visual_context(self) -> VisualContextManager:
        return self._visual_context

    @property
    def conversation_history(self) -> list[tuple[str, str]]:
        return list(self._history)

    def on_video_frame_ingested(self) -> None:
        """Schedule asynchronous scene-change VLM refresh without blocking ingestion."""
        if not self._stopped:
            self._visual_context.schedule_background_refresh(self._session, self._vlm)

    def _cancel_stream_async(self, st: MoonshineStreamingSession | None) -> None:
        if st is None:
            return
        t = asyncio.create_task(st.cancel())
        self._turn_tasks.add(t)
        t.add_done_callback(self._turn_tasks.discard)

    def on_speech_start(self, frames: list[object]) -> None:
        """Start an incremental ASR stream during SpeechState.SPEECH_START."""
        if self._stopped or not hasattr(self._asr, "create_streaming_session"):
            return
        if self._active_asr_stream is not None:
            self._cancel_stream_async(self._active_asr_stream)
            self._active_asr_stream = None
        self._asr_stream_seq += 1
        stream_id = f"asr_{self._asr_stream_seq}"
        sid = self._session.session_id

        def _on_partial(txt: str, seq: int, srv_ns: int) -> None:
            if not self._stopped:
                self._dispatch_json(
                    {
                        "type": "asr_partial",
                        "session_id": sid,
                        "stream_id": stream_id,
                        "text": txt,
                        "seq": seq,
                        "is_final": False,
                        "server_ns": srv_ns,
                    }
                )

        st: MoonshineStreamingSession = self._asr.create_streaming_session(  # type: ignore[attr-defined]
            session_id=sid,
            stream_id=stream_id,
            on_partial=_on_partial,
        )
        st.start()
        self._active_asr_stream = st
        self.on_speech_frames(frames)

    def on_speech_frames(self, frames: list[object]) -> None:
        """Feed incremental audio frames into the active Moonshine stream."""
        st = self._active_asr_stream
        if st is None or self._stopped:
            return
        try:
            for f in frames:
                samples = getattr(f, "samples_float32", None)
                if samples is not None:
                    st.push_pcm_float32(samples)
        except ASRValidationError:
            self._active_asr_stream = None
            self._cancel_stream_async(st)

    def on_speech_rejected(self) -> None:
        """Discard active incremental ASR stream on short-utterance rejection."""
        st = self._active_asr_stream
        self._active_asr_stream = None
        self._cancel_stream_async(st)

    def on_audio_discontinuity(self) -> None:
        """Discard active incremental ASR stream on stream discontinuity."""
        self.on_speech_rejected()

    def on_speech_end(self, frames: list[object]) -> None:
        """Push final frames and mark end-of-speech on the incremental ASR stream."""
        st = self._active_asr_stream
        if st is None:
            return
        self.on_speech_frames(frames)
        if self._active_asr_stream is not None:
            st.mark_end_of_speech()
            self._pending_asr_streams.append(st)
            self._active_asr_stream = None

    def start(self) -> None:
        if self._dispatch_task is None and not self._stopped:
            self._dispatch_task = asyncio.create_task(self._dispatch_loop())
            self.on_video_frame_ingested()

    async def stop(self) -> None:
        self._stopped = True
        if self._dispatch_task is not None and not self._dispatch_task.done():
            self._dispatch_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._dispatch_task
        self._dispatch_task = None

        self.cancel_active_turn(reason="session_shutdown")
        if self._active_asr_stream is not None:
            with suppress(Exception):
                await self._active_asr_stream.cancel()
            self._active_asr_stream = None
        while self._pending_asr_streams:
            st = self._pending_asr_streams.popleft()
            with suppress(Exception):
                await st.cancel()
        for task in list(self._turn_tasks):
            if not task.done():
                task.cancel()
        for task in list(self._turn_tasks):
            with suppress(asyncio.CancelledError, Exception):
                await task
        self._turn_tasks.clear()
        self._history.clear()
        await self._visual_context.stop()
        for obj in (self._asr, self._llm, self._vlm):
            aclose = getattr(obj, "aclose", None)
            if callable(aclose):
                with suppress(Exception):
                    await aclose()

    def set_camera_enabled(self, enabled: bool) -> None:
        """Enable or disable visual context & clear buffered frames when camera turns off."""
        self._session.camera_enabled = enabled
        self._visual_context.set_refresh_enabled(enabled)
        if not enabled:
            self._session.video_buffer.clear()
            self._session.metrics.video_frames_retained = 0
            self._session.metrics.video_buffer_memory_bytes = 0

    def cancel_active_turn(self, reason: str = "user_interruption") -> bool:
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
        if self._active_turn is not None:
            self.cancel_active_turn(reason="superseded_by_new_utterance")

        dispatch_wait_ns = max(0, time.perf_counter_ns() - utterance.completed_at_ns)
        self._session.metrics.utterance_dispatch_wait_ns.append(dispatch_wait_ns)

        self._turn_seq_counter += 1
        turn_seq = self._turn_seq_counter
        turn_id = self._session.playback.start_turn()
        request_uuid = uuid.uuid4()
        request_id = str(request_uuid)
        turn = _ActiveTextTurn(
            turn_id=turn_id,
            turn_seq=turn_seq,
            request_id=request_id,
            request_uuid=request_uuid,
            cancel_event=asyncio.Event(),
        )
        self._active_turn = turn
        self._session.metrics.inference_turns_started += 1
        task = asyncio.create_task(self._run_turn(turn, utterance))
        turn.task = task
        self._turn_tasks.add(task)
        task.add_done_callback(self._turn_tasks.discard)
        return turn_id

    async def _run_turn(self, turn: _ActiveTextTurn, utterance: CompletedUtterance) -> None:
        sid = self._session.session_id
        turn_start_ns = time.perf_counter_ns()
        llm_task: asyncio.Task[None] | None = None
        tts_task: asyncio.Task[None] | None = None

        try:
            pcm_audio = b"".join(pkt.pcm_bytes for pkt in utterance.frames)
            if turn.cancel_event.is_set():
                return

            correlation_id = f"{sid}:{turn.turn_id}:{turn.request_id}"
            cache_lookup_start_ns = time.perf_counter_ns()
            start_decision = self._visual_context.evaluate_visual_freshness(
                reference_timestamp_us=utterance.end_timestamp_us
            )
            visual_cache_lookup_ms = (time.perf_counter_ns() - cache_lookup_start_ns) / 1e6
            visual_context_available_at_turn_start = start_decision.available
            visual_context_fresh_at_turn_start = start_decision.is_fresh
            visual_context_age_at_turn_start_ms = start_decision.age_ms
            visual_refresh_in_flight_at_turn_start = self._visual_context.has_in_flight_refresh
            visual_context_source = "cached" if start_decision.is_fresh else "none"
            visual_on_demand_refresh_ms = 0.0

            ctx_entry = start_decision.entry
            is_fresh = start_decision.is_fresh
            age_ms = start_decision.age_ms
            visual_wait_ms = 0.0

            if not is_fresh:
                ctx_entry, is_fresh, age_ms, visual_wait_ms = (
                    await self._visual_context.get_or_wait_context(
                        self._session,
                        reference_timestamp_us=utterance.end_timestamp_us,
                        wait_timeout_ms=self._turn_wait_timeout_ms,
                        cancel_event=turn.cancel_event,
                    )
                )
                if is_fresh:
                    visual_context_source = "inflight_refresh"
            if ctx_entry is None and self._sync_refresh_if_missing:
                od_start_ns = time.perf_counter_ns()
                ctx_entry = await self._visual_context.refresh_now(
                    self._session,
                    self._vlm,
                    end_timestamp_us=utterance.end_timestamp_us,
                    cancel_event=turn.cancel_event,
                    trigger="missing_context",
                )
                visual_on_demand_refresh_ms += (time.perf_counter_ns() - od_start_ns) / 1e6
                post_decision = self._visual_context.evaluate_visual_freshness(
                    reference_timestamp_us=utterance.end_timestamp_us
                )
                ctx_entry = post_decision.entry
                is_fresh = post_decision.is_fresh
                age_ms = post_decision.age_ms
                if is_fresh:
                    visual_context_source = "on_demand_refresh"

            self._dispatch_json(
                {
                    "type": "inference_started",
                    "session_id": sid,
                    "turn_id": turn.turn_id,
                    "turn_seq": turn.turn_seq,
                    "request_id": turn.request_id,
                    "correlation_id": correlation_id,
                    "utterance_id": utterance.utterance_id,
                    "last_voiced_timestamp_us": utterance.end_timestamp_us,
                    "pipeline_mode": "text_first",
                    "visual_context_fresh": is_fresh,
                    "visual_context_source": visual_context_source,
                    "visual_context_age_ms": round(age_ms, 2) if age_ms is not None else None,
                    "visual_turn_wait_ms": round(visual_wait_ms, 2),
                    "server_ns": time.perf_counter_ns(),
                }
            )

            # 1. Finalize incremental ASR stream if active, else run batch/streaming ASR on utterance
            incr_stream = self._pending_asr_streams.popleft() if self._pending_asr_streams else None
            asr_start_ns = time.perf_counter_ns()
            asr_first_partial_ns: int | None = None
            transcript = ""
            asr_finalization_ms: float = 0.0
            if incr_stream is not None:
                if turn.cancel_event.is_set():
                    await incr_stream.cancel()
                    return
                res = await incr_stream.finish()
                if turn.cancel_event.is_set():
                    return
                transcript = res.text
                asr_first_partial_ns = res.first_partial_ns
                asr_end_ns = res.finalization_end_ns
                asr_finalization_ms = res.post_utterance_finalization_ms
                self._dispatch_json(
                    {
                        "type": "asr_final",
                        "session_id": sid,
                        "turn_id": turn.turn_id,
                        "turn_seq": turn.turn_seq,
                        "text": transcript,
                        "is_final": True,
                        "post_utterance_finalization_ms": asr_finalization_ms,
                        "partials_count": res.partials_count,
                        "server_ns": asr_end_ns,
                    }
                )
            else:
                asr_req = ASRRequest(
                    session_id=sid,
                    turn_id=turn.turn_id,
                    request_id=turn.request_id,
                    pcm_audio=pcm_audio,
                    sample_rate=utterance.sample_rate,
                    channels=1,
                    cancel_event=turn.cancel_event,
                )
                async for asr_ev in self._asr.transcribe_stream(asr_req):
                    if turn.cancel_event.is_set():
                        return
                    if asr_first_partial_ns is None and asr_ev.text:
                        asr_first_partial_ns = time.perf_counter_ns()
                    if asr_ev.is_final:
                        transcript = asr_ev.text
                asr_end_ns = time.perf_counter_ns()
                asr_finalization_ms = round((asr_end_ns - asr_start_ns) / 1e6, 2)
            if turn.cancel_event.is_set():
                return
            transcript_quality = evaluate_transcript_quality(
                transcript, incomplete=utterance.incomplete
            )
            if not transcript_quality.accepted and transcript_quality.clarification_prompt is None:
                self._session.playback.on_playback_ended(turn.turn_id)
                self._session.metrics.inference_turns_completed += 1
                return
            transcript = transcript_quality.normalized_transcript

            if (
                self._session.camera_enabled
                and not is_fresh
                and self._visual_query_max_wait_ms > 0
                and _is_visual_query(transcript)
                and self._session.video_buffer.retained_entries()
            ):
                remaining_wait_ms = self._visual_query_max_wait_ms
                if self._visual_context.has_in_flight_refresh:
                    ctx_entry, is_fresh, age_ms, extra_wait_ms = (
                        await self._visual_context.get_or_wait_context(
                            self._session,
                            reference_timestamp_us=utterance.end_timestamp_us,
                            wait_timeout_ms=remaining_wait_ms,
                            cancel_event=turn.cancel_event,
                        )
                    )
                    visual_wait_ms += extra_wait_ms
                    remaining_wait_ms = max(0, remaining_wait_ms - int(round(extra_wait_ms)))
                    if is_fresh:
                        visual_context_source = "inflight_refresh"
                if not is_fresh and remaining_wait_ms > 0 and not turn.cancel_event.is_set():
                    od_start_ns = time.perf_counter_ns()
                    with suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(
                            self._visual_context.refresh_now(
                                self._session,
                                self._vlm,
                                end_timestamp_us=utterance.end_timestamp_us,
                                cancel_event=turn.cancel_event,
                                trigger="on_demand_refresh",
                            ),
                            timeout=remaining_wait_ms / 1000.0,
                        )
                    visual_on_demand_refresh_ms += (time.perf_counter_ns() - od_start_ns) / 1e6
                    post_decision = self._visual_context.evaluate_visual_freshness(
                        reference_timestamp_us=utterance.end_timestamp_us
                    )
                    ctx_entry = post_decision.entry
                    is_fresh = post_decision.is_fresh
                    age_ms = post_decision.age_ms
                    if is_fresh:
                        visual_context_source = "on_demand_refresh"

            # 2. Stream TextLLM -> SentenceClauseChunker -> Piper TTS -> Binary Audio Queue
            text_queue: asyncio.Queue[str | None] = asyncio.Queue(
                maxsize=self._text_queue_maxsize
            )
            tts_done_event = asyncio.Event()
            chunker = SentenceClauseChunker()
            stage_ts: dict[str, int | float] = {
                "asr_first_partial_ms": round(
                    max(0, asr_first_partial_ns - asr_start_ns) / 1e6, 2
                )
                if asr_first_partial_ns is not None
                else 0,
                "asr_final_ms": asr_finalization_ms,
                "asr_finalization_ms": asr_finalization_ms,
                "asr_incremental": 1 if incr_stream is not None else 0,
            }

            async def _put_text_item(item: str | None) -> bool:
                return await put_queue_item_cancellable(
                    text_queue,
                    item,
                    turn.cancel_event,
                    exit_event=tts_done_event,
                )

            turn_history = tuple(self._history)
            final_assistant_text = ""

            # Authoritative freshness evaluation at the exact moment of LLM dispatch
            prompt_start_ns = time.perf_counter_ns()
            llm_ref_ts_us = utterance.end_timestamp_us + max(
                0, (prompt_start_ns - turn_start_ns) // 1000
            )
            if self._session.camera_enabled:
                llm_decision = self._visual_context.evaluate_visual_freshness(
                    reference_timestamp_us=llm_ref_ts_us
                )
                visual_context_fresh_at_llm_dispatch = llm_decision.is_fresh
                visual_context_injected_into_llm = bool(
                    llm_decision.is_fresh and llm_decision.entry is not None
                )
            else:
                llm_decision = self._visual_context.evaluate_visual_freshness(
                    reference_timestamp_us=llm_ref_ts_us
                )
                visual_context_fresh_at_llm_dispatch = False
                visual_context_injected_into_llm = False
            if not visual_context_injected_into_llm:
                visual_context_source = "none"
            visual_context_generation = llm_decision.generation
            visual_context_received_after_wait = bool(
                (not visual_context_fresh_at_turn_start)
                and visual_context_injected_into_llm
            )
            is_fresh = visual_context_fresh_at_llm_dispatch
            age_ms = llm_decision.age_ms
            ctx_entry = llm_decision.entry
            self._session.metrics.record_visual_turn_outcome(
                is_fresh=llm_decision.is_fresh,
                has_entry=llm_decision.available,
                age_ms=llm_decision.age_ms,
                wait_ms=visual_wait_ms,
                injected=visual_context_injected_into_llm,
            )

            llm_req_snapshot = TextLLMRequest(
                session_id=sid,
                turn_id=turn.turn_id,
                request_id=turn.request_id,
                transcript=transcript,
                visual_context_text=(
                    llm_decision.entry.description
                    if visual_context_injected_into_llm and llm_decision.entry is not None
                    else None
                ),
                visual_context_is_fresh=visual_context_injected_into_llm,
                visual_context_age_ms=(
                    llm_decision.age_ms if visual_context_injected_into_llm else None
                ),
                history=turn_history,
                cancel_event=turn.cancel_event,
            )
            prompt_build_ms = (time.perf_counter_ns() - prompt_start_ns) / 1e6

            async def _llm_producer() -> None:
                nonlocal final_assistant_text
                llm_start_ns = time.perf_counter_ns()
                stage_ts["llm_start_ns"] = llm_start_ns
                first_tok = False
                first_sent = False
                parts: list[str] = []
                llm_req = llm_req_snapshot

                async def _emit_direct_reply(msg: str, finish_reason: str) -> None:
                    nonlocal final_assistant_text
                    parts.append(msg)
                    self._dispatch_json(
                        {
                            "type": "vlm_text_delta",
                            "session_id": sid,
                            "turn_id": turn.turn_id,
                            "turn_seq": turn.turn_seq,
                            "request_id": turn.request_id,
                            "delta": msg,
                            "seq": 0,
                            "server_ns": time.perf_counter_ns(),
                        }
                    )
                    if not await _put_text_item(msg):
                        return
                    final_assistant_text = msg
                    self._dispatch_json(
                        {
                            "type": "vlm_completed",
                            "session_id": sid,
                            "turn_id": turn.turn_id,
                            "turn_seq": turn.turn_seq,
                            "request_id": turn.request_id,
                            "text": msg,
                            "finish_reason": finish_reason,
                            "server_ns": time.perf_counter_ns(),
                        }
                    )

                try:
                    if not transcript_quality.accepted and transcript_quality.clarification_prompt:
                        await _emit_direct_reply(
                            transcript_quality.clarification_prompt,
                            f"UNCLEAR_TRANSCRIPT:{transcript_quality.reason}",
                        )
                        return

                    if (
                        self._session.camera_enabled
                        and _is_visual_query(transcript)
                        and not visual_context_injected_into_llm
                        and self._visual_context.last_failure_category in ("rate_limit", "overload", "auth_error")
                    ):
                        cat = self._visual_context.last_failure_category
                        if cat == "overload":
                            await _emit_direct_reply(
                                "My visual service is temporarily overloaded. "
                                "Please try again in a moment.",
                                "OVERLOAD_VISUAL",
                            )
                        elif cat == "auth_error":
                            await _emit_direct_reply(
                                "My visual API credentials were rejected. "
                                "Please check your API key.",
                                "AUTH_ERROR_VISUAL",
                            )
                        else:
                            await _emit_direct_reply(
                                "My visual API limit has been exhausted. "
                                "Please wait or check your API quota.",
                                "RATE_LIMIT_VISUAL",
                            )
                        return

                    async for ch in self._llm.stream_response(llm_req):
                        if turn.cancel_event.is_set():
                            return
                        if ch.is_final and ch.timings_ms:
                            stage_ts["llm_headers_ms"] = ch.timings_ms.get("headers_ms", 0.0)
                            stage_ts["llm_first_byte_ms"] = ch.timings_ms.get("first_byte_ms", 0.0)
                            stage_ts["llm_inter_token_max_ms"] = ch.timings_ms.get("inter_token_max_ms", 0.0)
                        if ch.delta:
                            if not first_tok:
                                first_tok = True
                                now_ns = time.perf_counter_ns()
                                stage_ts["llm_first_token_ns"] = now_ns
                                self._session.metrics.vlm_ttft_ns.append(now_ns - llm_start_ns)
                            parts.append(ch.delta)
                            self._dispatch_json(
                                {
                                    "type": "vlm_text_delta",
                                    "session_id": sid,
                                    "turn_id": turn.turn_id,
                                    "turn_seq": turn.turn_seq,
                                    "request_id": turn.request_id,
                                    "delta": ch.delta,
                                    "seq": ch.seq,
                                    "server_ns": ch.server_ns,
                                }
                            )
                            for seg in chunker.push(ch.delta):
                                if not first_sent:
                                    first_sent = True
                                    now_ns = time.perf_counter_ns()
                                    stage_ts["first_sentence_ns"] = now_ns
                                    self._session.metrics.vlm_first_sentence_ns.append(
                                        now_ns - llm_start_ns
                                    )
                                if not await _put_text_item(seg):
                                    return
                    if turn.cancel_event.is_set():
                        return
                    rem = chunker.flush()
                    if rem:
                        if not first_sent:
                            first_sent = True
                            now_ns = time.perf_counter_ns()
                            stage_ts["first_sentence_ns"] = now_ns
                            self._session.metrics.vlm_first_sentence_ns.append(
                                now_ns - llm_start_ns
                            )
                        if not await _put_text_item(rem):
                            return
                    self._session.metrics.vlm_total_ns.append(time.perf_counter_ns() - llm_start_ns)
                    stage_ts["llm_completed_ns"] = time.perf_counter_ns()
                    final_assistant_text = "".join(parts).strip()
                    self._dispatch_json(
                        {
                            "type": "vlm_completed",
                            "session_id": sid,
                            "turn_id": turn.turn_id,
                            "turn_seq": turn.turn_seq,
                            "request_id": turn.request_id,
                            "text": "".join(parts),
                            "finish_reason": "STOP",
                            "server_ns": time.perf_counter_ns(),
                        }
                    )
                finally:
                    await _put_text_item(None)

            async def _text_iter() -> AsyncIterator[str]:
                first_seg = False
                while not turn.cancel_event.is_set():
                    ok, seg = await get_queue_item_cancellable(text_queue, turn.cancel_event)
                    if not ok:
                        return
                    text_queue.task_done()
                    if seg is None:
                        return
                    if not first_seg:
                        first_seg = True
                        stage_ts["tts_request_start_ns"] = time.perf_counter_ns()
                    yield seg

            async def _tts_consumer() -> None:
                tts_start_ns = time.perf_counter_ns()
                tts_started = False
                first_enqueued = False
                expected_seq = 0
                total_chunks = 0
                tts_req = TTSRequest(
                    session_id=sid,
                    turn_id=turn.turn_id,
                    request_id=turn.request_id,
                    text_stream=_text_iter(),
                    cancel_event=turn.cancel_event,
                )
                try:
                    async for chunk in self._tts.stream_audio(tts_req):
                        if turn.cancel_event.is_set() or not self._session.playback.is_turn_valid(
                            turn.turn_id
                        ):
                            return
                        validate_tts_chunk(
                            chunk,
                            expected_seq=expected_seq,
                            max_payload_bytes=self._limits.max_tts_binary_payload_bytes,
                        )
                        expected_seq += 1
                        if not tts_started:
                            tts_started = True
                            now_ns = time.perf_counter_ns()
                            stage_ts["tts_first_chunk_ns"] = now_ns
                            self._session.metrics.tts_ttfb_ns.append(now_ns - tts_start_ns)
                            if "tts_request_start_ns" in stage_ts:
                                self._session.metrics.tts_synthesis_ttfb_ns.append(
                                    max(0, now_ns - stage_ts["tts_request_start_ns"])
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
                            frame, max_payload_bytes=self._limits.max_tts_binary_payload_bytes
                        )
                        dur_ms = (
                            0.0
                            if chunk.is_final
                            else estimate_chunk_duration_ms(
                                len(chunk.audio), chunk.sample_rate, chunk.channels, chunk.encoding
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
                        if not first_enqueued and not chunk.is_final:
                            first_enqueued = True
                            enq_ns = time.perf_counter_ns()
                            stage_ts["first_enqueue_ns"] = enq_ns
                            self._session.metrics.pipeline_first_audio_enqueue_ns.append(
                                enq_ns - turn_start_ns
                            )
                            redacted_sid = f"{sid[:10]}..." if len(sid) > 10 else sid
                            self._session.metrics.turn_stage_traces.append(
                                {
                                    "session_redacted": redacted_sid,
                                    "correlation_id": correlation_id,
                                    "turn_id": turn.turn_id,
                                    "pipeline_mode": "text_first",
                                    "asr_first_partial_ms": stage_ts["asr_first_partial_ms"],
                                    "asr_final_ms": stage_ts["asr_final_ms"],
                                    "asr_finalization_ms": stage_ts["asr_finalization_ms"],
                                    "visual_cache_lookup_ms": round(visual_cache_lookup_ms, 3),
                                    "visual_turn_wait_ms": round(visual_wait_ms, 3),
                                    "visual_on_demand_refresh_ms": round(
                                        visual_on_demand_refresh_ms, 3
                                    ),
                                    "prompt_build_ms": round(prompt_build_ms, 3),
                                    "groq_headers_ms": stage_ts.get("llm_headers_ms"),
                                    "groq_ttft_ms": round(
                                        (
                                            stage_ts.get("llm_first_token_ns", enq_ns)
                                            - stage_ts.get("llm_start_ns", enq_ns)
                                        )
                                        / 1e6,
                                        3,
                                    ),
                                    "groq_first_delta_ms": stage_ts.get("llm_first_byte_ms"),
                                    "llm_ttft_ms": round(
                                        (
                                            stage_ts.get("llm_first_token_ns", enq_ns)
                                            - stage_ts.get("llm_start_ns", enq_ns)
                                        )
                                        / 1e6,
                                        3,
                                    ),
                                    "tts_ttfb_ms": round(
                                        (
                                            stage_ts.get("tts_first_chunk_ns", enq_ns)
                                            - stage_ts.get("tts_request_start_ns", enq_ns)
                                        )
                                        / 1e6,
                                        3,
                                    )
                                    if "tts_request_start_ns" in stage_ts
                                    else None,
                                    "first_audio_enqueue_ms": round(
                                        (enq_ns - turn_start_ns) / 1e6, 3
                                    ),
                                    "first_enqueue_ms": round((enq_ns - turn_start_ns) / 1e6, 3),
                                    "end_to_end_ttfab_ms": None,
                                    "visual_context_fresh": visual_context_fresh_at_llm_dispatch,
                                    "visual_context_available_at_turn_start": visual_context_available_at_turn_start,
                                    "visual_context_fresh_at_turn_start": visual_context_fresh_at_turn_start,
                                    "visual_context_age_at_turn_start_ms": round(
                                        visual_context_age_at_turn_start_ms, 2
                                    )
                                    if visual_context_age_at_turn_start_ms is not None
                                    else None,
                                    "visual_refresh_in_flight_at_turn_start": visual_refresh_in_flight_at_turn_start,
                                    "visual_context_received_after_wait": visual_context_received_after_wait,
                                    "visual_context_injected_into_llm": visual_context_injected_into_llm,
                                    "visual_context_fresh_at_llm_dispatch": visual_context_fresh_at_llm_dispatch,
                                    "visual_context_source": visual_context_source,
                                    "visual_context_generation": visual_context_generation,
                                }
                            )
                        if not chunk.is_final:
                            total_chunks += 1
                finally:
                    tts_done_event.set()

                if not turn.cancel_event.is_set():
                    llm_start = stage_ts.get("llm_start_ns")
                    llm_ft = stage_ts.get("llm_first_token_ns")
                    llm_fs = stage_ts.get("first_sentence_ns")
                    llm_end = stage_ts.get("llm_completed_ns")
                    tts_req_s = stage_ts.get("tts_request_start_ns")
                    tts_fc = stage_ts.get("tts_first_chunk_ns")
                    stage_timings_ms = {
                        "asr_first_partial_ms": stage_ts.get("asr_first_partial_ms"),
                        "asr_final_ms": stage_ts.get("asr_final_ms"),
                        "asr_finalization_ms": stage_ts.get("asr_finalization_ms"),
                        "asr_incremental": bool(stage_ts.get("asr_incremental")),
                        "visual_cache_lookup_ms": round(visual_cache_lookup_ms, 2),
                        "visual_turn_wait_ms": round(visual_wait_ms, 2),
                        "visual_on_demand_refresh_ms": round(visual_on_demand_refresh_ms, 2),
                        "prompt_build_ms": round(prompt_build_ms, 2),
                        "llm_ttft_ms": round((llm_ft - llm_start) / 1e6, 2) if (llm_start and llm_ft) else None,
                        "groq_ttft_ms": round((llm_ft - llm_start) / 1e6, 2) if (llm_start and llm_ft) else None,
                        "groq_headers_ms": stage_ts.get("llm_headers_ms"),
                        "groq_first_delta_ms": stage_ts.get("llm_first_byte_ms"),
                        "llm_headers_ms": stage_ts.get("llm_headers_ms"),
                        "llm_first_byte_ms": stage_ts.get("llm_first_byte_ms"),
                        "llm_inter_token_max_ms": stage_ts.get("llm_inter_token_max_ms"),
                        "llm_first_sentence_ms": round((llm_fs - llm_start) / 1e6, 2) if (llm_start and llm_fs) else None,
                        "llm_total_ms": round((llm_end - llm_start) / 1e6, 2) if (llm_start and llm_end) else None,
                        "tts_ttfb_ms": round((tts_fc - tts_req_s) / 1e6, 2) if (tts_req_s and tts_fc) else None,
                        "tts_synthesis_ttfb_ms": round((tts_fc - tts_req_s) / 1e6, 2) if (tts_req_s and tts_fc) else None,
                        "first_audio_enqueue_ms": round((stage_ts["first_enqueue_ns"] - turn_start_ns) / 1e6, 2) if "first_enqueue_ns" in stage_ts else None,
                        "backend_first_enqueue_ms": round((stage_ts["first_enqueue_ns"] - turn_start_ns) / 1e6, 2) if "first_enqueue_ns" in stage_ts else None,
                        "visual_context_source": visual_context_source,
                        "visual_context_injected_into_llm": visual_context_injected_into_llm,
                        "visual_context_fresh_at_llm_dispatch": visual_context_fresh_at_llm_dispatch,
                    }
                    self._dispatch_json(
                        {
                            "type": "tts_completed",
                            "session_id": sid,
                            "turn_id": turn.turn_id,
                            "turn_seq": turn.turn_seq,
                            "request_id": turn.request_id,
                            "total_chunks": total_chunks,
                            "stage_timings_ms": stage_timings_ms,
                            "server_ns": time.perf_counter_ns(),
                        }
                    )

            llm_task = asyncio.create_task(_llm_producer())
            tts_task = asyncio.create_task(_tts_consumer())
            done, pending = await asyncio.wait(
                {llm_task, tts_task}, return_when=asyncio.FIRST_EXCEPTION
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
                if transcript.strip() and final_assistant_text:
                    self._history.append(("user", transcript.strip()))
                    self._history.append(("assistant", final_assistant_text))
                    if len(self._history) > self._max_history_messages:
                        self._history = self._history[-self._max_history_messages :]
        except asyncio.CancelledError:
            raise
        except TextLLMRateLimitError as exc:
            self._emit_error(
                turn,
                "TextLLMRateLimitError",
                str(exc),
                error_code="rate_limit",
                recoverable=True,
                retry_after_s=exc.retry_after_s,
            )
        except TextLLMTimeoutError as exc:
            self._emit_error(
                turn,
                "TextLLMTimeoutError",
                str(exc),
                error_code="timeout",
                recoverable=True,
            )
        except (ASRError, TextLLMError, TTSError) as exc:
            self._emit_error(turn, type(exc).__name__, str(exc))
        except Exception as exc:
            self._emit_error(turn, "pipeline", f"{type(exc).__name__}: {exc}")
        finally:
            utterance.frames.clear()
            for t in (llm_task, tts_task):
                if t is not None and not t.done():
                    t.cancel()
                if t is not None:
                    with suppress(asyncio.CancelledError, Exception):
                        await t
            if self._active_turn is turn:
                self._active_turn = None

    def _emit_error(
        self,
        turn: _ActiveTextTurn,
        stage: str,
        error: str,
        *,
        error_code: str = "inference_error",
        recoverable: bool = False,
        retry_after_s: float | None = None,
    ) -> None:
        if turn.cancel_event.is_set():
            return
        self._session.metrics.inference_errors += 1
        payload: dict[str, object] = {
            "type": "inference_error",
            "session_id": self._session.session_id,
            "turn_id": turn.turn_id,
            "turn_seq": turn.turn_seq,
            "request_id": turn.request_id,
            "stage": stage,
            "error_code": error_code,
            "recoverable": recoverable,
            "error": error[:400],
            "server_ns": time.perf_counter_ns(),
        }
        if retry_after_s is not None:
            payload["retry_after_s"] = round(retry_after_s, 2)
        self._dispatch_json(payload)
