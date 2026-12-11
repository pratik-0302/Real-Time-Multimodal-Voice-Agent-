"""FastAPI application for Phase 1 session management and audio/video streaming."""

import asyncio
from contextlib import suppress
import json
import logging
import os
import time
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect

from app.audio.diagnostics import VADFrameDiagnostics
from app.audio.packet_parser import AudioPacketError, parse_audio_packet
from app.audio.state_machine import SpeechState
from app.inference.config import InferenceConfig
from app.inference.pipeline import QueuedBinaryAudio, SessionInferenceCoordinator
from app.inference.tts import ElevenLabsTTSProvider, MockTTSProvider, TTSProvider
from app.inference.vlm import GeminiVLMProvider, MockVLMProvider, VLMProvider
from app.session import (
    AudioQueueItem,
    SessionManager,
    SessionState,
    UtteranceQueueFullError,
    VADMode,
)
from app.video.frame_buffer import VideoPacketError, parse_video_packet

logger = logging.getLogger(__name__)

OUTGOING_CRITICAL_QUEUE_MAXSIZE = 64
OUTGOING_NORMAL_QUEUE_MAXSIZE = 128
CRITICAL_EVENT_TYPES = frozenset(
    {
        "barge_in",
        "stop_playback",
        "audio_overflow",
        "utterance_overflow",
        "session_error",
        "inference_cancelled",
        "inference_error",
    }
)


class CriticalEventQueueFullError(RuntimeError):
    """Raised when the critical outgoing WebSocket event lane is saturated."""


class OutgoingEventQueue:
    """3-lane bounded WebSocket queue: critical JSON > normal JSON > binary TTS audio."""

    def __init__(
        self,
        critical_maxsize: int = OUTGOING_CRITICAL_QUEUE_MAXSIZE,
        normal_maxsize: int = OUTGOING_NORMAL_QUEUE_MAXSIZE,
        binary_audio_max_chunks: int = 64,
        binary_audio_max_bytes: int = 512 * 1024,
        binary_audio_max_duration_ms: float = 8000.0,
    ) -> None:
        from collections import deque

        self.critical: asyncio.Queue[dict[str, object]] = asyncio.Queue(
            maxsize=critical_maxsize
        )
        self.normal: asyncio.Queue[dict[str, object]] = asyncio.Queue(
            maxsize=normal_maxsize
        )
        self.binary_audio: deque[QueuedBinaryAudio] = deque()
        self.binary_audio_max_chunks = binary_audio_max_chunks
        self.binary_audio_max_bytes = binary_audio_max_bytes
        self.binary_audio_max_duration_ms = binary_audio_max_duration_ms
        self._binary_bytes = 0
        self._binary_duration_ms = 0.0
        self._ready = asyncio.Event()
        self._binary_space_cond = asyncio.Condition()

    def total_qsize(self) -> int:
        return self.critical.qsize() + self.normal.qsize() + len(self.binary_audio)

    def _binary_has_space(self, item: QueuedBinaryAudio) -> bool:
        if len(self.binary_audio) >= self.binary_audio_max_chunks:
            return False
        if (self._binary_bytes + len(item.raw_bytes)) > self.binary_audio_max_bytes:
            return False
        if (self._binary_duration_ms + item.duration_ms) > self.binary_audio_max_duration_ms:
            return False
        return True

    def _sync_binary_metrics(self, session: SessionState) -> None:
        session.metrics.binary_audio_queue_depth = len(self.binary_audio)
        session.metrics.binary_audio_queue_bytes = self._binary_bytes
        session.metrics.outgoing_ws_queue_depth = self.total_qsize()

    async def put_binary_audio(
        self,
        item: QueuedBinaryAudio,
        session: SessionState,
        cancel_event: asyncio.Event | None = None,
        timeout_s: float = 0.5,
    ) -> bool:
        """Enqueue a binary TTS audio chunk with FIFO backpressure; never evict chunks."""
        deadline = time.monotonic() + timeout_s
        waited = False
        async with self._binary_space_cond:
            while not self._binary_has_space(item):
                if cancel_event is not None and cancel_event.is_set():
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    session.metrics.binary_audio_saturation_cancellations += 1
                    return False
                if not waited:
                    waited = True
                    session.metrics.binary_audio_backpressure_waits += 1
                wait_coro = self._binary_space_cond.wait()
                if cancel_event is None:
                    try:
                        await asyncio.wait_for(wait_coro, timeout=remaining)
                    except asyncio.TimeoutError:
                        if not self._binary_has_space(item):
                            session.metrics.binary_audio_saturation_cancellations += 1
                            return False
                else:
                    wait_task = asyncio.create_task(wait_coro)
                    cancel_task = asyncio.create_task(cancel_event.wait())
                    done, pending = await asyncio.wait(
                        {wait_task, cancel_task},
                        timeout=remaining,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for p in pending:
                        p.cancel()
                        with suppress(asyncio.CancelledError, Exception):
                            await p
                    if not done:
                        if not self._binary_has_space(item):
                            session.metrics.binary_audio_saturation_cancellations += 1
                            return False
                    elif cancel_task in done:
                        return False

            if cancel_event is not None and cancel_event.is_set():
                return False
            self.binary_audio.append(item)
            self._binary_bytes += len(item.raw_bytes)
            self._binary_duration_ms += item.duration_ms
            self._sync_binary_metrics(session)
            self._ready.set()
            return True

    async def purge_turn_audio(self, turn_seq: int, session: SessionState | None = None) -> int:
        """Remove all queued binary audio chunks belonging to a cancelled turn."""
        removed = 0
        async with self._binary_space_cond:
            if self.binary_audio:
                from collections import deque

                kept: deque[QueuedBinaryAudio] = deque()
                new_bytes = 0
                new_dur = 0.0
                for entry in self.binary_audio:
                    if entry.turn_seq == turn_seq:
                        removed += 1
                    else:
                        kept.append(entry)
                        new_bytes += len(entry.raw_bytes)
                        new_dur += entry.duration_ms
                self.binary_audio = kept
                self._binary_bytes = new_bytes
                self._binary_duration_ms = new_dur
                if session is not None:
                    self._sync_binary_metrics(session)
            self._binary_space_cond.notify_all()
        return removed

    def purge_turn_audio_nowait(
        self, turn_seq: int, session: SessionState | None = None
    ) -> int:
        """Synchronous purge helper for immediate cancellation paths."""
        removed = 0
        if self.binary_audio:
            from collections import deque

            kept: deque[QueuedBinaryAudio] = deque()
            new_bytes = 0
            new_dur = 0.0
            for entry in self.binary_audio:
                if entry.turn_seq == turn_seq:
                    removed += 1
                else:
                    kept.append(entry)
                    new_bytes += len(entry.raw_bytes)
                    new_dur += entry.duration_ms
            self.binary_audio = kept
            self._binary_bytes = new_bytes
            self._binary_duration_ms = new_dur
            if session is not None:
                self._sync_binary_metrics(session)
        return removed

    def put_nowait(
        self, payload: dict[str, object], session: SessionState
    ) -> bool:
        event_type = str(payload.get("type", ""))
        if event_type in CRITICAL_EVENT_TYPES:
            try:
                self.critical.put_nowait(payload)
            except asyncio.QueueFull as exc:
                # Never silently evict an existing critical event; fail explicitly.
                session.metrics.critical_event_overflow_count += 1
                session.metrics.outgoing_ws_queue_depth = self.total_qsize()
                logger.error(
                    "Critical outgoing WS queue full for session %s (event=%s)",
                    session.session_id,
                    event_type,
                )
                raise CriticalEventQueueFullError(
                    f"Critical outgoing queue full (maxsize={self.critical.maxsize}) "
                    f"for session {session.session_id} (event={event_type})"
                ) from exc
            session.metrics.outgoing_ws_queue_depth = self.total_qsize()
            self._ready.set()
            return True

        # Non-critical lane: evict oldest non-critical item when full.
        if self.normal.full():
            with suppress(asyncio.QueueEmpty):
                self.normal.get_nowait()
                self.normal.task_done()
                session.metrics.outgoing_ws_dropped_count += 1

        self.normal.put_nowait(payload)
        session.metrics.outgoing_ws_queue_depth = self.total_qsize()
        self._ready.set()
        return True

    async def get(self) -> tuple[dict[str, object], asyncio.Queue[dict[str, object]]]:
        """Always drain critical events before normal events (Phase 1 compatibility)."""
        while True:
            if not self.critical.empty():
                return self.critical.get_nowait(), self.critical
            if not self.normal.empty():
                return self.normal.get_nowait(), self.normal
            self._ready.clear()
            if self.critical.empty() and self.normal.empty():
                await self._ready.wait()

    async def get_outbound(
        self, session: SessionState | None = None
    ) -> tuple[str, object, asyncio.Queue[dict[str, object]] | None]:
        """Drain critical JSON > normal JSON > binary TTS audio."""
        while True:
            if not self.critical.empty():
                return "json", self.critical.get_nowait(), self.critical
            if not self.normal.empty():
                return "json", self.normal.get_nowait(), self.normal
            if self.binary_audio:
                async with self._binary_space_cond:
                    if self.binary_audio:
                        item = self.binary_audio.popleft()
                        self._binary_bytes -= len(item.raw_bytes)
                        self._binary_duration_ms = max(
                            0.0, self._binary_duration_ms - item.duration_ms
                        )
                        if session is not None:
                            self._sync_binary_metrics(session)
                        self._binary_space_cond.notify_all()
                        return "binary", item, None
            self._ready.clear()
            if self.critical.empty() and self.normal.empty() and not self.binary_audio:
                await self._ready.wait()


def _dispatch_outgoing(
    outgoing: OutgoingEventQueue,
    payload: dict[str, object],
    session: SessionState,
    backpressure_close: asyncio.Event | None = None,
) -> bool:
    """Enqueue an outgoing event and transition session to failed state on critical saturation."""
    try:
        return outgoing.put_nowait(payload, session)
    except CriticalEventQueueFullError:
        session.backpressure_failed = True
        session.failure_reason = "critical_event_queue_full"
        if backpressure_close is not None:
            backpressure_close.set()
        return False


load_dotenv(override=False)

app = FastAPI(
    title="Real-Time Multimodal Voice Agent",
    description="Phase 1: Streaming Ingestion + VAD",
    version="0.1.0",
)

_raw_vad_mode = os.getenv("VAD_MODE", "energy").lower()
_vad_mode: VADMode = "silero" if _raw_vad_mode == "silero" else "energy"

session_manager = SessionManager(
    silero_model_path=os.getenv("SILERO_VAD_ONNX_PATH"),
    vad_mode=_vad_mode,
)


@app.get("/health")
async def health_check() -> dict[str, object]:
    """Basic health check endpoint."""
    return {
        "status": "ok",
        "phase": "1",
        "vad_mode": session_manager.vad_mode,
        "active_sessions": session_manager.active_count,
    }


@app.get("/metrics")
async def get_metrics() -> dict[str, object]:
    """Return runtime metrics across active sessions."""
    return session_manager.aggregate_metrics()


@app.post("/api/session", status_code=201)
async def create_session() -> dict[str, object]:
    """Create a new isolated streaming session."""
    session = session_manager.create_session()
    return {
        "session_id": session.session_id,
        "created_at_ns": session.created_at_ns,
        "vad_mode": session.vad_mode,
        "status": "created",
    }


@app.get("/api/session/{session_id}")
async def get_session(session_id: str) -> dict[str, object]:
    """Retrieve session status and metrics."""
    session = session_manager.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return session.to_status_dict()


@app.delete("/api/session/{session_id}")
async def delete_session(session_id: str) -> dict[str, str]:
    """Terminate and clean up a session."""
    if not session_manager.delete_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session_id": session_id, "status": "deleted"}


def _build_inference_providers() -> tuple[VLMProvider, TTSProvider, InferenceConfig]:
    cfg = InferenceConfig.from_env()
    vlm: VLMProvider = (
        GeminiVLMProvider(cfg.vlm, limits=cfg.limits)
        if cfg.vlm.provider == "gemini"
        else MockVLMProvider(limits=cfg.limits)
    )
    tts: TTSProvider = (
        ElevenLabsTTSProvider(cfg.tts, limits=cfg.limits)
        if cfg.tts.provider == "elevenlabs"
        else MockTTSProvider(limits=cfg.limits)
    )
    return vlm, tts, cfg


async def _ws_writer_loop(
    websocket: WebSocket,
    outgoing: OutgoingEventQueue,
    session: SessionState,
) -> None:
    """Serialize all outgoing WebSocket JSON and binary TTS writes through a single task."""
    while True:
        kind, payload, source_queue = await outgoing.get_outbound(session)
        session.metrics.outgoing_ws_queue_depth = outgoing.total_qsize()
        if kind == "json":
            assert source_queue is not None
            try:
                await websocket.send_json(payload)
            finally:
                source_queue.task_done()
        else:
            item = payload
            assert isinstance(item, QueuedBinaryAudio)
            if session.playback.is_turn_valid(item.turn_id):
                await websocket.send_bytes(item.raw_bytes)


def _finish_utterance_safely(
    outgoing: OutgoingEventQueue,
    session: SessionState,
    reason: str,
    backpressure_close: asyncio.Event | None = None,
) -> None:
    try:
        session.utterance_buffer.finish(reason, metrics=session.metrics)
    except UtteranceQueueFullError as exc:
        session.audio_stream_incomplete = True
        if exc.hard_overflow:
            session.backpressure_failed = True
            session.failure_reason = "utterance_hard_overflow"
            if backpressure_close is not None:
                backpressure_close.set()
        _dispatch_outgoing(
            outgoing,
            {
                "type": "utterance_overflow",
                "session_id": session.session_id,
                "reason": reason,
                "hard_overflow": exc.hard_overflow,
                "error": str(exc),
            },
            session,
            backpressure_close,
        )


async def _audio_consumer_loop(
    outgoing: OutgoingEventQueue,
    session: SessionState,
    backpressure_close: asyncio.Event | None = None,
) -> None:
    """Process queued audio packets and serialized discontinuity boundaries."""
    diagnostics = VADFrameDiagnostics()
    while True:
        item = await session.audio_queue.get()
        try:
            session.metrics.update_queue_depth(session.audio_queue.qsize())
            session.metrics.record_queue_wait_ns(
                time.perf_counter_ns() - item.enqueued_ns
            )

            if item.kind == "discontinuity":
                session.utterance_buffer.mark_incomplete()
                _finish_utterance_safely(
                    outgoing,
                    session,
                    item.reason or "stream_discontinuity",
                    backpressure_close,
                )
                session.vad.reset()
                session.state_machine.reset()
                continue

            packet = item.packet
            assert packet is not None

            vad_result = session.vad.predict(packet.samples_float32)
            session.metrics.record_vad_ns(vad_result.inference_ns)

            transition = session.state_machine.process_frame(
                frame=packet,
                speech_probability=vad_result.probability,
                is_ai_playing=session.playback.is_playing,
            )
            diagnostics.maybe_log(
                session_id=session.session_id,
                timestamp_us=packet.timestamp_us,
                vad_result=vad_result,
                state_machine=session.state_machine,
                transition=transition,
            )

            if transition.rejected_short_utterance:
                session.utterance_buffer.reset_active()
            elif transition.state == SpeechState.SPEECH_START:
                preroll_count = max(0, len(transition.forwarded_frames) - 1)
                session.utterance_buffer.start(
                    transition.forwarded_frames, preroll_frames=preroll_count
                )
            elif transition.state in (
                SpeechState.SPEAKING,
                SpeechState.ENDPOINT_PENDING,
            ):
                session.utterance_buffer.append(transition.forwarded_frames)
            elif transition.state == SpeechState.SPEECH_END:
                session.utterance_buffer.append(transition.forwarded_frames)
                _finish_utterance_safely(
                    outgoing,
                    session,
                    transition.end_reason or "hangover_complete",
                    backpressure_close,
                )

            for event_name in transition.emitted_events:
                if event_name == "short_utterance_rejected":
                    session.metrics.short_utterances_rejected += 1
                    _dispatch_outgoing(
                        outgoing,
                        {
                            "type": "short_utterance_rejected",
                            "session_id": session.session_id,
                            "timestamp_us": packet.timestamp_us,
                            "reason": transition.end_reason,
                        },
                        session,
                        backpressure_close,
                    )
                elif event_name == "speech_start":
                    session.metrics.speech_start_count += 1
                    _dispatch_outgoing(
                        outgoing,
                        {
                            "type": "speech_start",
                            "session_id": session.session_id,
                            "timestamp_us": packet.timestamp_us,
                            "preroll_frames": max(
                                0, len(transition.forwarded_frames) - 1
                            ),
                        },
                        session,
                        backpressure_close,
                    )
                elif event_name == "speech_end":
                    session.metrics.speech_end_count += 1
                    _dispatch_outgoing(
                        outgoing,
                        {
                            "type": "speech_end",
                            "session_id": session.session_id,
                            "timestamp_us": packet.timestamp_us,
                            "reason": transition.end_reason,
                        },
                        session,
                        backpressure_close,
                    )
                elif event_name == "barge_in":
                    session.metrics.barge_in_count += 1
                    coordinator = session.inference_coordinator
                    if isinstance(coordinator, SessionInferenceCoordinator) and coordinator.active_turn_id is not None:
                        _dispatch_outgoing(
                            outgoing,
                            {
                                "type": "barge_in",
                                "session_id": session.session_id,
                                "turn_id": coordinator.active_turn_id,
                                "timestamp_us": packet.timestamp_us,
                            },
                            session,
                            backpressure_close,
                        )
                        coordinator.cancel_active_turn(reason="user_interruption")
                    else:
                        turn_id = session.playback.active_turn_id
                        _dispatch_outgoing(
                            outgoing,
                            {
                                "type": "barge_in",
                                "session_id": session.session_id,
                                "turn_id": turn_id,
                                "timestamp_us": packet.timestamp_us,
                            },
                            session,
                            backpressure_close,
                        )
                        stop_payload = session.playback.cancel_active_turn(
                            reason="user_interruption"
                        )
                        if stop_payload is not None:
                            _dispatch_outgoing(
                                outgoing,
                                {
                                    **stop_payload,
                                    "session_id": session.session_id,
                                    "timestamp_us": packet.timestamp_us,
                                },
                                session,
                                backpressure_close,
                            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            session.metrics.consumer_error_count += 1
            session.audio_stream_incomplete = True
            session.utterance_buffer.mark_incomplete()
            _finish_utterance_safely(
                outgoing, session, "consumer_exception", backpressure_close
            )
            session.vad.reset()
            session.state_machine.reset()
            _dispatch_outgoing(
                outgoing,
                {
                    "type": "session_error",
                    "session_id": session.session_id,
                    "error": f"Audio consumer recovery: {exc}",
                    "server_ns": time.perf_counter_ns(),
                },
                session,
                backpressure_close,
            )
        finally:
            session.audio_queue.task_done()


def _enqueue_audio_item(
    session: SessionState,
    outgoing: OutgoingEventQueue,
    item: AudioQueueItem,
    sequence_for_event: int,
    timestamp_us_for_event: int,
    backpressure_close: asyncio.Event | None = None,
) -> bool:
    """Enqueue an audio item or handle bounded-queue overflow explicitly."""
    try:
        session.audio_queue.put_nowait(item)
        session.metrics.update_queue_depth(session.audio_queue.qsize())
        return True
    except asyncio.QueueFull:
        session.metrics.audio_overflow_count += 1
        session.audio_stream_incomplete = True
        session.drain_audio_queue()
        session.audio_queue.put_nowait(
            AudioQueueItem(
                kind="discontinuity",
                enqueued_ns=time.perf_counter_ns(),
                reason="audio_overflow",
            )
        )
        _dispatch_outgoing(
            outgoing,
            {
                "type": "audio_overflow",
                "session_id": session.session_id,
                "sequence": sequence_for_event,
                "timestamp_us": timestamp_us_for_event,
            },
            session,
            backpressure_close,
        )
        return False


def _on_consumer_done(
    task: asyncio.Task[None],
    session: SessionState,
    outgoing: OutgoingEventQueue,
    backpressure_close: asyncio.Event | None = None,
) -> None:
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        session.metrics.unexpected_consumer_exit_count += 1
        logger.error(
            "Audio consumer exited unexpectedly for session %s: %s",
            session.session_id,
            exc,
        )
        _dispatch_outgoing(
            outgoing,
            {
                "type": "session_error",
                "session_id": session.session_id,
                "error": f"Unexpected audio consumer termination: {exc}",
            },
            session,
            backpressure_close,
        )


@app.websocket("/ws/audio/{session_id}")
async def audio_websocket(websocket: WebSocket, session_id: str) -> None:
    """Ingest binary PCM audio packets and JSON playback control events."""
    session = session_manager.get_session(session_id)
    if session is None:
        await websocket.close(code=4004, reason="Session not found")
        return

    if session.audio_ws_active:
        await websocket.close(
            code=4009, reason="Audio WebSocket already active for session"
        )
        return

    if session.backpressure_failed:
        await websocket.close(
            code=1013,
            reason=session.failure_reason or "Session in backpressure failed state",
        )
        return

    await websocket.accept()
    session.audio_ws_active = True
    session.reset_audio_pipeline()

    vlm_provider, tts_provider, inf_cfg = _build_inference_providers()
    outgoing = OutgoingEventQueue(
        binary_audio_max_chunks=inf_cfg.limits.binary_audio_max_chunks,
        binary_audio_max_bytes=inf_cfg.limits.binary_audio_max_bytes,
        binary_audio_max_duration_ms=float(inf_cfg.limits.binary_audio_max_duration_ms),
    )
    backpressure_close = asyncio.Event()
    coordinator = SessionInferenceCoordinator(
        session=session,
        vlm_provider=vlm_provider,
        tts_provider=tts_provider,
        dispatch_json=lambda payload: _dispatch_outgoing(
            outgoing, payload, session, backpressure_close
        ),
        enqueue_binary_audio=lambda item, cancel_ev, timeout_s: outgoing.put_binary_audio(
            item, session, cancel_event=cancel_ev, timeout_s=timeout_s
        ),
        purge_turn_audio=lambda turn_seq: outgoing.purge_turn_audio_nowait(
            turn_seq, session
        ),
        limits=inf_cfg.limits,
    )
    session.inference_coordinator = coordinator
    if websocket.query_params.get("inference") in ("1", "true", "yes"):
        coordinator.start()

    writer_task = asyncio.create_task(_ws_writer_loop(websocket, outgoing, session))
    consumer_task = asyncio.create_task(
        _audio_consumer_loop(outgoing, session, backpressure_close)
    )
    consumer_task.add_done_callback(
        lambda t: _on_consumer_done(t, session, outgoing, backpressure_close)
    )
    session.audio_consumer_task = consumer_task

    try:
        while (
            not backpressure_close.is_set()
            and not session.backpressure_failed
            and not session.closed_event.is_set()
        ):
            recv_task = asyncio.create_task(websocket.receive())
            bp_task = asyncio.create_task(backpressure_close.wait())
            closed_task = asyncio.create_task(session.closed_event.wait())
            done, pending = await asyncio.wait(
                {recv_task, bp_task, closed_task}, return_when=asyncio.FIRST_COMPLETED
            )
            for p in pending:
                p.cancel()
                with suppress(asyncio.CancelledError):
                    await p

            if bp_task in done:
                await websocket.close(
                    code=1013,
                    reason=session.failure_reason or "Backpressure limit exceeded",
                )
                break

            if closed_task in done:
                await websocket.close(code=1000, reason="Session deleted")
                break

            message = recv_task.result()
            if message["type"] == "websocket.disconnect":
                break

            if message.get("bytes") is not None:
                try:
                    packet = parse_audio_packet(message["bytes"])
                except AudioPacketError as exc:
                    _dispatch_outgoing(
                        outgoing,
                        {
                            "type": "session_error",
                            "session_id": session_id,
                            "error": str(exc),
                            "server_ns": time.perf_counter_ns(),
                        },
                        session,
                        backpressure_close,
                    )
                    continue

                session.metrics.audio_packets_received += 1
                seq_check = session.sequence_validator.validate(packet)
                session.metrics.audio_duplicates = (
                    session.sequence_validator.duplicate_count
                )
                session.metrics.audio_out_of_order = (
                    session.sequence_validator.out_of_order_count
                )
                session.metrics.audio_non_monotonic_timestamps = (
                    session.sequence_validator.non_monotonic_count
                )

                if seq_check.status in ("duplicate", "out_of_order"):
                    session.audio_stream_incomplete = True
                    _enqueue_audio_item(
                        session,
                        outgoing,
                        AudioQueueItem(
                            kind="discontinuity",
                            enqueued_ns=time.perf_counter_ns(),
                            reason=seq_check.status,
                        ),
                        packet.sequence,
                        packet.timestamp_us,
                        backpressure_close,
                    )
                    _dispatch_outgoing(
                        outgoing,
                        {
                            "type": "stream_discontinuity",
                            "session_id": session_id,
                            "reason": seq_check.status,
                            "sequence": packet.sequence,
                            "timestamp_us": packet.timestamp_us,
                        },
                        session,
                        backpressure_close,
                    )
                    continue

                if seq_check.requires_recovery:
                    session.metrics.audio_sequence_gaps = (
                        session.sequence_validator.gap_count
                    )
                    session.audio_stream_incomplete = True
                    reason = (
                        "sequence_gap"
                        if seq_check.status == "gap"
                        else f"timestamp_{seq_check.timestamp_status}"
                    )
                    _enqueue_audio_item(
                        session,
                        outgoing,
                        AudioQueueItem(
                            kind="discontinuity",
                            enqueued_ns=time.perf_counter_ns(),
                            reason=reason,
                        ),
                        packet.sequence,
                        packet.timestamp_us,
                        backpressure_close,
                    )
                    _dispatch_outgoing(
                        outgoing,
                        {
                            "type": "stream_discontinuity",
                            "session_id": session_id,
                            "reason": reason,
                            "missing_count": seq_check.missing_count,
                            "timestamp_status": seq_check.timestamp_status,
                            "sequence": packet.sequence,
                            "timestamp_us": packet.timestamp_us,
                        },
                        session,
                        backpressure_close,
                    )

                _enqueue_audio_item(
                    session,
                    outgoing,
                    AudioQueueItem(
                        kind="packet",
                        enqueued_ns=time.perf_counter_ns(),
                        packet=packet,
                    ),
                    packet.sequence,
                    packet.timestamp_us,
                    backpressure_close,
                )

            elif message.get("text") is not None:
                try:
                    event = json.loads(message["text"])
                except json.JSONDecodeError:
                    _dispatch_outgoing(
                        outgoing,
                        {
                            "type": "session_error",
                            "session_id": session_id,
                            "error": "Malformed JSON control message",
                        },
                        session,
                        backpressure_close,
                    )
                    continue

                event_type = event.get("type")
                turn_id = event.get("turn_id")
                if event_type == "playback_started" and isinstance(turn_id, str):
                    accepted = session.playback.on_playback_started(turn_id)
                    if not accepted:
                        _dispatch_outgoing(
                            outgoing,
                            {
                                "type": "stop_playback",
                                "session_id": session_id,
                                "turn_id": turn_id,
                                "reason": "turn_already_cancelled",
                            },
                            session,
                            backpressure_close,
                        )
                elif event_type == "playback_ended" and isinstance(turn_id, str):
                    session.playback.on_playback_ended(turn_id)
                elif event_type == "start_inference":
                    coordinator.start()
                elif event_type == "cancel_response":
                    reason = event.get("reason")
                    coordinator.cancel_active_turn(
                        reason=reason if isinstance(reason, str) else "client_cancelled"
                    )
    except WebSocketDisconnect:
        pass
    finally:
        session.audio_ws_active = False
        session.audio_consumer_task = None
        await coordinator.stop()
        session.inference_coordinator = None
        consumer_task.cancel()
        writer_task.cancel()
        with suppress(asyncio.CancelledError):
            await consumer_task
        with suppress(asyncio.CancelledError):
            await writer_task
        if session.utterance_buffer.active:
            session.utterance_buffer.mark_incomplete()
            try:
                session.utterance_buffer.finish(
                    "session_disconnect", metrics=session.metrics
                )
            except UtteranceQueueFullError as exc:
                session.audio_stream_incomplete = True
                logger.warning(
                    "Utterance queue overflow on disconnect for session %s: %s",
                    session_id,
                    exc,
                )
        session.reset_audio_pipeline()


@app.websocket("/ws/video/{session_id}")
async def video_websocket(websocket: WebSocket, session_id: str) -> None:
    """Ingest encoded webcam frames independently of the audio WebSocket."""
    session = session_manager.get_session(session_id)
    if session is None:
        await websocket.close(code=4004, reason="Session not found")
        return

    conn_owner = object()
    if not session.try_claim_video_ws(conn_owner):
        await websocket.close(
            code=4009, reason="Video WebSocket already active for session"
        )
        return

    close_watcher: asyncio.Task[None] | None = None
    try:
        await websocket.accept()

        async def _close_on_session_delete() -> None:
            await session.wait_closed()
            with suppress(Exception):
                await websocket.close(code=1000, reason="Session deleted")

        close_watcher = asyncio.create_task(_close_on_session_delete())
        while not session.closed_event.is_set():
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            if message.get("bytes") is not None:
                try:
                    frame = parse_video_packet(message["bytes"])
                except VideoPacketError as exc:
                    await websocket.send_json(
                        {
                            "type": "session_error",
                            "session_id": session_id,
                            "error": str(exc),
                        }
                    )
                    continue

                seq_check = session.video_sequence_validator.validate(frame)
                session.metrics.video_sequence_gaps = (
                    session.video_sequence_validator.gap_count
                )
                session.metrics.video_non_monotonic_timestamps = (
                    session.video_sequence_validator.non_monotonic_count
                )

                if not seq_check.accepted:
                    await websocket.send_json(
                        {
                            "type": "video_discontinuity",
                            "session_id": session_id,
                            "reason": seq_check.status,
                            "timestamp_status": seq_check.timestamp_status,
                            "sequence": frame.sequence,
                            "timestamp_us": frame.timestamp_us,
                        }
                    )
                    continue

                session.metrics.video_frames_received += 1
                session.ingest_video_frame(frame)
    except WebSocketDisconnect:
        pass
    finally:
        if close_watcher is not None:
            close_watcher.cancel()
            with suppress(asyncio.CancelledError):
                await close_watcher
        session.release_video_ws(conn_owner)
