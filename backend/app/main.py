"""FastAPI application for Phase 1 session management and audio/video streaming."""

import asyncio
from contextlib import suppress
import json
import os
import time
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect

from app.audio.packet_parser import AudioPacketError, parse_audio_packet
from app.audio.state_machine import SpeechState
from app.session import (
    AudioQueueItem,
    SessionManager,
    SessionState,
    UtteranceQueueFullError,
    VADMode,
)
from app.video.frame_buffer import VideoPacketError, parse_video_packet

OUTGOING_WS_QUEUE_MAXSIZE = 128
CRITICAL_EVENT_TYPES = frozenset(
    {
        "barge_in",
        "stop_playback",
        "audio_overflow",
        "utterance_overflow",
        "session_error",
    }
)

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


def enqueue_outgoing_event(
    outgoing: asyncio.Queue[dict[str, object]],
    payload: dict[str, object],
    session: SessionState,
) -> bool:
    """Enqueue an outgoing WS event with bounded-queue priority preservation.

    Critical events (barge_in, stop_playback, overflow, session_error) evict the
    oldest non-critical event when full instead of being dropped.
    """
    try:
        outgoing.put_nowait(payload)
        session.metrics.outgoing_ws_queue_depth = outgoing.qsize()
        return True
    except asyncio.QueueFull:
        event_type = str(payload.get("type", ""))
        if event_type in CRITICAL_EVENT_TYPES:
            # Drain into a temporary list, drop oldest non-critical item, preserve order.
            buffered: list[dict[str, object]] = []
            while not outgoing.empty():
                try:
                    buffered.append(outgoing.get_nowait())
                    outgoing.task_done()
                except asyncio.QueueEmpty:
                    break

            dropped_non_critical = False
            kept: list[dict[str, object]] = []
            for item in buffered:
                if not dropped_non_critical and str(item.get("type", "")) not in CRITICAL_EVENT_TYPES:
                    dropped_non_critical = True
                    session.metrics.outgoing_ws_dropped_count += 1
                    continue
                kept.append(item)

            if not dropped_non_critical and kept:
                # All buffered items are critical; evict oldest to avoid deadlock.
                kept.pop(0)
                session.metrics.outgoing_ws_dropped_count += 1

            for item in kept:
                outgoing.put_nowait(item)
            outgoing.put_nowait(payload)
            session.metrics.outgoing_ws_queue_depth = outgoing.qsize()
            return True

        session.metrics.outgoing_ws_dropped_count += 1
        session.metrics.outgoing_ws_queue_depth = outgoing.qsize()
        return False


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


async def _ws_writer_loop(
    websocket: WebSocket,
    outgoing: asyncio.Queue[dict[str, object]],
    session: SessionState,
) -> None:
    """Serialize all outgoing WebSocket JSON writes through a single task."""
    while True:
        payload = await outgoing.get()
        session.metrics.outgoing_ws_queue_depth = outgoing.qsize()
        try:
            await websocket.send_json(payload)
        finally:
            outgoing.task_done()


def _finish_utterance_safely(
    outgoing: asyncio.Queue[dict[str, object]],
    session: SessionState,
    reason: str,
) -> None:
    try:
        session.utterance_buffer.finish(reason, metrics=session.metrics)
    except UtteranceQueueFullError as exc:
        enqueue_outgoing_event(
            outgoing,
            {
                "type": "utterance_overflow",
                "session_id": session.session_id,
                "reason": reason,
                "error": str(exc),
            },
            session,
        )


async def _audio_consumer_loop(
    outgoing: asyncio.Queue[dict[str, object]], session: SessionState
) -> None:
    """Process queued audio packets and serialized discontinuity boundaries."""
    while True:
        item = await session.audio_queue.get()
        session.metrics.update_queue_depth(session.audio_queue.qsize())
        session.metrics.record_queue_wait_ns(time.perf_counter_ns() - item.enqueued_ns)

        if item.kind == "discontinuity":
            session.utterance_buffer.mark_incomplete()
            _finish_utterance_safely(
                outgoing, session, item.reason or "stream_discontinuity"
            )
            session.vad.reset()
            session.state_machine.reset()
            session.audio_queue.task_done()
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

        if transition.state == SpeechState.SPEECH_START:
            preroll_count = max(0, len(transition.forwarded_frames) - 1)
            session.utterance_buffer.start(
                transition.forwarded_frames, preroll_frames=preroll_count
            )
        elif transition.state in (SpeechState.SPEAKING, SpeechState.ENDPOINT_PENDING):
            session.utterance_buffer.append(transition.forwarded_frames)
        elif transition.state == SpeechState.SPEECH_END:
            session.utterance_buffer.append(transition.forwarded_frames)
            _finish_utterance_safely(
                outgoing, session, transition.end_reason or "hangover_complete"
            )

        for event_name in transition.emitted_events:
            if event_name == "speech_start":
                session.metrics.speech_start_count += 1
                enqueue_outgoing_event(
                    outgoing,
                    {
                        "type": "speech_start",
                        "session_id": session.session_id,
                        "timestamp_us": packet.timestamp_us,
                        "preroll_frames": max(0, len(transition.forwarded_frames) - 1),
                    },
                    session,
                )
            elif event_name == "speech_end":
                session.metrics.speech_end_count += 1
                enqueue_outgoing_event(
                    outgoing,
                    {
                        "type": "speech_end",
                        "session_id": session.session_id,
                        "timestamp_us": packet.timestamp_us,
                        "reason": transition.end_reason,
                    },
                    session,
                )
            elif event_name == "barge_in":
                session.metrics.barge_in_count += 1
                turn_id = session.playback.active_turn_id
                enqueue_outgoing_event(
                    outgoing,
                    {
                        "type": "barge_in",
                        "session_id": session.session_id,
                        "turn_id": turn_id,
                        "timestamp_us": packet.timestamp_us,
                    },
                    session,
                )
                stop_payload = session.playback.cancel_active_turn(
                    reason="user_interruption"
                )
                if stop_payload is not None:
                    enqueue_outgoing_event(
                        outgoing,
                        {
                            **stop_payload,
                            "session_id": session.session_id,
                            "timestamp_us": packet.timestamp_us,
                        },
                        session,
                    )

        session.audio_queue.task_done()


def _enqueue_audio_item(
    session: SessionState,
    outgoing: asyncio.Queue[dict[str, object]],
    item: AudioQueueItem,
    sequence_for_event: int,
    timestamp_us_for_event: int,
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
        # Enqueue a serialized discontinuity boundary so the consumer resets safely.
        session.audio_queue.put_nowait(
            AudioQueueItem(
                kind="discontinuity",
                enqueued_ns=time.perf_counter_ns(),
                reason="audio_overflow",
            )
        )
        enqueue_outgoing_event(
            outgoing,
            {
                "type": "audio_overflow",
                "session_id": session.session_id,
                "sequence": sequence_for_event,
                "timestamp_us": timestamp_us_for_event,
            },
            session,
        )
        return False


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

    await websocket.accept()
    session.audio_ws_active = True
    session.reset_audio_pipeline()

    outgoing: asyncio.Queue[dict[str, object]] = asyncio.Queue(
        maxsize=OUTGOING_WS_QUEUE_MAXSIZE
    )
    writer_task = asyncio.create_task(_ws_writer_loop(websocket, outgoing, session))
    consumer_task = asyncio.create_task(_audio_consumer_loop(outgoing, session))
    session.audio_consumer_task = consumer_task

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            if message.get("bytes") is not None:
                try:
                    packet = parse_audio_packet(message["bytes"])
                except AudioPacketError as exc:
                    enqueue_outgoing_event(
                        outgoing,
                        {
                            "type": "session_error",
                            "session_id": session_id,
                            "error": str(exc),
                            "server_ns": time.perf_counter_ns(),
                        },
                        session,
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
                    enqueue_outgoing_event(
                        outgoing,
                        {
                            "type": "stream_discontinuity",
                            "session_id": session_id,
                            "reason": seq_check.status,
                            "sequence": packet.sequence,
                            "timestamp_us": packet.timestamp_us,
                        },
                        session,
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
                    )
                    enqueue_outgoing_event(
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
                )

            elif message.get("text") is not None:
                try:
                    event = json.loads(message["text"])
                except json.JSONDecodeError:
                    enqueue_outgoing_event(
                        outgoing,
                        {
                            "type": "session_error",
                            "session_id": session_id,
                            "error": "Malformed JSON control message",
                        },
                        session,
                    )
                    continue

                event_type = event.get("type")
                turn_id = event.get("turn_id")
                if event_type == "playback_started" and isinstance(turn_id, str):
                    accepted = session.playback.on_playback_started(turn_id)
                    if not accepted:
                        enqueue_outgoing_event(
                            outgoing,
                            {
                                "type": "stop_playback",
                                "session_id": session_id,
                                "turn_id": turn_id,
                                "reason": "turn_already_cancelled",
                            },
                            session,
                        )
                elif event_type == "playback_ended" and isinstance(turn_id, str):
                    session.playback.on_playback_ended(turn_id)
    except WebSocketDisconnect:
        pass
    finally:
        session.audio_ws_active = False
        session.audio_consumer_task = None
        if session.utterance_buffer.active:
            session.utterance_buffer.mark_incomplete()
            with suppress(UtteranceQueueFullError):
                session.utterance_buffer.finish(
                    "session_disconnect", metrics=session.metrics
                )
        consumer_task.cancel()
        writer_task.cancel()
        with suppress(asyncio.CancelledError):
            await consumer_task
        with suppress(asyncio.CancelledError):
            await writer_task
        session.reset_audio_pipeline()


@app.websocket("/ws/video/{session_id}")
async def video_websocket(websocket: WebSocket, session_id: str) -> None:
    """Ingest encoded webcam frames independently of the audio WebSocket."""
    session = session_manager.get_session(session_id)
    if session is None:
        await websocket.close(code=4004, reason="Session not found")
        return

    await websocket.accept()
    try:
        while True:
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
                dropped = session.video_buffer.push(frame)
                if dropped:
                    session.metrics.video_frames_dropped = (
                        session.video_buffer.dropped_count
                    )
    except WebSocketDisconnect:
        pass
