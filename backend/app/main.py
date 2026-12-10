"""FastAPI application for Phase 1 session management and audio streaming."""

import asyncio
from contextlib import suppress
import json
import os
import time
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect

from app.audio.packet_parser import AudioPacketError, parse_audio_packet
from app.audio.state_machine import SpeechState
from app.session import SessionManager, SessionState, VADMode
from app.video.frame_buffer import VideoPacketError, parse_video_packet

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
    websocket: WebSocket, outgoing: asyncio.Queue[dict[str, object]]
) -> None:
    """Serialize all outgoing WebSocket JSON writes through a single task."""
    while True:
        payload = await outgoing.get()
        await websocket.send_json(payload)
        outgoing.task_done()


async def _audio_consumer_loop(
    outgoing: asyncio.Queue[dict[str, object]], session: SessionState
) -> None:
    """Process queued audio packets through VAD, state machine, and utterance sink."""
    while True:
        packet = await session.audio_queue.get()
        session.metrics.update_queue_depth(session.audio_queue.qsize())

        vad_result = session.vad.predict(packet.samples_float32)
        session.metrics.record_vad_ns(vad_result.inference_ns)

        transition = session.state_machine.process_frame(
            frame=packet,
            speech_probability=vad_result.probability,
            is_ai_playing=session.playback.is_playing,
        )

        if transition.state == SpeechState.SPEECH_START:
            session.utterance_buffer.start(transition.forwarded_frames)
        elif transition.state in (SpeechState.SPEAKING, SpeechState.ENDPOINT_PENDING):
            session.utterance_buffer.append(transition.forwarded_frames)
        elif transition.state == SpeechState.SPEECH_END:
            session.utterance_buffer.append(transition.forwarded_frames)
            session.utterance_buffer.finish(transition.end_reason or "completed")

        for event_name in transition.emitted_events:
            if event_name == "speech_start":
                session.metrics.speech_start_count += 1
                await outgoing.put(
                    {
                        "type": "speech_start",
                        "session_id": session.session_id,
                        "timestamp_us": packet.timestamp_us,
                        "preroll_frames": len(transition.forwarded_frames) - 1,
                    }
                )
            elif event_name == "speech_end":
                session.metrics.speech_end_count += 1
                await outgoing.put(
                    {
                        "type": "speech_end",
                        "session_id": session.session_id,
                        "timestamp_us": packet.timestamp_us,
                        "reason": transition.end_reason,
                    }
                )
            elif event_name == "barge_in":
                session.metrics.barge_in_count += 1
                turn_id = session.playback.active_turn_id
                await outgoing.put(
                    {
                        "type": "barge_in",
                        "session_id": session.session_id,
                        "turn_id": turn_id,
                        "timestamp_us": packet.timestamp_us,
                    }
                )
                stop_payload = session.playback.cancel_active_turn(
                    reason="user_interruption"
                )
                if stop_payload is not None:
                    await outgoing.put(
                        {
                            **stop_payload,
                            "session_id": session.session_id,
                            "timestamp_us": packet.timestamp_us,
                        }
                    )


@app.websocket("/ws/audio/{session_id}")
async def audio_websocket(websocket: WebSocket, session_id: str) -> None:
    """Ingest binary PCM audio packets and JSON playback control events."""
    session = session_manager.get_session(session_id)
    if session is None:
        await websocket.close(code=4004, reason="Session not found")
        return

    if session.audio_ws_active:
        await websocket.close(code=4009, reason="Audio WebSocket already active for session")
        return

    await websocket.accept()
    session.audio_ws_active = True
    session.reset_audio_pipeline()

    outgoing: asyncio.Queue[dict[str, object]] = asyncio.Queue()
    writer_task = asyncio.create_task(_ws_writer_loop(websocket, outgoing))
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
                    await outgoing.put(
                        {
                            "type": "session_error",
                            "session_id": session_id,
                            "error": str(exc),
                            "server_ns": time.perf_counter_ns(),
                        }
                    )
                    continue

                session.metrics.audio_packets_received += 1
                seq_check = session.sequence_validator.validate(packet)
                session.metrics.audio_non_monotonic_timestamps = (
                    session.sequence_validator.non_monotonic_count
                )

                if seq_check.status in ("duplicate", "out_of_order"):
                    await outgoing.put(
                        {
                            "type": "stream_discontinuity",
                            "session_id": session_id,
                            "reason": seq_check.status,
                            "sequence": packet.sequence,
                            "timestamp_us": packet.timestamp_us,
                        }
                    )
                    continue

                if seq_check.status == "gap":
                    session.metrics.audio_sequence_gaps = (
                        session.sequence_validator.gap_count
                    )
                    session.audio_stream_incomplete = True
                    session.utterance_buffer.mark_incomplete()
                    session.utterance_buffer.finish("sequence_gap")
                    session.vad.reset()
                    session.state_machine.reset()
                    await outgoing.put(
                        {
                            "type": "stream_discontinuity",
                            "session_id": session_id,
                            "reason": "sequence_gap",
                            "missing_count": seq_check.missing_count,
                            "sequence": packet.sequence,
                            "timestamp_us": packet.timestamp_us,
                        }
                    )

                try:
                    session.audio_queue.put_nowait(packet)
                    session.metrics.update_queue_depth(session.audio_queue.qsize())
                except asyncio.QueueFull:
                    session.metrics.audio_overflow_count += 1
                    session.audio_stream_incomplete = True
                    session.utterance_buffer.mark_incomplete()
                    session.utterance_buffer.finish("audio_overflow")
                    session.reset_audio_pipeline()
                    await outgoing.put(
                        {
                            "type": "audio_overflow",
                            "session_id": session_id,
                            "sequence": packet.sequence,
                            "timestamp_us": packet.timestamp_us,
                        }
                    )

            elif message.get("text") is not None:
                try:
                    event = json.loads(message["text"])
                except json.JSONDecodeError:
                    await outgoing.put(
                        {
                            "type": "session_error",
                            "session_id": session_id,
                            "error": "Malformed JSON control message",
                        }
                    )
                    continue

                event_type = event.get("type")
                turn_id = event.get("turn_id")
                if event_type == "playback_started" and isinstance(turn_id, str):
                    accepted = session.playback.on_playback_started(turn_id)
                    if not accepted:
                        await outgoing.put(
                            {
                                "type": "stop_playback",
                                "session_id": session_id,
                                "turn_id": turn_id,
                                "reason": "turn_already_cancelled",
                            }
                        )
                elif event_type == "playback_ended" and isinstance(turn_id, str):
                    session.playback.on_playback_ended(turn_id)
    except WebSocketDisconnect:
        pass
    finally:
        session.audio_ws_active = False
        session.audio_consumer_task = None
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

                session.metrics.video_frames_received += 1
                dropped = session.video_buffer.push(frame)
                if dropped:
                    session.metrics.video_frames_dropped = (
                        session.video_buffer.dropped_count
                    )
    except WebSocketDisconnect:
        pass
