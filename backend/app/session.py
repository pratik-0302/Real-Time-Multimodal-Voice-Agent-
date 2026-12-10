"""Per-session isolated state and session lifecycle management."""

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Literal
import uuid

from app.audio.packet_parser import AudioPacket, SequenceValidator
from app.audio.state_machine import SpeechStateMachine, VADConfig
from app.audio.vad import EnergyVAD, SileroOnnxVAD, VADEngine
from app.monitoring.metrics import SessionMetrics
from app.playback.playback_state import PlaybackStateManager
from app.video.frame_buffer import VideoFrameBuffer

DEFAULT_AUDIO_QUEUE_MAXSIZE = 64
DEFAULT_VIDEO_BUFFER_CAPACITY = 10
VADMode = Literal["silero", "energy"]


@dataclass
class UtteranceBuffer:
    """Downstream-ready utterance collector receiving pre-roll, speech, and end flags."""

    utterance_id: int = 0
    active: bool = False
    incomplete: bool = False
    frames: list[AudioPacket] = field(default_factory=list)
    completed_utterances: list[dict[str, object]] = field(default_factory=list)

    def start(self, frames: list[AudioPacket]) -> None:
        self.utterance_id += 1
        self.active = True
        self.incomplete = False
        self.frames = list(frames)

    def append(self, frames: list[AudioPacket]) -> None:
        if self.active and frames:
            self.frames.extend(frames)

    def mark_incomplete(self) -> None:
        if self.active:
            self.incomplete = True

    def finish(self, reason: str) -> dict[str, object] | None:
        if not self.active:
            return None
        record = {
            "utterance_id": self.utterance_id,
            "frame_count": len(self.frames),
            "incomplete": self.incomplete,
            "reason": reason,
            "frames": self.frames,
        }
        self.completed_utterances.append(record)
        self.active = False
        self.incomplete = False
        self.frames = []
        return record

    def reset(self) -> None:
        self.active = False
        self.incomplete = False
        self.frames = []


@dataclass
class SessionState:
    """Isolated state container for one multimodal voice-agent session."""

    session_id: str
    created_at_ns: int
    vad_mode: VADMode
    vad: VADEngine
    state_machine: SpeechStateMachine
    playback: PlaybackStateManager
    video_buffer: VideoFrameBuffer = field(
        default_factory=lambda: VideoFrameBuffer(capacity=DEFAULT_VIDEO_BUFFER_CAPACITY)
    )
    sequence_validator: SequenceValidator = field(default_factory=SequenceValidator)
    utterance_buffer: UtteranceBuffer = field(default_factory=UtteranceBuffer)
    metrics: SessionMetrics = field(default_factory=SessionMetrics)
    audio_queue: asyncio.Queue[AudioPacket] = field(
        default_factory=lambda: asyncio.Queue(maxsize=DEFAULT_AUDIO_QUEUE_MAXSIZE)
    )
    audio_ws_active: bool = False
    audio_consumer_task: asyncio.Task[None] | None = None
    audio_stream_incomplete: bool = False

    def drain_audio_queue(self) -> int:
        drained = 0
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
                self.audio_queue.task_done()
                drained += 1
            except asyncio.QueueEmpty:
                break
        self.metrics.update_queue_depth(0)
        return drained

    def reset_audio_pipeline(self) -> None:
        self.drain_audio_queue()
        self.vad.reset()
        self.state_machine.reset()
        self.utterance_buffer.reset()
        self.sequence_validator.reset()
        self.audio_stream_incomplete = False

    def reset(self) -> None:
        self.reset_audio_pipeline()
        self.playback.reset()
        self.video_buffer.clear()

    def to_status_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
            "created_at_ns": self.created_at_ns,
            "vad_mode": self.vad_mode,
            "vad_engine": type(self.vad).__name__,
            "speech_state": self.state_machine.state.value,
            "is_ai_playing": self.playback.is_playing,
            "active_turn_id": self.playback.active_turn_id,
            "audio_ws_active": self.audio_ws_active,
            "audio_stream_incomplete": self.audio_stream_incomplete,
            "completed_utterances": len(self.utterance_buffer.completed_utterances),
            "metrics": self.metrics.to_dict(),
        }


class SessionManager:
    """Manages creation, lookup, and cleanup of active sessions."""

    def __init__(
        self,
        silero_model_path: str | Path | None = None,
        vad_mode: VADMode = "energy",
        vad_config: VADConfig | None = None,
        audio_queue_maxsize: int = DEFAULT_AUDIO_QUEUE_MAXSIZE,
    ) -> None:
        self._silero_model_path = Path(silero_model_path) if silero_model_path else None
        self._vad_mode: VADMode = vad_mode
        self._vad_config = vad_config or VADConfig()
        self._audio_queue_maxsize = audio_queue_maxsize
        self._sessions: dict[str, SessionState] = {}

    @property
    def vad_mode(self) -> VADMode:
        return self._vad_mode

    def _create_vad(self) -> VADEngine:
        if self._vad_mode == "silero":
            if not self._silero_model_path or not self._silero_model_path.exists():
                raise RuntimeError(
                    "VAD_MODE='silero' requires SILERO_VAD_ONNX_PATH to point to a valid .onnx file"
                )
            return SileroOnnxVAD(self._silero_model_path)
        return EnergyVAD()

    def create_session(self) -> SessionState:
        session_id = f"session_{uuid.uuid4().hex[:12]}"
        session = SessionState(
            session_id=session_id,
            created_at_ns=time.perf_counter_ns(),
            vad_mode=self._vad_mode,
            vad=self._create_vad(),
            state_machine=SpeechStateMachine(self._vad_config),
            playback=PlaybackStateManager(),
            audio_queue=asyncio.Queue(maxsize=self._audio_queue_maxsize),
        )
        self._sessions[session_id] = session
        return session

    def get_session(self, session_id: str) -> SessionState | None:
        return self._sessions.get(session_id)

    def delete_session(self, session_id: str) -> bool:
        session = self._sessions.pop(session_id, None)
        if session is None:
            return False
        if session.audio_consumer_task and not session.audio_consumer_task.done():
            session.audio_consumer_task.cancel()
        session.reset()
        return True

    @property
    def active_count(self) -> int:
        return len(self._sessions)

    def aggregate_metrics(self) -> dict[str, object]:
        return {
            "active_sessions": len(self._sessions),
            "sessions": {
                sid: s.metrics.to_dict() for sid, s in self._sessions.items()
            },
        }
