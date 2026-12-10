"""Per-session isolated state and session lifecycle management."""

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
import time
import uuid

from app.audio.packet_parser import AudioPacket, SequenceValidator
from app.audio.state_machine import SpeechStateMachine, VADConfig
from app.audio.vad import EnergyVAD, SileroOnnxVAD, VADEngine
from app.monitoring.metrics import SessionMetrics
from app.playback.playback_state import PlaybackStateManager
from app.video.frame_buffer import VideoFrameBuffer

DEFAULT_AUDIO_QUEUE_MAXSIZE = 64
DEFAULT_VIDEO_BUFFER_CAPACITY = 10


@dataclass
class SessionState:
    """Isolated state container for one multimodal voice-agent session."""

    session_id: str
    created_at_ns: int
    vad: VADEngine
    state_machine: SpeechStateMachine
    playback: PlaybackStateManager
    video_buffer: VideoFrameBuffer = field(
        default_factory=lambda: VideoFrameBuffer(capacity=DEFAULT_VIDEO_BUFFER_CAPACITY)
    )
    sequence_validator: SequenceValidator = field(default_factory=SequenceValidator)
    metrics: SessionMetrics = field(default_factory=SessionMetrics)
    audio_queue: asyncio.Queue[AudioPacket] = field(
        default_factory=lambda: asyncio.Queue(maxsize=DEFAULT_AUDIO_QUEUE_MAXSIZE)
    )
    audio_stream_incomplete: bool = False

    def reset(self) -> None:
        self.vad.reset()
        self.state_machine.reset()
        self.playback.reset()
        self.video_buffer.clear()
        self.audio_stream_incomplete = False

    def to_status_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
            "created_at_ns": self.created_at_ns,
            "speech_state": self.state_machine.state.value,
            "is_ai_playing": self.playback.is_playing,
            "active_turn_id": self.playback.active_turn_id,
            "audio_stream_incomplete": self.audio_stream_incomplete,
            "metrics": self.metrics.to_dict(),
        }


class SessionManager:
    """Manages creation, lookup, and cleanup of active sessions."""

    def __init__(
        self,
        silero_model_path: str | Path | None = None,
        vad_config: VADConfig | None = None,
        audio_queue_maxsize: int = DEFAULT_AUDIO_QUEUE_MAXSIZE,
    ) -> None:
        self._silero_model_path = Path(silero_model_path) if silero_model_path else None
        self._vad_config = vad_config or VADConfig()
        self._audio_queue_maxsize = audio_queue_maxsize
        self._sessions: dict[str, SessionState] = {}

    def _create_vad(self) -> VADEngine:
        if self._silero_model_path and self._silero_model_path.exists():
            return SileroOnnxVAD(self._silero_model_path)
        return EnergyVAD()

    def create_session(self) -> SessionState:
        session_id = f"session_{uuid.uuid4().hex[:12]}"
        session = SessionState(
            session_id=session_id,
            created_at_ns=time.perf_counter_ns(),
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
