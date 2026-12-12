"""Per-session isolated state, bounded utterance queue, and lifecycle management."""

import asyncio
from collections import deque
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
from app.video.frame_buffer import (
    FrameSelectionResult,
    VideoFrame,
    VideoFrameBuffer,
    VideoPushOutcome,
    VideoSequenceValidator,
    VisualBufferConfig,
)

DEFAULT_AUDIO_QUEUE_MAXSIZE = 64
DEFAULT_UTTERANCE_QUEUE_MAXSIZE = 16
MAX_UTTERANCE_SPILL = 4
DEFAULT_UTTERANCE_HISTORY_MAXLEN = 32
DEFAULT_VIDEO_BUFFER_CAPACITY = 12
VADMode = Literal["silero", "energy"]


class UtteranceQueueFullError(RuntimeError):
    """Raised when the downstream utterance queue (and/or spill buffer) is full."""

    def __init__(self, message: str, *, hard_overflow: bool = False) -> None:
        super().__init__(message)
        self.hard_overflow = hard_overflow


@dataclass(slots=True)
class CompletedUtterance:
    """Self-contained utterance delivered to downstream Phase 3 inference."""

    session_id: str
    utterance_id: int
    frames: list[AudioPacket]
    preroll_frames: int
    start_timestamp_us: int
    end_timestamp_us: int
    start_sequence: int
    end_sequence: int
    reason: str
    incomplete: bool
    sample_rate: int = 16000
    encoding: str = "pcm_s16le"
    completed_at_ns: int = field(default_factory=time.perf_counter_ns)

    def to_metadata_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
            "utterance_id": self.utterance_id,
            "frame_count": len(self.frames),
            "preroll_frames": self.preroll_frames,
            "start_timestamp_us": self.start_timestamp_us,
            "end_timestamp_us": self.end_timestamp_us,
            "start_sequence": self.start_sequence,
            "end_sequence": self.end_sequence,
            "sample_rate": self.sample_rate,
            "encoding": self.encoding,
            "reason": self.reason,
            "incomplete": self.incomplete,
        }


@dataclass(frozen=True, slots=True)
class AudioQueueItem:
    """Serialized item processed by the per-session audio consumer loop."""

    kind: Literal["packet", "discontinuity"]
    enqueued_ns: int
    packet: AudioPacket | None = None
    reason: str | None = None


class UtteranceBuffer:
    """Collects active utterance frames and delivers completed utterances to a bounded queue."""

    def __init__(
        self,
        session_id: str,
        queue_maxsize: int = DEFAULT_UTTERANCE_QUEUE_MAXSIZE,
        history_maxlen: int = DEFAULT_UTTERANCE_HISTORY_MAXLEN,
    ) -> None:
        self._session_id = session_id
        self._utterance_id = 0
        self._active = False
        self._incomplete = False
        self._preroll_frames = 0
        self._frames: list[AudioPacket] = []
        self.queue: asyncio.Queue[CompletedUtterance] = asyncio.Queue(
            maxsize=queue_maxsize
        )
        # Explicit bounded spill buffer without automatic eviction (MAX_UTTERANCE_SPILL).
        self.overflow_spill: deque[CompletedUtterance] = deque()
        # Preserved active utterance on hard overflow so it is never silently discarded.
        self.hard_overflow_utterance: CompletedUtterance | None = None
        # Bounded metadata-only diagnostic history (no PCM payloads retained).
        self.recent_metadata: deque[dict[str, object]] = deque(maxlen=history_maxlen)

    @property
    def active(self) -> bool:
        return self._active

    def start(self, frames: list[AudioPacket], preroll_frames: int) -> None:
        self._utterance_id += 1
        self._active = True
        self._incomplete = False
        self._preroll_frames = max(0, preroll_frames)
        self._frames = list(frames)

    def append(self, frames: list[AudioPacket]) -> None:
        if self._active and frames:
            self._frames.extend(frames)

    def mark_incomplete(self) -> None:
        if self._active:
            self._incomplete = True

    def finish(
        self, reason: str, metrics: SessionMetrics | None = None
    ) -> CompletedUtterance | None:
        if not self._active:
            return None

        frames = self._frames
        utterance = CompletedUtterance(
            session_id=self._session_id,
            utterance_id=self._utterance_id,
            frames=frames,
            preroll_frames=self._preroll_frames,
            start_timestamp_us=frames[0].timestamp_us if frames else 0,
            end_timestamp_us=frames[-1].timestamp_us if frames else 0,
            start_sequence=frames[0].sequence if frames else -1,
            end_sequence=frames[-1].sequence if frames else -1,
            reason=reason,
            incomplete=self._incomplete,
        )

        self._active = False
        self._incomplete = False
        self._preroll_frames = 0
        self._frames = []

        self.recent_metadata.append(utterance.to_metadata_dict())

        try:
            self._drain_spill_into_queue(metrics)
            self.queue.put_nowait(utterance)
        except asyncio.QueueFull as exc:
            if len(self.overflow_spill) < MAX_UTTERANCE_SPILL:
                self.overflow_spill.append(utterance)
                if metrics is not None:
                    metrics.utterance_overflow_count += 1
                    metrics.update_utterance_queue_depth(self.queue.qsize())
                raise UtteranceQueueFullError(
                    f"Utterance queue full (maxsize={self.queue.maxsize}); "
                    f"preserved in spill ({len(self.overflow_spill)}/{MAX_UTTERANCE_SPILL}) "
                    f"for session {self._session_id}",
                    hard_overflow=False,
                ) from exc

            # Both queue and spill buffer are exhausted: preserve utterance in hard_overflow_utterance.
            if self.hard_overflow_utterance is None:
                self.hard_overflow_utterance = utterance
            if metrics is not None:
                metrics.utterance_overflow_count += 1
                metrics.utterance_hard_overflow_count += 1
                metrics.update_utterance_queue_depth(self.queue.qsize())
            raise UtteranceQueueFullError(
                f"Utterance queue and spill buffer exhausted "
                f"(queue={self.queue.maxsize}, spill={MAX_UTTERANCE_SPILL}) "
                f"for session {self._session_id}",
                hard_overflow=True,
            ) from exc

        if metrics is not None:
            metrics.completed_utterances_count += 1
            metrics.update_utterance_queue_depth(self.queue.qsize())

        return utterance

    def _drain_spill_into_queue(self, metrics: SessionMetrics | None = None) -> None:
        while self.overflow_spill and not self.queue.full():
            spilled = self.overflow_spill[0]
            self.queue.put_nowait(spilled)
            self.overflow_spill.popleft()
            if metrics is not None:
                metrics.completed_utterances_count += 1

        if (
            self.hard_overflow_utterance is not None
            and not self.overflow_spill
            and not self.queue.full()
        ):
            self.queue.put_nowait(self.hard_overflow_utterance)
            self.hard_overflow_utterance = None
            if metrics is not None:
                metrics.completed_utterances_count += 1

    def reset_active(self) -> None:
        self._active = False
        self._incomplete = False
        self._preroll_frames = 0
        self._frames = []

    def clear_all(self) -> None:
        self.reset_active()
        if self.hard_overflow_utterance is not None:
            self.hard_overflow_utterance.frames.clear()
            self.hard_overflow_utterance = None
        while self.overflow_spill:
            utt = self.overflow_spill.popleft()
            utt.frames.clear()
        while not self.queue.empty():
            try:
                utt = self.queue.get_nowait()
                utt.frames.clear()
                self.queue.task_done()
            except asyncio.QueueEmpty:
                break


@dataclass
class SessionState:
    """Isolated state container for one multimodal voice-agent session."""

    session_id: str
    created_at_ns: int
    vad_mode: VADMode
    vad: VADEngine
    state_machine: SpeechStateMachine
    playback: PlaybackStateManager
    utterance_buffer: UtteranceBuffer
    video_buffer: VideoFrameBuffer = field(
        default_factory=lambda: VideoFrameBuffer(capacity=DEFAULT_VIDEO_BUFFER_CAPACITY)
    )
    video_sequence_validator: VideoSequenceValidator = field(
        default_factory=VideoSequenceValidator
    )
    sequence_validator: SequenceValidator = field(default_factory=SequenceValidator)
    metrics: SessionMetrics = field(default_factory=SessionMetrics)
    audio_queue: asyncio.Queue[AudioQueueItem] = field(
        default_factory=lambda: asyncio.Queue(maxsize=DEFAULT_AUDIO_QUEUE_MAXSIZE)
    )
    audio_ws_active: bool = False
    _audio_ws_owner: object | None = field(default=None, repr=False)
    video_ws_active: bool = False
    _video_ws_owner: object | None = field(default=None, repr=False)
    audio_consumer_task: asyncio.Task[None] | None = None
    inference_coordinator: object | None = field(default=None, repr=False)
    audio_stream_incomplete: bool = False
    camera_enabled: bool = True
    backpressure_failed: bool = False
    failure_reason: str | None = None
    last_activity_ns: int = field(default_factory=time.perf_counter_ns)
    closed_event: asyncio.Event = field(default_factory=asyncio.Event)
    _close_waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = field(
        default_factory=list, repr=False
    )

    def touch(self) -> None:
        """Record activity timestamp for idle-session expiration."""
        self.last_activity_ns = time.perf_counter_ns()

    def try_claim_audio_ws(self, owner: object) -> bool:
        """Atomically check and claim audio WebSocket ownership without awaiting."""
        if self.audio_ws_active:
            return False
        self.audio_ws_active = True
        self._audio_ws_owner = owner
        self.touch()
        return True

    def release_audio_ws(self, owner: object) -> None:
        """Release audio WebSocket ownership only if the caller owns the slot."""
        if self._audio_ws_owner is owner:
            self.audio_ws_active = False
            self._audio_ws_owner = None
            self.touch()

    def try_claim_video_ws(self, owner: object) -> bool:
        """Atomically check and claim video WebSocket ownership without awaiting."""
        if self.video_ws_active:
            return False
        self.video_ws_active = True
        self._video_ws_owner = owner
        self.touch()
        return True

    def release_video_ws(self, owner: object) -> None:
        """Release video WebSocket ownership only if the caller owns the slot."""
        if self._video_ws_owner is owner:
            self.video_ws_active = False
            self._video_ws_owner = None
            self.touch()

    def mark_closed(self) -> None:
        """Signal all active connection watchers that the session has been deleted."""
        self.closed_event.set()
        for loop, ev in list(self._close_waiters):
            if not loop.is_closed():
                loop.call_soon_threadsafe(ev.set)

    async def wait_closed(self) -> None:
        """Await session closure safely on the caller's running event loop."""
        if self.closed_event.is_set():
            return
        loop = asyncio.get_running_loop()
        ev = asyncio.Event()
        entry = (loop, ev)
        self._close_waiters.append(entry)
        try:
            if self.closed_event.is_set():
                return
            await ev.wait()
        finally:
            if entry in self._close_waiters:
                self._close_waiters.remove(entry)

    async def consume_utterance(self) -> CompletedUtterance:
        """Downstream inference consumer interface: awaits next utterance and updates depth."""
        utterance = await self.utterance_buffer.queue.get()
        self.utterance_buffer.queue.task_done()
        self.utterance_buffer._drain_spill_into_queue(self.metrics)
        self.metrics.update_utterance_queue_depth(self.utterance_buffer.queue.qsize())
        return utterance

    def consume_utterance_nowait(self) -> CompletedUtterance | None:
        """Non-blocking downstream consumer pop."""
        try:
            utterance = self.utterance_buffer.queue.get_nowait()
        except asyncio.QueueEmpty:
            return None
        self.utterance_buffer.queue.task_done()
        self.utterance_buffer._drain_spill_into_queue(self.metrics)
        self.metrics.update_utterance_queue_depth(self.utterance_buffer.queue.qsize())
        return utterance

    def select_visual_context(
        self,
        start_timestamp_us: int,
        end_timestamp_us: int,
        max_frames: int = 4,
        pre_context_us: int = 1_000_000,
    ) -> FrameSelectionResult:
        """Select utterance-aligned keyframes and record selection metrics."""
        result = self.video_buffer.select_frames(
            start_timestamp_us=start_timestamp_us,
            end_timestamp_us=end_timestamp_us,
            max_frames=max_frames,
            pre_context_us=pre_context_us,
        )
        self.metrics.record_video_selection(
            candidates=result.total_candidates,
            selected=result.selected_count,
            duration_ns=result.selection_ns,
        )
        return result

    def ingest_video_frame(self, frame: VideoFrame) -> VideoPushOutcome:
        """Push a validated frame into the visual buffer and accumulate session metrics."""
        self.video_buffer.push(frame)
        outcome = self.video_buffer.last_outcome
        self.metrics.record_video_signature_ns(outcome.signature_ns)
        self.metrics.video_frames_retained = len(self.video_buffer)
        self.metrics.video_buffer_memory_bytes = self.video_buffer.retained_bytes
        self.metrics.video_stale_frames_evicted += outcome.stale_evicted
        self.metrics.video_capacity_evictions += outcome.capacity_evicted
        self.metrics.video_memory_cap_evictions += outcome.memory_cap_evicted
        self.metrics.video_frames_dropped = (
            self.metrics.video_stale_frames_evicted
            + self.metrics.video_capacity_evictions
            + self.metrics.video_memory_cap_evictions
        )
        self.metrics.video_redundant_frames_rejected += outcome.redundant_rejected
        self.metrics.video_scene_changes_detected += outcome.scene_change_detected
        self.metrics.video_invalid_frames_rejected += outcome.invalid_rejected
        return outcome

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
        self.utterance_buffer.reset_active()
        self.playback.reset()
        self.sequence_validator.reset()
        self.audio_stream_incomplete = False

    def reset(self) -> None:
        self.reset_audio_pipeline()
        self.utterance_buffer.clear_all()
        self.playback.reset()
        self.video_buffer.clear()
        self.video_sequence_validator.reset()
        self.metrics.video_frames_retained = 0
        self.metrics.video_buffer_memory_bytes = 0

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
            "video_ws_active": self.video_ws_active,
            "audio_stream_incomplete": self.audio_stream_incomplete,
            "backpressure_failed": self.backpressure_failed,
            "failure_reason": self.failure_reason,
            "metrics": self.metrics.to_dict(),
        }


class SessionCapacityError(RuntimeError):
    """Raised when active sessions reach the configured maximum."""


class SessionManager:
    """Manages creation, lookup, and cleanup of active sessions."""

    def __init__(
        self,
        silero_model_path: str | Path | None = None,
        vad_mode: VADMode = "energy",
        vad_config: VADConfig | None = None,
        audio_queue_maxsize: int = DEFAULT_AUDIO_QUEUE_MAXSIZE,
        utterance_queue_maxsize: int = DEFAULT_UTTERANCE_QUEUE_MAXSIZE,
        max_sessions: int = 32,
        session_ttl_s: float = 1800.0,
    ) -> None:
        if max_sessions <= 0:
            raise ValueError("max_sessions must be positive")
        self._silero_model_path = Path(silero_model_path) if silero_model_path else None
        self._vad_mode: VADMode = vad_mode
        self._vad_config = vad_config or VADConfig()
        self._audio_queue_maxsize = audio_queue_maxsize
        self._utterance_queue_maxsize = utterance_queue_maxsize
        self._max_sessions = max_sessions
        self._session_ttl_ns = int(max(0.0, session_ttl_s) * 1_000_000_000)
        self._sessions: dict[str, SessionState] = {}
        self._silero_ort_session: object | None = None

    @property
    def vad_mode(self) -> VADMode:
        return self._vad_mode

    def _create_vad(self) -> VADEngine:
        if self._vad_mode == "silero":
            if not self._silero_model_path or not self._silero_model_path.exists():
                raise RuntimeError(
                    "VAD_MODE='silero' requires SILERO_VAD_ONNX_PATH to point to a valid .onnx file"
                )
            if self._silero_ort_session is None:
                vad = SileroOnnxVAD(self._silero_model_path)
                self._silero_ort_session = vad._session
                return vad
            return SileroOnnxVAD(self._silero_model_path, session=self._silero_ort_session)  # type: ignore[arg-type]
        return EnergyVAD()

    def cleanup_idle_sessions(self) -> int:
        """Evict sessions with no active WebSockets whose idle age exceeds TTL."""
        if self._session_ttl_ns <= 0:
            return 0
        now_ns = time.perf_counter_ns()
        expired_ids = [
            sid
            for sid, sess in list(self._sessions.items())
            if not sess.audio_ws_active
            and not sess.video_ws_active
            and (now_ns - sess.last_activity_ns) >= self._session_ttl_ns
        ]
        removed = 0
        for sid in expired_ids:
            if self.delete_session(sid):
                removed += 1
        return removed

    def create_session(self) -> SessionState:
        self.cleanup_idle_sessions()
        if len(self._sessions) >= self._max_sessions:
            raise SessionCapacityError(
                f"Maximum active sessions ({self._max_sessions}) reached"
            )
        session_id = f"session_{uuid.uuid4().hex[:12]}"
        now_ns = time.perf_counter_ns()
        session = SessionState(
            session_id=session_id,
            created_at_ns=now_ns,
            last_activity_ns=now_ns,
            vad_mode=self._vad_mode,
            vad=self._create_vad(),
            state_machine=SpeechStateMachine(self._vad_config),
            playback=PlaybackStateManager(),
            utterance_buffer=UtteranceBuffer(
                session_id=session_id,
                queue_maxsize=self._utterance_queue_maxsize,
            ),
            audio_queue=asyncio.Queue(maxsize=self._audio_queue_maxsize),
        )
        self._sessions[session_id] = session
        return session

    def get_session(self, session_id: str) -> SessionState | None:
        session = self._sessions.get(session_id)
        if session is not None:
            session.touch()
        return session

    def delete_session(self, session_id: str) -> bool:
        session = self._sessions.pop(session_id, None)
        if session is None:
            return False
        session.mark_closed()
        coord = session.inference_coordinator
        if coord is not None and hasattr(coord, "cancel_active_turn"):
            coord.cancel_active_turn(reason="session_deleted")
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
