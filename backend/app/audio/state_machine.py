"""Four-state speech state machine with hysteresis, pre-roll, hangover, and fast barge-in."""

from dataclasses import dataclass, field
from enum import Enum
import math
from app.audio.packet_parser import AudioPacket
from app.audio.ring_buffer import AudioRingBuffer, DEFAULT_PREROLL_FRAMES

FRAME_DURATION_MS = 32


class SpeechState(str, Enum):
    SILENCE = "SILENCE"
    SPEECH_START = "SPEECH_START"
    SPEAKING = "SPEAKING"
    ENDPOINT_PENDING = "ENDPOINT_PENDING"
    SPEECH_END = "SPEECH_END"


@dataclass(frozen=True, slots=True)
class VADConfig:
    entry_threshold: float = 0.55
    exit_threshold: float = 0.40
    normal_confirm_frames: int = 3
    barge_in_confirm_frames: int = 2
    barge_in_threshold: float = 0.55
    hangover_frames: int = 8  # 8 * 32 ms = 256 ms
    min_utterance_ms: int = 200  # Minimum voiced speech duration (7 frames = 224 ms)
    preroll_frames: int = DEFAULT_PREROLL_FRAMES  # 8 * 32 ms = 256 ms
    max_utterance_frames: int = 937  # ~30 seconds @ 32 ms/frame

    @property
    def min_speech_frames(self) -> int:
        if self.min_utterance_ms <= 0:
            return 0
        return math.ceil(self.min_utterance_ms / FRAME_DURATION_MS)


LEGACY_VAD_CONFIG = VADConfig(
    entry_threshold=0.50,
    exit_threshold=0.35,
    normal_confirm_frames=3,
    barge_in_confirm_frames=2,
    barge_in_threshold=0.50,
    hangover_frames=4,
    min_utterance_ms=0,
)


@dataclass(frozen=True, slots=True)
class StateTransitionResult:
    state: SpeechState
    emitted_events: list[str] = field(default_factory=list)
    forwarded_frames: list[AudioPacket] = field(default_factory=list)
    end_reason: str | None = None
    rejected_short_utterance: bool = False


class SpeechStateMachine:
    """Per-session speech state machine driving speech_start, speech_end, and barge_in."""

    def __init__(self, config: VADConfig | None = None) -> None:
        self._config = config or VADConfig()
        self._ring_buffer = AudioRingBuffer(capacity=self._config.preroll_frames)
        self._state = SpeechState.SILENCE
        self._confirm_count = 0
        self._hangover_count = 0
        self._utterance_frames = 0
        self._voiced_frames = 0

    @property
    def state(self) -> SpeechState:
        return self._state

    @property
    def config(self) -> VADConfig:
        return self._config

    @property
    def diagnostic_phase(self) -> str:
        """Return simplified diagnostic phase: SILENCE, CONFIRMING, or SPEAKING."""
        if self._state == SpeechState.SILENCE:
            return "CONFIRMING" if self._confirm_count > 0 else "SILENCE"
        return "SPEAKING"

    @property
    def voiced_frames(self) -> int:
        return self._voiced_frames

    @property
    def hangover_count(self) -> int:
        return self._hangover_count

    @property
    def utterance_duration_ms(self) -> int:
        return self._utterance_frames * FRAME_DURATION_MS

    def reset(self) -> None:
        """Reset state machine and pre-roll buffer for a new session or turn."""
        self._ring_buffer.clear()
        self._state = SpeechState.SILENCE
        self._confirm_count = 0
        self._hangover_count = 0
        self._utterance_frames = 0
        self._voiced_frames = 0

    def process_frame(
        self,
        frame: AudioPacket,
        speech_probability: float,
        is_ai_playing: bool = False,
    ) -> StateTransitionResult:
        """Advance the state machine by one 32 ms audio frame."""
        cfg = self._config

        if self._state == SpeechState.SILENCE:
            self._ring_buffer.push(frame)
            threshold = (
                cfg.barge_in_threshold if is_ai_playing else cfg.entry_threshold
            )
            needed = (
                cfg.barge_in_confirm_frames
                if is_ai_playing
                else cfg.normal_confirm_frames
            )

            if speech_probability >= threshold:
                self._confirm_count += 1
                if self._confirm_count >= needed:
                    confirmed = self._confirm_count
                    preroll = self._ring_buffer.flush(exclude_sequence=frame.sequence)
                    forwarded = [*preroll, frame]
                    self._confirm_count = 0
                    self._hangover_count = 0
                    # Count confirmed speech frames (excluding pre-roll) toward duration limits.
                    self._utterance_frames = confirmed
                    self._voiced_frames = confirmed
                    self._state = SpeechState.SPEAKING

                    events = ["speech_start"]
                    if is_ai_playing:
                        events.append("barge_in")

                    return StateTransitionResult(
                        state=SpeechState.SPEECH_START,
                        emitted_events=events,
                        forwarded_frames=forwarded,
                    )
            else:
                self._confirm_count = 0

            return StateTransitionResult(state=SpeechState.SILENCE)

        if self._state == SpeechState.SPEAKING:
            self._utterance_frames += 1
            if self._utterance_frames >= cfg.max_utterance_frames:
                self._reset_to_silence()
                return StateTransitionResult(
                    state=SpeechState.SPEECH_END,
                    emitted_events=["speech_end"],
                    forwarded_frames=[frame],
                    end_reason="max_utterance_duration",
                )

            if speech_probability < cfg.exit_threshold:
                self._state = SpeechState.ENDPOINT_PENDING
                self._hangover_count = 1
                if self._hangover_count >= cfg.hangover_frames:
                    return self._complete_hangover([frame])
                return StateTransitionResult(
                    state=SpeechState.ENDPOINT_PENDING,
                    forwarded_frames=[frame],
                )

            self._voiced_frames += 1
            return StateTransitionResult(
                state=SpeechState.SPEAKING,
                forwarded_frames=[frame],
            )

        # SpeechState.ENDPOINT_PENDING
        self._utterance_frames += 1
        if self._utterance_frames >= cfg.max_utterance_frames:
            self._reset_to_silence()
            return StateTransitionResult(
                state=SpeechState.SPEECH_END,
                emitted_events=["speech_end"],
                forwarded_frames=[frame],
                end_reason="max_utterance_duration",
            )

        if speech_probability >= cfg.exit_threshold:
            self._state = SpeechState.SPEAKING
            self._hangover_count = 0
            self._voiced_frames += 1
            return StateTransitionResult(
                state=SpeechState.SPEAKING,
                forwarded_frames=[frame],
            )

        self._hangover_count += 1
        if self._hangover_count >= cfg.hangover_frames:
            return self._complete_hangover([frame])

        return StateTransitionResult(
            state=SpeechState.ENDPOINT_PENDING,
            forwarded_frames=[frame],
        )

    def _complete_hangover(self, forwarded: list[AudioPacket]) -> StateTransitionResult:
        too_short = (
            self._config.min_speech_frames > 0
            and self._voiced_frames < self._config.min_speech_frames
        )
        self._reset_to_silence()
        if too_short:
            return StateTransitionResult(
                state=SpeechState.SILENCE,
                emitted_events=["short_utterance_rejected"],
                forwarded_frames=[],
                end_reason="below_min_duration",
                rejected_short_utterance=True,
            )
        return StateTransitionResult(
            state=SpeechState.SPEECH_END,
            emitted_events=["speech_end"],
            forwarded_frames=forwarded,
            end_reason="hangover_complete",
        )

    def _reset_to_silence(self) -> None:
        self._state = SpeechState.SILENCE
        self._confirm_count = 0
        self._hangover_count = 0
        self._utterance_frames = 0
        self._voiced_frames = 0
        self._ring_buffer.clear()
