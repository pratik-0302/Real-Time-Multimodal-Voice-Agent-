"""Four-state speech state machine with hysteresis, pre-roll, hangover, and fast barge-in."""

from dataclasses import dataclass, field
from enum import Enum
from app.audio.packet_parser import AudioPacket
from app.audio.ring_buffer import AudioRingBuffer, DEFAULT_PREROLL_FRAMES


class SpeechState(str, Enum):
    SILENCE = "SILENCE"
    SPEECH_START = "SPEECH_START"
    SPEAKING = "SPEAKING"
    ENDPOINT_PENDING = "ENDPOINT_PENDING"
    SPEECH_END = "SPEECH_END"


@dataclass(frozen=True, slots=True)
class VADConfig:
    entry_threshold: float = 0.50
    exit_threshold: float = 0.35
    normal_confirm_frames: int = 3
    barge_in_confirm_frames: int = 2
    barge_in_threshold: float = 0.50
    hangover_frames: int = 4  # 4 * 32 ms = 128 ms
    preroll_frames: int = DEFAULT_PREROLL_FRAMES  # 8 * 32 ms = 256 ms
    max_utterance_frames: int = 937  # ~30 seconds @ 32 ms/frame


@dataclass(frozen=True, slots=True)
class StateTransitionResult:
    state: SpeechState
    emitted_events: list[str] = field(default_factory=list)
    forwarded_frames: list[AudioPacket] = field(default_factory=list)
    end_reason: str | None = None


class SpeechStateMachine:
    """Per-session speech state machine driving speech_start, speech_end, and barge_in."""

    def __init__(self, config: VADConfig | None = None) -> None:
        self._config = config or VADConfig()
        self._ring_buffer = AudioRingBuffer(capacity=self._config.preroll_frames)
        self._state = SpeechState.SILENCE
        self._confirm_count = 0
        self._hangover_count = 0
        self._utterance_frames = 0

    @property
    def state(self) -> SpeechState:
        return self._state

    def reset(self) -> None:
        """Reset state machine and pre-roll buffer for a new session or turn."""
        self._ring_buffer.clear()
        self._state = SpeechState.SILENCE
        self._confirm_count = 0
        self._hangover_count = 0
        self._utterance_frames = 0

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
                    preroll = self._ring_buffer.flush(exclude_sequence=frame.sequence)
                    forwarded = [*preroll, frame]
                    self._confirm_count = 0
                    self._hangover_count = 0
                    # Count only confirmed speech frames, not pre-roll, toward max utterance duration.
                    self._utterance_frames = 1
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
                    self._reset_to_silence()
                    return StateTransitionResult(
                        state=SpeechState.SPEECH_END,
                        emitted_events=["speech_end"],
                        forwarded_frames=[frame],
                        end_reason="hangover_complete",
                    )
                return StateTransitionResult(
                    state=SpeechState.ENDPOINT_PENDING,
                    forwarded_frames=[frame],
                )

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
            return StateTransitionResult(
                state=SpeechState.SPEAKING,
                forwarded_frames=[frame],
            )

        self._hangover_count += 1
        if self._hangover_count >= cfg.hangover_frames:
            self._reset_to_silence()
            return StateTransitionResult(
                state=SpeechState.SPEECH_END,
                emitted_events=["speech_end"],
                forwarded_frames=[frame],
                end_reason="hangover_complete",
            )

        return StateTransitionResult(
            state=SpeechState.ENDPOINT_PENDING,
            forwarded_frames=[frame],
        )

    def _reset_to_silence(self) -> None:
        self._state = SpeechState.SILENCE
        self._confirm_count = 0
        self._hangover_count = 0
        self._utterance_frames = 0
        self._ring_buffer.clear()
