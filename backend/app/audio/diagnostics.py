"""Configurable frame-level VAD diagnostic logger (no raw audio logged)."""

import logging
import os

from app.audio.state_machine import SpeechStateMachine, StateTransitionResult
from app.audio.vad import VADResult

diag_logger = logging.getLogger("app.audio.diagnostics")

_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})


def is_vad_diagnostics_enabled() -> bool:
    """Return True when VAD_DIAGNOSTICS is explicitly enabled."""
    return os.getenv("VAD_DIAGNOSTICS", "false").strip().lower() in _TRUTHY_VALUES


def _ensure_handler() -> None:
    diag_logger.setLevel(logging.INFO)
    if not diag_logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
        diag_logger.addHandler(handler)


class VADFrameDiagnostics:
    """Logs frame-level VAD metrics on state changes or at a sampling interval."""

    def __init__(
        self,
        sample_interval_frames: int | None = None,
        enabled: bool | None = None,
    ) -> None:
        self._enabled = (
            is_vad_diagnostics_enabled() if enabled is None else enabled
        )
        if sample_interval_frames is None:
            raw = os.getenv("VAD_DIAG_LOG_INTERVAL", "16")
            sample_interval_frames = max(1, int(raw))
        if sample_interval_frames <= 0:
            raise ValueError("sample_interval_frames must be positive")
        self._sample_interval = sample_interval_frames
        self._frame_count = 0
        self._last_phase: str | None = None

        if self._enabled:
            _ensure_handler()

    @property
    def enabled(self) -> bool:
        return self._enabled

    def maybe_log(
        self,
        *,
        session_id: str,
        timestamp_us: int,
        vad_result: VADResult,
        state_machine: SpeechStateMachine,
        transition: StateTransitionResult,
    ) -> bool:
        """Emit a structured INFO log on phase change, emitted events, or sampling interval."""
        if not self._enabled:
            return False

        self._frame_count += 1
        phase = state_machine.diagnostic_phase
        phase_changed = self._last_phase is not None and phase != self._last_phase
        has_events = bool(transition.emitted_events)
        interval_hit = (self._frame_count % self._sample_interval) == 0

        self._last_phase = phase

        if not (phase_changed or has_events or interval_hit):
            return False

        cfg = state_machine.config
        rms_str = f"{vad_result.rms:.5f}" if vad_result.rms is not None else "n/a"
        diag_logger.info(
            "vad_diag session_id=%s timestamp_us=%d rms=%s prob=%.4f state=%s "
            "entry_th=%.2f exit_th=%.2f voiced_frames=%d hangover=%d utt_ms=%d events=%s",
            session_id,
            timestamp_us,
            rms_str,
            vad_result.probability,
            phase,
            cfg.entry_threshold,
            cfg.exit_threshold,
            state_machine.voiced_frames,
            state_machine.hangover_count,
            state_machine.utterance_duration_ms,
            transition.emitted_events,
        )
        return True
