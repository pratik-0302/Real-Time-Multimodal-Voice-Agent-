"""Per-session playback state and turn-ID cancellation coordinator."""

from collections import deque


class PlaybackStateManager:
    """Tracks AI playback state and invalidates cancelled turn IDs."""

    def __init__(self, max_cancelled_history: int = 128) -> None:
        self._turn_counter = 0
        self._active_turn_id: str | None = None
        self._is_playing = False
        self._cancelled_order: deque[str] = deque(maxlen=max_cancelled_history)
        self._cancelled_turns: set[str] = set()

    @property
    def active_turn_id(self) -> str | None:
        return self._active_turn_id

    @property
    def is_playing(self) -> bool:
        return self._is_playing

    def start_turn(self, turn_id: str | None = None) -> str:
        """Register a new AI response turn and return its turn_id."""
        if turn_id is None:
            self._turn_counter += 1
            turn_id = f"turn_{self._turn_counter:03d}"
        self._active_turn_id = turn_id
        return turn_id

    def on_playback_started(self, turn_id: str) -> bool:
        """Record playback start; returns False if turn_id was already cancelled."""
        if turn_id in self._cancelled_turns:
            return False
        self._active_turn_id = turn_id
        self._is_playing = True
        return True

    def on_playback_ended(self, turn_id: str) -> None:
        """Record playback completion for the active turn."""
        if self._active_turn_id == turn_id:
            self._is_playing = False
            self._active_turn_id = None

    def cancel_active_turn(
        self, reason: str = "user_interruption"
    ) -> dict[str, str] | None:
        """Cancel the active turn and return a stop_playback event payload if active."""
        turn_id = self._active_turn_id
        if turn_id is None:
            self._is_playing = False
            return None

        self._record_cancelled(turn_id)
        self._active_turn_id = None
        self._is_playing = False
        return {
            "type": "stop_playback",
            "turn_id": turn_id,
            "reason": reason,
        }

    def is_turn_valid(self, turn_id: str) -> bool:
        """Return False if turn_id has been cancelled (reject stale audio)."""
        return turn_id not in self._cancelled_turns

    def reset(self) -> None:
        """Reset all playback and turn state."""
        self._turn_counter = 0
        self._active_turn_id = None
        self._is_playing = False
        self._cancelled_order.clear()
        self._cancelled_turns.clear()

    def _record_cancelled(self, turn_id: str) -> None:
        if len(self._cancelled_order) == self._cancelled_order.maxlen:
            evicted = self._cancelled_order.popleft()
            self._cancelled_turns.discard(evicted)
        self._cancelled_order.append(turn_id)
        self._cancelled_turns.add(turn_id)
