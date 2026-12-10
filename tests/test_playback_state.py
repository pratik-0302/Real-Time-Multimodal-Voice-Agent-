"""Unit tests for per-session playback state and turn-ID cancellation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.playback.playback_state import PlaybackStateManager


def test_playback_lifecycle_and_turn_ids() -> None:
    mgr = PlaybackStateManager()
    assert mgr.is_playing is False
    assert mgr.active_turn_id is None

    t1 = mgr.start_turn()
    assert t1 == "turn_001"
    assert mgr.on_playback_started(t1) is True
    assert mgr.is_playing is True

    mgr.on_playback_ended(t1)
    assert mgr.is_playing is False
    assert mgr.active_turn_id is None


def test_cancel_active_turn_invalidates_stale_audio() -> None:
    mgr = PlaybackStateManager()
    t1 = mgr.start_turn("turn_007")
    assert mgr.on_playback_started(t1) is True

    stop_event = mgr.cancel_active_turn(reason="user_interruption")
    assert stop_event == {
        "type": "stop_playback",
        "turn_id": "turn_007",
        "reason": "user_interruption",
    }
    assert mgr.is_playing is False
    assert mgr.active_turn_id is None
    assert mgr.is_turn_valid("turn_007") is False
    assert mgr.on_playback_started("turn_007") is False

    # A new turn starts cleanly and is valid.
    t2 = mgr.start_turn()
    assert t2 == "turn_001"
    assert mgr.is_turn_valid(t2) is True


def test_cancel_when_idle_returns_none() -> None:
    mgr = PlaybackStateManager()
    assert mgr.cancel_active_turn() is None
    assert mgr.is_playing is False
