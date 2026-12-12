from __future__ import annotations

import time
from app.session import SessionManager


def test_idle_session_without_websockets_is_evicted_on_ttl() -> None:
    mgr = SessionManager(vad_mode="energy", max_sessions=2, session_ttl_s=0.05)
    s1 = mgr.create_session()
    s2 = mgr.create_session()
    # Backdate s1 activity past TTL
    s1.last_activity_ns = time.perf_counter_ns() - 200_000_000

    # Creating s3 should evict expired idle s1 and succeed without SessionCapacityError
    s3 = mgr.create_session()
    assert mgr.get_session(s1.session_id) is None
    assert mgr.get_session(s2.session_id) is not None
    assert mgr.get_session(s3.session_id) is not None


def test_active_websocket_session_is_not_evicted_by_idle_ttl() -> None:
    mgr = SessionManager(vad_mode="energy", max_sessions=2, session_ttl_s=0.05)
    s1 = mgr.create_session()
    s1.try_claim_audio_ws(object())
    s1.last_activity_ns = time.perf_counter_ns() - 200_000_000

    removed = mgr.cleanup_idle_sessions()
    assert removed == 0
    assert mgr.get_session(s1.session_id) is not None


def test_get_session_touches_last_activity() -> None:
    mgr = SessionManager(vad_mode="energy", max_sessions=2, session_ttl_s=0.05)
    s1 = mgr.create_session()
    old_ts = time.perf_counter_ns() - 200_000_000
    s1.last_activity_ns = old_ts

    fetched = mgr.get_session(s1.session_id)
    assert fetched is s1
    assert s1.last_activity_ns > old_ts
    assert mgr.cleanup_idle_sessions() == 0
