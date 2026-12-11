"""Unit and integration tests for intelligent VideoFrameBuffer and memory caps."""

from io import BytesIO
import struct
import sys
from pathlib import Path
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.main import app, session_manager
from app.video.frame_buffer import (
    MAX_VIDEO_PAYLOAD_BYTES,
    VideoFrameBuffer,
    VideoPacketError,
    VideoSequenceValidator,
    VisualBufferConfig,
    parse_video_packet,
)


def _encode_scene(seed_shift: int = 0, fmt: str = "JPEG", checker: bool = False) -> bytes:
    w, h = 160, 120
    if checker:
        yy, xx = np.mgrid[0:h, 0:w]
        arr = (((xx // 16) + (yy // 16)) % 2 * 255).astype(np.uint8)
    else:
        x = np.linspace(0, 200, w, dtype=np.int16)[None, :]
        y = np.linspace(0, 40, h, dtype=np.int16)[:, None]
        arr = np.clip(x + y + seed_shift, 0, 255).astype(np.uint8)
    rgb = np.stack([arr, arr, arr], axis=-1)
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format=fmt, quality=85)
    return buf.getvalue()


def _make_video_packet(
    seq: int,
    timestamp_us: int = 1_000_000,
    width: int = 160,
    height: int = 120,
    fmt_code: int = 1,
    payload: bytes | None = None,
) -> bytes:
    if payload is None:
        payload = _encode_scene(fmt="WEBP" if fmt_code == 2 else "JPEG")
    header = struct.pack(
        ">IQHHBBI", seq, timestamp_us, width, height, fmt_code, 0, len(payload)
    )
    return header + payload


def test_parse_valid_and_invalid_video_packets() -> None:
    raw = _make_video_packet(seq=7, timestamp_us=2_500_000, fmt_code=2)
    frame = parse_video_packet(raw)
    assert frame.sequence == 7
    assert frame.timestamp_us == 2_500_000
    assert frame.width == 160
    assert frame.height == 120
    assert frame.encoding == "image/webp"

    with pytest.raises(VideoPacketError, match="Incomplete video header"):
        parse_video_packet(b"\x00" * 10)

    with pytest.raises(VideoPacketError, match="Unsupported video format"):
        parse_video_packet(_make_video_packet(seq=0, fmt_code=9))

    with pytest.raises(VideoPacketError, match="Invalid frame dimensions"):
        parse_video_packet(_make_video_packet(seq=0, width=4096, height=2160))

    with pytest.raises(VideoPacketError, match="Invalid video payload size"):
        parse_video_packet(
            _make_video_packet(seq=0, payload=b"\x00" * (MAX_VIDEO_PAYLOAD_BYTES + 1))
        )


def test_video_sequence_and_timestamp_validator() -> None:
    v = VideoSequenceValidator()
    f0 = parse_video_packet(_make_video_packet(seq=0, timestamp_us=500_000))
    assert v.validate(f0).accepted is True
    assert v.validate(f0).status == "duplicate"

    f2 = parse_video_packet(_make_video_packet(seq=2, timestamp_us=1_000_000))
    gap_res = v.validate(f2)
    assert gap_res.status == "gap" and gap_res.missing_count == 1 and gap_res.accepted

    f1 = parse_video_packet(_make_video_packet(seq=1, timestamp_us=1_500_000))
    assert v.validate(f1).accepted is False

    f3_back = parse_video_packet(_make_video_packet(seq=3, timestamp_us=900_000))
    assert v.validate(f3_back).accepted is False


def test_static_scene_deduplication_and_periodic_heartbeat() -> None:
    buf = VideoFrameBuffer(
        config=VisualBufferConfig(
            capacity=12, max_age_us=5_000_000, max_idle_heartbeat_us=1_500_000
        )
    )
    static_jpg = _encode_scene(seed_shift=0, fmt="JPEG")

    # t=0.0s retained, t=0.5s and t=1.0s rejected as redundant, t=1.5s retained as heartbeat
    buf.push(parse_video_packet(_make_video_packet(0, 1_000_000, payload=static_jpg)))
    buf.push(parse_video_packet(_make_video_packet(1, 1_500_000, payload=static_jpg)))
    buf.push(parse_video_packet(_make_video_packet(2, 2_000_000, payload=static_jpg)))
    buf.push(parse_video_packet(_make_video_packet(3, 2_500_000, payload=static_jpg)))

    assert len(buf) == 2
    assert buf.redundant_frames_rejected == 2
    assert [f.sequence for f in buf.recent()] == [0, 3]


def test_scene_changes_return_to_earlier_scene_and_mixed_formats() -> None:
    buf = VideoFrameBuffer()
    scene_a_jpg = _encode_scene(seed_shift=0, fmt="JPEG", checker=False)
    scene_b_webp = _encode_scene(fmt="WEBP", checker=True)

    buf.push(parse_video_packet(_make_video_packet(0, 1_000_000, fmt_code=1, payload=scene_a_jpg)))
    buf.push(parse_video_packet(_make_video_packet(1, 1_200_000, fmt_code=2, payload=scene_b_webp)))
    buf.push(parse_video_packet(_make_video_packet(2, 1_400_000, fmt_code=1, payload=scene_a_jpg)))

    assert len(buf) == 3
    assert buf.scene_changes_detected == 2
    assert [f.encoding for f in buf.recent()] == ["image/jpeg", "image/webp", "image/jpeg"]
    assert buf.latest() is not None and buf.latest().sequence == 2


def test_stale_capacity_and_eviction_priority_preserves_scene_changes() -> None:
    buf = VideoFrameBuffer(
        config=VisualBufferConfig(
            capacity=3,
            max_age_us=2_000_000,
            max_idle_heartbeat_us=100_000,  # allow every frame to be retained
        )
    )
    scene_a = _encode_scene(seed_shift=0, checker=False)
    scene_b = _encode_scene(checker=True)

    # seq 0: initial (non-scene-change), seq 1: scene change, seq 2: non-scene-change
    buf.push(parse_video_packet(_make_video_packet(0, 1_000_000, payload=scene_a)))
    buf.push(parse_video_packet(_make_video_packet(1, 1_200_000, payload=scene_b)))
    buf.push(parse_video_packet(_make_video_packet(2, 1_400_000, payload=scene_b)))

    # seq 3 forces capacity eviction; oldest non-scene-change (seq 0) is evicted, keeping seq 1!
    evicted = buf.push(parse_video_packet(_make_video_packet(3, 1_600_000, payload=scene_b)))
    assert evicted is True
    assert buf.capacity_evictions == 1
    assert [f.sequence for f in buf.recent()] == [1, 2, 3]

    # Far future frame triggers stale eviction for all older frames.
    buf.push(parse_video_packet(_make_video_packet(4, 10_000_000, payload=scene_b)))
    assert buf.stale_frames_evicted == 3
    assert [f.sequence for f in buf.recent()] == [4]
    assert buf.dropped_count == buf.stale_frames_evicted + buf.capacity_evictions + buf.memory_cap_evictions


def test_memory_cap_oversized_and_invalid_image_handling() -> None:
    sample = _encode_scene(checker=True)
    # Allow only ~2 frames worth of bytes in max_buffer_bytes
    cap_bytes = len(sample) * 2 + 10
    buf = VideoFrameBuffer(
        config=VisualBufferConfig(
            capacity=10,
            max_buffer_bytes=cap_bytes,
            max_idle_heartbeat_us=100_000,
        )
    )

    buf.push(parse_video_packet(_make_video_packet(0, 1_000_000, payload=sample)))
    buf.push(parse_video_packet(_make_video_packet(1, 1_200_000, payload=sample)))
    assert buf.retained_bytes <= cap_bytes

    # 3rd frame exceeds memory cap -> evicts oldest without exceeding cap
    buf.push(parse_video_packet(_make_video_packet(2, 1_400_000, payload=sample)))
    assert buf.memory_cap_evictions == 1
    assert buf.retained_bytes <= cap_bytes
    assert len(buf) == 2

    # Single oversized payload is rejected without evicting existing retained frames
    oversized = _encode_scene(checker=False) + b"\x00" * (cap_bytes + 500)
    assert buf.push(parse_video_packet(_make_video_packet(3, 1_600_000, payload=oversized))) is False
    assert len(buf) == 2
    assert buf.invalid_frames_rejected == 1

    # Corrupted JPEG payload is rejected safely without crashing
    assert buf.push(parse_video_packet(_make_video_packet(4, 1_800_000, payload=b"\xff\xd8bad"))) is False
    assert len(buf) == 2
    assert buf.invalid_frames_rejected == 2


def test_video_websocket_ingestion_and_session_reset_metrics() -> None:
    client = TestClient(app)
    session_id = client.post("/api/session").json()["session_id"]

    try:
        static_jpg = _encode_scene(seed_shift=0, fmt="JPEG")
        scene_b_webp = _encode_scene(fmt="WEBP", checker=True)
        with client.websocket_connect(f"/ws/video/{session_id}") as ws:
            ws.send_bytes(_make_video_packet(0, 1_000_000, fmt_code=1, payload=static_jpg))
            ws.send_bytes(_make_video_packet(1, 1_500_000, fmt_code=1, payload=static_jpg))  # redundant
            ws.send_bytes(_make_video_packet(2, 2_000_000, fmt_code=2, payload=scene_b_webp))  # scene change

        metrics = client.get(f"/api/session/{session_id}").json()["metrics"]
        assert metrics["video_frames_received"] == 3
        assert metrics["video_frames_retained"] == 2
        assert metrics["video_redundant_frames_rejected"] == 1
        assert metrics["video_scene_changes_detected"] == 1
        assert metrics["video_buffer_memory_bytes"] == len(static_jpg) + len(scene_b_webp)
        assert metrics["video_signature_extraction"]["count"] == 3
    finally:
        assert client.delete(f"/api/session/{session_id}").status_code == 200


def test_cumulative_video_metrics_survive_session_reset() -> None:
    client = TestClient(app)
    session_id = client.post("/api/session").json()["session_id"]
    session = session_manager.get_session(session_id)
    assert session is not None

    try:
        initial = client.get(f"/api/session/{session_id}").json()["metrics"]
        assert initial["video_frames_received"] == 0
        assert initial["video_frames_retained"] == 0
        assert initial["video_redundant_frames_rejected"] == 0
        assert initial["video_scene_changes_detected"] == 0
        assert initial["video_buffer_memory_bytes"] == 0
        assert initial["video_frames_dropped"] == 0

        static_jpg = _encode_scene(seed_shift=0, fmt="JPEG")
        scene_b_webp = _encode_scene(fmt="WEBP", checker=True)

        with client.websocket_connect(f"/ws/video/{session_id}") as ws:
            ws.send_bytes(_make_video_packet(0, 1_000_000, fmt_code=1, payload=static_jpg))
            ws.send_bytes(_make_video_packet(1, 1_500_000, fmt_code=1, payload=static_jpg))
            ws.send_bytes(_make_video_packet(2, 2_000_000, fmt_code=2, payload=scene_b_webp))

        mid = client.get(f"/api/session/{session_id}").json()["metrics"]
        assert mid["video_frames_received"] == 3
        assert mid["video_frames_retained"] == 2
        assert mid["video_redundant_frames_rejected"] == 1
        assert mid["video_scene_changes_detected"] == 1
        assert mid["video_buffer_memory_bytes"] == len(static_jpg) + len(scene_b_webp)

        # Resetting clears retained frames and gauges, but preserves cumulative counters
        session.reset()
        assert len(session.video_buffer) == 0
        after_reset = client.get(f"/api/session/{session_id}").json()["metrics"]
        assert after_reset["video_frames_retained"] == 0
        assert after_reset["video_buffer_memory_bytes"] == 0
        assert after_reset["video_frames_received"] == 3
        assert after_reset["video_redundant_frames_rejected"] == 1
        assert after_reset["video_scene_changes_detected"] == 1

        # Reconnect and push more frames: cumulative counters increment without double-counting
        with client.websocket_connect(f"/ws/video/{session_id}") as ws:
            ws.send_bytes(_make_video_packet(0, 3_000_000, fmt_code=1, payload=static_jpg))
            ws.send_bytes(_make_video_packet(1, 3_500_000, fmt_code=1, payload=static_jpg))

        final = client.get(f"/api/session/{session_id}").json()["metrics"]
        assert final["video_frames_received"] == 5
        assert final["video_frames_retained"] == 1
        assert final["video_redundant_frames_rejected"] == 2
        assert final["video_scene_changes_detected"] == 1
        assert final["video_buffer_memory_bytes"] == len(static_jpg)
    finally:
        assert client.delete(f"/api/session/{session_id}").status_code == 200


def test_video_ws_ownership_and_outcome_delta_accounting() -> None:
    client = TestClient(app)
    session_id = client.post("/api/session").json()["session_id"]
    session = session_manager.get_session(session_id)
    assert session is not None

    try:
        # 1. Atomic ownership claim & non-owner release protection
        owner_a = object()
        owner_b = object()
        assert session.try_claim_video_ws(owner_a) is True
        assert session.try_claim_video_ws(owner_b) is False
        session.release_video_ws(owner_b)
        assert session.video_ws_active is True
        session.release_video_ws(owner_a)
        assert session.video_ws_active is False

        # 2. Configure tight capacity=2 and max_age_us=1_000_000 to exercise evictions + rejections
        session.video_buffer = VideoFrameBuffer(
            VisualBufferConfig(capacity=2, max_age_us=1_000_000)
        )
        scene_a = _encode_scene(seed_shift=0, fmt="JPEG")
        scene_b = _encode_scene(fmt="WEBP", checker=True)
        scene_c = _encode_scene(seed_shift=80, fmt="JPEG")

        with client.websocket_connect(f"/ws/video/{session_id}") as ws:
            ws.send_bytes(_make_video_packet(0, 1_000_000, fmt_code=1, payload=scene_a))  # retained
            ws.send_bytes(_make_video_packet(1, 1_100_000, fmt_code=1, payload=b"\xff\xd8bad"))  # invalid
            ws.send_bytes(_make_video_packet(2, 1_200_000, fmt_code=1, payload=scene_a))  # redundant
            ws.send_bytes(_make_video_packet(3, 1_400_000, fmt_code=2, payload=scene_b))  # scene change
            ws.send_bytes(_make_video_packet(4, 1_600_000, fmt_code=1, payload=scene_c))  # capacity eviction
            ws.send_bytes(_make_video_packet(5, 3_000_000, fmt_code=1, payload=scene_a))  # stale evictions (2)

        m = client.get(f"/api/session/{session_id}").json()["metrics"]
        assert m["video_frames_received"] == 6
        assert m["video_invalid_frames_rejected"] == 1
        assert m["video_redundant_frames_rejected"] == 1
        assert m["video_scene_changes_detected"] >= 1
        assert m["video_capacity_evictions"] == 1
        assert m["video_stale_frames_evicted"] == 2
        assert m["video_frames_dropped"] == 3
        assert m["video_frames_retained"] == 1

        # 3. Reset + reconnect + one more invalid frame: cumulative deltas preserved, no double count
        session.reset()
        with client.websocket_connect(f"/ws/video/{session_id}") as ws:
            ws.send_bytes(_make_video_packet(0, 4_000_000, fmt_code=1, payload=b"\xff\xd8bad"))

        m2 = client.get(f"/api/session/{session_id}").json()["metrics"]
        assert m2["video_frames_received"] == 7
        assert m2["video_invalid_frames_rejected"] == 2
        assert m2["video_redundant_frames_rejected"] == 1
        assert m2["video_capacity_evictions"] == 1
        assert m2["video_stale_frames_evicted"] == 2
        assert m2["video_frames_dropped"] == 3
        assert m2["video_frames_retained"] == 0
    finally:
        assert client.delete(f"/api/session/{session_id}").status_code == 200
        assert client.get("/health").json()["active_sessions"] == 0
