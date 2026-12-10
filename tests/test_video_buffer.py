"""Unit tests for binary video packet parsing and bounded video frame buffer."""

import struct
import sys
from pathlib import Path
from fastapi.testclient import TestClient
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.main import app
from app.video.frame_buffer import (
    VideoFrameBuffer,
    VideoPacketError,
    parse_video_packet,
)


def _make_video_packet(
    seq: int,
    timestamp_us: int = 1_000_000,
    width: int = 640,
    height: int = 480,
    fmt_code: int = 1,
    payload: bytes = b"\xff\xd8\xff\xe0test",
) -> bytes:
    header = struct.pack(
        ">IQHHBBI", seq, timestamp_us, width, height, fmt_code, 0, len(payload)
    )
    return header + payload


def test_parse_valid_video_packet() -> None:
    raw = _make_video_packet(seq=7, timestamp_us=2_500_000, fmt_code=2)
    frame = parse_video_packet(raw)
    assert frame.sequence == 7
    assert frame.timestamp_us == 2_500_000
    assert frame.width == 640
    assert frame.height == 480
    assert frame.encoding == "image/webp"


def test_reject_invalid_video_packet() -> None:
    with pytest.raises(VideoPacketError, match="Incomplete video header"):
        parse_video_packet(b"\x00" * 10)

    bad_fmt = _make_video_packet(seq=0, fmt_code=9)
    with pytest.raises(VideoPacketError, match="Unsupported video format"):
        parse_video_packet(bad_fmt)

    bad_dims = _make_video_packet(seq=0, width=4096, height=2160)
    with pytest.raises(VideoPacketError, match="Invalid frame dimensions"):
        parse_video_packet(bad_dims)


def test_bounded_video_buffer_drops_oldest_and_expired() -> None:
    buf = VideoFrameBuffer(capacity=3, max_age_us=2_000_000)
    for seq in range(5):
        buf.push(parse_video_packet(_make_video_packet(seq=seq, timestamp_us=(seq + 1) * 300_000)))

    assert len(buf) == 3
    assert buf.dropped_count == 2
    assert [f.sequence for f in buf.recent()] == [2, 3, 4]
    assert buf.latest() is not None
    assert buf.latest().sequence == 4

    # Frame far in the future evicts expired frames by time window.
    buf.push(parse_video_packet(_make_video_packet(seq=5, timestamp_us=10_000_000)))
    assert [f.sequence for f in buf.recent()] == [5]


def test_video_websocket_ingestion() -> None:
    client = TestClient(app)
    session_id = client.post("/api/session").json()["session_id"]

    try:
        with client.websocket_connect(f"/ws/video/{session_id}") as ws:
            for seq in range(4):
                ws.send_bytes(_make_video_packet(seq=seq, timestamp_us=(seq + 1) * 500_000))

        status = client.get(f"/api/session/{session_id}").json()
        assert status["metrics"]["video_frames_received"] == 4
    finally:
        client.delete(f"/api/session/{session_id}")
