"""Deterministic unit tests for utterance-aligned keyframe selection."""

from io import BytesIO
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.audio.state_machine import SpeechStateMachine
from app.audio.vad import EnergyVAD
from app.playback.playback_state import PlaybackStateManager
from app.session import SessionState, UtteranceBuffer
from app.video.frame_buffer import VideoFrame, VideoFrameBuffer, VisualBufferConfig


def _scene_bytes(mode: str, fmt: str = "JPEG") -> bytes:
    w, h = 160, 120
    yy, xx = np.mgrid[0:h, 0:w]
    if mode == "gradient":
        arr = ((xx * 200 // w) + (yy * 40 // h)).astype(np.uint8)
    elif mode == "checker":
        arr = (((xx // 16) + (yy // 16)) % 2 * 255).astype(np.uint8)
    elif mode == "stripes":
        arr = ((yy // 10 % 2) * 240).astype(np.uint8)
    elif mode == "bright_box":
        arr = np.full((h, w), 30, dtype=np.uint8)
        arr[20:100, 30:130] = 240
    elif mode == "dark_box":
        arr = np.full((h, w), 220, dtype=np.uint8)
        arr[20:100, 30:130] = 10
    else:
        arr = np.full((h, w), 120, dtype=np.uint8)
    rgb = np.stack([arr, arr, arr], axis=-1)
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format=fmt, quality=85)
    return buf.getvalue()


def _vf(seq: int, ts_us: int, mode: str = "gradient", fmt: str = "JPEG") -> VideoFrame:
    return VideoFrame(
        sequence=seq,
        timestamp_us=ts_us,
        width=160,
        height=120,
        encoding="image/webp" if fmt == "WEBP" else "image/jpeg",
        payload=_scene_bytes(mode, fmt=fmt),
    )


def test_empty_buffer_selection() -> None:
    buf = VideoFrameBuffer()
    res = buf.select_frames(1_000_000, 2_000_000, max_frames=4)
    assert res.frames == []
    assert res.reasons == []
    assert res.total_candidates == 0
    assert res.selected_count == 0
    assert res.requested_start_us == 1_000_000
    assert res.requested_end_us == 2_000_000
    assert res.window_start_us == 0


def test_single_frame_inside_and_frames_outside_window() -> None:
    buf = VideoFrameBuffer(VisualBufferConfig(max_idle_heartbeat_us=100_000))
    buf.push(_vf(0, 500_000, "gradient"))
    buf.push(_vf(1, 2_000_000, "checker"))
    buf.push(_vf(2, 4_000_000, "stripes"))

    res = buf.select_frames(1_800_000, 2_500_000, max_frames=4, pre_context_us=500_000)
    assert [f.frame.sequence for f in res.frames] == [1]
    assert res.total_candidates == 1
    assert res.selected_count == 1


def test_pre_utterance_context_inclusion_and_zero_pre_context() -> None:
    buf = VideoFrameBuffer(VisualBufferConfig(max_idle_heartbeat_us=100_000))
    buf.push(_vf(0, 1_500_000, "gradient"))
    buf.push(_vf(1, 2_200_000, "checker"))

    with_pre = buf.select_frames(2_000_000, 2_500_000, max_frames=4, pre_context_us=1_000_000)
    assert [f.frame.sequence for f in with_pre.frames] == [0, 1]
    assert with_pre.window_start_us == 1_000_000

    no_pre = buf.select_frames(2_000_000, 2_500_000, max_frames=4, pre_context_us=0)
    assert [f.frame.sequence for f in no_pre.frames] == [1]
    assert no_pre.window_start_us == 2_000_000


def test_scene_change_preference_chronological_and_max_limit() -> None:
    buf = VideoFrameBuffer(VisualBufferConfig(capacity=12, max_idle_heartbeat_us=200_000))
    # Mix static heartbeat frames and distinct scene changes across 1.0s..3.2s
    buf.push(_vf(0, 1_000_000, "gradient"))
    buf.push(_vf(1, 1_300_000, "gradient"))
    buf.push(_vf(2, 1_600_000, "checker"))  # scene change
    buf.push(_vf(3, 1_900_000, "checker"))
    buf.push(_vf(4, 2_200_000, "stripes"))  # scene change
    buf.push(_vf(5, 2_500_000, "stripes"))
    buf.push(_vf(6, 2_800_000, "bright_box", fmt="WEBP"))  # scene change (WebP)

    res = buf.select_frames(1_000_000, 3_000_000, max_frames=3, pre_context_us=0)
    assert res.selected_count == 3
    assert [f.frame.sequence for f in res.frames] == [2, 4, 6]
    assert res.reasons == ["scene_change", "scene_change", "scene_change"]
    assert res.frames == sorted(res.frames, key=lambda x: x.frame.timestamp_us)


def test_multiple_scene_changes_exceeding_max_frames_uses_temporal_spread() -> None:
    buf = VideoFrameBuffer(VisualBufferConfig(capacity=12, max_idle_heartbeat_us=100_000))
    modes = ["gradient", "checker", "stripes", "bright_box", "dark_box", "checker"]
    for idx, mode in enumerate(modes):
        buf.push(_vf(idx, 1_000_000 + idx * 400_000, mode))

    res = buf.select_frames(1_000_000, 3_500_000, max_frames=3, pre_context_us=0)
    assert res.selected_count == 3
    assert all(r == "scene_change" for r in res.reasons)
    seqs = [f.frame.sequence for f in res.frames]
    assert seqs == sorted(seqs)


def test_all_similar_frames_selects_single_representative_heartbeat() -> None:
    buf = VideoFrameBuffer(VisualBufferConfig(capacity=12, max_idle_heartbeat_us=500_000))
    for i in range(6):
        buf.push(_vf(i, 1_000_000 + i * 600_000, "gradient"))

    # Buffer retains all 6 heartbeats, but selection avoids packing redundant copies.
    assert len(buf) == 6
    res = buf.select_frames(1_000_000, 4_500_000, max_frames=3, pre_context_us=0)
    assert res.total_candidates == 6
    assert res.selected_count == 1
    assert res.reasons == ["heartbeat"]
    assert res.frames[0].frame.sequence == 5


def test_determinism_and_non_mutation() -> None:
    buf = VideoFrameBuffer(VisualBufferConfig(capacity=12, max_idle_heartbeat_us=200_000))
    for i, mode in enumerate(["gradient", "checker", "stripes", "bright_box", "dark_box"]):
        buf.push(_vf(i, 1_000_000 + i * 300_000, mode))

    before_entries = buf.retained_entries()
    r1 = buf.select_frames(1_000_000, 2_500_000, max_frames=3)
    r2 = buf.select_frames(1_000_000, 2_500_000, max_frames=3)

    assert [f.frame.sequence for f in r1.frames] == [f.frame.sequence for f in r2.frames]
    assert r1.reasons == r2.reasons
    assert buf.retained_entries() == before_entries


def test_invalid_arguments_raise_value_error() -> None:
    buf = VideoFrameBuffer()
    with pytest.raises(ValueError, match="max_frames"):
        buf.select_frames(0, 1000, max_frames=0)
    with pytest.raises(ValueError, match="pre_context_us"):
        buf.select_frames(0, 1000, max_frames=2, pre_context_us=-1)
    with pytest.raises(ValueError, match="Timestamps"):
        buf.select_frames(-1, 1000, max_frames=2)
    with pytest.raises(ValueError, match="end_timestamp_us"):
        buf.select_frames(2000, 1000, max_frames=2)


def test_session_select_visual_context_records_metrics() -> None:
    session = SessionState(
        session_id="session_vis",
        created_at_ns=1,
        vad_mode="energy",
        vad=EnergyVAD(),
        state_machine=SpeechStateMachine(),
        playback=PlaybackStateManager(),
        utterance_buffer=UtteranceBuffer("session_vis"),
    )
    session.video_buffer.push(_vf(0, 1_000_000, "gradient"))
    session.video_buffer.push(_vf(1, 1_500_000, "checker", fmt="WEBP"))

    res = session.select_visual_context(1_200_000, 1_800_000, max_frames=4)
    assert res.selected_count == 2
    assert session.metrics.video_selection_calls == 1
    assert session.metrics.video_selection_candidates_total == 2
    assert session.metrics.video_frames_selected == 2
    assert session.metrics.video_empty_selections == 0

    empty_res = session.select_visual_context(5_000_000, 6_000_000, max_frames=4, pre_context_us=0)
    assert empty_res.selected_count == 0
    assert session.metrics.video_empty_selections == 1
