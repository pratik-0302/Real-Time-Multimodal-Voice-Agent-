"""Automated Phase 2 validation tests verifying ablation invariants and edge cases."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.video.frame_buffer import VideoFrame, VideoFrameBuffer, VisualBufferConfig
from phase2_validation_benchmark import build_scenarios, evaluate_all


def test_validation_benchmark_scenarios_and_ablation() -> None:
    report = evaluate_all(max_frames=4)
    by_name = {s["scenario"]: s for s in report["scenarios"]}

    # 1. Static scene: strong deduplication + single representative heartbeat selected (0% dup)
    static = by_name["1_static_scene"]
    assert static["optimized"]["rejected_redundant"] > 0
    assert static["comparison"]["retained_frame_reduction_pct"] > 50.0
    assert static["optimized"]["retained_frames"] >= 3
    assert static["optimized"]["selected_count"] == 1
    assert static["optimized"]["duplicate_selection_pct"] == 0.0

    # 2. Moving object: motion frames retained (not all rejected as static)
    moving = by_name["2_moving_object"]
    assert moving["optimized"]["retained_frames"] >= 5

    # 3. Scene transitions: 100% of ground-truth transitions represented in selection
    trans = by_name["3_scene_transitions"]
    assert trans["optimized"]["scene_retention_pct"] == 100.0
    assert trans["baseline"]["scene_retention_pct"] < trans["optimized"]["scene_retention_pct"]

    # 4. Returning scene: returning to A after B is retained and represented without duplicate slots
    ret = by_name["4_returning_scene"]
    assert ret["optimized"]["scene_retention_pct"] == 100.0
    assert ret["optimized"]["duplicate_selection_pct"] == 0.0

    # 5. Rapid motion: max_frames respected and selection timestamps ordered
    rapid = by_name["5_rapid_motion"]
    assert rapid["optimized"]["selected_count"] <= 4
    assert rapid["optimized"]["selected_seqs"] == sorted(rapid["optimized"]["selected_seqs"])

    # 6. Mixed JPEG & WebP: transitions preserved, 0% duplicate selection
    mixed = by_name["7_mixed_jpeg_webp"]
    assert mixed["optimized"]["scene_retention_pct"] == 100.0
    assert mixed["optimized"]["duplicate_selection_pct"] == 0.0

    # 7. All 4 ablation strategies present
    assert set(mixed["ablation"].keys()) == {
        "1_fifo_only",
        "2_fifo_dedup",
        "3_dedup_scene",
        "4_full_optimized",
    }


def test_malformed_frame_resilience_and_byte_limits() -> None:
    scenarios = build_scenarios(seed=42)
    valid_frame = scenarios[0].frames[0]
    cap_bytes = len(valid_frame.payload) * 2
    buf = VideoFrameBuffer(
        VisualBufferConfig(capacity=12, max_buffer_bytes=cap_bytes, max_idle_heartbeat_us=100_000)
    )
    buf.push(valid_frame)
    bad = VideoFrame(99, 1_000_000, 640, 480, "image/jpeg", b"\xff\xd8corrupt")
    assert buf.push(bad) is False
    assert buf.invalid_frames_rejected == 1
    assert buf.retained_bytes <= cap_bytes
