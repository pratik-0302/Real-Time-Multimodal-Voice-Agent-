"""Phase 2 Final Validation Benchmark: Baseline FIFO vs. Optimized Dynamic Visual Buffer.

Compares compute/memory efficiency and visual information retention across 7 deterministic
synthetic 640x480 scenarios. Does NOT measure VLM visual tokens (no VLM in Phase 2).
"""

from dataclasses import asdict, dataclass
from io import BytesIO
import json
import platform
import sys
import time
import tracemalloc
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.video.frame_buffer import VideoFrame, VideoFrameBuffer, VisualBufferConfig
from app.video.frame_signature import are_similar, compute_frame_signature


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    description: str
    frames: list[VideoFrame]
    scene_transition_seqs: tuple[int, ...]
    event_seqs: tuple[int, ...]


def _encode(arr: np.ndarray, fmt: str = "JPEG", quality: int = 75) -> bytes:
    buf = BytesIO()
    Image.fromarray(np.stack([arr, arr, arr], axis=-1)).save(
        buf, format=fmt, quality=quality
    )
    return buf.getvalue()


def _base_scene(kind: str, w: int = 640, h: int = 480) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    if kind == "gradient":
        return ((xx * 200 // w) + (yy * 40 // h)).astype(np.uint8)
    if kind == "checker":
        return (((xx // 32) + (yy // 32)) % 2 * 255).astype(np.uint8)
    if kind == "stripes":
        return ((yy // 16 % 2) * 240).astype(np.uint8)
    if kind == "bright_box":
        arr = np.full((h, w), 30, dtype=np.uint8)
        arr[80:400, 120:520] = 235
        return arr
    return np.full((h, w), 25, dtype=np.uint8)


def build_scenarios(seed: int = 42) -> list[ScenarioSpec]:
    rng = np.random.default_rng(seed)
    step_us = 500_000  # 2 FPS
    scenarios: list[ScenarioSpec] = []

    # 1. Static scene (16 identical frames, 0 transitions)
    static_bytes = _encode(_base_scene("gradient"))
    scenarios.append(
        ScenarioSpec(
            name="1_static_scene",
            description="16 identical 640x480 JPEG frames at 2 FPS (8.0s).",
            frames=[
                VideoFrame(i, (i + 1) * step_us, 640, 480, "image/jpeg", static_bytes)
                for i in range(16)
            ],
            scene_transition_seqs=(),
            event_seqs=(),
        )
    )

    # 2. Moving object (120x120 bright block shifts across static background)
    moving_frames: list[VideoFrame] = []
    event_seqs: list[int] = []
    bg = _base_scene("gradient")
    for i in range(12):
        arr = bg.copy()
        x0 = (i // 2) * 80 + 40
        arr[160:320, x0 : x0 + 140] = 250
        if i > 0 and i % 2 == 0:
            event_seqs.append(i)
        moving_frames.append(
            VideoFrame(i, (i + 1) * step_us, 640, 480, "image/jpeg", _encode(arr))
        )
    scenarios.append(
        ScenarioSpec(
            name="2_moving_object",
            description="12 frames with a 160x140 high-contrast object shifting every 2 frames.",
            frames=moving_frames,
            scene_transition_seqs=(),
            event_seqs=tuple(event_seqs),
        )
    )

    # 3. Scene transitions (4 distinct scenes across 12 frames = 6.0s; transitions at 3, 6, 9 within 5s window)
    kinds = ["gradient", "checker", "stripes", "bright_box"]
    trans_frames = [
        VideoFrame(
            i, (i + 1) * step_us, 640, 480, "image/jpeg", _encode(_base_scene(kinds[i // 3]))
        )
        for i in range(12)
    ]
    scenarios.append(
        ScenarioSpec(
            name="3_scene_transitions",
            description="12 frames transitioning across 4 distinct scenes at seq 3, 6, 9 (all within 5s window).",
            frames=trans_frames,
            scene_transition_seqs=(3, 6, 9),
            event_seqs=(3, 6, 9),
        )
    )

    # 4. Returning scene (A -> B -> A)
    ret_kinds = ["gradient"] * 4 + ["checker"] * 4 + ["gradient"] * 4
    scenarios.append(
        ScenarioSpec(
            name="4_returning_scene",
            description="12 frames: Scene A (0-3) -> Scene B (4-7) -> Scene A (8-11).",
            frames=[
                VideoFrame(i, (i + 1) * step_us, 640, 480, "image/jpeg", _encode(_base_scene(k)))
                for i, k in enumerate(ret_kinds)
            ],
            scene_transition_seqs=(4, 8),
            event_seqs=(4, 8),
        )
    )

    # 5. Rapid motion (distinct alternating shifts every frame)
    rapid_frames: list[VideoFrame] = []
    for i in range(10):
        arr = np.full((480, 640), 20, dtype=np.uint8)
        if i % 2 == 0:
            arr[:, (i * 50) % 440 : ((i * 50) % 440) + 200] = 240
        else:
            arr[(i * 40) % 280 : ((i * 40) % 280) + 200, :] = 220
        rapid_frames.append(
            VideoFrame(i, (i + 1) * step_us, 640, 480, "image/jpeg", _encode(arr))
        )
    scenarios.append(
        ScenarioSpec(
            name="5_rapid_motion",
            description="10 frames with large alternating horizontal/vertical visual changes every frame.",
            frames=rapid_frames,
            scene_transition_seqs=tuple(range(1, 10)),
            event_seqs=tuple(range(1, 10)),
        )
    )

    # 6. Noisy low-light frames + 1 flash transition at seq 8
    noisy_frames: list[VideoFrame] = []
    for i in range(12):
        base = 230 if i == 8 else 25
        noise = rng.normal(0.0, 4.0, size=(480, 640))
        arr = np.clip(base + noise, 0, 255).astype(np.uint8)
        noisy_frames.append(
            VideoFrame(i, (i + 1) * step_us, 640, 480, "image/jpeg", _encode(arr))
        )
    scenarios.append(
        ScenarioSpec(
            name="6_noisy_low_light",
            description="12 low-light frames (mean=25) with Gaussian noise (sigma=4) and a flash at seq 8.",
            frames=noisy_frames,
            scene_transition_seqs=(8, 9),
            event_seqs=(8,),
        )
    )

    # 7. Mixed JPEG & WebP across 3 scenes
    mixed_kinds = ["gradient"] * 4 + ["checker"] * 4 + ["stripes"] * 4
    mixed_frames = []
    for i, k in enumerate(mixed_kinds):
        fmt = "WEBP" if i % 2 == 1 else "JPEG"
        enc = "image/webp" if fmt == "WEBP" else "image/jpeg"
        mixed_frames.append(
            VideoFrame(i, (i + 1) * step_us, 640, 480, enc, _encode(_base_scene(k), fmt=fmt))
        )
    scenarios.append(
        ScenarioSpec(
            name="7_mixed_jpeg_webp",
            description="12 alternating JPEG/WebP frames across 3 scenes (transitions at seq 4, 8).",
            frames=mixed_frames,
            scene_transition_seqs=(4, 8),
            event_seqs=(4, 8),
        )
    )

    return scenarios


def _safe_pct(num: float, den: float, default: float = 0.0) -> float:
    return round((num / den) * 100.0, 2) if den > 0 else default


def _duplicate_selection_rate(selected_frames: list[VideoFrame]) -> float:
    """Percentage of selected frames that are perceptually similar to any earlier selected frame."""
    if len(selected_frames) <= 1:
        return 0.0
    sigs = [compute_frame_signature(f.payload, f.encoding) for f in selected_frames]
    dups = sum(
        1
        for i in range(1, len(sigs))
        if any(are_similar(sigs[i], sigs[j]) for j in range(i))
    )
    return round((dups / len(selected_frames)) * 100.0, 2)


def _run_fifo_only(
    frames: list[VideoFrame], capacity: int = 12, max_age_us: int = 5_000_000, max_frames: int = 4
) -> dict[str, object]:
    """Strategy 1: Bounded FIFO retention (no deduplication) + latest-N selection."""
    tracemalloc.start()
    retained: list[VideoFrame] = []
    t_push_0 = time.perf_counter_ns()
    for f in frames:
        cutoff = f.timestamp_us - max_age_us
        while retained and retained[0].timestamp_us < cutoff:
            retained.pop(0)
        if len(retained) >= capacity:
            retained.pop(0)
        retained.append(f)
    t_push_ns = time.perf_counter_ns() - t_push_0

    start_us = frames[0].timestamp_us
    end_us = frames[-1].timestamp_us
    t_sel_0 = time.perf_counter_ns()
    in_window = [f for f in retained if start_us <= f.timestamp_us <= end_us]
    selected = in_window[-max_frames:]
    t_sel_ns = time.perf_counter_ns() - t_sel_0
    _cur, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "retained_frames": len(retained),
        "rejected_redundant": 0,
        "scene_changes_detected": 0,
        "selected_frames": selected,
        "retained_bytes": sum(len(f.payload) for f in retained),
        "selected_bytes": sum(len(f.payload) for f in selected),
        "signature_ns": 0,
        "push_ns": t_push_ns,
        "selection_ns": t_sel_ns,
        "peak_tracemalloc_bytes": peak_bytes,
    }


def _run_fifo_dedup(frames: list[VideoFrame], max_frames: int = 4) -> dict[str, object]:
    """Strategy 2: Perceptual deduplication + FIFO eviction (scene_change disabled) + latest-N."""
    cfg = VisualBufferConfig(scene_change_mad_threshold=2.0)  # disable scene-change priority
    buf = VideoFrameBuffer(cfg)
    tracemalloc.start()
    sig_ns_total = 0
    t_push_0 = time.perf_counter_ns()
    for f in frames:
        buf.push(f)
        sig_ns_total += buf.last_signature_ns
    t_push_ns = time.perf_counter_ns() - t_push_0

    start_us = frames[0].timestamp_us
    end_us = frames[-1].timestamp_us
    t_sel_0 = time.perf_counter_ns()
    in_window = [
        e.frame for e in buf.retained_entries() if start_us <= e.frame.timestamp_us <= end_us
    ]
    selected = in_window[-max_frames:]
    t_sel_ns = time.perf_counter_ns() - t_sel_0
    _cur, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "retained_frames": len(buf),
        "rejected_redundant": buf.redundant_frames_rejected,
        "scene_changes_detected": buf.scene_changes_detected,
        "selected_frames": selected,
        "retained_bytes": buf.retained_bytes,
        "selected_bytes": sum(len(f.payload) for f in selected),
        "signature_ns": sig_ns_total,
        "push_ns": t_push_ns,
        "selection_ns": t_sel_ns,
        "peak_tracemalloc_bytes": peak_bytes,
    }


def _run_dedup_scene_latest(frames: list[VideoFrame], max_frames: int = 4) -> dict[str, object]:
    """Strategy 3: Deduplication + scene-change detection/eviction + latest-N selection."""
    buf = VideoFrameBuffer(VisualBufferConfig())
    tracemalloc.start()
    sig_ns_total = 0
    t_push_0 = time.perf_counter_ns()
    for f in frames:
        buf.push(f)
        sig_ns_total += buf.last_signature_ns
    t_push_ns = time.perf_counter_ns() - t_push_0

    start_us = frames[0].timestamp_us
    end_us = frames[-1].timestamp_us
    t_sel_0 = time.perf_counter_ns()
    in_window = [
        e.frame for e in buf.retained_entries() if start_us <= e.frame.timestamp_us <= end_us
    ]
    selected = in_window[-max_frames:]
    t_sel_ns = time.perf_counter_ns() - t_sel_0
    _cur, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "retained_frames": len(buf),
        "rejected_redundant": buf.redundant_frames_rejected,
        "scene_changes_detected": buf.scene_changes_detected,
        "selected_frames": selected,
        "retained_bytes": buf.retained_bytes,
        "selected_bytes": sum(len(f.payload) for f in selected),
        "signature_ns": sig_ns_total,
        "push_ns": t_push_ns,
        "selection_ns": t_sel_ns,
        "peak_tracemalloc_bytes": peak_bytes,
    }


def _run_optimized(frames: list[VideoFrame], max_frames: int = 4) -> dict[str, object]:
    """Strategy 4: Complete VideoFrameBuffer + utterance-aligned select_frames()."""
    buf = VideoFrameBuffer(VisualBufferConfig())
    tracemalloc.start()
    sig_ns_total = 0
    t_push_0 = time.perf_counter_ns()
    for f in frames:
        buf.push(f)
        sig_ns_total += buf.last_signature_ns
    t_push_ns = time.perf_counter_ns() - t_push_0

    start_us = frames[0].timestamp_us
    end_us = frames[-1].timestamp_us
    sel = buf.select_frames(start_us, end_us, max_frames=max_frames, pre_context_us=0)
    _cur, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    selected = [entry.frame for entry in sel.frames]
    return {
        "retained_frames": len(buf),
        "rejected_redundant": buf.redundant_frames_rejected,
        "scene_changes_detected": buf.scene_changes_detected,
        "selected_frames": selected,
        "retained_bytes": buf.retained_bytes,
        "selected_bytes": sum(len(f.payload) for f in selected),
        "signature_ns": sig_ns_total,
        "push_ns": t_push_ns,
        "selection_ns": sel.selection_ns,
        "peak_tracemalloc_bytes": peak_bytes,
    }


def _summarize_strategy(
    raw: dict[str, object], sc: ScenarioSpec, window_span: int
) -> dict[str, object]:
    sel: list[VideoFrame] = raw["selected_frames"]  # type: ignore[assignment]
    seqs = {f.sequence for f in sel}
    trans_hit = sum(1 for s in sc.scene_transition_seqs if s in seqs)
    ev_hit = sum(1 for s in sc.event_seqs if s in seqs)
    coverage = (
        0.0
        if len(sel) <= 1
        else _safe_pct(sel[-1].timestamp_us - sel[0].timestamp_us, window_span)
    )
    return {
        "retained_frames": raw["retained_frames"],
        "rejected_redundant": raw["rejected_redundant"],
        "scene_changes_detected": raw["scene_changes_detected"],
        "selected_count": len(sel),
        "selected_seqs": [f.sequence for f in sel],
        "retained_bytes": raw["retained_bytes"],
        "selected_bytes": raw["selected_bytes"],
        "signature_ms": round(raw["signature_ns"] / 1e6, 4),  # type: ignore[operator]
        "push_ms": round(raw["push_ns"] / 1e6, 4),  # type: ignore[operator]
        "selection_ms": round(raw["selection_ns"] / 1e6, 4),  # type: ignore[operator]
        "peak_tracemalloc_bytes": raw["peak_tracemalloc_bytes"],
        "scene_retention_pct": _safe_pct(
            trans_hit, len(sc.scene_transition_seqs), 100.0
        ),
        "event_retention_pct": _safe_pct(ev_hit, len(sc.event_seqs), 100.0),
        "missed_transitions": len(sc.scene_transition_seqs) - trans_hit,
        "temporal_coverage_pct": coverage,
        "duplicate_selection_pct": _duplicate_selection_rate(sel),
    }


def _percentile_summary_ms(samples_ns: list[int]) -> dict[str, object]:
    """Compute median, p95, p99, and max in milliseconds from nanosecond samples."""
    if not samples_ns:
        return {"sample_count": 0, "median_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}
    arr = np.sort(np.asarray(samples_ns, dtype=np.float64) / 1e6)
    return {
        "sample_count": int(arr.size),
        "median_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "max_ms": round(float(arr[-1]), 4),
    }


def _run_latency_suite(
    scenarios: list[ScenarioSpec],
    max_frames: int = 4,
    warmup_runs: int = 10,
    measured_runs: int = 50,
) -> dict[str, object]:
    """Run warm-up + measured iterations to collect per-frame and per-call percentiles."""
    all_frames = [f for sc in scenarios for f in sc.frames]

    # Warm-up (excluded from measured statistics)
    for _ in range(warmup_runs):
        buf = VideoFrameBuffer(VisualBufferConfig())
        for f in all_frames[:10]:
            buf.push(f)
        buf.select_frames(
            all_frames[0].timestamp_us,
            all_frames[9].timestamp_us,
            max_frames=max_frames,
            pre_context_us=0,
        )

    opt_sig_ns: list[int] = []
    opt_push_ns: list[int] = []
    opt_sel_ns: list[int] = []
    fifo_push_ns: list[int] = []
    fifo_sel_ns: list[int] = []

    for _ in range(measured_runs):
        for sc in scenarios:
            # Optimized per-frame push + signature + per-call selection
            buf = VideoFrameBuffer(VisualBufferConfig())
            for f in sc.frames:
                t0 = time.perf_counter_ns()
                buf.push(f)
                opt_push_ns.append(time.perf_counter_ns() - t0)
                if buf.last_signature_ns > 0:
                    opt_sig_ns.append(buf.last_signature_ns)
            sel = buf.select_frames(
                sc.frames[0].timestamp_us,
                sc.frames[-1].timestamp_us,
                max_frames=max_frames,
                pre_context_us=0,
            )
            opt_sel_ns.append(sel.selection_ns)

            # Baseline FIFO per-frame push + per-call selection
            retained: list[VideoFrame] = []
            for f in sc.frames:
                t0 = time.perf_counter_ns()
                cutoff = f.timestamp_us - 5_000_000
                while retained and retained[0].timestamp_us < cutoff:
                    retained.pop(0)
                if len(retained) >= 12:
                    retained.pop(0)
                retained.append(f)
                fifo_push_ns.append(time.perf_counter_ns() - t0)
            t_sel0 = time.perf_counter_ns()
            start_us = sc.frames[0].timestamp_us
            end_us = sc.frames[-1].timestamp_us
            in_window = [f for f in retained if start_us <= f.timestamp_us <= end_us]
            _ = in_window[-max_frames:]
            fifo_sel_ns.append(time.perf_counter_ns() - t_sel0)

    return {
        "warmup_runs": warmup_runs,
        "measured_runs": measured_runs,
        "optimized": {
            "signature_ms_per_frame": _percentile_summary_ms(opt_sig_ns),
            "push_ms_per_frame": _percentile_summary_ms(opt_push_ns),
            "selection_ms_per_call": _percentile_summary_ms(opt_sel_ns),
        },
        "baseline_fifo": {
            "push_ms_per_frame": _percentile_summary_ms(fifo_push_ns),
            "selection_ms_per_call": _percentile_summary_ms(fifo_sel_ns),
        },
    }


def evaluate_all(max_frames: int = 4) -> dict[str, object]:
    scenarios = build_scenarios(seed=42)
    results: list[dict[str, object]] = []

    for sc in scenarios:
        input_bytes = sum(len(f.payload) for f in sc.frames)
        window_span = max(1, sc.frames[-1].timestamp_us - sc.frames[0].timestamp_us)

        s1 = _summarize_strategy(_run_fifo_only(sc.frames, max_frames=max_frames), sc, window_span)
        s2 = _summarize_strategy(_run_fifo_dedup(sc.frames, max_frames=max_frames), sc, window_span)
        s3 = _summarize_strategy(_run_dedup_scene_latest(sc.frames, max_frames=max_frames), sc, window_span)
        s4 = _summarize_strategy(_run_optimized(sc.frames, max_frames=max_frames), sc, window_span)

        results.append(
            {
                "scenario": sc.name,
                "description": sc.description,
                "incoming_frames": len(sc.frames),
                "input_payload_bytes": input_bytes,
                "ground_truth_transitions": len(sc.scene_transition_seqs),
                "ground_truth_events": len(sc.event_seqs),
                "ablation": {
                    "1_fifo_only": s1,
                    "2_fifo_dedup": s2,
                    "3_dedup_scene": s3,
                    "4_full_optimized": s4,
                },
                "baseline": s1,
                "optimized": s4,
                "comparison": {
                    "retained_frame_reduction_pct": _safe_pct(
                        s1["retained_frames"] - s4["retained_frames"],
                        s1["retained_frames"],
                    ),
                    "retained_bytes_reduction_pct": _safe_pct(
                        s1["retained_bytes"] - s4["retained_bytes"],
                        s1["retained_bytes"],
                    ),
                    "selected_bytes_reduction_pct": _safe_pct(
                        s1["selected_bytes"] - s4["selected_bytes"],
                        s1["selected_bytes"],
                    ),
                },
            }
        )

    latency_percentiles = _run_latency_suite(
        scenarios, max_frames=max_frames, warmup_runs=10, measured_runs=50
    )

    return {
        "environment": {
            "os": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "vlm_tokens_measured": False,
            "vlm_note": "No VLM integration in Phase 2; token savings not yet measured.",
        },
        "measurement_definitions": {
            "scenario_signature_ms": "Cumulative signature extraction time across all frames in one scenario (single run, ms).",
            "scenario_push_ms": "Cumulative buffer insertion time across all frames in one scenario (single run, ms).",
            "scenario_selection_ms": "Single select_frames() call duration at the end of one scenario (single run, ms).",
            "peak_tracemalloc_bytes": "Peak Python heap allocation measured by tracemalloc across one scenario's ingestion + selection (single run, bytes).",
            "latency_percentiles.signature_ms_per_frame": "Per-frame signature extraction duration across 50 measured runs after 10 warm-up runs (ms).",
            "latency_percentiles.push_ms_per_frame": "Per-frame push duration across 50 measured runs after 10 warm-up runs (ms).",
            "latency_percentiles.selection_ms_per_call": "Per-call selection duration across 50 measured runs after 10 warm-up runs (ms).",
        },
        "config": asdict(VisualBufferConfig()),
        "max_context_frames": max_frames,
        "latency_percentiles": latency_percentiles,
        "scenarios": results,
    }


def main() -> None:
    report = evaluate_all(max_frames=4)
    out_path = ROOT / "reports" / "phase2_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    for sc in report["scenarios"]:
        b = sc["baseline"]
        o = sc["optimized"]
        c = sc["comparison"]
        print(
            f"{sc['scenario']:22s} | ret: {b['retained_frames']:2d}->{o['retained_frames']:2d} "
            f"({c['retained_frame_reduction_pct']:5.1f}%) | "
            f"scene_ret: {b['scene_retention_pct']:5.1f}%->{o['scene_retention_pct']:5.1f}% | "
            f"dup_sel: {b['duplicate_selection_pct']:5.1f}%->{o['duplicate_selection_pct']:5.1f}%"
        )


if __name__ == "__main__":
    main()
