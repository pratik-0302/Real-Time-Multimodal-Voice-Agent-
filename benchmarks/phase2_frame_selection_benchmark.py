"""Phase 2 Task 4 benchmark for utterance-aligned keyframe selection.

Uses deterministic synthetic frames and precomputed signatures (not live webcam data).
"""

from io import BytesIO
import platform
import statistics
import sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.video.frame_buffer import VideoFrame, VideoFrameBuffer, VisualBufferConfig


def _scene_bytes(mode: int) -> bytes:
    w, h = 640, 480
    yy, xx = np.mgrid[0:h, 0:w]
    if mode % 4 == 0:
        arr = ((xx * 200 // w) + (yy * 40 // h)).astype(np.uint8)
    elif mode % 4 == 1:
        arr = (((xx // 32) + (yy // 32)) % 2 * 255).astype(np.uint8)
    elif mode % 4 == 2:
        arr = ((yy // 16 % 2) * 240).astype(np.uint8)
    else:
        arr = np.full((h, w), 40, dtype=np.uint8)
        arr[80:400, 120:520] = 230
    rgb = np.stack([arr, arr, arr], axis=-1)
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def _summarize_ms(samples_ns: list[int]) -> dict[str, float]:
    ordered = sorted(samples_ns)
    n = len(ordered)
    return {
        "median_ms": round(statistics.median(ordered) / 1e6, 4),
        "p95_ms": round(ordered[min(n - 1, int(0.95 * (n - 1)))] / 1e6, 4),
        "p99_ms": round(ordered[min(n - 1, int(0.99 * (n - 1)))] / 1e6, 4),
        "max_ms": round(ordered[-1] / 1e6, 4),
    }


def _bench_case(label: str, buf: VideoFrameBuffer, start_us: int, end_us: int, max_frames: int = 4, runs: int = 500) -> None:
    for _ in range(25):  # warm-up
        buf.select_frames(start_us, end_us, max_frames=max_frames)
    times: list[int] = []
    last_res = None
    for _ in range(runs):
        last_res = buf.select_frames(start_us, end_us, max_frames=max_frames)
        times.append(last_res.selection_ns)
    assert last_res is not None
    print(
        f"  {label:28s} | candidates={last_res.total_candidates:2d} selected={last_res.selected_count:2d} | "
        f"{_summarize_ms(times)}"
    )


def main() -> None:
    print(f"Environment: {platform.system()} {platform.machine()}, Python {platform.python_version()}")
    print("Synthetic deterministic benchmark (not live webcam data):")

    scenes = [_scene_bytes(i) for i in range(4)]

    # 1. Empty buffer
    _bench_case("empty_buffer", VideoFrameBuffer(), 1_000_000, 3_000_000)

    # 2. 1 candidate
    b1 = VideoFrameBuffer()
    b1.push(VideoFrame(0, 1_500_000, 640, 480, "image/jpeg", scenes[0]))
    _bench_case("1_candidate", b1, 1_000_000, 3_000_000)

    # 3. 4 candidates
    b4 = VideoFrameBuffer(VisualBufferConfig(max_idle_heartbeat_us=200_000))
    for i in range(4):
        b4.push(VideoFrame(i, 1_000_000 + i * 500_000, 640, 480, "image/jpeg", scenes[i % 4]))
    _bench_case("4_candidates", b4, 1_000_000, 3_000_000)

    # 4. 12 candidates (scene-change heavy)
    b12_sc = VideoFrameBuffer(VisualBufferConfig(capacity=12, max_idle_heartbeat_us=200_000))
    for i in range(12):
        b12_sc.push(VideoFrame(i, 1_000_000 + i * 300_000, 640, 480, "image/jpeg", scenes[i % 4]))
    _bench_case("12_candidates_scene_heavy", b12_sc, 1_000_000, 5_000_000)

    # 5. Static / redundant heartbeats (12 candidates)
    b12_st = VideoFrameBuffer(VisualBufferConfig(capacity=12, max_age_us=20_000_000, max_idle_heartbeat_us=300_000))
    for i in range(12):
        b12_st.push(VideoFrame(i, 1_000_000 + i * 400_000, 640, 480, "image/jpeg", scenes[0]))
    _bench_case("12_candidates_static", b12_st, 1_000_000, 6_000_000)


if __name__ == "__main__":
    main()
