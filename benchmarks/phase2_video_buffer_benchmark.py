"""Phase 2 Task 3 benchmark for VideoFrameBuffer ingestion, deduplication, and memory."""

from io import BytesIO
import platform
import statistics
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.video.frame_buffer import VideoFrame, VideoFrameBuffer, VisualBufferConfig


def _make_640x480(fmt: str, checker: bool = False) -> bytes:
    yy, xx = np.mgrid[0:480, 0:640]
    if checker:
        arr = (((xx // 32) + (yy // 32)) % 2 * 255).astype(np.uint8)
    else:
        arr = ((xx * 255 // 640 + yy * 64 // 480) % 256).astype(np.uint8)
    rgb = np.stack([arr, arr, arr], axis=-1)
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format=fmt, quality=75)
    return buf.getvalue()


def _summarize_ms(samples_ns: list[int]) -> dict[str, float]:
    ordered = sorted(samples_ns)
    n = len(ordered)
    return {
        "count": n,
        "median_ms": round(statistics.median(ordered) / 1e6, 4),
        "p95_ms": round(ordered[min(n - 1, int(0.95 * (n - 1)))] / 1e6, 4),
        "p99_ms": round(ordered[min(n - 1, int(0.99 * (n - 1)))] / 1e6, 4),
        "max_ms": round(ordered[-1] / 1e6, 4),
    }


def run_benchmark(iterations: int = 200) -> None:
    jpg_a = _make_640x480("JPEG", checker=False)
    jpg_b = _make_640x480("JPEG", checker=True)
    webp_a = _make_640x480("WEBP", checker=False)

    print(f"Environment: {platform.system()} {platform.machine()}, Python {platform.python_version()}")
    print(f"Payloads (640x480): JPEG_A={len(jpg_a)} B, JPEG_B={len(jpg_b)} B, WEBP_A={len(webp_a)} B")

    # 1. Static-scene JPEG deduplication (500 ms spacing = 2 FPS)
    buf_static = VideoFrameBuffer(VisualBufferConfig())
    push_ns_static: list[int] = []
    sig_ns_static: list[int] = []
    for i in range(iterations):
        f = VideoFrame(i, (i + 1) * 500_000, 640, 480, "image/jpeg", jpg_a)
        t0 = time.perf_counter_ns()
        buf_static.push(f)
        t1 = time.perf_counter_ns()
        if i >= 10:
            push_ns_static.append(t1 - t0)
            sig_ns_static.append(buf_static.last_signature_ns)
    print(
        f"Static JPEG (2 FPS): retained={len(buf_static)}, mem={buf_static.retained_bytes} B, "
        f"redundant_rej={buf_static.redundant_frames_rejected}, "
        f"sig={_summarize_ms(sig_ns_static)}, push={_summarize_ms(push_ns_static)}"
    )

    # 2. Alternating scene changes (JPEG)
    buf_scene = VideoFrameBuffer(VisualBufferConfig())
    push_ns_scene: list[int] = []
    for i in range(iterations):
        payload = jpg_a if i % 2 == 0 else jpg_b
        f = VideoFrame(i, (i + 1) * 500_000, 640, 480, "image/jpeg", payload)
        t0 = time.perf_counter_ns()
        buf_scene.push(f)
        t1 = time.perf_counter_ns()
        if i >= 10:
            push_ns_scene.append(t1 - t0)
    print(
        f"Scene-change JPEG: retained={len(buf_scene)}, mem={buf_scene.retained_bytes} B, "
        f"scene_changes={buf_scene.scene_changes_detected}, push={_summarize_ms(push_ns_scene)}"
    )

    # 3. WebP ingestion
    buf_webp = VideoFrameBuffer(VisualBufferConfig())
    push_ns_webp: list[int] = []
    sig_ns_webp: list[int] = []
    for i in range(100):
        f = VideoFrame(i, (i + 1) * 500_000, 640, 480, "image/webp", webp_a)
        t0 = time.perf_counter_ns()
        buf_webp.push(f)
        t1 = time.perf_counter_ns()
        if i >= 10:
            push_ns_webp.append(t1 - t0)
            sig_ns_webp.append(buf_webp.last_signature_ns)
    print(
        f"Static WebP (2 FPS): retained={len(buf_webp)}, mem={buf_webp.retained_bytes} B, "
        f"sig={_summarize_ms(sig_ns_webp)}, push={_summarize_ms(push_ns_webp)}"
    )


if __name__ == "__main__":
    run_benchmark()
