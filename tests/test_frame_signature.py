"""Unit tests for perceptual frame signature extraction and similarity metrics."""

from io import BytesIO
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.video.frame_signature import (
    FrameSignature,
    FrameSignatureError,
    SimilarityThresholds,
    are_similar,
    calculate_mad,
    compute_frame_signature,
    hamming_distance,
)


def _encode(arr: np.ndarray, fmt: str = "JPEG") -> bytes:
    img = Image.fromarray(arr, mode="RGB")
    buf = BytesIO()
    img.save(buf, format=fmt, quality=85)
    return buf.getvalue()


def _gradient_scene(width: int = 160, height: int = 120, shift: int = 0) -> np.ndarray:
    x = np.linspace(0, 200, width, dtype=np.int16)[None, :]
    y = np.linspace(0, 40, height, dtype=np.int16)[:, None]
    gray = np.clip(x + y + shift, 0, 255).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def test_identical_images_jpeg_and_webp() -> None:
    scene = _gradient_scene()
    sig_jpg_1 = compute_frame_signature(_encode(scene, "JPEG"), "image/jpeg")
    sig_jpg_2 = compute_frame_signature(_encode(scene, "JPEG"), "image/jpeg")
    sig_webp = compute_frame_signature(_encode(scene, "WEBP"), "image/webp")

    assert len(sig_jpg_1.grayscale_32x32) == 1024
    assert sig_jpg_1.extraction_ns > 0
    assert hamming_distance(sig_jpg_1.dhash, sig_jpg_2.dhash) == 0
    assert calculate_mad(sig_jpg_1, sig_jpg_2) == 0.0
    assert are_similar(sig_jpg_1, sig_jpg_2) is True

    # JPEG and WebP of the same scene should be perceptually similar.
    assert are_similar(sig_jpg_1, sig_webp) is True


def test_slight_brightness_change_remains_similar() -> None:
    base = _gradient_scene(shift=0)
    brighter = _gradient_scene(shift=4)
    sig_a = compute_frame_signature(_encode(base, "JPEG"), "image/jpeg")
    sig_b = compute_frame_signature(_encode(brighter, "JPEG"), "image/jpeg")

    mad = calculate_mad(sig_a, sig_b)
    assert 0.0 < mad <= 0.025
    assert are_similar(sig_a, sig_b, SimilarityThresholds()) is True


def test_significant_visual_change_and_different_scenes() -> None:
    scene_a = _gradient_scene()
    scene_b = scene_a.copy()
    scene_b[:60, :80] = 255  # Large bright occluder in top-left quadrant

    sig_a = compute_frame_signature(_encode(scene_a, "JPEG"), "image/jpeg")
    sig_b = compute_frame_signature(_encode(scene_b, "JPEG"), "image/jpeg")
    assert are_similar(sig_a, sig_b) is False

    # Completely different scene: checkerboard vs gradient
    yy, xx = np.mgrid[0:120, 0:160]
    checker = (((xx // 16) + (yy // 16)) % 2 * 255).astype(np.uint8)
    checker_rgb = np.stack([checker, checker, checker], axis=-1)
    sig_c = compute_frame_signature(_encode(checker_rgb, "WEBP"), "image/webp")

    assert calculate_mad(sig_a, sig_c) > 0.2
    assert hamming_distance(sig_a.dhash, sig_c.dhash) > 10
    assert are_similar(sig_a, sig_c) is False


def test_corrupted_payload_and_invalid_format_raise() -> None:
    with pytest.raises(FrameSignatureError, match="Empty image payload"):
        compute_frame_signature(b"", "image/jpeg")

    with pytest.raises(FrameSignatureError, match="Unsupported image format"):
        compute_frame_signature(b"\xff\xd8\xff", "image/png")

    with pytest.raises(FrameSignatureError, match="Corrupted or invalid JPEG"):
        compute_frame_signature(b"not-a-valid-jpeg", "image/jpeg")

    with pytest.raises(FrameSignatureError, match="Corrupted or invalid WEBP"):
        compute_frame_signature(b"RIFF\x00\x00\x00\x00WEBPbad", "image/webp")


def test_hamming_distance_and_mad_normalization() -> None:
    assert hamming_distance(0b1010, 0b1100) == 2
    assert hamming_distance(0, (1 << 64) - 1) == 64

    black = FrameSignature(dhash=0, grayscale_32x32=bytes([0] * 1024), extraction_ns=1)
    white = FrameSignature(dhash=0, grayscale_32x32=bytes([255] * 1024), extraction_ns=1)
    mid = FrameSignature(dhash=0, grayscale_32x32=bytes([128] * 1024), extraction_ns=1)

    assert calculate_mad(black, black) == 0.0
    assert calculate_mad(black, white) == pytest.approx(1.0)
    assert calculate_mad(black, mid) == pytest.approx(128 / 255.0)


def _rect_scene(color: tuple[int, int, int], box: tuple[int, int, int, int] = (20, 16, 44, 48), size: tuple[int, int] = (64, 64)) -> np.ndarray:
    arr = np.full((size[1], size[0], 3), 235, dtype=np.uint8)
    x0, y0, x1, y1 = box
    arr[y0:y1, x0:x1] = np.array(color, dtype=np.uint8)
    return arr


def test_rgb_color_changes_detected_even_with_similar_grayscale_intensity() -> None:
    # Red (220, 30, 30) and Blue (30, 80, 220) have nearly identical grayscale luminance
    red_sig = compute_frame_signature(_encode(_rect_scene((220, 30, 30)), "JPEG"), "image/jpeg")
    blue_sig = compute_frame_signature(_encode(_rect_scene((30, 80, 220)), "JPEG"), "image/jpeg")

    assert calculate_mad(red_sig, blue_sig) > 0.05
    assert are_similar(red_sig, blue_sig) is False
    assert are_similar(blue_sig, red_sig) is False

    # Unchanged image remains similar
    red_sig_2 = compute_frame_signature(_encode(_rect_scene((220, 30, 30)), "JPEG"), "image/jpeg")
    assert are_similar(red_sig, red_sig_2) is True


def test_small_sensor_noise_brightness_shift_and_resolution_normalization() -> None:
    base = _rect_scene((60, 140, 200), size=(64, 64))
    sig_base = compute_frame_signature(_encode(base, "JPEG"), "image/jpeg")

    # Small random pixel noise remains similar
    rng = np.random.default_rng(7)
    noisy = np.clip(base.astype(np.int16) + rng.integers(-3, 4, size=base.shape), 0, 255).astype(np.uint8)
    sig_noisy = compute_frame_signature(_encode(noisy, "JPEG"), "image/jpeg")
    assert are_similar(sig_base, sig_noisy) is True

    # Small brightness shift without color change remains similar
    bright = np.clip(base.astype(np.int16) + 4, 0, 255).astype(np.uint8)
    sig_bright = compute_frame_signature(_encode(bright, "JPEG"), "image/jpeg")
    assert are_similar(sig_base, sig_bright) is True

    # Resolution change of same scene normalizes to same 32x32 signature
    hi_res = _rect_scene((60, 140, 200), box=(40, 32, 88, 96), size=(128, 128))
    sig_hires = compute_frame_signature(_encode(hi_res, "JPEG"), "image/jpeg")
    assert are_similar(sig_base, sig_hires) is True


def test_object_movement_detected_and_repeated_frames_do_not_trigger_vlm() -> None:
    from app.inference.visual_context import VisualContextManager
    from app.inference.vlm import MockVLMProvider
    from app.session import SessionManager
    from app.video.frame_buffer import VideoFrame

    left = _encode(_rect_scene((40, 160, 80), box=(8, 16, 28, 48)), "JPEG")
    right = _encode(_rect_scene((40, 160, 80), box=(36, 16, 56, 48)), "JPEG")
    assert are_similar(
        compute_frame_signature(left, "jpeg"),
        compute_frame_signature(right, "jpeg"),
    ) is False

    mgr = SessionManager(max_sessions=4)
    sess = mgr.create_session()
    vctx = VisualContextManager(refresh_interval_us=60_000_000)
    calls = 0

    class _CountingVLM(MockVLMProvider):
        async def stream_response(self, request):
            nonlocal calls
            calls += 1
            async for ch in super().stream_response(request):
                yield ch

    import asyncio

    red_center = _encode(_rect_scene((220, 30, 30), box=(16, 12, 48, 52)), "JPEG")
    blue_center = _encode(_rect_scene((30, 80, 220), box=(16, 12, 48, 52)), "JPEG")

    async def _run() -> None:
        vlm = _CountingVLM()
        # Push 4 identical frames -> only 1 VLM refresh triggered (repeated frames deduplicated)
        for seq in range(4):
            sess.ingest_video_frame(VideoFrame(seq, (seq + 1) * 500_000, 64, 64, "jpeg", red_center))
            vctx.schedule_background_refresh(sess, vlm)
            await asyncio.sleep(0.02)
        assert calls == 1

        # Now swap to a different color with identical geometry -> triggers scene change & VLM refresh
        outcome = sess.ingest_video_frame(VideoFrame(4, 2_500_000, 64, 64, "jpeg", blue_center))
        assert outcome.scene_change_detected == 1
        assert vctx.schedule_background_refresh(sess, vlm) is True
        await asyncio.sleep(0.02)
        assert calls == 2
        await vctx.stop()

    asyncio.run(_run())
    mgr.delete_session(sess.session_id)
