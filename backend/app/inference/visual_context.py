"""Per-session decoupled visual context manager for text-first inference."""

import asyncio
from contextlib import suppress
from dataclasses import dataclass
import time

from app.inference.vlm import VLMImageInput, VLMProvider, VLMRequest
from app.session import SessionState


@dataclass(frozen=True, slots=True)
class VisualContextEntry:
    """Bounded cached scene description tied to a specific frame capture timestamp."""

    description: str
    captured_timestamp_us: int
    updated_at_ns: int
    frame_sequence: int
    confidence: float = 1.0


class VisualContextManager:
    """Maintains an isolated, monotonically updated scene description cache per session."""

    def __init__(
        self,
        max_age_us: int = 10_000_000,
        max_description_chars: int = 512,
        refresh_enabled: bool = True,
        refresh_interval_us: int = 2_000_000,
    ) -> None:
        self._max_age_us = max_age_us
        self._max_description_chars = max_description_chars
        self._refresh_enabled = refresh_enabled
        self._refresh_interval_us = refresh_interval_us
        self._latest: VisualContextEntry | None = None
        self._refresh_task: asyncio.Task[None] | None = None
        self._last_requested_seq: int | None = None

    @property
    def latest(self) -> VisualContextEntry | None:
        return self._latest

    def clear(self) -> None:
        self._latest = None
        self._last_requested_seq = None

    def update_context(
        self,
        description: str,
        captured_timestamp_us: int,
        frame_sequence: int,
        confidence: float = 1.0,
    ) -> bool:
        """Store description only if it is at least as recent as the current entry."""
        clean = " ".join(description.split())[: self._max_description_chars].strip()
        if not clean:
            return False
        if self._latest is not None and captured_timestamp_us < self._latest.captured_timestamp_us:
            return False
        self._latest = VisualContextEntry(
            description=clean,
            captured_timestamp_us=captured_timestamp_us,
            updated_at_ns=time.perf_counter_ns(),
            frame_sequence=frame_sequence,
            confidence=confidence,
        )
        return True

    def get_latest_valid_context(
        self,
        reference_timestamp_us: int | None = None,
    ) -> tuple[VisualContextEntry | None, bool, float | None]:
        """Return (entry, is_fresh, age_ms) without treating expired context as current."""
        entry = self._latest
        if entry is None:
            return None, False, None
        if reference_timestamp_us is not None:
            age_us = max(0, reference_timestamp_us - entry.captured_timestamp_us)
            age_ms = age_us / 1000.0
            is_fresh = age_us <= self._max_age_us
            return entry, is_fresh, age_ms
        age_ms = (time.perf_counter_ns() - entry.updated_at_ns) / 1e6
        is_fresh = (age_ms * 1000.0) <= self._max_age_us
        return entry, is_fresh, age_ms

    async def refresh_now(
        self,
        session: SessionState,
        vlm_provider: VLMProvider,
        end_timestamp_us: int | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> VisualContextEntry | None:
        """Synchronously analyze the latest buffered frame and update the cache."""
        ref_us = end_timestamp_us
        if ref_us is None:
            latest_frames = session.video_buffer.retained_entries()
            if not latest_frames:
                return None
            ref_us = latest_frames[-1].frame.timestamp_us
        selection = session.select_visual_context(
            start_timestamp_us=ref_us,
            end_timestamp_us=ref_us,
            max_frames=1,
        )
        if not selection.frames:
            return None
        chosen = selection.frames[-1]
        frame = chosen.frame
        enc = (
            "webp"
            if frame.encoding in ("webp", "image/webp")
            else "jpeg"
        )
        req = VLMRequest(
            session_id=session.session_id,
            turn_id="visual_ctx",
            request_id=f"vctx-{frame.sequence}",
            pcm_audio=b"\x00\x00" * 800,  # 50 ms silent placeholder for image-only description
            utterance_start_us=frame.timestamp_us,
            utterance_end_us=frame.timestamp_us,
            sample_rate=16000,
            channels=1,
            frames=(
                VLMImageInput(
                    payload=frame.payload,
                    encoding=enc,  # type: ignore[arg-type]
                    timestamp_us=frame.timestamp_us,
                    is_scene_change=chosen.is_scene_change,
                ),
            ),
            prompt_text="Describe what is visible in the image in one brief sentence.",
            cancel_event=cancel_event,
        )
        parts: list[str] = []
        async for ch in vlm_provider.stream_response(req):
            if cancel_event is not None and cancel_event.is_set():
                return None
            if ch.delta:
                parts.append(ch.delta)
        text = "".join(parts).strip()
        if text and self.update_context(
            description=text,
            captured_timestamp_us=frame.timestamp_us,
            frame_sequence=frame.sequence,
            confidence=1.0 if chosen.is_scene_change else 0.9,
        ):
            return self._latest
        return None

    def schedule_background_refresh(
        self,
        session: SessionState,
        vlm_provider: VLMProvider,
    ) -> bool:
        """Trigger non-blocking background VLM refresh on scene change or refresh interval."""
        if not self._refresh_enabled:
            return False
        if self._refresh_task is not None and not self._refresh_task.done():
            return False
        latest_frames = session.video_buffer.retained_entries()
        if not latest_frames:
            return False
        latest = latest_frames[-1]
        if self._last_requested_seq == latest.frame.sequence:
            return False
        if self._latest is not None and not latest.is_scene_change:
            age_ns = time.perf_counter_ns() - self._latest.updated_at_ns
            if age_ns < self._refresh_interval_us * 1000:
                return False
        self._last_requested_seq = latest.frame.sequence

        async def _run() -> None:
            with suppress(Exception):
                await self.refresh_now(session, vlm_provider, end_timestamp_us=latest.frame.timestamp_us)

        self._refresh_task = asyncio.create_task(_run())
        return True

    async def stop(self) -> None:
        if self._refresh_task is not None and not self._refresh_task.done():
            self._refresh_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await self._refresh_task
        self._refresh_task = None
