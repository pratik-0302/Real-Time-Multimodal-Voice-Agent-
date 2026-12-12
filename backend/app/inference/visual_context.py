"""Per-session decoupled visual context manager for text-first inference."""

import asyncio
from contextlib import suppress
from dataclasses import dataclass
import logging
import time

from app.inference.vlm import (
    VLMError,
    VLMImageInput,
    VLMProvider,
    VLMRequest,
    VLMTimeoutError,
    VLMValidationError,
)
from app.session import SessionState

logger = logging.getLogger(__name__)


def _classify_refresh_error(exc: BaseException) -> str:
    if isinstance(exc, asyncio.CancelledError):
        return "cancelled"
    if isinstance(exc, (VLMTimeoutError, asyncio.TimeoutError, TimeoutError)):
        return "timeout"
    if isinstance(exc, VLMValidationError):
        return "validation_error"
    if isinstance(exc, VLMError):
        msg = str(exc).lower()
        if (
            "401" in msg
            or "403" in msg
            or "authentication" in msg
            or "permission" in msg
            or "unauthorized" in msg
        ):
            return "auth_error"
        if "overload" in msg or "1305" in msg or "503" in msg:
            return "overload"
        if "429" in msg or "rate" in msg or "quota" in msg or "1113" in msg:
            return "rate_limit"
        return "vlm_error"
    return "unexpected_error"


@dataclass(frozen=True, slots=True)
class VisualContextEntry:
    """Bounded cached scene description tied to a specific frame capture timestamp."""

    description: str
    captured_timestamp_us: int
    updated_at_ns: int
    frame_sequence: int
    confidence: float = 1.0
    generation: int = 0


@dataclass(frozen=True, slots=True)
class VisualFreshnessDecision:
    """Authoritative evaluation of visual context availability and freshness."""

    entry: VisualContextEntry | None
    available: bool
    is_fresh: bool
    age_ms: float | None
    generation: int
    reason: str  # "fresh" | "missing" | "expired" | "generation_mismatch"


class VisualContextManager:
    """Maintains an isolated, monotonically updated scene description cache per session."""

    def __init__(
        self,
        max_age_us: int = 5_000_000,
        max_description_chars: int = 512,
        refresh_enabled: bool = True,
        refresh_interval_us: int = 2_000_000,
        scene_debounce_us: int = 300_000,
    ) -> None:
        self._max_age_us = max_age_us
        self._max_description_chars = max_description_chars
        self._refresh_enabled = refresh_enabled
        self._refresh_interval_us = refresh_interval_us
        self._scene_debounce_us = max(0, scene_debounce_us)
        self._latest: VisualContextEntry | None = None
        self._refresh_task: asyncio.Task[None] | None = None
        self._last_requested_seq: int | None = None
        self._last_refresh_frame_ts_us: int | None = None
        self._pending_scene_refresh: bool = False
        self._pending_scene_seq: int | None = None
        self._generation: int = 0
        self._rate_limit_streak: int = 0
        self._rate_limit_backoff_until_ns: int = 0
        self._last_failure_category: str | None = None

    @property
    def latest(self) -> VisualContextEntry | None:
        return self._latest

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def has_in_flight_refresh(self) -> bool:
        return self._refresh_task is not None and not self._refresh_task.done()

    @property
    def last_failure_category(self) -> str | None:
        return self._last_failure_category

    def set_refresh_enabled(self, enabled: bool) -> None:
        self._refresh_enabled = enabled
        if not enabled:
            if self._refresh_task is not None and not self._refresh_task.done():
                self._refresh_task.cancel()
            self.clear()

    def clear(self) -> None:
        self._latest = None
        self._last_requested_seq = None
        self._pending_scene_refresh = False
        self._pending_scene_seq = None
        self._generation += 1
        self._rate_limit_streak = 0
        self._rate_limit_backoff_until_ns = 0
        self._last_failure_category = None

    def update_context(
        self,
        description: str,
        captured_timestamp_us: int,
        frame_sequence: int,
        confidence: float = 1.0,
        *,
        generation: int | None = None,
        session: SessionState | None = None,
        trigger: str = "manual",
    ) -> bool:
        """Store description only if it is from the current generation and at least as recent."""
        clean = " ".join(description.split())[: self._max_description_chars].strip()
        if not clean:
            return False
        if generation is not None and generation < self._generation:
            if session is not None:
                session.metrics.visual_refresh_stale_discarded_count += 1
            logger.info(
                "visual_refresh_discarded_stale session_id=%s trigger=%s reason=older_generation "
                "refresh_gen=%d current_gen=%d frame_seq=%d",
                session.session_id if session is not None else "unknown",
                trigger,
                generation,
                self._generation,
                frame_sequence,
            )
            return False
        if self._latest is not None and captured_timestamp_us < self._latest.captured_timestamp_us:
            if session is not None:
                session.metrics.visual_refresh_stale_discarded_count += 1
            logger.info(
                "visual_refresh_discarded_stale session_id=%s trigger=%s reason=older_timestamp "
                "captured_ts_us=%d latest_ts_us=%d frame_seq=%d",
                session.session_id if session is not None else "unknown",
                trigger,
                captured_timestamp_us,
                self._latest.captured_timestamp_us,
                frame_sequence,
            )
            return False
        self._latest = VisualContextEntry(
            description=clean,
            captured_timestamp_us=captured_timestamp_us,
            updated_at_ns=time.perf_counter_ns(),
            frame_sequence=frame_sequence,
            confidence=confidence,
            generation=self._generation if generation is None else generation,
        )
        return True

    def evaluate_visual_freshness(
        self,
        *,
        reference_timestamp_us: int | None = None,
        entry: VisualContextEntry | None = None,
    ) -> VisualFreshnessDecision:
        """Authoritative single source of truth for visual context freshness."""
        target = self._latest if entry is None else entry
        if target is None:
            return VisualFreshnessDecision(
                entry=None,
                available=False,
                is_fresh=False,
                age_ms=None,
                generation=self._generation,
                reason="missing",
            )
        if reference_timestamp_us is not None:
            age_us = float(max(0, reference_timestamp_us - target.captured_timestamp_us))
        else:
            age_us = (time.perf_counter_ns() - target.updated_at_ns) / 1000.0
        age_ms = age_us / 1000.0
        if target.generation != self._generation:
            return VisualFreshnessDecision(
                entry=target,
                available=True,
                is_fresh=False,
                age_ms=age_ms,
                generation=self._generation,
                reason="generation_mismatch",
            )
        if age_us > self._max_age_us:
            return VisualFreshnessDecision(
                entry=target,
                available=True,
                is_fresh=False,
                age_ms=age_ms,
                generation=self._generation,
                reason="expired",
            )
        return VisualFreshnessDecision(
            entry=target,
            available=True,
            is_fresh=True,
            age_ms=age_ms,
            generation=self._generation,
            reason="fresh",
        )

    def get_latest_valid_context(
        self,
        reference_timestamp_us: int | None = None,
    ) -> tuple[VisualContextEntry | None, bool, float | None]:
        """Return (entry, is_fresh, age_ms) using the authoritative freshness evaluator."""
        decision = self.evaluate_visual_freshness(
            reference_timestamp_us=reference_timestamp_us
        )
        return decision.entry, decision.is_fresh, decision.age_ms

    async def get_or_wait_context(
        self,
        session: SessionState,
        *,
        reference_timestamp_us: int | None = None,
        wait_timeout_ms: int = 100,
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[VisualContextEntry | None, bool, float | None, float]:
        """Return fresh context immediately, or wait up to wait_timeout_ms for an in-flight refresh."""
        entry, is_fresh, age_ms = self.get_latest_valid_context(
            reference_timestamp_us=reference_timestamp_us
        )
        if entry is not None and is_fresh:
            return entry, True, age_ms, 0.0

        task = self._refresh_task
        if task is None or task.done() or wait_timeout_ms <= 0:
            return entry, False, age_ms, 0.0

        if cancel_event is not None and cancel_event.is_set():
            return entry, False, age_ms, 0.0

        wait_start_ns = time.perf_counter_ns()
        shielded = asyncio.shield(task)
        wait_set: set[asyncio.Future[object]] = {shielded}
        cancel_task: asyncio.Task[bool] | None = None
        if cancel_event is not None:
            cancel_task = asyncio.create_task(cancel_event.wait())
            wait_set.add(cancel_task)

        try:
            await asyncio.wait(
                wait_set,
                timeout=wait_timeout_ms / 1000.0,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            if not shielded.done():
                shielded.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await shielded
            if cancel_task is not None:
                if not cancel_task.done():
                    cancel_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await cancel_task

        wait_ms = (time.perf_counter_ns() - wait_start_ns) / 1e6
        entry, is_fresh, age_ms = self.get_latest_valid_context(
            reference_timestamp_us=reference_timestamp_us
        )
        return entry, is_fresh, age_ms, wait_ms

    async def refresh_now(
        self,
        session: SessionState,
        vlm_provider: VLMProvider,
        end_timestamp_us: int | None = None,
        cancel_event: asyncio.Event | None = None,
        *,
        trigger: str = "manual",
        refresh_generation: int | None = None,
    ) -> VisualContextEntry | None:
        """Analyze the latest buffered frame and update the cache if still current."""
        gen = self._generation if refresh_generation is None else refresh_generation
        start_ns = time.perf_counter_ns()
        logger.debug(
            "visual_refresh_start session_id=%s trigger=%s generation=%d",
            session.session_id,
            trigger,
            gen,
        )

        try:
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
            if selection.frames:
                chosen = selection.frames[-1]
            else:
                latest_entries = session.video_buffer.retained_entries()
                if not latest_entries:
                    return None
                chosen = latest_entries[-1]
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
                prompt_text=(
                    "Concisely describe the person, clothing colors, held objects, "
                    "visible text, and key surroundings in 1-2 short sentences."
                ),
                cancel_event=cancel_event,
            )
            parts: list[str] = []
            async for ch in vlm_provider.stream_response(req):
                if cancel_event is not None and cancel_event.is_set():
                    return None
                if ch.delta:
                    parts.append(ch.delta)

            duration_ns = time.perf_counter_ns() - start_ns
            session.metrics.record_visual_refresh_ns(duration_ns)
            text = "".join(parts).strip()
            if not text:
                logger.info(
                    "visual_refresh_empty session_id=%s trigger=%s generation=%d duration_ms=%.2f",
                    session.session_id,
                    trigger,
                    gen,
                    duration_ns / 1e6,
                )
                return None

            accepted = self.update_context(
                description=text,
                captured_timestamp_us=frame.timestamp_us,
                frame_sequence=frame.sequence,
                confidence=1.0 if chosen.is_scene_change else 0.9,
                generation=gen,
                session=session,
                trigger=trigger,
            )
            if accepted:
                self._rate_limit_streak = 0
                self._rate_limit_backoff_until_ns = 0
                self._last_failure_category = None
                session.metrics.visual_refresh_success_count += 1
                logger.info(
                    "visual_refresh_complete session_id=%s trigger=%s generation=%d "
                    "frame_seq=%d accepted=true duration_ms=%.2f",
                    session.session_id,
                    trigger,
                    gen,
                    frame.sequence,
                    duration_ns / 1e6,
                )
                return self._latest
            return None
        except asyncio.CancelledError:
            duration_ns = time.perf_counter_ns() - start_ns
            session.metrics.record_visual_refresh_ns(duration_ns)
            logger.info(
                "visual_refresh_cancelled session_id=%s trigger=%s generation=%d duration_ms=%.2f",
                session.session_id,
                trigger,
                gen,
                duration_ns / 1e6,
            )
            raise
        except Exception as exc:
            duration_ns = time.perf_counter_ns() - start_ns
            session.metrics.record_visual_refresh_ns(duration_ns)
            session.metrics.visual_refresh_failure_count += 1
            failure_category = _classify_refresh_error(exc)
            self._last_failure_category = failure_category
            if failure_category in ("rate_limit", "overload"):
                self._rate_limit_streak += 1
                backoff_s = min(30, 2 ** min(self._rate_limit_streak, 4))
                self._rate_limit_backoff_until_ns = (
                    time.perf_counter_ns() + backoff_s * 1_000_000_000
                )
            logger.warning(
                "visual_refresh_failed session_id=%s trigger=%s generation=%d "
                "failure_category=%s exc_type=%s duration_ms=%.2f",
                session.session_id,
                trigger,
                gen,
                failure_category,
                type(exc).__name__,
                duration_ns / 1e6,
            )
            return None

    def schedule_background_refresh(
        self,
        session: SessionState,
        vlm_provider: VLMProvider,
        *,
        _bypass_scene_debounce: bool = False,
        _pending_seq: int | None = None,
    ) -> bool:
        """Trigger non-blocking background VLM refresh on scene change or refresh interval."""
        if not self._refresh_enabled:
            return False
        if time.perf_counter_ns() < self._rate_limit_backoff_until_ns:
            session.metrics.visual_refresh_duplicate_skipped_count += 1
            return False
        if self._refresh_task is not None and not self._refresh_task.done():
            latest_frames = session.video_buffer.retained_entries()
            if latest_frames and latest_frames[-1].is_scene_change:
                self._pending_scene_refresh = True
                self._pending_scene_seq = latest_frames[-1].frame.sequence
            session.metrics.visual_refresh_duplicate_skipped_count += 1
            return False
        latest_frames = session.video_buffer.retained_entries()
        if not latest_frames:
            return False
        latest = latest_frames[-1]
        if _pending_seq is not None:
            for cand in reversed(latest_frames):
                if cand.frame.sequence == _pending_seq:
                    latest = cand
                    break
        if self._last_requested_seq == latest.frame.sequence:
            return False
        if (
            not _bypass_scene_debounce
            and self._latest is not None
            and not latest.is_scene_change
        ):
            age_ns = time.perf_counter_ns() - self._latest.updated_at_ns
            if age_ns < self._refresh_interval_us * 1000:
                return False

        trigger = "interval"
        if self._latest is None:
            trigger = "missing_context"
        if latest.is_scene_change or _bypass_scene_debounce:
            trigger = "scene_change" if latest.is_scene_change else "pending_scene_change"
            if (
                not _bypass_scene_debounce
                and self._scene_debounce_us > 0
                and self._last_refresh_frame_ts_us is not None
                and (latest.frame.timestamp_us - self._last_refresh_frame_ts_us)
                < self._scene_debounce_us
            ):
                session.metrics.visual_refresh_duplicate_skipped_count += 1
                return False
            if self._latest is not None and latest.frame.sequence != self._latest.frame_sequence:
                # Invalidate old scene description and advance generation on genuine scene change
                self._generation += 1
                self._latest = None

        self._last_requested_seq = latest.frame.sequence
        self._last_refresh_frame_ts_us = latest.frame.timestamp_us
        gen = self._generation

        async def _run() -> None:
            cancelled = False
            try:
                await self.refresh_now(
                    session,
                    vlm_provider,
                    end_timestamp_us=latest.frame.timestamp_us,
                    trigger=trigger,
                    refresh_generation=gen,
                )
            except asyncio.CancelledError:
                cancelled = True
                raise
            finally:
                current = asyncio.current_task()
                if self._refresh_task is current:
                    self._refresh_task = None
                should_follow_up = (
                    self._pending_scene_refresh
                    and not cancelled
                    and self._refresh_enabled
                    and not session.closed_event.is_set()
                )
                pending_seq = self._pending_scene_seq
                self._pending_scene_refresh = False
                self._pending_scene_seq = None
                if should_follow_up:
                    self.schedule_background_refresh(
                        session,
                        vlm_provider,
                        _bypass_scene_debounce=True,
                        _pending_seq=pending_seq,
                    )

        self._refresh_task = asyncio.create_task(_run())
        return True

    async def stop(self) -> None:
        if self._refresh_task is not None and not self._refresh_task.done():
            self._refresh_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await self._refresh_task
        self._refresh_task = None
