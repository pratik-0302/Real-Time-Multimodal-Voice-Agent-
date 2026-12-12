# Phase 4.4.2 — Reliable Visual Context Delivery and Background Refresh Observability

## 1. Objective

Improve the reliability and observability of camera-derived visual context in `PIPELINE_MODE=text_first` without introducing synchronous Gemini VLM calls on the voice-critical path.

## 2. Behavior Before vs. After

### Before
- `VisualContextManager.schedule_background_refresh()` wrapped `refresh_now()` in `with suppress(Exception):`, silently hiding Gemini refresh failures.
- At voice-turn start, `TextFirstInferenceCoordinator` read `get_latest_valid_context()` without coordinating with an in-flight background refresh (`sync_refresh_if_missing=False`). If a user spoke before the refresh finished (or right after a scene-change invalidation), `visual_context_fresh` was `false`.
- Late completions from an older scene-change refresh were only guarded by capture timestamp, not explicit generation ordering.

### After
- **Observability (`visual_context.py`, `metrics.py`):**
  - Replaced silent exception suppression with structured logging (`visual_refresh_start`, `visual_refresh_complete`, `visual_refresh_empty`, `visual_refresh_failed`, `visual_refresh_cancelled`, `visual_refresh_discarded_stale`) with safe failure categories (`rate_limit`, `timeout`, `validation_error`, `vlm_error`, `cancelled`, `unexpected_error`) and `exc_type`. No API keys, image bytes, full prompts, or user content are logged.
  - Added `SessionMetrics` fields: `visual_refresh_success_count`, `visual_refresh_failure_count`, `visual_refresh_stale_discarded_count`, `visual_refresh_duplicate_skipped_count`, `visual_refresh_duration_ms`, `visual_turn_wait_ms`, `visual_context_age_ms`, and `visual_context_freshness` (`fresh_turns`, `stale_turns`, `unavailable_turns`).
- **Bounded In-Flight Coordination (`get_or_wait_context()`):**
  - Fresh cached context is returned immediately (`0.0 ms` wait).
  - If context is missing or expired and a background refresh is already in flight, the turn awaits `asyncio.shield(refresh_task)` for up to `VISUAL_CONTEXT_TURN_WAIT_TIMEOUT_MS` (default `100 ms`).
  - Cancelling a waiting voice turn (`cancel_event`) exits the wait immediately without cancelling the shared background refresh.
  - Duplicate concurrent refreshes for the same session are skipped and counted.
  - If no refresh is in flight or the timeout elapses, the voice pipeline continues without visual context (expired descriptions are never injected into the LLM prompt).
- **Generation Guard:**
  - `VisualContextManager` increments `_generation` on `clear()` and genuine scene-change invalidations; `update_context()` discards completions from older generations or older timestamps and increments `visual_refresh_stale_discarded_count`.

## 3. Configuration

- `VISUAL_CONTEXT_TURN_WAIT_TIMEOUT_MS` (default `100`, validated `>= 0`)
- `VISUAL_CONTEXT_REFRESH_INTERVAL_MS` (retained default `2000`)
- `VISUAL_CONTEXT_MAX_AGE_MS` (retained default `5000`)

## 4. Benchmark Comparison (M1 Mac, 20-Turn Synthetic Timed Workload)

Source: `reports/phase4_4_2_visual_context_benchmark.json` via `backend/scripts/phase4_4_2_visual_context_benchmark.py` (mocked ASR/LLM/TTS + `_TimedVLM` with `[45, 65, 55, 140, 50] ms` delays, user speaking `15 ms` after frame arrival).

| Metric | Before (`wait_timeout_ms=0`) | After (`wait_timeout_ms=100`) |
|---|---:|---:|
| Fresh visual context turns | 30.0% (`6/20`) | 90.0% (`18/20`) |
| Turn-start wait P50 / P95 / max | `0.0 / 0.0 / 0.0 ms` | `29.08 / 100.32 / 100.42 ms` |
| Mock-pipeline TTFAB P50 / P95 | `0.73 / 1.25 ms` | `31.04 / 101.12 ms` |
| Refresh success / failure | `8 / 0` | `13 / 0` |
| Duplicate skipped / stale discarded | `11 / 0` | `6 / 0` |
| Leaked asyncio tasks | `0` | `0` |

Note: Mocked provider timings isolate coordination overhead only; live Gemini VLM refreshes (~1–2 s) that exceed `100 ms` still continue without blocking the voice turn beyond `100 ms`.

## 5. Tests

- Added `tests/test_phase4_4_2_visual_context_reliability.py` (7 deterministic test functions covering config validation, immediate fresh return, no-inflight immediate continuation, bounded wait success, timeout bound + `asyncio.shield` turn cancellation isolation, duplicate skip, structured error logging without secrets, stale generation race, and expired-context exclusion when Gemini fails).
