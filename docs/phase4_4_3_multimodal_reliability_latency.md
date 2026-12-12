# Phase 4.4.3 — Multimodal Reliability, Visual Context Correctness & End-to-End Latency Optimization

## 1. Executive Summary

Resolved the `visual_context_freshness` vs `turn_stage_traces` contradiction, added authoritative per-turn visual freshness evaluation at LLM dispatch, added monotonic end-to-end per-turn tracing, separated `VISUAL_QUERY_MAX_WAIT_MS=1500` from the `100 ms` turn-start coordination bound, added `300 ms` scene-change refresh debouncing, and reduced live Groq TTFT from **626.4 ms** (`openai/gpt-oss-20b`) to **162.83 ms P50 / 301.06 ms P95** (`qwen/qwen3.8-27b`), yielding **250.74 ms P50 / 513.96 ms P95** server-side first-audio enqueue latency in the 10-turn live benchmark.

## 2. Root Cause of Freshness Metric Inconsistency

In Phase 4.4.2, `TextFirstInferenceCoordinator._run_turn()` recorded `record_visual_turn_outcome()` **before** ASR finalization and **before** the post-ASR visual-query fallback. Turns that had `None` at turn start (e.g. `turn_008`, `turn_011`) incremented `visual_context_unavailable_turns`, then succeeded during the visual-query wait and logged `visual_context_fresh: true` in `turn_stage_traces`.

### Fix (`evaluate_visual_freshness` + single LLM-dispatch recording)
- Added `VisualContextManager.evaluate_visual_freshness()` as the single authoritative evaluator checking existence, generation match (`entry.generation == self._generation`), and `age_us <= max_age_us`.
- Recorded `record_visual_turn_outcome()` **once** at the exact moment of LLM dispatch, alongside 10 explicit per-turn fields:
  - `visual_context_available_at_turn_start`
  - `visual_context_fresh_at_turn_start`
  - `visual_context_age_at_turn_start_ms`
  - `visual_refresh_in_flight_at_turn_start`
  - `visual_turn_wait_ms`
  - `visual_context_received_after_wait`
  - `visual_context_injected_into_llm`
  - `visual_context_fresh_at_llm_dispatch`
  - `visual_context_source` (`cached` | `inflight_refresh` | `on_demand_refresh` | `none`)
  - `visual_context_generation`

## 3. Three Visual Refresh Paths & Configuration

1. **Background refresh (`VISUAL_CONTEXT_REFRESH_INTERVAL_MS=2000`, `scene_debounce_us=300_000`):** Triggered asynchronously on video ingestion; scene changes invalidate `self._latest` and advance `_generation` immediately while debouncing back-to-back refreshes within `300 ms`.
2. **Bounded turn-start coordination (`VISUAL_CONTEXT_TURN_WAIT_TIMEOUT_MS=100`):** Awaits an already-in-flight refresh via `asyncio.shield` for up to `100 ms`. Non-visual turns never wait longer.
3. **Explicit visual-query fallback (`VISUAL_QUERY_MAX_WAIT_MS=1500`):** Only when `not is_fresh` after ASR, `_is_visual_query(transcript)` is True, and frames exist in `video_buffer`: reuses an in-flight refresh up to `1500 ms` or runs a bounded `on_demand_refresh`. On timeout, continues without visual context.

## 4. Per-Turn Tracing

`turn_stage_traces` and `tts_completed.stage_timings_ms` now record `correlation_id`, `asr_finalization_ms`, `visual_cache_lookup_ms`, `visual_turn_wait_ms`, `visual_on_demand_refresh_ms`, `prompt_build_ms`, `groq_headers_ms`, `groq_ttft_ms`, `groq_first_delta_ms`, `tts_ttfb_ms`, `first_audio_enqueue_ms`, and `end_to_end_ttfab_ms: null` (clearly distinguishing server enqueue from browser audible playback).

## 5. Groq TTFT Analysis & Optimization

- Live comparison (`backend/scripts` / `.env` models):
  - `openai/gpt-oss-20b`: `615.2–630.9 ms` warm median TTFT (`546.2–567.3 ms` headers, `153` input tokens) due to internal reasoning overhead.
  - `qwen/qwen3.8-27b`: **`168.6 ms`** warm median TTFT (`166.9 ms` headers, `99` input tokens).
- Switched `.env` `TEXT_LLM_MODEL` to `qwen/qwen3.8-27b` and trimmed `TextLLMRequest.system_prompt` while preserving safety and visual-grounding instructions.

## 6. Benchmark Results (`reports/phase4_4_3_benchmarks.json`)

### Mocked Integration Suite (Scenarios A–I, 10 turns each)

| Scenario | Fresh % | Injected % | Visual Wait P50 / P95 (ms) | First Enqueue P50 / P95 (ms) |
|---|---:|---:|---:|---:|
| A. Audio-only | 0.0% | 0.0% | 0.0 / 0.0 | 12.55 / 12.61 |
| B. Camera non-visual (warm) | 100.0% | 100.0% | 0.0 / 0.0 | 12.54 / 12.58 |
| C. Visual (warm) | 100.0% | 100.0% | 0.0 / 0.0 | 12.88 / 13.11 |
| D. Visual missing (in-flight) | 80.0% | 80.0% | 0.0 / 40.2 | 53.13 / 59.45 |
| E. Visual missing (no in-flight) | 80.0% | 80.0% | 0.0 / 0.0 | 59.25 / 59.56 |
| F. Visual after scene change | 100.0% | 100.0% | 0.0 / 45.61 | 58.53 / 64.39 |
| G. Visual during Gemini timeout | 0.0% | 0.0% | 250.68 / 250.9 | 415.51 / 416.41 |
| H. Consecutive unchanged scene | 100.0% | 100.0% | 0.0 / 0.0 | 13.43 / 13.81 |
| I. Rapid scene changes (27 debounced) | 100.0% | 100.0% | 0.0 / 10.48 | 58.74 / 59.20 |

### Live-Provider Benchmark (10 turns: `qwen/qwen3.8-27b` + Piper TTS + Gemini `gemini-3.5-flash-lite`)

- **Completed / Errors:** `10 / 0` (`10/10` fresh & injected)
- **Groq TTFT:** P50 `162.83 ms`, P95 `301.06 ms`, max `431.54 ms`
- **Piper TTS TTFB:** P50 `81.28 ms`, P95 `128.16 ms`
- **Server First-Audio Enqueue:** P50 `250.74 ms`, P95 `513.96 ms`, max `688.08 ms`
- **Gemini background refresh:** `2,742.0 ms` (`1` call)
- **Memory & tasks:** `82.95 MB -> 243.61 MB` RSS, `0` leaked tasks
