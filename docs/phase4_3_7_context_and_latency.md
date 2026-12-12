# Phase 4.3.7 — Multimodal Context Correctness & Tail-Latency Optimization

## 1. Objective

Phase 4.3.7 resolves the two remaining issues from Phase 4.3.6:
1. **Issue A (Stale visual context)**: On Turn 27, a non-visual follow-up about Mercury received a stale red-image description (`Visual context (stale, ...)`).
2. **Issue B (Tail latency)**: Instrument Groq TTFT and Moonshine ASR finalization to identify the exact root causes of P95/max latency spikes.

## 2. Root Cause & Fix for Stale Visual Context

- **Root cause**:
  - `TextFirstInferenceCoordinator._run_turn()` passed `ctx_entry.description` into `TextLLMRequest` even when `is_fresh` was `False`.
  - `OpenAICompatibleTextLLMProvider.build_user_prompt()` and `GeminiTextLLMProvider.build_prompt_text()` still formatted `Visual context (stale, ...): <description>` whenever `visual_context_text` was non-empty.
  - `VisualContextManager.schedule_background_refresh()` did not invalidate the prior scene's cached entry when a genuine scene change arrived.
- **Fix ([text_first_pipeline.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/app/inference/text_first_pipeline.py), [text_llm.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/app/inference/text_llm.py), [visual_context.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/app/inference/visual_context.py), [config.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/app/inference/config.py))**:
  - Set default `VISUAL_CONTEXT_MAX_AGE_MS=5000` (`5_000_000 us`).
  - Pass `visual_context_text=ctx_entry.description if (ctx_entry is not None and is_fresh) else None`.
  - Update `build_user_prompt()` / `build_prompt_text()` to emit `"Visual context: unavailable or expired."` whenever `not request.visual_context_is_fresh`.
  - Invalidate `self._latest = None` on genuine scene change in `schedule_background_refresh()` while the new refresh is in flight.
  - Historical text conversation (`request.history`) remains intact so prior visual Q&A stays in conversation history without masquerading as current camera evidence.

## 3. Groq Tail-Latency Instrumentation (`reports/phase4_3_7_benchmarks.json`)

Added `headers_ms`, `first_byte_ms`, `ttft_ms`, `inter_token_max_ms`, `retry_delay_ms`, and `total_ms` to `OpenAICompatibleTextLLMProvider`:
- **Standalone 10-turn Groq `qwen/qwen3.8-27b` probe (`n=9` warm)**:
  - `headers_ms`: median `159.47 ms`, P95 `450.98 ms`
  - `first_byte_ms`: median `160.06 ms`, P95 `451.66 ms`
  - `ttft_ms`: median `160.61 ms`, P95 `451.88 ms`
  - `inter_token_max_ms`: median `8.18 ms`, P95 `73.02 ms`
- **Live Chrome 30-turn `qwen/qwen3.8-27b` (`n=29` warm)**:
  - `warm_llm_headers_summary`: median `165.55 ms`, P95 `444.86 ms`, max `740.21 ms`
  - `warm_llm_ttft_summary`: median `190.69 ms`, P95 `445.51 ms`, max `741.09 ms`
- **Root cause**: `99%+` of Groq P95/max TTFT (`444.86 → 445.51 ms` P95, `740.21 → 741.09 ms` max) occurs *before* HTTP response headers arrive (network RTT + Groq cloud queueing/scheduling), not in Python SSE parsing or connection reuse.

## 4. ASR Pacing & Accuracy Investigation

- **Paced 32 ms vs burst-fed (`5` phrases)**:
  - Burst-fed: median `69.56 ms`, P95 `82.46 ms`
  - Real-time `32 ms` paced: median **`49.10 ms`**, P95 **`79.87 ms`**
- **Phonetic accuracy observations (`tiny-streaming-en`)**:
  - `"What is two plus two?"` → `"What is 2 plus 2?"` (accurate)
  - `"Turn on the desk lamp."` → `"Turn on the desk slam."` (minor phonetic miss)
  - `"Explain photosynthesis in one brief sentence."` → `"Next, slang photosynthesis in one brief sentence."` (onset phonetic miss)

## 5. Before vs After 30-Turn Live Chrome 157 Comparison (`Chrome/157.0.8103.81`, M1 8GB)

| Metric | Phase 4.3.6 (Before) | Phase 4.3.7 (After) | Change |
| --- | ---: | ---: | ---: |
| Turns succeeded | 30/30 (`0` 429, `0` TO) | 30/30 (`0` 429, `0` TO) | Unchanged |
| Cold Turn 1 TTFAB | 661.3 ms | **652.3 ms** | -9.0 ms |
| Warm TTFAB P50 (`n=29`) | 450.0 ms | **438.3 ms** | -11.7 ms |
| Warm TTFAB P95 (`n=29`) | 1,080.8 ms | **728.0 ms** | **-352.8 ms** |
| Warm TTFAB Max (`n=29`) | 1,653.0 ms | **953.3 ms** | **-699.7 ms** |
| Warm TTFAS P50 / P95 | 450.3 / 1,081.2 ms | **438.4 / 728.1 ms** | -11.9 / -353.1 ms |
| Warm Est. Audible P50 / P95 | 466.1 / 1,097.0 ms | **454.2 / 743.9 ms** | -11.9 / -353.1 ms |
| ASR Finalization P50 / P95 | 84.17 / 223.02 ms | **83.92 / 130.03 ms** | -0.25 / -92.99 ms |
| Turn 27 (Mercury follow-up) | Hallucinated red image | **Accurate Mercury answer** | **Fixed** |
| Server RSS (pre-warmed) | 305.59 MB | 318.20 MB (`530.88 ms` prewarm) | +12.61 MB |

## 6. Remaining Limitations & Recommended Next Phase

- **Warm P95 TTFAB (`728.0 ms`)** remains above `500 ms` due to Groq free-tier cloud TTFT variance (`445.51 ms` P95, `741.09 ms` max).
- **Moonshine `tiny-streaming-en`** occasionally mishears onset/short words; evaluating `base_streaming` on M1 CPU is worthwhile if memory (`~80–120 MB` delta) fits.
- **Recommended next phase**: **Phase 4.3.8 — Security and Resource Audit** (per `docs/NEXT_STEPS.md`).
