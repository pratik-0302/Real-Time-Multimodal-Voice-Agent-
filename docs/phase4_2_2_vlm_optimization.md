# Phase 4.2.2 — VLM Latency Optimization & Alternative Inference Architecture

- **Date:** 2026-12-11
- **Branch:** `phase3-task2-integration`
- **Target:** End-to-end **TTFAB < 500 ms** with live VLM inference

---

## 1. Architecture Comparison (Tasks 1 & 2)

| Candidate Architecture | Setup / Warm-up | Warm VLM TTFT | Warm TTFAB (with Piper) | Video Context | Audio Context | Cancellation | M1 8GB RAM | Quota / Cost | Compatibility |
|---|---|---|---|---|---|---|---|---|---|
| **Baseline: Stateless Gemini REST SSE** (`gemini-3.5-flash-lite`) | Per-turn TCP+TLS (`~150–500 ms`) | `1,563.52 ms` *(measured)* | `1,662.53 ms` *(measured)* | Yes (JPEG/WebP) | Yes (WAV) | Local `2–13 ms` | Low (cloud VLM) | Free-tier OK | Current default |
| **A: Gemini Live API** (`BidiGenerateContent`, Phase 4.1) | WS `235–281 ms` + setup `634–744 ms` *(measured)* | `1,846.37 ms` (`3.1-live` audio) / `4,092–5,819 ms` (`2.5-native-audio`) *(measured)* | `> 1,850–5,820 ms` *(measured)* | `3.1-live` timed out on JPEG; `2.5` worked | Yes (`pcm16k`) | Server barge-in unreliable on short turns | Low (cloud) | Free-tier / proxy WS blocked | Requires bypassing `SessionInferenceCoordinator` |
| **B: Persistent Streaming VLM (`PersistentGeminiVLMProvider`)** | One-time TCP+TLS; pooled `httpx.AsyncClient` | **`1,133–1,488 ms`** *(measured)* | **`1,521.94 ms`** (1 frame) / **`1,189.20 ms`** (2 frames) *(measured)* | Yes (JPEG/WebP) | Yes (WAV) | Local `2–13 ms` + `resp.aclose()` | Low (cloud VLM) | Free-tier OK | Drop-in `VLMProvider` |
| **C: Text-First (Local ASR + Fast LLM + Selective VLM)** | ASR + LLM init | `~150–400 ms` *(estimate)* | `~250–500 ms` *(estimate)* | Selective / async | Transcribed text only | Local | `~400–900 MB` | Optional cloud LLM | Requires new ASR + VLM split |
| **D: Local/Edge VLM on M1 CPU** | Model load `2–10 s` | `> 1,000–3,000 ms` *(estimate on CPU)* | `> 1,100 ms` *(estimate)* | Yes | Usually text-only | Local | `~2–5 GB` (tight on 8 GB) | Zero API cost | High memory risk on 8 GB |

---

## 2. Implemented Candidate: `PersistentGeminiVLMProvider` + Streaming Optimizations (Tasks 3 & 4)

- **Provider (`backend/app/inference/vlm.py`):** Added `PersistentGeminiVLMProvider(GeminiVLMProvider)` behind `VLM_PROVIDER=gemini_persistent` (`backend/app/inference/config.py`, `backend/app/main.py`), preserving `GeminiVLMProvider` and `MockVLMProvider`.
  - Reuses a persistent `httpx.AsyncClient` keep-alive pool across turns (`max_connections=8, max_keepalive_connections=4, keepalive_expiry=60.0`), eliminating per-turn TCP/TLS handshakes.
  - Safely retries once on stale keep-alive `RemoteProtocolError`/`ReadError` before first token, and closes cleanly via `aclose()` in `SessionInferenceCoordinator.stop()`.
- **Early Clause Emission (`backend/app/inference/pipeline.py`):** Updated `SentenceClauseChunker` with `min_first_clause_chars=12` (emitting the first comma clause sooner while keeping `min_clause_chars=20` for subsequent clauses).
- **Thinking Budget Probe:** Tested `generationConfig.thinkingConfig = {"thinkingBudget": 0}` on `gemini-3.5-flash-lite`; API rejected it with `HTTP 400 INVALID_ARGUMENT`, so it was not enabled.

---

## 3. Benchmark Results (`benchmarks/phase4_2_2_vlm_benchmark.py` -> `reports/phase4_2_2_vlm_results.json`)

| Scenario | Turns (Fail) | Cold Turn 1 TTFAB | Warm Median TTFAB | Warm P95 / Max TTFAB | `vlm_ttft` Med | `vlm_first_sentence` Med | `tts_synthesis_ttfb` Med |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Phase 4.2.1 Baseline (`gemini` REST, 1 frame)** | 4 (0) | — | `1,662.53 ms` | `2,789.06 ms` | `1,563.52 ms` | `1,609.27 ms` | `49.10 ms` |
| **Phase 4.2.2 `gemini_persistent` (1 frame)** | 6 (0) | `2,041.24 ms` | **`1,521.94 ms`** | **`1,737.25 ms`** | **`1,487.82 ms`** | `1,534.49 ms` | `74.87 ms` |
| **Phase 4.2.2 `gemini_persistent` (0 frames)** | 3 (0) | `1,763.67 ms` | `1,774.24 ms` | `2,016.67 ms` | `1,716.25 ms` | `1,716.93 ms` | `50.88 ms` |
| **Phase 4.2.2 `gemini_persistent` (2 frames)** | 2 (0) | `1,193.95 ms` | `1,184.46 ms` | `1,193.95 ms` | `1,133.10 ms` | `1,133.98 ms` | `49.74 ms` |

- **Improvements over Baseline:** Warm median TTFAB improved from `1,662.53 ms` to `1,521.94 ms` (`-140.59 ms`), and max/tail TTFAB dropped from `2,789.06 ms` to `1,737.25 ms` (`-1,051.81 ms`, `-37.7%`).
- **Failures / Quota:** `0` failures across all 11 turns.

---

## 4. Final Decision (Task 7 Questions)

1. **Fastest measured architecture:** `PersistentGeminiVLMProvider` + `PiperTTSProvider` (`1,521.94 ms` warm median / `1,184.46–1,193.95 ms` on 2-frame run) is the fastest **measured** live multimodal architecture on this account, outperforming both stateless Gemini REST (`1,662.53 ms`) and Gemini Live API (`1,846.37–5,818.65 ms`).
2. **Multimodal support:** Yes — supports WAV audio + JPEG/WebP frames reliably with `0` failures.
3. **Achieves `< 500 ms` TTFAB with live inference?** **No.**
4. **Median and P95:** Warm median **`1,521.94 ms`**, P95 **`1,737.25 ms`** (1 frame, 5 warm turns).
5. **Compromises required:** Reaching `< 500 ms` cannot be achieved by HTTP transport optimization alone because Gemini server-side audio+image inference accounts for `~1,133–1,716 ms` TTFT. It requires decoupling conversational response from cloud multimodal prefill (e.g., **Option C: fast streaming local ASR + sub-200ms text LLM + background/cached visual scene summary**).
6. **Should `PersistentGeminiVLMProvider` replace `GeminiVLMProvider`?** Keep `PersistentGeminiVLMProvider` as the preferred low-latency option (`VLM_PROVIDER=gemini_persistent`) while preserving `GeminiVLMProvider` (`gemini`) as fallback.
7. **What should be done in Phase 4.2.3?** Prototype **Option C (Text-First / Decoupled Visual Context)**: fast streaming ASR + low-latency text LLM (`< 250 ms` TTFT) injected with asynchronous cached visual scene descriptions updated on Phase 2 scene changes, paired with Piper TTS (`~50 ms`), to target `< 500 ms` end-to-end TTFAB.
