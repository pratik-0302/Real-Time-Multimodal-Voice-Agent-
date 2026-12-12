# Phase 4.2.3 — Text-First Architecture with Decoupled Visual Context

- **Date:** 2026-12-11
- **Branch:** `phase3-task2-integration`
- **Feature Flag:** `PIPELINE_MODE=text_first` (experimental; default remains `multimodal`)

---

## 1. Architecture & Components Implemented

- **ASR Abstraction (`backend/app/inference/asr.py`):** `ASRProvider`, `ASRRequest`, `ASRTranscriptEvent`, `MockASRProvider`, and `GeminiASRProvider` (audio-only transcription with cancellation and bounded streaming).
- **Text LLM Abstraction (`backend/app/inference/text_llm.py`):** `TextLLMProvider`, `TextLLMRequest`, `TextLLMChunk`, `MockTextLLMProvider`, and `GeminiTextLLMProvider` (persistent HTTP keep-alive text-only streaming with injected visual context freshness/age).
- **Decoupled Visual Context Manager (`backend/app/inference/visual_context.py`):** `VisualContextManager` & `VisualContextEntry` — isolated per-session cache, bounded description length (`512` chars), monotonic `captured_timestamp_us` updates (preventing stale VLM responses from overwriting newer scenes), expiration checks (`max_age_us`), and non-blocking background scene-change refresh.
- **Experimental Coordinator (`backend/app/inference/text_first_pipeline.py`):** `TextFirstInferenceCoordinator` wired behind `PIPELINE_MODE=text_first` in `backend/app/inference/config.py` and `backend/app/main.py` (including scene-change hooks on `/ws/video/{session_id}`).

---

## 2. Benchmark Comparison (`benchmarks/phase4_2_3_text_first_benchmark.py` -> `reports/phase4_2_3_results.json`)

| Architecture | Turns (Fail) | Cold Turn 1 TTFAB | Warm Median TTFAB | Warm P95 / Max TTFAB | LLM/VLM TTFT Med | TTS Synth TTFB Med |
|---|---:|---:|---:|---:|---:|---:|
| **A: Gemini REST VLM + Piper** *(Phase 4.2.1)* | 4 (0) | — | `1,662.53 ms` | `2,789.06 ms` | `1,563.52 ms` | `49.10 ms` |
| **B: Persistent Gemini VLM + Piper** *(Phase 4.2.2)* | 6 (0) | `2,041.24 ms` | **`1,521.94 ms`** | **`1,737.25 ms`** | `1,487.82 ms` | `74.87 ms` |
| **C1: Mock ASR + Mock TextLLM + Piper** *(pipeline overhead)* | 6 (0) | `445.40 ms` | `62.14 ms` | `77.21 ms` | `0.007 ms` | `66.37 ms` |
| **C2: Live `GeminiASR` + `GeminiTextLLM` + Piper** | 6 (0) | `14,774.11 ms` | **`5,166.73 ms`** | **`18,320.72 ms`** | `1,280.27 ms` *(ASR: `1,490–12,906 ms`)* | `140.50 ms` |

- **Scene-change refresh validation (Scenario C2):**
  - Initial frame (`Turn 0`, blue): `"That's just a solid blue screen."`
  - Scene change (`Turn 4`, red): `"The image is a solid red color."` (`visual_context_fresh=true` on subsequent turns).

---

## 3. Final Decision (Task 8 Questions)

1. **Which ASR and text LLM providers were tested?**
   - Offline: `MockASRProvider` + `MockTextLLMProvider`.
   - Live (using the only available configured API key `GEMINI_API_KEY`): `GeminiASRProvider` (`gemini-3.5-flash-lite`) + `GeminiTextLLMProvider` (`gemini-3.5-flash-lite`), paired with `PiperTTSProvider`. (`OPENAI_API_KEY`, `GROQ_API_KEY`, `DEEPGRAM_API_KEY` are unset, and no local ASR package is installed.)
2. **What are their measured TTFT values?**
   - `GeminiASRProvider`: `1,490–12,906 ms` first partial (`1,492–12,909 ms` final).
   - `GeminiTextLLMProvider`: `775.14–14,644.08 ms` TTFT (`1,280.27 ms` median across 6 turns; `779.2–892.0 ms` in standalone warm text-only probe).
3. **Does text-first architecture achieve sub-500ms TTFAB?**
   - **No** with live Gemini ASR + Gemini Text LLM (`5,166.73 ms` warm median TTFAB). Even `GeminiTextLLMProvider` alone (`775–1,280 ms` TTFT) exceeds `500 ms` before adding ASR or TTS.
4. **How fresh is the cached visual context?**
   - Within `max_age_us` (`15 s` in benchmark; `10 s` default) when refreshed on scene changes (`visual_context_fresh=True`), with monotonic `captured_timestamp_us` ordering preventing stale overwrites.
5. **Does the system correctly answer questions about changing scenes?**
   - **Yes**, once `VisualContextManager.refresh_now()` or `schedule_background_refresh()` completes (`"solid blue screen"` -> `"solid red color"`). However, if a user speaks *immediately* after a scene change before background VLM refresh finishes, the LLM sees the prior cached scene (or staleness metadata).
6. **What is the accuracy and latency trade-off?**
   - With cloud Gemini for both ASR and Text LLM, sequentializing two Gemini calls (`ASR -> TextLLM`) **increases** latency (`5,166.73 ms` vs `1,521.94 ms`) while losing direct acoustic/visual prosody. Text-first only wins if ASR is streaming/local (`< 150 ms`) and Text LLM is `< 250 ms`.
7. **Should text-first become the default architecture or remain experimental?**
   - **Remain experimental (`PIPELINE_MODE=text_first`).** Keep `multimodal` (`PersistentGeminiVLMProvider` + `PiperTTSProvider`, `1,521.94 ms` warm median) as the default until a `< 150 ms` streaming ASR and `< 250 ms` text LLM are available.
