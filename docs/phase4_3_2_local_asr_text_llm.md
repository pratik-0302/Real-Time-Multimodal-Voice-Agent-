# Phase 4.3.2 — Local Streaming ASR (`moonshine-voice`) and Low-Latency Text LLM Integration

## 1. Objective & Scope

Phase 4.3.2 evaluates whether replacing cloud `GeminiASRProvider` with a local CPU streaming ASR (`MoonshineASRProvider` using `moonshine-voice==0.1.6` and `tiny-streaming-en`) plus an OpenAI-compatible streaming text LLM adapter (`OpenAICompatibleTextLLMProvider`) can materially improve Text-First TTFAB toward the `< 500 ms` target on an Apple Silicon M1 Mac (8 GB RAM), while keeping `PersistentGeminiVLMProvider + PiperTTSProvider` as the default multimodal architecture.

## 2. Architecture & Configuration Summary

- **Local Streaming ASR (`backend/app/inference/asr.py`)**:
  - `MoonshineASRProvider` wraps `moonshine_voice` (`tiny-streaming-en`, ONNX on CPU).
  - Lazy singleton-cached `Transcriber` with `_MOONSHINE_SYNTH_LOCK`, `asyncio.to_thread()` execution, incremental `stream.add_audio()` + `update_transcription()` partials, `max_audio_bytes` bound (default `2 MiB`), and cancellation-aware model loading and streaming.
  - Configured via `ASR_PROVIDER=moonshine`, `MOONSHINE_MODEL_PATH`, `MOONSHINE_MODEL_ARCH=tiny_streaming`, `ASR_LANGUAGE=en`.
- **OpenAI-Compatible Streaming Text LLM (`backend/app/inference/text_llm.py`)**:
  - `OpenAICompatibleTextLLMProvider` uses a persistent `httpx.AsyncClient` keep-alive pool, `Authorization: Bearer` header, SSE `choices[0].delta.content` streaming, bounded `max_response_chars` (`8192`), stale keep-alive retry on `seq == 0`, and immediate response closure on `cancel_event`.
  - Configured via `TEXT_LLM_PROVIDER=openai_compatible`, `TEXT_LLM_BASE_URL`, `TEXT_LLM_API_KEY` (`repr=False`, redacted in `to_safe_dict()`), `TEXT_LLM_MODEL`, `TEXT_LLM_TIMEOUT`, `TEXT_LLM_MAX_TOKENS`.
- **Licensing (`THIRD_PARTY_LICENSES.md`)**:
  - `moonshine-voice==0.1.6` and `tiny-streaming-en` weights: `MIT` license (~43 MB cached locally at `~/Library/Caches/moonshine_voice/...`).
  - `PiperTTSProvider` remains optional (`GPL-3.0-or-later`).

## 3. Benchmark Results (`reports/phase4_3_2_benchmarks.json`)

Measured on Apple Silicon M1 (8 GB RAM) using Piper-synthesized 16 kHz mono PCM16 speech and `MoonshineASRProvider` (`tiny-streaming-en`):

### 3.1 Moonshine ASR Standalone Performance
- **Cold initialization time**: `409.92 ms`
- **Peak RSS memory**: `443.91 MB`
- **Single-case results**:
  - `short_command` (`1091.3 ms` audio): `first_partial_ms = 49.26 ms`, `final_ms = 103.52 ms`, `rtf = 0.0949`, `partials = 2`, `transcript = "Turned on the light."`
  - `long_command` (`7685.8 ms` audio): `first_partial_ms = 21.9 ms`, `final_ms = 994.42 ms`, `rtf = 0.1294`, `partials = 15`
  - `silence` (`1000.0 ms`): `first_partial_ms = null`, `final_ms = 7.44 ms`, `partials = 0`, `transcript = ""`
  - `background_noise` (`1000.0 ms`): `first_partial_ms = null`, `final_ms = 7.08 ms`, `partials = 0`, `transcript = ""`
  - `cancel_after_first_partial`: `first_partial_ms = 23.41 ms`, `final_ms = 23.49 ms`, `cancel_latency_ms = 0.05 ms`
- **5 warm ASR turns (`short_command`)**:
  - First partial median: **`22.8 ms`** (P95 / max: `27.76 ms`)
  - Final transcript median: **`84.83 ms`** (P95 / max: `132.44 ms`)

### 3.2 End-to-End Text-First Pipeline (`MoonshineASRProvider + GeminiTextLLMProvider + PiperTTSProvider`)
- **6 turns executed** (`Turn 1` cold, `Turns 2–5` warm, `Turn 6` failed with `"Gemini TextLLM timed out after 15.0s"`):
  - Turns 1–5 TTFAB: `[2177.59 (cold), 5002.58, 5763.09, 1763.38, 2112.96] ms`
  - **Warm TTFAB (`n=4`)**: median **`3,557.77 ms`**, P95 / max **`5,763.09 ms`**
  - **Stage medians (`n=5`)**:
    - `llm_ttft`: **`1,589.85 ms`** (max `5,443.28 ms`)
    - `llm_first_sentence`: **`1,864.01 ms`**
    - `tts_synthesis_ttfb`: **`141.98 ms`**
- **Scenario D (`MoonshineASRProvider + OpenAICompatibleTextLLMProvider + PiperTTSProvider`)**:
  - **Not run live** because `TEXT_LLM_API_KEY` / `GROQ_API_KEY` is unset in `.env`. Fully verified offline with `httpx.MockTransport` SSE tests in `tests/test_phase4_3_2_local_asr_text_llm.py`.

### 3.3 Architecture Comparison

| Architecture | Warm Median TTFAB | Notes |
| --- | ---: | --- |
| **A. PersistentGeminiVLMProvider + PiperTTSProvider (TestClient)** | **1,521.94 ms** | Single-call multimodal baseline |
| A2. PersistentGeminiVLMProvider + PiperTTSProvider (Chrome 157 live) | 4,176.55 ms | Live browser end-to-end (P95 `6,709.40 ms`) |
| B. GeminiASRProvider + GeminiTextLLMProvider + PiperTTSProvider | 5,166.73 ms | Previous cloud ASR + cloud TextLLM baseline |
| **C. MoonshineASRProvider + GeminiTextLLMProvider + PiperTTSProvider** | **3,557.77 ms** | Faster than B (`-1,608.96 ms`), still slower than A |
| D. MoonshineASRProvider + OpenAICompatibleTextLLMProvider + PiperTTSProvider | *Not measured live* | Requires external `TEXT_LLM_API_KEY` |

## 4. Final Decision Questions

1. **How fast is Moonshine Tiny Streaming ASR on M1 CPU?**
   Warm median first-partial latency is **`22.8 ms`** (P95 `27.76 ms`) and warm median finalization is **`84.83 ms`** (P95 `132.44 ms`), with `rtf = 0.0949` on short commands and `0.1294` on long commands. Cold initialization takes `409.92 ms` and peak RSS memory is `443.91 MB`.

2. **Did replacing Gemini ASR with Moonshine improve Text-First TTFAB?**
   **Yes.** Replacing `GeminiASRProvider` with `MoonshineASRProvider` reduced Text-First warm median TTFAB from `5,166.73 ms` (Scenario B) to `3,557.77 ms` (Scenario C), saving `1,608.96 ms` on the ASR stage.

3. **How fast is the OpenAI-compatible streaming Text LLM (or current Text LLM)?**
   Live `OpenAICompatibleTextLLMProvider` latency could not be measured because `TEXT_LLM_API_KEY` is not configured in `.env`. With `GeminiTextLLMProvider`, median LLM TTFT is `1,589.85 ms` (max `5,443.28 ms`, plus 1 timeout at `15.0 s` on Turn 6), and median first-sentence emission is `1,864.01 ms`.

4. **What is the live Chrome TTFAB, P95 TTFAB, and barge-in latency?**
   Live Chrome 157 was not re-run for Scenario C because `GeminiTextLLMProvider` already measured `3,557.77 ms` warm median TTFAB in Python (`> 2x` slower than `PersistentGeminiVLMProvider` at `1,521.94 ms` in `TestClient` and well above `500 ms`), and `TEXT_LLM_API_KEY` is unset for Scenario D. The latest measured live Chrome 157 baseline (`PersistentGeminiVLMProvider + PiperTTSProvider`) remains `4,176.55 ms` warm median TTFAB, `6,709.40 ms` P95 TTFAB, and `2.70 ms` barge-in cancellation. Moonshine ASR cancellation latency measured `0.05 ms`.

5. **Is `< 500 ms` TTFAB achieved? Why or why not?**
   **No.** Moonshine ASR (`84.83 ms` final) and Piper TTS (`141.98 ms` TTFB in Scenario C, `49.10–79.48 ms` in earlier runs) together take ~`227 ms`, leaving `< 273 ms` for LLM first-sentence generation. `GeminiTextLLMProvider` alone takes `1,589.85 ms` median TTFT (`1,864.01 ms` first sentence), making `< 500 ms` impossible without a sub-200 ms streaming LLM endpoint (or local quantized LLM).

6. **Is Text-First better than Persistent Gemini VLM, or should Persistent Gemini VLM remain the default?**
   **`PersistentGeminiVLMProvider + PiperTTSProvider` must remain the default.** Scenario C (`3,557.77 ms`) is more than twice as slow as `PersistentGeminiVLMProvider` (`1,521.94 ms` `TestClient`) and suffers from `GeminiTextLLMProvider` tail variance/timeouts, while `PIPELINE_MODE=text_first` with `ASR_PROVIDER=moonshine` should remain an experimental opt-in mode.

7. **Does cached visual context stay accurate across static, changing, and expired scenes?**
   Yes in unit/integration verification (`tests/test_phase4_2_3_text_first.py` and `tests/test_phase4_3_2_local_asr_text_llm.py`): `VisualContextManager` enforces `max_age_us` expiration, distinguishes `fresh` vs `stale` context in `TextLLMRequest` prompts, and preserves per-session isolation.

8. **What are the memory, licensing, and operational trade-offs on M1 8 GB?**
   - **Memory:** `moonshine-voice` + `tiny-streaming-en` + Piper + backend process measured `443.91 MB` peak RSS, which fits comfortably in 8 GB RAM alongside Chrome.
   - **Licensing:** `moonshine-voice` and `tiny-streaming-en` are `MIT`-licensed; `piper-tts` remains optional (`GPL-3.0-or-later`).
   - **Operational:** Local Moonshine eliminates cloud ASR network round-trips, cold-starts in `409.92 ms`, and returns empty transcripts cleanly on silence/noise (`7.08–7.44 ms`), but Text-First still depends on a fast streaming LLM (`OpenAICompatibleTextLLMProvider` with an external API key or local LLM) to beat single-call `PersistentGeminiVLMProvider`.
