# Phase 4.3.3 — Groq LLM Integration, Latency Optimization & Benchmarking

## 1. Objective & Scope

Phase 4.3.3 integrates Groq's OpenAI-compatible streaming Chat Completions endpoint (`https://api.groq.com/openai/v1`) via the existing `OpenAICompatibleTextLLMProvider` and benchmarks **Moonshine Tiny Streaming ASR + Groq LLM + Piper TTS** against the Phase 4.3.2 Gemini baselines on Apple Silicon M1 (8 GB RAM).

## 2. Configuration & Security

- **Provider reuse**: Reused [`OpenAICompatibleTextLLMProvider`](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/app/inference/text_llm.py) without adding a separate Groq-specific provider class.
- **Settings & secret handling**:
  - Updated [`InferenceConfig.from_env()`](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/app/inference/config.py) to fall back to `GROQ_API_KEY` when `TEXT_LLM_API_KEY` is empty or an unexpanded `${...}` placeholder.
  - Added `TextLLMRateLimitError` (subclass of `TextLLMError`) for HTTP `429` responses and `input_tokens` / `output_tokens` parsing from SSE `usage` / `x_groq.usage` payloads on `TextLLMChunk`.
  - `.env` remains gitignored (`.gitignore:12`), `text_llm_api_key` is `repr=False`, `to_safe_dict()` exposes only `has_text_llm_api_key: bool`, and HTTP error messages never include `Authorization` headers.

## 3. Groq Account Model Verification

Queried `GET https://api.groq.com/openai/v1/models` (`HTTP 200`):
- **Available chat models tested**:
  1. `openai/gpt-oss-20b` (requested #1)
  2. `openai/gpt-oss-120b` (requested #2)
  3. `qwen/qwen3.8-27b` (third fast chat model available on the account; `llama-3.1-8b-instant` was not present in this account's `/models` list)
- **Quota / rate-limit observations**: `0` HTTP `429` errors and `0` timeouts across all 33 end-to-end benchmark turns (`11` per model) and 10 live Chrome turns.

## 4. Hardware & Environment

- **Platform**: `macOS-27.0.1-arm64-arm-64bit-Mach-O` (`arm64` Apple Silicon M1, 8 GB RAM)
- **Python**: `3.13.7`
- **Peak RSS (benchmark process with Moonshine + Piper loaded)**: `563.58 MB`
- **Audio / TTS**: `MoonshineASRProvider` (`tiny-streaming-en`, `MIT`), `PiperTTSProvider` (`en_US-ljspeech-medium.onnx`, 22050 Hz mono PCM16LE, optional `GPL-3.0-or-later`).

## 5. End-to-End Pipeline Benchmark (`backend/scripts/phase4_3_3_groq_benchmark.py`)

Each model ran **11 consecutive turns** (Turn 1 cold + Turns 2–11 warm, `n = 10` warm) through `TextFirstInferenceCoordinator` + `MoonshineASRProvider` + `OpenAICompatibleTextLLMProvider` + `PiperTTSProvider`:

| Configuration | Success | Cold TTFAB | Warm TTFAB Median | Warm TTFAB P95 | Warm TTFAB Max | Warm LLM TTFT Median | Warm LLM Total Median | Barge-in Cancel |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A. Persistent Gemini VLM + Piper (historical TestClient) | — | — | 1,521.94 ms | — | — | — | — | — |
| B. Gemini ASR + Gemini Text LLM + Piper (historical) | — | — | 5,166.73 ms | — | — | — | — | — |
| C. Moonshine ASR + Gemini Text LLM + Piper (Phase 4.3.2) | 5/6 | 2,177.59 ms | 3,557.77 ms (`n=4`) | 5,763.09 ms (`n<5`) | 5,763.09 ms | 1,589.85 ms | — | — |
| **D. Moonshine + Groq `openai/gpt-oss-20b` + Piper** | **11/11** | **835.74 ms** | **868.18 ms** (`n=10`) | **1,015.48 ms** | **1,015.48 ms** | **781.80 ms** | **794.64 ms** | **0.05 ms** |
| **E. Moonshine + Groq `openai/gpt-oss-120b` + Piper** | **11/11** | **782.12 ms** | **841.10 ms** (`n=10`) | **1,221.00 ms** | **1,221.00 ms** | **737.48 ms** | **773.51 ms** | **0.045 ms** |
| **F. Moonshine + Groq `qwen/qwen3.8-27b` + Piper** | **11/11** | **345.40 ms** | **454.75 ms** (`n=10`) | **2,701.30 ms** | **2,701.30 ms** | **370.39 ms** | **396.01 ms** | **0.063 ms** |

### Why `openai/gpt-oss-20b` and `openai/gpt-oss-120b` are slower than `qwen/qwen3.8-27b`
Standalone SSE probes (`reports/phase4_3_3_groq_benchmarks.json`) show why:
- `openai/gpt-oss-20b` emitted `81–169` total output tokens for a 1-sentence answer (`103.06–279.53 tok/s`) because it generates internal reasoning tokens before the first `delta.content` token (`593.32–782.23 ms` TTFT).
- `openai/gpt-oss-120b` emitted `161–192` total output tokens (`247.62–265.62 tok/s`, `555.12–726.04 ms` TTFT) for the same reason.
- `qwen/qwen3.8-27b` emitted `17–21` tokens directly as `delta.content`, achieving `370.39 ms` warm median LLM TTFT (with 1 tail outlier at `2,701.30 ms` on Turn 3).

## 6. Live Chrome 157 Validation (`qwen/qwen3.8-27b`)

Tested live against `uvicorn` (`PIPELINE_MODE=text_first`, `ASR_PROVIDER=moonshine`, `TEXT_LLM_PROVIDER=openai_compatible`, `TEXT_LLM_MODEL=qwen/qwen3.8-27b`, `TTS_PROVIDER=piper`) and Vite (`http://127.0.0.1:5173`) in **Chrome 157.0.8103.81** over real WebSockets (`/ws/video` + `/ws/audio?inference=1`) with Piper-synthesized 16 kHz spoken turns (`session_7e61fb8e8ac0`):

- **Turns succeeded**: `10 / 10` (`0` errors)
- **Cold Turn 1 TTFAB**: `1,142.1 ms`
- **Warm TTFAB (Turns 2–10, `n=9`)**:
  - **Median**: **`429.5 ms`** (8 of 9 warm turns `< 500 ms`: `380.1, 474.7, 423.1, 430.5, 327.7, 429.5, 453.7, 533.5, 290.6 ms`)
  - **P95 / Max**: **`533.5 ms`**
- **Local AudioContext cancellation**: `0.1 ms`
- **Measurement note**: `sched_ms` / `audible_ms` were `null` in the inline CDP script because the script's binary header offset check skipped scheduling; audio framing and `StreamingAudioPlayer` scheduling remain verified by `frontend/tests/frontend.test.ts` (`15 passed`).

## 7. Response Quality Evaluation

- **Relevance & conciseness**: All 3 Groq models answered in 1–2 concise, natural sentences suitable for Piper TTS playback.
- **Visual context & hallucinations**:
  - In the Python benchmark (where `VisualContextManager` was updated before each turn), all 3 models accurately referenced the desk lamp, ceramic mug, notebook color, and plant without hallucinating unseen objects.
  - In the live Chrome run (where `sync_refresh_if_missing=False` and no background VLM refresh had completed), `qwen/qwen3.8-27b` honestly stated it had no current camera view (`"I don't have a current view of your screen..."`) instead of fabricating scene details.
- **ASR edge case**: Moonshine transcribed `"Turn on the desk lamp."` as `"Turn on the desk slant."` in Turn 1 of the Python benchmark (`openai/gpt-oss-20b`), showing minor small-model ASR sensitivity on short imperatives.

## 8. Sub-500 ms Target Verdict & Next Optimization

- **Is `< 500 ms` TTFAB achieved?**
  - **With `qwen/qwen3.8-27b`**: **Yes on warm median** (`454.75 ms` Python, **`429.5 ms`** live Chrome 157, `8/9` warm turns `< 500 ms`), though **P95** (`533.5 ms` Chrome, `2,701.30 ms` Python) and **cold Turn 1** (`1,142.1 ms` Chrome) exceed `500 ms`.
  - **With `openai/gpt-oss-20b` (`868.18 ms`) and `openai/gpt-oss-120b` (`841.10 ms`)**: **No**, because default reasoning tokens delay `delta.content` by ~`737–782 ms`.
- **Remaining bottlenecks & next optimization**:
  1. **Reasoning overhead on `gpt-oss-20b`/`120b`**: Setting `reasoning_effort="low"` (or using non-reasoning fast models) would eliminate the ~`400 ms` pre-content reasoning delay.
  2. **Cold-start & tail latency**: Pre-warming Moonshine/Piper at server startup (`lifespan`) avoids the `1,142.1 ms` Turn 1 cold spike, and decoupling visual context refresh onto a background timer ensures `VisualContextManager` is populated before the first visual question.
