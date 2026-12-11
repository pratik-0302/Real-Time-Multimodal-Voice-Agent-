# Phase 4.3.4 — Cold-Start Elimination, Tail-Latency Optimization & Browser Measurement Hardening

## 1. Objective & Scope

Phase 4.3.4 eliminates avoidable cold-start latency for **Moonshine Tiny Streaming ASR + Groq `qwen/qwen3.8-27b` + Piper TTS**, fixes the Chrome CDP 46-byte binary header measurement bug, instruments every pipeline stage with monotonic timestamps, and hardens `VisualContextManager` background refresh on Apple Silicon M1 (8 GB RAM).

## 2. Implemented Changes

- **FastAPI Lifespan Pre-Warming ([main.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/app/main.py), [asr.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/app/inference/asr.py), [tts.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/app/inference/tts.py), [config.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/app/inference/config.py))**:
  - Added `PREWARM_ASR` and `PREWARM_TTS` configuration flags (`InferenceConfig`), without overriding explicit provider selections.
  - Added `MoonshineASRProvider.prewarm()` and `PiperTTSProvider.prewarm()`, reusing existing singleton caches and `asyncio.to_thread()` so the event loop is never blocked.
  - Added `_app_lifespan` with `_PREWARM_LOCK` (preventing concurrent duplicate initialization), explicit `RuntimeError` on startup failure, `app.state.prewarm_stats` exposed on `GET /health`, and graceful shutdown cleanup (`clear_moonshine_cache()`, `clear_piper_voice_cache()`, and active session teardown).
- **Stage-Level Tail-Latency Instrumentation ([text_first_pipeline.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/app/inference/text_first_pipeline.py))**:
  - Emits `stage_timings_ms` on `tts_completed`: `asr_first_partial_ms`, `asr_final_ms`, `llm_ttft_ms`, `llm_first_sentence_ms`, `llm_total_ms`, `tts_synthesis_ttfb_ms`, and `backend_first_enqueue_ms`.
- **VisualContextManager Bug Fix & Throttled Refresh ([visual_context.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/app/inference/visual_context.py))**:
  - Fixed `AttributeError: 'VideoFrameBuffer' object has no attribute 'latest_frames'` by using `session.video_buffer.retained_entries()`.
  - Added `VISUAL_CONTEXT_REFRESH_ENABLED`, `VISUAL_CONTEXT_REFRESH_INTERVAL_MS`, and `VISUAL_CONTEXT_MAX_AGE_MS` configuration and validation.
  - Triggered initial background refresh in `TextFirstInferenceCoordinator.start()` when video frames are already buffered.
- **Repeatable Chrome CDP & Backend Benchmarks ([phase4_3_4_chrome_benchmark.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/scripts/phase4_3_4_chrome_benchmark.py), [phase4_3_4_benchmark.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/scripts/phase4_3_4_benchmark.py))**:
  - Fixed the 46-byte binary audio header parser in `phase4_3_4_chrome_benchmark.py` to match `frontend/src/playback/streamingAudioPlayer.ts` (`magic 0x56 0x41`, `version@2`, `flags@3`, `turnSeq@4`, `chunkSeq@24`, `timestampUs@28`, `sampleRate@36`, `channels@40`, `encoding@41`, `payloadLen@42`, `payload@46`).
  - Separately reports browser receive (`TTFAB`), `AudioContext` scheduling (`TTFAS`), scheduling overhead, and estimated audible playback start (`est_audible_ms`, including `baseLatency`/`outputLatency` and `10 ms` scheduling cushion).

## 3. Pre-Warming & Memory Impact (8 GB M1)

Measured via `GET /health` (`uvicorn` server process, `PREWARM_ASR=true`, `PREWARM_TTS=true`):
- **Startup pre-warm duration**: **`341.42 ms`** (`asr_init_ms = 81.47 ms`, `tts_init_ms = 259.87 ms`)
- **Server RSS before pre-warming**: `84.30 MB`
- **Server RSS after pre-warming both models**: **`325.78 MB`** (`+241.48 MB`)
- **Full benchmark runner peak RSS** (loading all scenarios A–D in one process): `750.61 MB`

## 4. Benchmark Comparison (`reports/phase4_3_4_benchmarks.json`)

| Scenario | Turns | Cold Turn 1 TTFAB | Warm TTFAB Median | Warm TTFAB P95 | Warm TTFAB Max | Barge-in Cancel |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **A. Moonshine + Groq Qwen + Piper (no pre-warm, Python)** | 11/11 | **1,091.56 ms** | 407.79 ms (`n=10`) | 909.15 ms | 909.15 ms | 0.023 ms |
| **B. Moonshine + Groq Qwen + Piper (with pre-warm, Python)** | 11/11 | **349.05 ms** | 467.02 ms (`n=10`) | 636.56 ms | 636.56 ms | 0.037 ms |
| **C. Persistent Gemini VLM + Piper (Python)** | 5/5 | 3,924.69 ms | 2,261.16 ms (`n=4`) | 2,468.21 ms (`n<5`) | 2,468.21 ms | — |
| **D. Mock ASR + Mock LLM + Piper (local baseline, Python)** | 5/5 | 85.39 ms | 97.55 ms (`n=4`) | 106.68 ms (`n<5`) | 106.68 ms | 0.021 ms |
| **B2. Chrome 157 Live (with pre-warm, `qwen/qwen3.8-27b`)** | 10/10 | **438.90 ms** | **431.20 ms** (`n=9`) | **689.00 ms** | **689.00 ms** | 0.0 ms local / 18.2 ms server |

### Corrected Chrome 157 Breakdown (`B2`, `n=9` warm turns)
- **TTFAB (browser receive)**: `431.20 ms` median, `689.00 ms` P95/max (Cold Turn 1: `438.90 ms`)
- **TTFAS (`AudioContext` scheduled)**: `431.50 ms` median, `689.20 ms` P95/max (Cold Turn 1: `440.60 ms`)
- **Scheduling overhead (`TTFAS - TTFAB`)**: `0.20 ms` median, `0.40 ms` P95/max
- **Estimated audible playback (`est_audible_ms`, `baseLatency = 5.80 ms` + `10 ms` buffer)**: **`447.30 ms`** median, `705.00 ms` P95/max (Cold Turn 1: `456.40 ms`)

## 5. Tail-Latency Root Cause Analysis

From `stage_timings_ms` in `reports/phase4_3_4_benchmarks.json`:
1. **Batch-after-VAD Moonshine ASR (`116–264 ms`)**: Because `MoonshineASRProvider.transcribe_stream` runs on the completed utterance *after* VAD hangover finishes rather than streaming live audio frames while the user is speaking, longer utterances (`Turn 9` in Chrome: `264 ms`, `Turn 3`: `235 ms`) consume half of the `500 ms` budget before the LLM request even starts.
2. **Groq `qwen/qwen3.8-27b` cloud TTFT variance (`128.18–293.24 ms` in Chrome, up to `673.67 ms` in Python Scenario A)**: Combined with `150–264 ms` ASR finalization and `70–95 ms` Piper first-chunk synthesis, any turn where `asr_final_ms + llm_first_sentence_ms > 400 ms` exceeds `500 ms` (Chrome Turns 3, 6, 9: `534.6`, `495.6`, `689.0 ms`).
3. **Cold-start elimination**: Pre-warming completely eliminated the `~740 ms` Turn 1 cold-start penalty (Python: `1,091.56 ms` -> `349.05 ms`; Chrome: `1,142.1 ms` -> `438.9 ms`).

## 6. Visual Context Freshness & Barge-In

- **Visual context freshness**: In Chrome 157, Turn 1 ran while the async Gemini VLM background refresh was still in flight (`visual_context_fresh = False`); Turns 2–4 saw `visual_context_fresh = True` (`100%` of turns within the `10 s` `max_age_ms` window after initial refresh). Turns 5–10 expired as expected because only 1 static frame was sent at session start.
- **Barge-in**: Local `AudioContext` stop measured `0.0 ms`, and server-side `stop_playback` acknowledgment arrived in `18.2 ms` in Chrome 157 (`0.023–0.037 ms` coordinator cancellation in Python).

## 7. Honest Assessment of `< 500 ms` & Recommended Phase 4.3.5

- **Is `< 500 ms` achieved?**
  - **Median & Cold Turn 1: Yes** (`438.90 ms` Cold Turn 1 TTFAB, `431.20 ms` warm median TTFAB, `447.30 ms` warm median estimated audible latency in live Chrome 157; `8/10` total turns `< 500 ms` TTFAB).
  - **P95 / Every turn: No** (`689.00 ms` Chrome P95 TTFAB, `705.00 ms` Chrome P95 estimated audible).
- **Recommended Phase 4.3.5**: Stream audio frames incrementally into `MoonshineASRProvider` *during* `SpeechState.SPEAKING` (before VAD hangover ends) so `asr_final_ms` after speech end drops from `150–264 ms` to `< 30 ms`, bringing P95 TTFAB below `500 ms`.
