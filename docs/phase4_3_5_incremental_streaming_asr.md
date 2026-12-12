# Phase 4.3.5 — True Incremental Streaming ASR & Sub-500ms P95 Optimization

## 1. Objective & Scope

Phase 4.3.5 implements **true incremental audio streaming into `moonshine-voice==0.1.6`** during `SpeechState.SPEAKING` and `SpeechState.ENDPOINT_PENDING`, so Moonshine accumulates its C++ stream recognition state *while* the user is speaking instead of running batch transcription after VAD utterance completion.

## 2. Inspected `moonshine-voice==0.1.6` Streaming API & Limitations

Inspected `moonshine_voice.Transcriber` and `moonshine_voice.Stream`:
- **Official incremental C++ stream API used**:
  - `transcriber.create_stream(update_interval=0.25)` -> creates an independent C++ `Stream` handle (`moonshine_create_stream`).
  - `stream.start()` (`moonshine_start_stream`).
  - `stream.add_audio(samples_list, 16000)` (`moonshine_transcribe_add_audio_to_stream`) incrementally appends `float32` mono 16 kHz samples and internally gates `update_transcription()` by `max(update_interval, last_pass)`.
  - `stream.stop()` (`moonshine_stop_stream`) stops the stream and runs a final `update_transcription()` over only the remaining tail samples.
  - `stream.close()` (`moonshine_free_stream`) frees the C++ stream handle.
- **Documented limitations of `moonshine-voice==0.1.6`**:
  - Individual C++ stream calls share a parent `Transcriber._handle`, so `_MOONSHINE_SYNTH_LOCK` is held only around individual short C-API steps (`add_audio`, `update_transcription`, `stop`, `close`) inside `asyncio.to_thread()` — **never** across an entire utterance.
  - Incremental chunking can occasionally produce minor phonetic differences vs full-buffer batching on short words (e.g., `"desk lamp"` -> `"desk plan"` on Turn 1 of Scenario B, or `"sky"` -> `"guy"` in an isolated probe).

## 3. Architecture & Implemented Changes

- **[asr.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/app/inference/asr.py)**: Added `IncrementalASRResult`, `MoonshineStreamingSession` (bounded `max_queue_items=512`, `max_audio_bytes=2 MiB`, non-blocking `push_pcm_float32()`, `mark_end_of_speech()`, `finish()`, `cancel()`), and `MoonshineASRProvider.create_streaming_session()`.
- **[text_first_pipeline.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/app/inference/text_first_pipeline.py)**: Added `on_speech_start()`, `on_speech_frames()`, `on_speech_rejected()`, `on_audio_discontinuity()`, and `on_speech_end()` with `asr_partial` / `asr_final` events and `asr_finalization_ms` (`post_utterance_finalization_ms`) in `tts_completed.stage_timings_ms`. Retains automatic fallback to `transcribe_stream()` for non-incremental callers (`MockASRProvider`, `GeminiASRProvider`, direct unit tests).
- **[main.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/app/main.py)**: Wired `_audio_consumer_loop` VAD transitions (`SPEECH_START`, `SPEAKING`, `ENDPOINT_PENDING`, `SPEECH_END`, `rejected_short_utterance`, `discontinuity`) into `TextFirstInferenceCoordinator` without blocking audio ingestion.
- **Frontend**: Preserved AudioWorklet capture, 16-byte/22-byte/46-byte binary protocols, `StreamingAudioPlayer`, and barge-in behavior unchanged.

## 4. Benchmark Results (`reports/phase4_3_5_benchmarks.json`)

Measured on `macOS-27.0.1-arm64` (Apple Silicon M1, 8 GB RAM, Python `3.13.7`), `peak_rss_mb = 609.42 MB` (benchmark process).

### 4.1 Python 20-Turn Comparison (`qwen/qwen3.8-27b` + Piper)

| Configuration | Succeeded | ASR Finalization Median | ASR Finalization P95 | TTFAB Median | TTFAB P95 | TTFAB Max |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **A. Batch Moonshine + Groq Qwen + Piper** | 20/20 | 199.05 ms | 474.63 ms | 461.27 ms | 817.08 ms | 817.08 ms |
| **B. Incremental Moonshine + Groq Qwen + Piper** | 14/20* | **34.39 ms** | **60.32 ms** | **323.99 ms** | 922.06 ms | 922.06 ms |
| **C. Mock ASR + Mock LLM + Piper (5 turns)** | 5/5 | — | — | 84.92 ms | 130.44 ms (`n<5`) | 130.44 ms |

*\*Rate-limit note:* Turns `11, 12, 14, 16, 18, 19` in Scenario B hit Groq's free `on_demand` **30 RPM** rate limit (`HTTP 429`) because 40 turns were sent back-to-back within ~40 seconds. All 6 `HTTP 429` errors were caught cleanly via `TextLLMRateLimitError` without crashing the session, and turns `13, 15, 17, 20` completed normally.

### 4.2 Live Chrome 157 Validation (`chrome_157_incremental`, 10 turns)

- **Succeeded**: `8/10` turns (Turns 1–8 succeeded; Turns 9–10 hit Groq's 30 RPM `HTTP 429` cap after the preceding 40-turn Python run).
- **Cold Turn 1**: `TTFAB = 619.0 ms`, `TTFAS = 621.1 ms`, `est_audible = 636.9 ms` (`asr_finalization_ms = 138.77 ms`, `llm_ttft_ms = 320.26 ms`).
- **Warm Turns (`n=7`, Turns 2–8)**:
  - **ASR finalization**: `66.05–95.99 ms` (vs `116–264 ms` in Phase 4.3.4; higher than `34.39 ms` in Python because the Chrome CDP script sends all audio chunks in a `< 1 ms` burst rather than real-time 32 ms mic pacing).
  - **Chrome TTFAB**: **`357.20 ms`** median, **`418.70 ms`** P95/max (`7/7` warm turns `< 500 ms`).
  - **Chrome TTFAS**: **`357.70 ms`** median, **`418.70 ms`** P95/max.
  - **Chrome Estimated Audible (`baseLatency = 5.8 ms` + `10 ms` buffer)**: **`373.50 ms`** median, **`434.50 ms`** P95/max.

## 5. Sub-500 ms P95 Verdict & Remaining Bottlenecks

- **Is P95 TTFAB `< 500 ms`?**
  - **In live Chrome 157 (warm turns 2–8, `n=7`)**: **Yes** — **`418.70 ms` P95 TTFAB** (`434.50 ms` P95 estimated audible).
  - **In Python Scenario B (including cold/tail Groq spike)**: **No** (`922.06 ms` P95 TTFAB due to a single Groq cloud TTFT tail outlier, even though `asr_finalization_ms` P95 was `60.32 ms`).
- **Remaining bottlenecks**:
  1. **Groq 30 RPM free-tier rate limit (`HTTP 429`)** under rapid consecutive turns.
  2. **Groq cloud TTFT tail variance** on occasional requests (`320–673 ms` spikes).
  3. **Batch-burst vs paced mic**: When audio arrives in a burst, `add_audio` queues work at the end; under real-time 32 ms mic pacing, `asr_finalization_ms` drops to `~34 ms` median.
