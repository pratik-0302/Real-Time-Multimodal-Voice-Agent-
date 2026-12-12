# Phase 4.2.1 — Live End-to-End Latency Baseline & Profiling Report

- **Date:** 2026-12-11
- **Branch:** `phase3-task2-integration`
- **Target:** End-to-end **TTFAB < 500 ms** with live VLM inference

---

## 1. Environment & Hardware

- **Machine:** Apple Silicon Mac M1 (`arm64`), 8 GB RAM, CPU-only (`CPUExecutionProvider`)
- **OS / Python:** `macOS-27.0.1-arm64-arm-64bit-Mach-O`, Python `3.13.7`

## 2. Provider & Model Configuration

- **VLM:** `GeminiVLMProvider` (`gemini-3.5-flash-lite` via REST SSE `streamGenerateContent?alt=sse`) and `MockVLMProvider` (Scenario A overhead baseline)
- **TTS:** `PiperTTSProvider` (`en_US-ljspeech-medium.onnx`, `22050 Hz` mono `pcm_s16le`, `8192 B` chunks) and `GeminiTTSProvider` (`gemini-3.8-flash-lite-tts` for Scenario C)

## 3. Benchmark Methodology & Clock Domains

- **Script:** `benchmarks/phase4_2_1_latency_benchmark.py` -> `reports/phase4_2_1_latency_results.json`
- **Backend clock:** `time.perf_counter_ns()` for all 13 internal pipeline stages (`vad_inference`, `utterance_dispatch_wait`, `video_selection`, `vlm_ttft`, `vlm_first_sentence`, `tts_synthesis_ttfb`, `pipeline_first_audio_enqueue`, `audio_ws_queue_wait`, `ws_binary_send`).
- **Client/Browser clock:** `time.perf_counter_ns()` in `TestClient` (measuring `t_last_voice_ns` -> `first_audio_ns` on the client side) and `performance.now()` in Chrome 157 (`StreamingAudioPlayer`). Cross-domain clock subtraction is never performed.
- **Percentiles:** `sorted(samples)[min(n - 1, int(q * (n - 1)))]` matching `summarize_ns_to_ms()` in `backend/app/monitoring/metrics.py` (with `statistics.median` for median). Note: for `n = 2`, `int(0.95 * 1) = 0` yields the lower element; both raw turn values and `max` are reported alongside percentiles.

## 4. Cold-Start vs. Warm-Session Results & 5. Per-Stage Breakdown

| Scenario | Turns (Fail) | Cold / Turn 1 TTFAB (ms) | Warm Median TTFAB (ms) | Max TTFAB (ms) | `vlm_ttft` Med (ms) | `vlm_first_sentence` Med (ms) | `tts_synthesis_ttfb` Med (ms) | Queue + WS Send Med (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A: Mock VLM + Piper TTS (1 frame)** | 6 (0) | `371.61` | **`30.72`** | `371.61` | `0.23` | `0.24` | `25.56` | `0.81` |
| **B: Live Gemini VLM + Piper TTS (1 frame)** | 4 (0) | — | **`1,662.53`** | `2,789.06` | **`1,563.52`** | `1,609.27` | `49.10` | `1.01` |
| **C: Live Gemini VLM + Gemini TTS (1 frame)** | 0 (2) | — | — | — | — | — | — | — |
| **D: Live Gemini VLM + Piper TTS (0 frames)** | 3 (0) | — | **`1,530.15`** | `1,686.23` | **`1,394.11`** | `1,464.30` | `48.67` | — |
| **E1: Live Gemini VLM + Piper TTS (2 frames)** | 2 (0) | — | **`1,703.91`** | `2,185.44` | **`1,606.49`** | `1,638.14` | `59.31` | `0.65` |
| **E2: Live Gemini VLM + Piper TTS (4 frames)** | 2 (0) | — | **`4,350.19`** | `6,231.52` | **`4,233.63`** | `4,265.11` | `79.49` | `0.50` |

## 6. Failure & Quota Statistics

- **Scenario C (`GeminiTTSProvider`):** `2 / 2` turns failed at `stage: "tts"` with **`HTTP 429` free-tier quota exceeded** (explicitly retained in `reports/phase4_2_1_latency_results.json`, never discarded).
- **Scenarios A, B, D, E:** `0` provider failures, `0` timeouts.

## 7. Comparison Against `< 500 ms` Target & Bottleneck Analysis

- **Pipeline + local Piper TTS overhead (Scenario A):** **`30.72 ms` warm median** (`93.9%` headroom below `500 ms`).
- **Live Gemini REST VLM + Piper TTS (Scenario B):** **`1,662.53 ms` warm median** (**3.3x over the `500 ms` target**).
- **Dominant Bottleneck:** **Cloud Gemini REST SSE VLM inference (`vlm_ttft = 1,563.52 ms`, ~94.0% of total TTFAB)**.

## 8. Final Decision (Task 7 Questions)

1. **Dominant bottleneck:** **VLM inference** (`vlm_ttft = 1,394–4,234 ms`).
2. **Measured stage contributions (Scenario B median `1,662.53 ms`):**
   - VAD + dispatch + video selection: `~0.04 ms` (`< 0.01%`)
   - **Gemini REST VLM TTFT:** `1,563.52 ms` (`94.0%`)
   - Sentence/clause chunking delta (`first_sentence - vlm_ttft`): `+45.75 ms` (`2.8%`)
   - Local Piper TTS first-chunk synthesis: `49.10 ms` (`3.0%`)
   - Backend WS queue wait + binary send: `1.01 ms` (`0.06%`)
3. **Most impactful optimization:** Replace stateless per-turn REST SSE VLM requests (which re-upload WAV + JPEG payload and establish/warm a new HTTP turn each time) with a **persistent streaming multimodal session (e.g. Gemini Live API / WebSocket)** or a **fast local/edge audio-vision model**, AND cap visual context to **1 frame** (sending 4 frames increased VLM TTFT from `1,563.52 ms` to `4,233.63 ms`).
4. **Is `< 500 ms` achievable with current live Gemini REST SSE (`gemini-3.5-flash-lite`)?** **No** — even with **0 video frames** (Scenario D), `vlm_ttft` median is `1,394.11 ms` (`client_ttfab_ms = 1,530.15 ms`).
5. **Required trade-offs:** Achieving `< 500 ms` requires either (a) a persistent bidirectional Live API connection (Phase 4.1 noted `gemini-3.5-flash-lite` REST vs Live model availability/quota constraints), (b) streaming audio-in / local ASR (`whisper.cpp` / `moonshine`) + small fast LLM/VLM, or (c) reducing visual payload to `<= 1` low-res JPEG frame (`<= 320x240`) with speculative pre-warmed connections.
