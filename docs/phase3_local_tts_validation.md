# Phase 3.4 — Local CPU TTS Integration & Benchmarking Report

- **Date:** 2026-12-11
- **Hardware / OS:** Apple Silicon Mac M1 (`arm64`), 8 GB RAM, CPU-only (`CPUExecutionProvider`), macOS, Python 3.13.7
- **Selected Engine & Voice:** `piper-tts==1.9.0` + `en_US-ljspeech-medium.onnx` (`22050 Hz`, mono, `pcm_s16le`)

---

## 1. Piper vs. Kokoro Evaluation (Apple Silicon M1, 8 GB RAM, CPU)

| Criterion | Piper (`piper-tts==1.9.0`) | Kokoro (`kokoro-onnx==0.6.1`) |
|---|---|---|
| **Python 3.13 arm64 Wheel** | Native `piper_tts-1.9.0-cp39-abi3-macosx_11_0_arm64.whl` (only `onnxruntime` + `pathvalidate`) | `kokoro-onnx` + `espeakng-loader` (`macosx_11_0_arm64`) + `phonemizer` + `joblib` |
| **Model Footprint** | `en_US-ljspeech-medium.onnx` (`61 MB` + `4.9 KB` JSON) | `kokoro-v1.0.int8.onnx` (`~114 MB`) + `voices-v1.0.bin` (`~28 MB`) |
| **Peak Memory (RSS)** | **`352.52 MB`** measured (`tracemalloc` peak `8.60 MB`) | Typically `~350–600 MB` |
| **CPU Latency / RTF** | **`59.6–122.6 ms`** first chunk (short/multi-clause), **`RTF 0.028–0.052`** | Higher (`82M`-param StyleTTS2 vs lightweight VITS) |
| **Streaming & Output** | Sentence/clause synthesis + bounded PCM16 sub-chunking (`22050 Hz`, mono) | `create_stream()` async float32 chunks (`24000 Hz`, mono) |
| **Licensing** | Engine: `GPL-3.0-or-later`; `en_US-ljspeech-medium`: **Public Domain** | Wrapper: `MIT`, Weights: `Apache-2.0`; `phonemizer`/`espeak-ng`: `GPL-3.0` |

**Decision:** Selected **Piper (`piper-tts==1.9.0`)** with **`en_US-ljspeech-medium.onnx`** because it has a minimal 2-package dependency footprint on macOS arm64 Python 3.13, fits comfortably within 8 GB RAM (`352.52 MB` peak RSS), achieves `RTF 0.028–0.052` (~19–36x faster than real-time on M1 CPU), and uses a Public Domain voice dataset (`LJ Speech`). Note that `piper-tts` itself is `GPL-3.0-or-later` and is documented in `THIRD_PARTY_LICENSES.md`.

---

## 2. `PiperTTSProvider` Architecture

- **Config (`backend/app/inference/config.py`):** Added `"piper"` to `TTSProviderMode`, `PIPER_MODEL_PATH` (default `models/piper/en_US-ljspeech-medium.onnx`), `PIPER_CONFIG_PATH`, and `PIPER_CHUNK_BYTES` (default `8192`, even-aligned).
- **Provider (`backend/app/inference/tts.py`):**
  - Lazy ONNX model initialization (`PiperVoice.load(..., use_cuda=False)`), cached in a thread-safe module-level cache (`_PIPER_VOICE_CACHE`) so models are not reloaded across utterances or WebSocket sessions.
  - Graceful `TTSError` on missing `piper_tts`, missing `.onnx`/`.onnx.json` files, or load failures.
  - Non-blocking synthesis via `asyncio.to_thread()` raced against `request.cancel_event`, followed by bounded PCM16 sub-chunk emission (`max_sub_bytes`), contiguous `seq`, `validate_tts_chunk()`, and `is_final=True` EOS marker.
- **Preserved Providers:** `MockTTSProvider`, `GeminiTTSProvider`, and `ElevenLabsTTSProvider` remain intact.

---

## 3. Benchmark Results (`benchmarks/phase3_local_tts_benchmark.py`)

Measured locally on M1 CPU (`reports/phase3_local_tts_benchmark.json`):

| Scenario | First Chunk (ms) | Total Synth (ms) | Audio Duration (ms) | Chunks (`8192 B`) | Chunks/s | RTF | Cancel Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Cold Init (`PiperVoice.load`)** | — | `518.90` | — | — | — | — | — |
| **Warm Cache Lookup** | — | `0.0019` | — | — | — | — | — |
| **Short Sentence** | `85.17` | `85.32` | `1,648.62` | `9` | `105.49` | `0.0517` | — |
| **Long Sentence** | `294.32` | `295.12` | `9,903.31` | `54` | `182.98` | `0.0298` | — |
| **Multi-Sentence (3 clauses)** | `59.58` | `204.55` | `6,873.11` | `38` | `185.78` | `0.0298` | — |
| **Cancellation (after 1st chunk)** | `58.75` | `58.78` | `185.76` | `1` | `17.01` | `0.3164` | **`0.02`** |
| **5 Consecutive Turns** | `107.00–122.62` | `107.69–122.97` | `3,645.53–3,947.39` | `20–22` | `162.64–202.38` | `0.0275–0.0331` | — |

- **Peak RSS:** `352.52 MB` (`tracemalloc` peak: `8.60 MB`).

---

## 4. Live Chrome 157 Browser Validation (`TTS_PROVIDER=piper` + `VLM_PROVIDER=mock`)

- **Cold session (`session_398aaece09c5`):** `12` binary audio chunks (`87,040 B`), `sawFinalMarker: true`, backend `tts_ttfb = 411.58 ms`, `pipeline_first_audio_enqueue = 413.96 ms`, `inference_errors = 0`.
- **Warm session (`session_73e6522b3a29`, reusing cached model):** `11` binary audio chunks (`86,528 B`, `22050 Hz`, mono, `pcm_s16le`), `sawFinalMarker: true`, backend `tts_ttfb = 64.66 ms`, `pipeline_first_audio_enqueue = 66.87 ms`, browser `AudioContext` decode/schedule overhead `3.20 ms` (`ttfas - ttfab`).
- Note: End-to-end `< 500 ms` TTFAB with live cloud Gemini VLM (`1,188–3,307 ms` TTFT) is **not** claimed; Piper resolves the **TTS** bottleneck (`64.66 ms` warm TTS TTFB, zero API quota or cost).
