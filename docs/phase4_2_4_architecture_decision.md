# Phase 4.2.4 — Final Architecture Optimization & Performance Decision

- **Date:** 2026-12-11
- **Branch:** `phase3-task2-integration`
- **Hardware / OS:** Apple Silicon Mac M1 (`arm64`), 8 GB RAM, CPU-only (`CPUExecutionProvider`), macOS, Python 3.13.7

---

## 1. Cross-Phase Architecture Comparison (Measured)

| Architecture | Where Measured | Warm Median TTFAB | Warm P95 / Max TTFAB | VLM / LLM TTFT Med | TTS Synth TTFB Med | `< 500 ms` Met? |
|---|---|---:|---:|---:|---:|---|
| **Text-First Mock (`MockASR` + `MockLLM` + `Piper`)** | `TestClient` (4.2.3) | `62.14 ms` *(pipeline only)* | `77.21 ms` | `0.007 ms` | `66.37 ms` | N/A (Mock) |
| **Multimodal Mock (`MockVLM` + `Piper`)** | `TestClient` (4.2.1) | `30.72 ms` *(pipeline only)* | `32.23 ms` | `0.23 ms` | `25.56 ms` | N/A (Mock) |
| **Gemini REST VLM + Piper** | `TestClient` (4.2.1) | `1,662.53 ms` | `2,789.06 ms` | `1,563.52 ms` | `49.10 ms` | **No** |
| **Persistent Gemini VLM + Piper** | `TestClient` (4.2.2) | **`1,521.94 ms`** | **`1,737.25 ms`** | **`1,487.82 ms`** | `74.87 ms` | **No** |
| **Persistent Gemini VLM + Piper (Live Chrome 157)** | Chrome 157 (4.2.4) | **`4,176.55 ms`** *(1.47–6.71 s)* | **`6,709.40 ms`** | `3,982.35 ms` | `79.48 ms` | **No** |
| **Gemini ASR + Gemini Text LLM + Piper** | `TestClient` (4.2.3) | `5,166.73 ms` | `18,320.72 ms` | `1,280.27 ms` *(+ASR)* | `140.50 ms` | **No** |
| **Gemini Live API (`BidiGenerateContent`)** | WS Probe (4.1) | `1,846.37–5,818.65 ms` | — | `1,846–5,819 ms` | Integrated | **No** |

---

## 2. Safe Pipeline Optimizations Applied

1. **`PersistentGeminiVLMProvider` (`VLM_PROVIDER=gemini_persistent`):** Reuses HTTP keep-alive connections across turns (`-140.59 ms` warm median, `-1,051.81 ms` tail/max in Phase 4.2.2).
2. **`SentenceClauseChunker` early first-clause split (`max_first_clause_chars=36`, `min_first_clause_chars=12`):** Emits the first speakable phrase on a word boundary by 36 chars even without punctuation, allowing Piper TTS to start while Gemini is still streaming the first sentence.
3. **Piper CPU TTS (`PiperTTSProvider`):** `49.10–79.48 ms` warm synthesis TTFB (`~19–36x` faster than real-time on M1 CPU, `352.52 MB` RSS) vs `1,332.9 ms` + `HTTP 429` free-tier quota on hosted Gemini TTS.

---

## 3. Live Chrome 157 End-to-End Validation (`reports/phase4_2_4_final_benchmarks.json`)

- **Scenario:** `PersistentGeminiVLMProvider` (`gemini-3.5-flash-lite`) + `PiperTTSProvider` (`en_US-ljspeech-medium.onnx`), live JPEG scenes + scene change on Turn 4 + barge-in on Turn 6.
- **Turn 1 (Cold):** `ttfab_ms = 4,163.70 ms`, `ttfas_ms = 4,164.90 ms` (`26` chunks).
- **Warm Turns 2–5 (`n=4`):**
  - Browser TTFAB: median **`4,176.55 ms`**, P95/max **`6,709.40 ms`** (`1,472.5`, `3,397.8`, `6,709.4`, `4,955.3 ms`).
  - Browser TTFAS: median **`4,176.80 ms`**, P95/max **`6,709.50 ms`** (`+0.25 ms` `AudioContext` scheduling delta).
- **Barge-In Cancellation (Turn 6):** **`2.70 ms`** (`stop_playback` + `inference_cancelled`, `0` errors).
- **Backend Stage Medians:** `vad_inference = 0.0099 ms`, `vlm_ttft = 3,982.35 ms`, `vlm_first_sentence = 4,033.46 ms`, `tts_synthesis_ttfb = 79.48 ms`, `audio_ws_queue_wait + ws_binary_send = 0.64 ms`.

---

## 4. Final Decision (Phase 4.2.4 Questions)

1. **Fastest measured live architecture:** **`PersistentGeminiVLMProvider` (`gemini-3.5-flash-lite`) + `PiperTTSProvider`** (`1,521.94 ms` warm median in `TestClient`; `4,176.55 ms` warm median under Chrome 157 live run).
2. **Median and P95 TTFAB:** `1,521.94 ms` median / `1,737.25 ms` P95 (`TestClient`, `n=5` warm); `4,176.55 ms` median / `6,709.40 ms` P95 (Chrome 157, `n=4` warm).
3. **Is `< 500 ms` achievable with available providers?** **No.** Application overhead (VAD + visual selection + Piper TTS + WebSocket + Chrome `AudioContext`) is only **`~31–85 ms`** (`93%+` headroom below `500 ms`), while cloud Gemini inference TTFT alone (`1,488–3,982 ms` multimodal; `779–1,280 ms` text-only; `1,846–5,819 ms` Live API) exceeds `500 ms`.
4. **What prevents further improvement?** Cloud VLM/LLM server-side prefill & time-to-first-token latency on the available `GEMINI_API_KEY` tier, plus lack of local GPU/NPU acceleration for sub-200ms local VLM/LLM inference within 8 GB RAM and lack of funded low-latency cloud keys (e.g., Groq/Deepgram/ElevenLabs paid).
5. **Which architecture should be submitted?** Submit the **Multimodal `PersistentGeminiVLMProvider` (`VLM_PROVIDER=gemini_persistent`) + `PiperTTSProvider` (or `MockTTSProvider` fallback)** architecture, keeping `GeminiVLMProvider` (`gemini`) and experimental `PIPELINE_MODE=text_first` intact behind config flags.
6. **Which components are optional due to licensing or provider limitations?**
   - `PiperTTSProvider` (`piper-tts==1.9.0`, `GPL-3.0-or-later`): optional behind `TTS_PROVIDER=piper` pending challenge-manager GPL confirmation (`MockTTSProvider` is the MIT/BSD-clean default).
   - `GeminiTTSProvider` (`HTTP 429` free-tier quota) and `ElevenLabsTTSProvider` (`HTTP 401/402/403` free-tier restrictions): optional when funded accounts/quotas are available.
   - `PIPELINE_MODE=text_first`: experimental (`5,166.73 ms` with Gemini ASR+LLM), ready for future sub-150ms local/streaming ASR + sub-250ms LLM.
