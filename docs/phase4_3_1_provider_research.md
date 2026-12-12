# Phase 4.3.1 — Alternative Live Inference Provider Research & Benchmarking

- **Date:** 2026-12-11
- **Branch:** `phase3-task2-integration`
- **Hardware / OS:** Apple Silicon M1 (`arm64`), 8 GB RAM, CPU-only, macOS
- **Configured API Keys in `.env`:** `GEMINI_API_KEY` (set); `OPENAI_API_KEY`, `GROQ_API_KEY`, `DEEPGRAM_API_KEY`, `ELEVENLABS_API_KEY` (unset)

---

## 1. Provider Research & Measured Benchmarks (Tasks 1 & 2)

> **Methodology Note:** Measured numbers come from live probes on this machine (`TestClient`, Chrome 157 `performance.now()`, and `BidiGenerateContent` WebSocket probes). External providers without configured keys are labeled **Researched (Unverified Locally)** and are never compared as equivalent to browser TTFAB.

| Candidate | Type | Audio / Video | Setup / Init | Measured First-Response / TTFT | Streaming & Cancel | M1 8GB RAM | Cost / Quota |
|---|---|---|---|---|---|---|---|
| **`PersistentGeminiVLMProvider`** (`gemini-3.5-flash-lite`) + Piper | **Measured** | WAV + JPEG/WebP | Pooled keep-alive | `1,487.82 ms` VLM TTFT; **`1,521.94 ms`** `TestClient` / **`4,176.55 ms`** Chrome 157 TTFAB | SSE + `resp.aclose()` (`2.70 ms` Chrome cancel) | Low | Free-tier OK |
| **`GeminiTextLLMProvider`** (`gemini-3.5-flash-lite`, text-only) | **Measured** | Text only (via `VisualContextManager`) | Pooled keep-alive | `1,566.9 ms` cold; `779.2–892.0 ms` warm TTFT | SSE + `resp.aclose()` | Low | Free-tier OK |
| **Gemini Live (`gemini-3.8-live` / `4-live`)** | **Measured Probe** | `pcm16k` + JPEG | WS `151–301 ms` + setup `844–845 ms` | **`TimeoutError`** (> 12,000 ms) | `BidiGenerateContent` | Low | Free-tier |
| **Gemini Live (`gemini-3.1-flash-live-preview`)** | **Measured Probe** | `pcm16k` + JPEG | WS `650.5 ms` + setup `305.5 ms` | `1,846.37 ms` audio-only (4.1); **`TimeoutError`** on JPEG / burst | `BidiGenerateContent` | Low | Free-tier |
| **Gemini Live (`2.5-flash-native-audio-latest`)** | **Measured (4.1)** | `pcm16k` + JPEG | WS `235.3 ms` + setup `634.3 ms` | `4,091.62 ms` audio-only; `5,818.65 ms` audio + JPEG | `BidiGenerateContent` | Low | Free-tier |
| **Moonshine Tiny Streaming ONNX** | **Researched (MIT)** | Local ASR (`16 kHz` PCM) | `< 300 ms` load | `~34 ms` per streaming chunk *(literature)* | Native streaming | `~26–34 MB` model, `~150–300 MB` RAM | `$0` (local CPU) |
| **faster-whisper `tiny.en`** | **Researched (MIT)** | Local ASR (`16 kHz` PCM) | `< 500 ms` load | Segment/VAD-chunked *(slower than streaming)* | Chunked | `~39–75 MB` model, `~250–400 MB` RAM | `$0` (local CPU) |
| **Groq LPU** (Llama 3.1 8B / Whisper) | **Researched (No key)** | Text + Whisper | HTTP keep-alive | `~400–600 ms` TTFT *(literature)* | SSE | Cloud | Free tier (RPM/RPD caps, no card); `$0.05–$0.90/1M` |
| **Cerebras CS-3** | **Researched (No key)** | Text LLM | HTTP keep-alive | Ultra-high tok/s (`1,850–3,000 tok/s`) | SSE | Cloud | `$5` trial (card req.); `$0.35–$1.49/1M` |
| **OpenAI Realtime (`gpt-realtime-2.1` / `mini`)** | **Researched (No key)** | Native audio-to-audio | WebSocket | Low native S2S *(no video input in S2S)* | WebSocket | Cloud | No free tier (`$10–$64/1M` audio tokens) |

---

## 2. Final Decision (Phase 4.3.1 Questions)

1. **Which provider is fastest in actual tests?**
   - **`PersistentGeminiVLMProvider` (`gemini-3.5-flash-lite`) + `PiperTTSProvider`** (`1,487.82 ms` VLM TTFT, `1,521.94 ms` `TestClient` warm TTFAB, `4,176.55 ms` Chrome 157 warm TTFAB). On `Gemini Live API`, `3.8-live` and `4-live` timed out (> 12 s) and `2.5-flash-native-audio-latest` took `4,091.62–5,818.65 ms`.
2. **Which supports the required multimodal functionality?**
   - `PersistentGeminiVLMProvider` (and `GeminiVLMProvider` fallback) natively supports WAV audio + JPEG/WebP frames with `0%` failures across our benchmarks.
3. **Can it achieve sub-500ms browser TTFAB?**
   - **No** with any currently available/configured Gemini model (`779–1,488 ms` Gemini TTFT alone exceeds `500 ms`).
4. **What trade-offs are necessary?**
   - Achieving `< 500 ms` live TTFAB requires **hybrid decoupling**: (a) **local streaming MIT ASR** (`Moonshine Tiny Streaming ONNX`, `~34 ms`, `~150–300 MB` RAM) to replace `1,490–12,906 ms` cloud `GeminiASRProvider`, **plus** (b) a **sub-250ms streaming Text LLM** (e.g., Groq/Cerebras with a developer key, or a fast local/edge model) reading `VisualContextManager` (async background VLM on scene changes), paired with Piper TTS (`~50–80 ms`).
5. **Which provider should be integrated in Phase 4.3.2?**
   - Integrate **Moonshine Tiny Streaming ONNX** (local MIT `ASRProvider`, eliminating cloud ASR round-trip latency and working 100% offline on M1 CPU) + an **OpenAI-compatible streaming `TextLLMProvider`** (supporting Groq/Cerebras/local OpenAI-compatible endpoints via `TEXT_LLM_BASE_URL` / `TEXT_LLM_API_KEY`, with `GeminiTextLLMProvider` fallback) inside `TextFirstInferenceCoordinator`, while keeping `PersistentGeminiVLMProvider` as the default multimodal path until a sub-250ms LLM key is configured.
