# Phase 4.1 — Gemini Live API Feasibility & Latency Proof

- **Date:** 2026-12-11
- **Starting Point:** Phase 3 commit `24c96eb`
- **Endpoint Tested:** `wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent` (`x-goog-api-key` header, `proxy=None`, `certifi` SSL bundle)
- **Machine-Readable Probe Output:** `reports/phase4_live_api_probe.json`

---

## 1. Account Access & Supported Live Models

Queried `GET /v1beta/models?pageSize=100` on the configured `GEMINI_API_KEY` (HTTP `200`). Models advertising `bidiGenerateContent`:

- `models/gemini-2.5-flash-native-audio-latest` (`countTokens`, `bidiGenerateContent`)
- `models/gemini-2.5-flash-native-audio-preview-09-2025` (`countTokens`, `bidiGenerateContent`)
- `models/gemini-2.5-flash-native-audio-preview-12-2025` (`countTokens`, `bidiGenerateContent`)
- `models/gemini-3.1-flash-live-preview` (`bidiGenerateContent`)
- `models/gemini-3.8-live` (`bidiGenerateContent`)
- `models/gemini-3.8-live-extended-thinking` (`bidiGenerateContent`)
- `models/gemini-4-live` (`bidiGenerateContent`)
- `models/gemini-3.5-live-translate-preview`, `models/gemini-4-live-translate`, `models/gemini-transcribe-live-1`, `models/gemini-robotics-er-2-streaming-preview`

---

## 2. Protocol & Media Format Verification

- **Input Audio:** `audio/pcm;rate=16000` (raw 16 kHz mono 16-bit little-endian PCM chunks base64-encoded in `realtimeInput.audio`), terminated with `realtimeInput.audioStreamEnd: true`.
- **Input Video/Image:** `image/jpeg` in `realtimeInput.video`.
- **Output Capabilities:** `generationConfig.responseModalities: ["AUDIO"]` with `outputAudioTranscription: {}` streams `24 kHz` raw PCM16 audio chunks (`inlineData`) plus incremental transcription text (`serverContent.outputTranscription`).
- **Transport Note:** When `HTTPS_PROXY` is set in the shell, `websockets.connect` fails at handshake with `HTTP 403` (`proxy` blocks WebSocket upgrade); bypassing the proxy (`proxy=None`) with `certifi` CA roots succeeds.

---

## 3. Live WebSocket Probe Results

| Model | WS Connect (ms) | `setupComplete` (ms) | Audio-Only 1st Resp (ms) | Audio-Only Total (ms) | Audio + JPEG 1st Resp (ms) | Audio + JPEG Total (ms) | Interruption Event |
|---|---:|---:|---:|---:|---:|---:|---|
| `models/gemini-2.5-flash-native-audio-latest` | 235.30 | 634.31 | **4,091.62** (`"Hello there!"`, 48 KB PCM) | 5,729.91 | **5,818.65** (`"Red."`, 30.7 KB PCM) | 7,262.93 | `interrupted=false` (1-word turn finished before server barge-in) |
| `models/gemini-3.1-flash-live-preview` | 281.01 | 744.42 | **1,846.37** (`"Hello to you!"`, 45.6 KB PCM) | 2,884.50 | **TimeoutError** (> 15,000 ms) | — | Not reached |

---

## 4. Comparison vs. Phase 3 REST Baseline

| Metric | Phase 3 REST (`gemini-3.5-flash-lite` SSE) | Gemini Live API (`BidiGenerateContent`) |
|---|---:|---:|
| **First Response / TTFT** | `3,306.63 ms` median (Chrome session) / `1,188.24 ms` median (`TestClient` 5-turn) | `1,846.37 ms` (`3.1-flash-live-preview` audio-only) / `4,091.62–5,818.65 ms` (`2.5-flash-native-audio-latest`) |
| **Audio + Image Reliability** | **100%** (JPEG + WebP + WAV across all turns) | `2.5-flash-native-audio-latest` succeeded; `3.1-flash-live-preview` **timed out** on `realtimeInput.video` |
| **Cancellation Latency** | **`2.10 ms`** (playback) / **`13.20 ms`** (inference) | Server `interrupted` did not trigger on short turn (`32 ms` burst) |
| **`< 500 ms` TTFAB Target** | **Not met** | **Not met** (`1,846–5,819 ms` > `500 ms`) |

---

## 5. Go / No-Go Recommendation

**Recommendation: NO-GO for replacing the Phase 3 REST SSE pipeline with `BidiGenerateContent` at this stage.**

1. **Latency Does Not Solve `< 500 ms` TTFAB:** Even over a persistent WebSocket, `gemini-3.1-flash-live-preview` took `1,846.37 ms` (audio-only) and `gemini-2.5-flash-native-audio-latest` took `4,091.62 ms` (audio-only) / `5,818.65 ms` (audio + JPEG) from `audioStreamEnd` to first response event—neither approaches `< 500 ms`, and `2.5-flash-native-audio-latest` is slower than `gemini-3.5-flash-lite` REST SSE.
2. **Multimodal Stability Risk:** `gemini-3.1-flash-live-preview` timed out on `realtimeInput.video` + `audioStreamEnd`, whereas Phase 3 REST (`gemini-3.5-flash-lite`) reliably handled both JPEG and WebP frames.
3. **Cancellation Determinism:** Phase 3's local `SessionInferenceCoordinator` + `StreamingAudioPlayer` already achieves **`2.10–13.20 ms`** cancellation without relying on remote server-side barge-in detection.
4. **Preserve REST Baseline:** Keep `GeminiVLMProvider` (REST SSE) as the primary VLM backend and do not remove REST fallback. Live API can remain an optional future experiment (e.g., streaming continuous mic audio *without* `audioStreamEnd` or benchmarking `gemini-3.8-live` / `gemini-4-live`).
