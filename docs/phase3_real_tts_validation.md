# Phase 3.3 — Real Streaming TTS Integration & Validation Report

- **Date:** 2026-12-11
- **Hardware / OS:** Apple Silicon Mac M1, 8 GB RAM, macOS
- **Active Default `.env`:** `VLM_PROVIDER=gemini` (`gemini-3.5-flash-lite`), `TTS_PROVIDER=mock` (`GeminiTTSProvider` selectable via `TTS_PROVIDER=gemini` when quota permits)

---

## 1. Provider Research & Account Access Findings

| Provider / Endpoint | Access & Format Check | Result |
|---|---|---|
| **ElevenLabs** (`/v1/user/subscription`, `/v1/voices`, `/stream-input`, `/stream`) | `ELEVENLABS_API_KEY` | **Blocked on current plan:** `401` (`missing_permissions: user_read`), `403` (`WebSocket upgrades are not allowed` via proxy), `402` (`Free users cannot use library voices via the API`). |
| **Gemini `gemini-2.5-flash-preview-tts`** (`streamGenerateContent?alt=sse`) | `GEMINI_API_KEY` | **ReadTimeout** (> 15 s) on SSE streaming. |
| **Gemini `gemini-3.8-flash-lite-tts`** (`streamGenerateContent?alt=sse`) | `GEMINI_API_KEY` | **Supported & Streaming:** `audio/l16; rate=24000; channels=1` (verified signed 16-bit little-endian mono PCM16, `LE diff/rms=0.134` vs `BE diff/rms=1.087`). Hit **free-tier `HTTP 429` quota** during multi-turn browser validation. |

---

## 2. `GeminiTTSProvider` Adapter Implementation

- **File:** `backend/app/inference/tts.py` (`GeminiTTSProvider`), `backend/app/inference/config.py` (`TTSProviderMode = "mock" | "elevenlabs" | "gemini"`, `GEMINI_TTS_MODEL`, `GEMINI_TTS_VOICE`), `backend/app/main.py` (`_build_inference_providers`).
- **Behavior:**
  - Streams each incoming clause from `SentenceClauseChunker` over `POST .../models/{model}:streamGenerateContent?alt=sse` using `x-goog-api-key` header (never in URLs/logs).
  - Parses `audio/l16; rate=24000; channels=1` chunks, validates Base64 (`validate=True`), enforces PCM16 alignment and contiguous `seq`, and emits a final `is_final=True` (`audio=b""`) marker.
  - Supports immediate cancellation (`cancel_event` closes the HTTP response stream via `await resp.aclose()`).

---

## 3. Mock TTS vs. Real Gemini TTS Benchmark Comparison

| Metric | Mock TTS (`MockTTSProvider`) | Real Gemini TTS (`gemini-3.8-flash-lite-tts`) |
|---|---:|---:|
| **Synthesis / First-Chunk TTFB** | `< 5 ms` (synthetic 440 Hz tone) | **`1,332.9 ms`** (live SSE probe, `11` chunks, `33,120 B`) |
| **Total Audio Stream Duration** | `< 10 ms` | **`1,658.5 ms`** (`325.6 ms` streaming spread after TTFB) |
| **Audio Format** | `24000 Hz`, mono, `pcm_s16le` | `24000 Hz`, mono, `pcm_s16le` |
| **Live Pytest (`test_live_gemini_tts_optional`)** | N/A | **PASSED** (`1.07 s`) |
| **Multi-Turn Chrome 157 Browser Run** | **PASSED** (7 turns + 2 cancellations, `2.10–13.20 ms` cancel) | **Stopped on `HTTP 429`** (free-tier per-minute/daily quota exceeded after initial turns) |

---

## 4. Limitations & Viable Alternatives

1. **Free-Tier Quota Blocker (`HTTP 429`):** `gemini-3.8-flash-lite-tts` works cleanly on single requests and unit tests, but free-tier quota (`HTTP 429`) prevents sustained multi-turn Chrome validation without a paid/higher-quota tier.
2. **Latency Target (`< 500 ms` TTFAB):** Even before VLM TTFT (`1,188–3,307 ms`), `gemini-3.8-flash-lite-tts` alone has `1,332.9 ms` TTFB, so hosted REST TTS cannot meet `< 500 ms` TTFAB.
3. **Viable Next-Phase Alternatives:**
   - **Cloud streaming WebSocket TTS** with a funded/higher-quota key (ElevenLabs `eleven_flash_v2_5` or Deepgram Aura / Cartesia Sonic, bypassing proxy WS restrictions).
   - **Local lightweight CPU TTS** on Apple Silicon M1 (`piper` or `kokoro-onnx`, < 300 MB RAM, sub-100 ms first-chunk latency) if zero cloud TTS spend is required.
4. **No New Dependencies Added:** `GeminiTTSProvider` uses `httpx` (already installed and attributed in `THIRD_PARTY_LICENSES.md`).
