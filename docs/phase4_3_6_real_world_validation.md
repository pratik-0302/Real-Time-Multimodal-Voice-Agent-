# Phase 4.3.6 — Real-World Browser Validation, Rate-Limit Resilience & Conversation Reliability

## 1. Objective & Test Environment

Phase 4.3.6 hardens Groq HTTP 429 rate-limit resilience, adds per-session conversation history, improves frontend status/error UX, and validates **30 naturally paced voice turns** in live Chrome.

- **Browser**: `Chrome/157.0.8103.81` (`http://127.0.0.1:5173`)
- **Backend**: FastAPI + `uvicorn` (`http://127.0.0.1:8000`) on Apple Silicon M1 (8 GB RAM, `arm64`, Python `3.13.7`)
- **Pipeline**: `PIPELINE_MODE=text_first`, `ASR_PROVIDER=moonshine` (`tiny-streaming-en`), `TEXT_LLM_PROVIDER=openai_compatible` (`https://api.groq.com/openai/v1`, `qwen/qwen3.8-27b`), `TTS_PROVIDER=piper` (`en_US-ljspeech-medium.onnx`), `PREWARM_ASR=true`, `PREWARM_TTS=true`

## 2. Implemented Hardening

- **Groq 429 Rate-Limit Resilience ([text_llm.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/app/inference/text_llm.py), [config.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/app/inference/config.py))**:
  - Added `TEXT_LLM_MAX_RETRIES=2`, `TEXT_LLM_RETRY_BASE_DELAY_MS=500`, `TEXT_LLM_RETRY_MAX_DELAY_MS=3000` with validation.
  - Parses `Retry-After`, `x-ratelimit-reset-requests`, and `x-ratelimit-reset-tokens`.
  - Retries with bounded exponential backoff + jitter **only** if `seq == 0` (before any token/audio has been emitted) and interrupts backoff immediately on `cancel_event`.
  - Raises `TextLLMRateLimitError(..., retry_after_s=..., recoverable=True)` on exhaustion without leaking `Authorization` headers or raw secrets.
- **Per-Session Conversation History ([text_first_pipeline.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/app/inference/text_first_pipeline.py))**:
  - Added bounded per-session `self._history` (up to 10 turns / 20 messages) passed via `TextLLMRequest.history`.
  - Final user transcript + assistant response are appended **once** only when a turn completes without cancellation or error; cancelled turns, partial transcripts, and failed LLM calls never enter history.
  - Emits structured `error_code` (`rate_limit`, `timeout`, `inference_error`), `recoverable`, and `retry_after_s` on `inference_error`.
- **Frontend UX ([App.tsx](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/frontend/src/App.tsx), [audioSocket.ts](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/frontend/src/audio/audioSocket.ts))**:
  - Surfaces clear `AgentUiStatus` states (`idle`, `listening`, `transcribing`, `thinking`, `speaking`, `interrupted`, `rate_limited`, `connection_lost`, `session_failed`), recoverable notice dismissal, and a **Reconnect Session** button on disconnect/failure without exposing raw API responses or replaying completed audio.

## 3. 30-Turn Naturally Paced Chrome 157 Results (`reports/phase4_3_6_browser_benchmarks.json`)

Paced at ~2.2 s between turns (`~25 RPM`, within Groq's 30 RPM free tier):

- **Turns attempted**: `30` | **Succeeded**: `30/30` | **Failed**: `0` | **HTTP 429**: `0` | **Timeouts**: `0`
- **Cold Turn 1**: `TTFAB = 661.3 ms`
- **Warm Turns (`n=29`)**:
  - **TTFAB (browser receive)**: P50 = **`450.0 ms`**, P95 = **`1,080.8 ms`**, Max = `1,653.0 ms`
  - **TTFAS (`AudioContext` scheduled)**: P50 = **`450.3 ms`**, P95 = **`1,081.2 ms`**, Max = `1,653.1 ms`
  - **Estimated audible (`baseLatency` + `10 ms` buffer)**: P50 = **`466.1 ms`**, P95 = **`1,097.0 ms`**, Max = `1,668.9 ms`
  - **ASR finalization**: P50 = **`84.17 ms`**, P95 = `223.02 ms`, Max = `224.09 ms`
  - **Groq `qwen/qwen3.8-27b` TTFT**: P50 = **`183.12 ms`**, P95 = `699.84 ms`, Max = `1,458.97 ms`
- **Barge-in & WebSocket reliability**:
  - Local `AudioContext` stop: `0.1 ms`; server `stop_playback` ack: `17.5 ms`.
  - Session disconnect + fresh-session reconnect verified (`reconnect_verified = True`).
- **Memory stability**:
  - Server RSS after pre-warm before 30 turns: `305.59 MB` (`startup_prewarm_ms = 525.89 ms`).
  - `active_sessions = 0` after session teardown.

## 4. Conversation & Multimodal Observations

- **Context retention**: Follow-up turns succeeded (e.g., Turn 3 Mars fact → Turn 4 `"How long is a day on that planet?"` → `"A day on Mars is about 24 hours and 37 minutes..."`).
- **Multimodal scene change**: After sending a solid red frame on Turn 13, Turn 14 (`visual_context_fresh = True`) answered `"I see a solid red image."`
- **Observed limitations**:
  - On Turn 27 (`"Is it hotter than Earth?"`), stale visual context (`"A solid red image."`) in the prompt caused `qwen/qwen3.8-27b` to refer to the red image instead of Mercury.
  - On Turn 1 (`"desk lamp"` → `"desk flat"`) and Turn 21 (`"What is two plus two?"` → empty/unclear), small-model `tiny-streaming-en` ASR showed occasional phonetic misses.

## 5. Sub-500 ms Reproducibility Verdict

- **Warm P50 is reproducibly `< 500 ms`** (`450.0 ms` TTFAB, `466.1 ms` estimated audible across `n=29` warm Chrome turns).
- **Warm P95 is NOT `< 500 ms` over 30 turns** (`1,080.8 ms` P95 TTFAB) due to Groq cloud TTFT tail spikes (`699.84 ms` P95, `1,458.97 ms` max) and burst-fed ASR finalization (`223.02 ms` P95).
- **Recommended next phase (Phase 4.3.7)**: Suppress stale visual descriptions from non-visual follow-ups (or omit expired visual context after `max_age_ms`) and evaluate a local/dedicated low-jitter LLM or paid Groq tier to bring P95 TTFT below `250 ms`.
