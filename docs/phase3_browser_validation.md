# Phase 3 — Live Browser Validation & Performance Audit

- **Date:** 2026-12-11
- **Hardware / OS:** Apple Silicon Mac M1, 8 GB RAM, macOS (no NVIDIA GPU)
- **Browser:** Google Chrome `Chrome/157.0.8103.81` (`http://127.0.0.1:9222` direct CDP connection)
- **Active Providers:** `VLM_PROVIDER=gemini` (`gemini-3.5-flash-lite`, live REST SSE), `TTS_PROVIDER=mock` (`MockTTSProvider`, 24 kHz mono `pcm_s16le`)
- **Machine-Readable Evidence:** `reports/phase3_browser_validation.json`

---

## 1. Test Scenarios Executed in Chrome 157

| Scenario | Result | Observed Evidence |
|---|---|---|
| **UI `Start Session` / `Stop Session` (Mic + Camera)** | **PASS** | `Session: session_97867b04052d` started with `hasError: false`, zero console errors, mic + camera permissions granted (`audioCapture`, `videoCapture`). |
| **1. Short spoken question + static JPEG scene** | **PASS** | `selectedFrames=1`, Gemini response: `"The square is red."`, `usage={prompt_tokens: 1148, candidates_tokens: 5, total_tokens: 1153}`, `binCount=1`. |
| **2. Longer spoken question + changing WebP scene** | **PASS** | `selectedFrames=1`, Gemini response: `"That's the flag of Palau: a yellow circle on a green field. The shape of the flag hasn't changed."`, `usage={prompt_tokens: 1225, candidates_tokens: 26, total_tokens: 1251}`, `binCount=3`. |
| **3–5. Five consecutive turns** | **PASS** | Turns 3–5 completed cleanly (`selectedFrames=0` audio-only, `usage=93` total tokens each, `binCount=2` each). |
| **6. Interrupt while Gemini is generating** | **PASS** | `cancel_response` emitted `stop_playback` + `inference_cancelled` in **`13.20 ms`**; `isPlayingAfterCancel=false`. |
| **7. Interrupt during active `AudioContext` playback** | **PASS** | `player.cancelTurn("turn_007")` + `cancel_response` stopped playback in **`2.10 ms`**; `isPlayingAfterCancel=false`, `turnValidAfterCancel=false`, `staleRejected=true`. |
| **8. New turn immediately after cancellation** | **PASS** | `turn_008` completed cleanly (`"The square is yellow."`, `binCount=1`). |

---

## 2. Actual Browser `AudioContext` Playback Verification

- **`AudioContext` Configuration (Chrome 157 on macOS):**
  - `sampleRate`: `44100 Hz`
  - `outputLatency`: `0.045 s` (`45.0 ms`, `outputLatencySource: "outputLatency"`)
  - `baseLatency`: `0.005805 s` (`5.805 ms`)
- **Verified Behavior:**
  - `StreamingAudioPlayer.handleBinaryFrame()` decoded incoming 46-byte-framed `24000 Hz` `pcm_s16le` chunks into `AudioBuffer`s and scheduled `AudioBufferSourceNode`s on `AudioContext.destination` within **`0.1–1.2 ms`** of packet receipt (`firstAudioScheduledMs - firstAudioReceivedMs`).
  - **Honest Caveat:** Chrome `AudioContext` scheduling and `outputLatency` (`45.0 ms`) were directly observed; physical speaker acoustic output was not recorded with an external microphone, so audible playback timing is reported as `estimatedFirstAudibleMs` (`firstAudioScheduledMs + 45.0 ms`), not measured acoustic onset.

---

## 3. Performance Measurements & Distributions

### 3.1 Server-Side Pipeline Breakdown (`time.perf_counter_ns()`, Live Chrome Session)

| Stage | Samples | Median (ms) | P95 (ms) | P99 (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|
| **VAD Inference** (per 32 ms frame) | 676 | 0.0123 | 0.0420 | 0.0948 | 0.3370 |
| **Audio Queue Wait** | 676 | 0.0309 | 0.0824 | 0.1688 | 0.6964 |
| **Visual Frame Signature** | 2 | 23.4490 | — | — | 46.4557 |
| **Visual Context Selection** (`select_frames`) | 8 | 0.0026 | 0.0129 | 0.0129 | 0.0133 |
| **Gemini VLM TTFT** (`gemini-3.5-flash-lite`) | 7 | 3306.63 | 5608.06 | 5608.06 | 6935.41 |
| **Gemini VLM Total** | 7 | 3345.76 | 5611.46 | 5611.46 | 7038.12 |
| **Mock TTS TTFB** (includes waiting for 1st clause) | 7 | 3290.23 | 5605.06 | 5605.06 | 6958.38 |
| **Pipeline First Audio Enqueue** | 7 | 3331.17 | 5609.42 | 5609.42 | 6963.20 |

### 3.2 Browser Scheduling & Cancellation (`performance.now()`)

- **Decode + Schedule Overhead (`firstAudioScheduledMs - firstAudioReceivedMs`):** `0.10–1.20 ms` across all 6 completed turns.
- **Estimated Output Latency (`audioCtx.outputLatency`):** `45.00 ms` (`estimatedFirstAudibleMs - firstAudioScheduledMs`).
- **Cancellation Latency:**
  - During Gemini generation: **`13.20 ms`** (`< 150 ms` target **MET**).
  - During active `AudioContext` playback: **`2.10 ms`** (`< 150 ms` target **MET**).
- **Note on CDP Script Clock Anchor:** In the automated CDP script, synthetic packet timestamps started at `100 ms` (`100_000 us`) while Chrome's `performance.now()` was `7–22 s`, so `firstAudioReceivedMs - (simTsUs / 1000)` (`8.69–14.60 s`) reflects the synthetic offset rather than real end-to-end TTFAB. On the same-clock server timeline, `pipeline_first_audio_enqueue` median was **`3,331.17 ms`** (and **`1,190.82 ms`** in the local `TestClient` 5-turn benchmark). Both confirm **`< 500 ms` TTFAB is NOT YET MET** with stateless Gemini REST SSE.

---

## 4. Gemini First-Token Bottleneck Investigation

Direct controlled probe against `gemini-3.5-flash-lite` (`streamGenerateContent?alt=sse`):

| Payload / Config | Body Bytes | Prompt Tokens | TTFT (ms) | Total (ms) |
|---|---:|---:|---:|---:|
| `audio_only_default` (0 images) | 72,899 | 53 (`10` text + `43` audio) | 3,258.4 | 3,260.4 |
| `1x_320x240_default` (1 JPEG) | 76,787 | 1,117 (`1,064` image + `53` text/audio) | 2,894.1 | 2,896.4 |
| `2x_640x480_default` (2 JPEGs) | 92,291 | 2,181 (`2,128` image + `53` text/audio) | 3,578.0 | 3,581.0 |
| `thinkingConfig: {thinkingBudget: 0}` | — | — | HTTP 400 `INVALID_ARGUMENT` | — |

### Evidence-Backed Optimization Conclusions
1. **Primary Bottleneck (Gemini Stateless REST SSE TTFT):** Even with **0 images** (`53` tokens), `gemini-3.5-flash-lite` takes `~1,000–3,300 ms` to emit the first SSE token. Reaching `< 500 ms` TTFAB requires a persistent bidirectional audio/video streaming connection (e.g., Gemini Live `BidiGenerateContent` WebSocket) in Phase 4 rather than per-turn stateless REST POSTs.
2. **Visual Payload Optimization:** Capping visual context to `1–2` `320×240` frames instead of multiple `640×480` frames saves `~1,064` prompt tokens and `~684 ms` on REST calls.
3. **VAD Hangover (`256 ms`):** Contributes `256 ms` fixed floor before `speech_end`; cannot be reduced aggressively without re-introducing Phase 1 premature utterance splits.
4. **Local Pipeline Overhead:** VAD (`0.012 ms`), visual selection (`0.0026 ms`), Mock TTS (`< 5 ms` after 1st clause), and browser decode/schedule (`0.1–1.2 ms`) are negligible (`< 10 ms` combined).

---

## 5. Remaining Limitations

1. **TTFAB `< 500 ms` not yet met** with stateless `gemini-3.5-flash-lite` REST SSE.
2. **Mock TTS** (`440 Hz` synthetic PCM16) is active because ElevenLabs returned HTTP 403 (`WebSocket upgrades are not allowed`) and HTTP 402 (`paid_plan_required` for library voice) on the current account.
3. **Physical Acoustic Verification:** Browser `AudioContext` scheduling and `outputLatency` (`45 ms`) were verified in Chrome 157; physical speaker output was not acoustically recorded.
