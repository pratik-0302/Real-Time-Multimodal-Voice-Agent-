# Speech-to-Text (ASR) Accuracy Audit

**Repository:** `https://github.com/pratik-0302/Real-Time-Multimodal-Voice-Agent-`
**Branch:** `phase3-task2-integration`
**Environment:** Apple Silicon M1, 8 GB RAM, macOS ARM64, CPU-only, Python 3.13.7

---

## 1. Existing Audio-to-Transcript Pipeline Architecture

1. **Browser Capture (`frontend/src/audio/audioCapture.ts`, `frontend/public/pcmChunkProcessor.js`):**
   - `getUserMedia` requests `channelCount: 1`, `sampleRate: 16000`, `echoCancellation: true`, `noiseSuppression: true`, `autoGainControl: true`.
   - `PcmChunkProcessor` (`AudioWorklet`) resamples hardware rates (`44.1/48 kHz` → `16 kHz` via linear interpolation) into `512`-sample (`32 ms`) little-endian `Int16Array` chunks clamped to `[-1, 1]`.
2. **Binary Framing & Server Buffering (`audioPacket.ts`, `backend/app/audio/packet_parser.py`):**
   - `16`-byte big-endian header (`uint32 seq`, `uint64 timestamp_us`, `uint32 payload_len=1024`) + `1024` bytes PCM16LE (`1040` bytes/packet).
   - Server validates contiguous sequences (`SequenceValidator`) and converts `np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0`.
3. **VAD & Endpointing (`backend/app/main.py`, `backend/app/audio/vad.py`, `state_machine.py`):**
   - `main.py:408` defaults `VAD_MODE` to `"energy"` (`EnergyVAD`) unless `VAD_MODE=silero` is set in the environment.
   - `SpeechStateMachine` uses `preroll_frames = 8` (`256 ms`), `normal_confirm_frames = 3` (`96 ms`), `min_utterance_ms = 200`, and `hangover_frames = 8` (`256 ms`).
4. **Moonshine Streaming & Finalization (`backend/app/inference/asr.py`, `text_first_pipeline.py`):**
   - `MoonshineStreamingSession` ingests frames during `SPEAKING` / `ENDPOINT_PENDING`, emits `asr_partial` events, and finalizes via `st.stop()` on `SPEECH_END`.
   - `TextFirstInferenceCoordinator` forwards `asr_final` to `OpenAICompatibleTextLLMProvider` (Groq `qwen/qwen3.8-27b`).

---

## 2. Confirmed Root Causes

1. **Default `VAD_MODE=energy` instead of `silero`:**
   - Live browser session `session_56eba8065eb2` ran with `EnergyVAD` (`0.0659 ms` median), rejecting `1` short utterance out of `4` speech starts and clipping low-energy word boundaries. Switching to `VAD_MODE=silero` (`models/silero_vad.onnx`, `0.28–0.33 ms` median) eliminated short-utterance rejections (`0`).
2. **Tight `256 ms` hangover (`hangover_frames=8`) splits multi-clause sentences:**
   - In both live A/B testing (`12` utterances from `10` prompts) and the 20-prompt acoustic stress benchmark (`25.0%` split rate on `EnergyVAD` / `20.0%` on `Silero` with `hangover=8`), natural `350 ms` breath pauses split a single sentence into two separate turns. Increasing `hangover_frames` to `14` (`448 ms`) reduced split rate from `20.0%` to `10.0%`.
3. **Moonshine `tiny_streaming` limitations on proper nouns, numbers, accented English, and noise:**
   - On clean Piper-generated prompts (`ab_test1_silero_tiny.json`), `tiny_streaming` achieved `1.09%` WER (`46.63 ms` median finalization, `256.84 MB` server RSS), outperforming `small_streaming` (`4.35%` WER, `78.43 ms` median, `469.16 MB` RSS).
   - Under simulated acoustic stress (`benchmarks/asr_mic_benchmark.py`: Indian English names/numbers, `350 ms` pauses, additive noise), WER rose to `21.08–23.24%` across both Tiny and Small, confirming that compact on-device Moonshine models struggle with proper nouns, numbers, and noisy/accented speech.
4. **No transcript quality guard before Groq:**
   - Previously, non-empty noise fragments (`"..."`) or truncated `incomplete` utterances (`< 3` words) were sent directly to Groq, causing hallucinated or off-topic responses.

---

## 3. Benchmark Results

### A. Live Backend A/B Comparison (`reports/ab_test1_silero_tiny.json` vs `ab_test2_silero_small.json`, 10 Clean Prompts)

| Configuration | VAD Timing (med) | Short Rejected | WER | CER | Finalization (med / max) | Server RSS |
|---|---:|---:|---:|---:|---:|---:|
| `silero` + `tiny_streaming` | `0.331 ms` | `0` | **`1.09%`** | **`0.62%`** | **`46.63 ms` / `84.82 ms`** | **`256.84 MB`** |
| `silero` + `small_streaming` | `0.285 ms` | `0` | `4.35%` | `2.90%` | `78.43 ms` / `130.01 ms` | `469.16 MB` |

### B. 20-Prompt Simulated Acoustic Stress Comparison (`reports/asr_ab_comparison.json`)

> **Honest measurement note:** No human-recorded microphone `.wav` corpus exists in the repository yet. The table below uses Piper-synthesized speech with injected `350 ms` pauses, Indian English names/numbers, and additive Gaussian noise (`simulated_acoustic_stress_piper`). Use `benchmarks/asr_mic_benchmark.py --manifest <your_manifest.json>` (template: `benchmarks/asr_dataset_manifest.example.json`) to benchmark 30–50 real microphone recordings.

| Config | WER | CER | Exact Match | Avg / P95 Finalization | Empty Rate | Split Rate | RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `energy_hangover8_tiny` | `21.62%` | `13.60%` | `45.0%` | `215.79 / 531.59 ms` | `0.0%` | `25.0%` | `762.48 MB` |
| `silero_hangover8_tiny` | `22.16%` | `13.50%` | `50.0%` | `283.72 / 606.37 ms` | `0.0%` | `20.0%` | `762.48 MB` |
| `silero_hangover14_tiny` | `23.24%` | `14.09%` | `45.0%` | `315.66 / 579.47 ms` | `0.0%` | **`10.0%`** | `762.48 MB` |
| `silero_hangover14_small` | **`21.08%`** | `16.06%` | `45.0%` | `593.84 / 1,200.09 ms` | `0.0%` | **`10.0%`** | `762.48 MB` |

---

## 4. Alternative ASR Provider Trade-Offs

| Provider | Streaming | Latency Profile | Accuracy on Accents/Names | Cost / Constraints | Adapter Status |
|---|---|---|---|---|---|
| **Moonshine (`tiny_streaming`)** | Yes (local) | `~46 ms` finalization | Good on clean US English; weaker on noisy/Indian English names | Free, local CPU (`~257 MB` RSS) | Active default |
| **Moonshine (`small_streaming`)** | Yes (local) | `~78 ms` finalization (`~2x` Tiny) | Slightly better on some phrases, higher RAM | Free, local CPU (`~469 MB` RSS) | Supported via env |
| **Groq Whisper (`whisper-large-v3-turbo`)** | Batch per utterance | `~150–400 ms` REST | Very strong on Indian English, names, numbers | Cloud upload; Groq rate limits | `GroqWhisperASRProvider` implemented in `asr.py` (requires `--allow-external-upload` in harness) |
| **Deepgram (`nova-2` / `nova-3`)** | Yes (WS) | Sub-300 ms streaming | Strong on accents & telephony/mic | Paid/credit cloud API | Documented candidate |
| **Google Cloud STT** | Yes (gRPC) | `~200–400 ms` | Strong multilingual/Indian English | GCP credentials & billing | Documented candidate |

---

## 5. Transcript Quality Guard & Regression Protection

- Implemented `evaluate_transcript_quality()` in `backend/app/inference/transcript_guard.py` and wired it into `TextFirstInferenceCoordinator`:
  - Preserves `raw_transcript` without silently rewriting words.
  - Rejects empty transcripts silently; rejects non-lexical noise, `< 2`-char fragments, and truncated `incomplete` utterances (`< 3` words) with a spoken clarification request (`"Sorry, I didn't catch that clearly. Could you please repeat?"`) without calling Groq.
- Added regression tests in `tests/test_asr_accuracy_and_guard.py`.

---

## 6. Recommended Production Configuration

- **Local CPU (M1 8 GB, privacy/zero-cost):** `VAD_MODE=silero`, `MOONSHINE_MODEL_ARCH=tiny_streaming`, `hangover_frames=14` (`448 ms` for conversational multi-clause speech), with `evaluate_transcript_quality()` active.
- **Higher accuracy on accented/noisy speech (when cloud upload is authorized):** `GroqWhisperASRProvider` (`whisper-large-v3-turbo`) or streaming Deepgram `nova-2`/`nova-3` behind `ASRProvider`.
