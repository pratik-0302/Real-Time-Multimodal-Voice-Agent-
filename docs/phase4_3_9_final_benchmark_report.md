# Phase 4.3.9 — Final Comprehensive Benchmarking & Performance Certification

## 1. Benchmark Environment & Methodology

- **Hardware**: Apple Silicon M1 (`arm64`, 8 GB RAM, CPU-only inference, `macOS-27.0.1-arm64-arm-64bit-Mach-O`)
- **Software**: Python `3.13.7`, `Chrome/157.0.8103.81`, FastAPI + Uvicorn (`http://127.0.0.1:8000`), React + Vite (`http://127.0.0.1:5173`)
- **Active Pipeline (`PIPELINE_MODE=text_first`)**:
  - **ASR**: `MoonshineASRProvider` (`moonshine-voice==0.1.6`, `tiny-streaming-en`, incremental `SpeechState.SPEAKING` streaming)
  - **LLM**: `OpenAICompatibleTextLLMProvider` (`https://api.groq.com/openai/v1`, `qwen/qwen3.8-27b`, `TEXT_LLM_MAX_RETRIES=2`)
  - **TTS**: `PiperTTSProvider` (`en_US-ljspeech-medium.onnx`, 22050 Hz mono `pcm_s16le`)
  - **Pre-warming**: `PREWARM_ASR=true`, `PREWARM_TTS=true` (`551.82 ms` startup, `84.50 → 323.33 MB` RSS)
- **Methodology & Dataset Separation**:
  - **Monotonic clocks**: `time.perf_counter_ns()` on backend; `performance.now()` + `AudioContext.currentTime` on browser (clocks kept separate).
  - **Datasets kept strictly separate**: (1) 50-turn naturally paced live Chrome 157 CDP run (~2.3 s spacing), (2) 30-prompt 32 ms-paced Moonshine ASR accuracy run, (3) Piper TTS standalone run, (4) 20-turn cancellation run, (5) fault-injection recovery run.

## 2. End-to-End 50-Turn Live Chrome 157 Latency (`reports/phase4_3_9_final_benchmarks.json`)

- **Reliability**: **`50/50` succeeded**, `0` failed, `0` HTTP `429`s, `0` timeouts, `0` network/ASR/LLM/TTS errors.
- **Cold Turn 1**: `TTFAB = 644.6 ms`, `TTFAS = 646.2 ms`, `est_audible = 662.0 ms` (`asr_finalization_ms = 134.67 ms`, `llm_headers_ms = 354.26 ms`, `llm_ttft_ms = 356.63 ms`, `tts_synthesis_ttfb_ms = 136.20 ms`).
- **Warm Turns (`n=49`)**: *(Note: `n < 100`, so P99 equals max-tail and is marked preliminary.)*

| Metric (`n=49`) | Min | P50 (Median) | P90 | P95 | P99 (`n<100`) | Max | Target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **TTFAB (browser recv)** | 293.8 ms | **425.1 ms** | 782.1 ms | 1,005.4 ms | 1,574.9 ms | 1,574.9 ms | P50 < 500 ms (**Pass**) / P95 < 500 ms (**Fail**) |
| **TTFAS (`AudioContext`)** | 293.9 ms | **425.5 ms** | 782.5 ms | 1,005.5 ms | 1,575.3 ms | 1,575.3 ms | — |
| **Estimated Audible** | 309.7 ms | **441.3 ms** | 798.3 ms | 1,021.3 ms | 1,591.1 ms | 1,591.1 ms | P50 < 500 ms (**Pass**) |
| **ASR Finalization** | 62.80 ms | **86.46 ms** | 111.87 ms | 126.29 ms | 267.17 ms | 267.17 ms | — |
| **LLM Headers** | 114.09 ms | **143.28 ms** | 522.36 ms | 626.53 ms | 857.46 ms | 857.46 ms | — |
| **LLM TTFT** | 129.79 ms | **176.78 ms** | 546.82 ms | 662.04 ms | 858.27 ms | 858.27 ms | — |

## 3. ASR Accuracy & Latency (30 Prompts, 32 ms Paced)

- **WER**: **`0.1475`** (`14.75%`, `27` word edits / `183` reference words, unedited predictions)
- **CER**: **`0.1059`** (`10.59%`)
- **Empty transcript rate**: **`0.0`** (`0/30`)
- **Post-VAD finalization**: median **`46.61 ms`**, P90 `74.21 ms`, P95 **`75.89 ms`**, max `81.34 ms`, `post_vad_rtf_median = 0.0203`.
- **Observed errors**: Number formatting (`"twelve"` → `"12"`, `"twenty five"` → `"25"`) and technical/onset phonetic misses (`"WebSocket backpressure"` → `"website feedback for sure"`, `"kilohertz mono"` → `"Killer Hertz Model"`).

## 4. Piper TTS Standalone Benchmark

- **Cold voice load**: `226.56 ms` (`357.30 MB` process RSS)
- **Output format**: `22050 Hz`, `1` channel, `pcm_s16le`
- **Cases**:
  - `short`: `37.17 ms` first chunk (`37.22 ms` total, `1,277.1 ms` audio, `RTF = 0.0291`)
  - `medium`: `117.34 ms` first chunk (`4,423.4 ms` audio, `RTF = 0.0265`)
  - `long`: `223.30 ms` first chunk (`8,359.18 ms` audio, `RTF = 0.0267`)
  - `multi_sentence`: **`45.03 ms`** first chunk (`130.94 ms` total, `4,818.14 ms` audio, `RTF = 0.0272`)
- **Interrupted synthesis**: `1` chunk emitted, stopped in `100.93 ms`.

## 5. Barge-In Cancellation (20 Trials) & Failure Recovery

- **20-turn cancellation (`live_piper_tts`)**: `20/20` cancelled, `backend_cancel_ms` median **`0.02 ms`** (`1.46 ms` P95/max), `0` stale audio leaks, `history_clean_after_cancellations = True`, `other_session_completed = True`.
- **Fault injection (`http_429`, `timeout`)**: Structured `rate_limit` and `timeout` events emitted, subsequent turn recovered cleanly (`recovered_turn_completed = True`), `0.0` duplicate response rate, `0.0` stale audio rate, `0` active sessions after teardown.

## 6. Historical Comparison (Phases 4.3.5 → 4.3.9, Chrome 157)

| Phase | Chrome Turns | Warm TTFAB P50 | Warm TTFAB P95 | Warm Est. Audible P50 | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **4.3.5** | 8/10 (`n=7` warm) | 357.20 ms | 418.70 ms | 373.50 ms | Small sample; Turns 9–10 hit 30 RPM 429 |
| **4.3.6** | 30/30 (`n=29` warm) | 450.00 ms | 1,080.80 ms | 466.10 ms | Naturally paced (~2.2 s); Turn 27 stale visual bug |
| **4.3.7** | 30/30 (`n=29` warm) | 438.30 ms | 728.00 ms | 454.20 ms | Turn 27 fixed; `headers_ms` instrumented |
| **4.3.8** | — | — | — | — | Security/resource audit (`336.22 MB` flat RSS @ 50 turns) |
| **4.3.9** | **50/50** (`n=49` warm) | **425.10 ms** | **1,005.40 ms** | **441.30 ms** | Full certification; `0` failures, `0` 429s |

## 7. Honest Sub-500 ms & Submission Readiness Assessment

- **Sub-500 ms P50**: **Demonstrated** (`425.1 ms` TTFAB, `441.3 ms` estimated audible across `49` warm turns).
- **Sub-500 ms P95**: **Not achieved** (`1,005.4 ms` P95 TTFAB) because Groq cloud `llm_headers_ms` P95 is `626.53 ms` (`857.46 ms` max), which alone exceeds the `500 ms` budget on tail requests.
- **Submission readiness**: **Ready for Phase 4.4 (Submission Preparation)** — all functional, reliability, security, cancellation, and P50 `< 500 ms` targets are verified, with cloud tail variance and `piper-tts` optional `GPL-3.0-or-later` licensing clearly documented.
