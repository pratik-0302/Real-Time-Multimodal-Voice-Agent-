# Phase 2 Validation Report — Dynamic Visual Buffering & Token Optimization

- **Project:** Real-Time Multimodal Voice Agent — Sub-500ms Video-to-Speech Streaming
- **Benchmark Script:** `benchmarks/phase2_validation_benchmark.py`
- **Machine-Readable Output:** `reports/phase2_benchmark.json`
- **Environment:** Darwin arm64, Python 3.13.7
- **VLM Token Status:** **Not yet measured** (no VLM integration in Phase 2).

---

## 1. Measurement Definitions

- **`signature_ms` (scenario):** Cumulative perceptual signature extraction time (`compute_frame_signature`) across all incoming frames in one scenario (single run, ms).
- **`push_ms` (scenario):** Cumulative `push()` / buffer insertion time across all incoming frames in one scenario (single run, ms).
- **`selection_ms` (scenario):** Duration of a single `select_frames()` call at the end of one scenario (single run, ms).
- **`peak_tracemalloc_bytes`:** Peak Python heap allocation measured via `tracemalloc` across one scenario's ingestion and selection (single run, bytes).
- **`latency_percentiles`:** Per-frame (`signature_ms_per_frame`, `push_ms_per_frame`, `n = 4,300` samples) and per-call (`selection_ms_per_call`, `n = 350` samples) distributions collected across **50 measured runs** after **10 warm-up runs** (warm-up excluded).

---

## 2. Multi-Iteration Latency Percentiles (10 Warm-up + 50 Measured Runs)

| Strategy & Metric | Samples | Median (ms) | P95 (ms) | P99 (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|
| **Optimized** — `signature_ms_per_frame` | 4,300 | 0.1547 | 0.9882 | 1.1674 | 2.6275 |
| **Optimized** — `push_ms_per_frame` | 4,300 | 0.1703 | 1.0090 | 1.1978 | 2.6749 |
| **Optimized** — `selection_ms_per_call` | 350 | 0.0232 | 0.2666 | 0.2778 | 0.3383 |
| **Baseline FIFO** — `push_ms_per_frame` | 4,300 | 0.0002 | 0.0003 | 0.0004 | 0.0069 |
| **Baseline FIFO** — `selection_ms_per_call` | 350 | 0.0012 | 0.0015 | 0.0026 | 0.0049 |

**CPU Overhead Note:** Perceptual deduplication adds ~0.17 ms median (~1.01 ms P95) per incoming frame on CPU compared to un-decoded FIFO insertion, and ~0.023 ms median (~0.267 ms P95) per `select_frames()` call.

---

## 3. Baseline FIFO vs. Full Optimized Comparison (7 Synthetic 640×480 Scenarios)

All scenarios use identical incoming frames, `capacity=12`, `max_age_us=5_000_000`, and `max_context_frames=4`.

| Scenario | Retained Frames (FIFO → Opt) | Retained Frame Red. | Retained Bytes Red. | Selected Bytes (FIFO → Opt) | Selected Bytes Red. | Scene Retention (FIFO → Opt) | Dup. Selection (FIFO → Opt) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1_static_scene` | 11 → 4 | **63.64%** | **63.64%** | 38,436 → 9,609 | **75.00%** | 100.0% → 100.0% | 75.0% → **0.0%** |
| `2_moving_object` | 11 → 5 | **54.55%** | **54.56%** | 38,178 → 38,279 | **-0.26%** | 100.0% → 100.0% | 50.0% → **0.0%** |
| `3_scene_transitions` | 11 → 3 | **72.73%** | **75.64%** | 22,291 → 17,381 | **22.03%** | 33.3% → **100.0%** | 50.0% → **0.0%** |
| `4_returning_scene` | 11 → 5 | **54.55%** | **55.20%** | 38,436 → 15,913 | **58.60%** | 50.0% → **100.0%** | 75.0% → **0.0%** |
| `5_rapid_motion` | 10 → 10 | 0.00% | 0.00% | 23,746 → 22,186 | **6.57%** | 44.4% → 44.4% | 0.0% → 0.0% |
| `6_noisy_low_light` | 11 → 11 | 0.00% | 0.00% | 97,513 → 97,596 | **-0.09%** | 100.0% → 100.0% | 0.0% → 0.0% |
| `7_mixed_jpeg_webp` | 11 → 5 | **54.55%** | **61.88%** | 12,724 → 14,528 | **-14.18%** | 50.0% → **100.0%** | 75.0% → **0.0%** |

### Key Distinctions: Retained vs. Selected Bytes

- **Retained-frame & retained-buffer-byte reductions** are substantial across static, moving-object, scene-transition, returning-scene, and mixed-format streams (54.55%–72.73% fewer retained frames; 54.56%–75.64% fewer retained bytes).
- **Selected-context payload bytes do not always decrease:**
  - In `1_static_scene`, `3_scene_transitions`, `4_returning_scene`, and `5_rapid_motion`, selected bytes drop by **6.57%–75.00%** (in `1_static_scene` and `3_scene_transitions` because `select_frames` emits 1–3 diverse frames instead of padding to 4 redundant slots).
  - In `7_mixed_jpeg_webp` (**-14.18%**), `2_moving_object` (**-0.26%**), and `6_noisy_low_light` (**-0.09%**), selected payload bytes increase slightly because the optimized selector retains and selects visually distinct JPEG/scene-change frames (larger encoded payloads) instead of 4 copies of smaller latest WebP/static frames.

---

## 4. Scenario Resource & Peak Memory Summary

| Scenario | FIFO `push_ms` | Opt `push_ms` | FIFO `peak_tracemalloc_bytes` | Opt `peak_tracemalloc_bytes` |
|---|---:|---:|---:|---:|
| `1_static_scene` | 0.0149 | 5.6535 | 472 | 76,838 |
| `2_moving_object` | 0.0078 | 3.9968 | 472 | 79,120 |
| `3_scene_transitions` | 0.0080 | 3.8476 | 472 | 76,157 |
| `4_returning_scene` | 0.0073 | 4.0534 | 472 | 77,819 |
| `5_rapid_motion` | 0.0064 | 2.9657 | 440 | 82,748 |
| `6_noisy_low_light` | 0.0097 | 6.3822 | 472 | 85,357 |
| `7_mixed_jpeg_webp` | 0.0086 | 10.2637 | 472 | 1,374,245 |

---

## 5. Limitations

1. **VLM Token Consumption Not Yet Measured:** No VLM is integrated in Phase 2; token savings remain unmeasured until Phase 3.
2. **Synthetic Scenarios:** All 7 benchmark scenarios use deterministic 640×480 synthetic frames; real webcam lighting and compression variance will be evaluated with live Phase 3 VLM integration.
3. **Rapid Motion Retention:** Under `5_rapid_motion` (9 transitions in 10 frames within `max_frames=4`), `select_frames` is capped at 4 frames (44.4% transition retention), matching the context budget constraint.
