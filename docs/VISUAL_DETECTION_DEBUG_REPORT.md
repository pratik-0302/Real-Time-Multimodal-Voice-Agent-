# Visual Understanding Debug Report

**Repository:** `https://github.com/pratik-0302/Real-Time-Multimodal-Voice-Agent-`
**Branch:** `phase3-task2-integration`
**Diagnostic Script:** `backend/scripts/debug_visual_pipeline.py` → `reports/debug_visual_pipeline.json`

---

## 1. End-to-End Visual Pipeline Trace

1. **Browser Capture (`frontend/src/video/videoCapture.ts`, `frameEncoder.ts`):**
   - `startVideoCapture()` captures `640×480` video at `transmitFps = 2` (`500 ms` interval), encodes JPEG (`quality = 0.75`) via `CanvasFrameEncoder`, stamps monotonic `sequence` and `performance.now() * 1000` `timestampUs`, and sends a 22-byte binary header + JPEG payload over `/ws/video/{session_id}` (`videoSocket.ts`).
2. **Backend Ingestion & Filtering (`backend/app/main.py:1264-1288`, `video/frame_buffer.py`, `video/frame_signature.py`):**
   - `video_websocket()` validates the 22-byte packet and monotonic sequence/timestamp (`VideoSequenceValidator`), increments `video_frames_received`, calls `session.ingest_video_frame(frame)` (`VideoFrameBuffer.push()`), and notifies `TextFirstInferenceCoordinator.on_video_frame_ingested()`.
   - `frame_signature.py` converts each JPEG/WebP frame to **32×32 grayscale** (`convert("L")`), computes 64-bit dHash and grayscale MAD (`mad_from_prev`), rejects redundant frames (`are_similar`), and sets `is_scene_change = True` when `mad_from_prev >= scene_change_mad_threshold`.
3. **Background & On-Demand VLM Refresh (`backend/app/inference/visual_context.py`):**
   - `schedule_background_refresh()` selects the latest candidate (`session.select_visual_context(..., max_frames=1)`), wraps it in a `VLMRequest` (`mimeType: "image/jpeg"`, `50 ms` silent `audio/wav` placeholder, and prompt `"Concisely describe the person, clothing colors, held objects, visible text, and key surroundings in 1-2 short sentences."`), and streams `PersistentGeminiVLMProvider` (`gemini-3.5-flash-lite`).
   - On success, `update_context()` stores `VisualContextEntry(description, captured_timestamp_us, updated_at_ns, frame_sequence, generation)` if `generation == self._generation`.
4. **LLM Prompt Integration (`backend/app/inference/text_first_pipeline.py:493-585`, `text_llm.py:368-378`):**
   - At LLM dispatch, `evaluate_visual_freshness(reference_timestamp_us=llm_ref_ts_us)` checks `entry is not None`, `entry.generation == self._generation`, and `age_us <= 5_000_000` (`5 s`).
   - If fresh, `OpenAICompatibleTextLLMProvider.build_user_prompt()` injects `"Visual context (fresh, <age> ms ago): <description>"`; otherwise it injects `"Visual context: unavailable or expired."`.

---

## 2. Confirmed Root Causes

### Root Cause 1 (Primary in live sessions): Gemini HTTP 429 Quota Exhaustion Amplified by Unbounded `missing_context` Refreshes
- **Category:** Gemini inference + VisualContextManager scheduling (`visual_context.py`).
- **Evidence (from live backend log `task-3677` and direct Gemini probe):**
  ```text
  visual_refresh_failed session_id=session_caccd40f9108 trigger=missing_context generation=15 failure_category=rate_limit exc_type=VLMError duration_ms=240.76
  visual_refresh_failed session_id=session_caccd40f9108 trigger=missing_context generation=15 failure_category=rate_limit exc_type=VLMError duration_ms=335.70
  ... (10 consecutive failures in ~3s)
  ```
  Direct `GeminiVLMProvider` call returned:
  ```text
  ERR: VLMError Gemini API error HTTP 429: {
    "error": {
      "code": 429,
      "message": "You exceeded your current quota, please check your plan and billing details..."
    }
  }
  ```
- **Why it persisted:** In `VisualContextManager.schedule_background_refresh()` (`visual_context.py:443-445`), when `self._latest is None`, every incoming 2 FPS video frame triggered `trigger="missing_context"` with **zero rate-limit cooldown**, hammering Gemini at ~2 requests/sec (120 RPM) whenever a 429 occurred.

### Root Cause 2 (Color-blind deduplication & missed scene invalidation): Grayscale-only `frame_signature.py`
- **Category:** Frame filtering / deduplication & scene-change detection (`backend/app/video/frame_signature.py`, `frame_buffer.py`).
- **Evidence (direct signature test between `640×480` red `(220,30,30)` and blue `(30,80,220)` rectangles):**
  ```text
  red vs blue: mad= 0.004 dhash_dist= 1 are_similar= True
  ```
- **Mechanism:** `compute_frame_signature()` converts images to **grayscale** (`convert("L")`), where bright red and bright blue have nearly identical luminance. As a result:
  1. `VideoFrameBuffer.push()` treats a same-shape color change (red object → blue object) as **redundant** (`are_similar = True`) and drops the new frame.
  2. Even when a heartbeat frame is retained, `is_scene_change` remains `False`, so `VisualContextManager` does **not** invalidate the cached description of the previous color until `interval` refresh or `max_age_ms` (`5 s`) expiry.

### What Is Working Correctly
- Browser frame capture (`640×480` JPEG), 22-byte WebSocket framing, monotonic sequence/timestamp validation, `image/jpeg` MIME typing, `VisualContextManager` generation guards, and `OpenAICompatibleTextLLMProvider.build_user_prompt()` freshness gating are all functioning as designed (no stale description was leaked after a failed refresh).

---

## 3. Controlled 6-Scene Reproduction Results (`reports/debug_visual_pipeline.json`)

Executed with `.env` unchanged (`gemini-3.5-flash-lite` + Groq `qwen/qwen3.8-27b`):

| Scenario | Frame Seq | `is_scene_change` | Gemini Result | Visual Freshness | Sanitized Groq Prompt Prefix | Assistant Response |
|---|---:|---|---|---|---|---|
| 1. Red object | 0 | `false` | `VLMError` (`HTTP 429 rate_limit`, `818.54 ms`) | `false` (`missing`) | `Visual context: unavailable or expired.` | `"I can't see the object right now, so I'm unable to tell you its color."` |
| 2. Blue object | 1 | `false` | `VLMError` (`HTTP 429 rate_limit`, `181.74 ms`) | `false` (`missing`) | `Visual context: unavailable or expired.` | `"I don't have a current view of the object, so I can't identify its color."` |
| 3. Blue sq → Red circle | 2 | `false` | `VLMError` (`HTTP 429 rate_limit`, `210.52 ms`) | `false` (`missing`) | `Visual context: unavailable or expired.` | `"I don't have a current visual feed, so I can't see any shapes or colors right now."` |
| 4. Hold yellow cup | 3 | `false` | `VLMError` (`HTTP 429 rate_limit`, `180.55 ms`) | `false` (`missing`) | `Visual context: unavailable or expired.` | `"I can't see what you're holding up because my visual context is currently unavailable."` |
| 5. Move cup right | 4 | `false` | `VLMError` (`HTTP 429 rate_limit`, `520.64 ms`) | `false` (`missing`) | `Visual context: unavailable or expired.` | `"I don't have access to the current visual scene, so I can't tell you what changed."` |
| 6. Follow-up same scene | 4 | `false` | Skipped (`0.0 ms`) | `false` (`missing`) | `Visual context: unavailable or expired.` | `"I can't see the object because my visual context is unavailable."` |

---

## 4. Minimal Fix Applied & Remaining Recommendation

1. **Applied in `backend/app/inference/visual_context.py`:**
   - Added exponential `rate_limit` cooldown (`2s → 4s → 8s → 16s → max 30s`, reset on any successful refresh) in `VisualContextManager.refresh_now()` and checked `_rate_limit_backoff_until_ns` in `schedule_background_refresh()` to prevent 2 req/sec `HTTP 429` request storms.
   - Regression test added in `tests/test_phase4_7_stress_and_resilience.py::test_visual_context_rate_limit_backoff_prevents_request_storm`.
2. **Remaining Recommendations (not yet applied pending Gemini quota reset for live verification):**
   - **Color-aware scene-change check:** Add a lightweight `32×32` RGB channel MAD alongside grayscale `dhash`/`mad` in `frame_signature.py` so pure hue changes (e.g., red → blue object) are not dropped as redundant and still trigger `is_scene_change = True`.
   - **Gemini quota:** Wait for Gemini `gemini-3.5-flash-lite` quota reset (or upgrade tier / check Google AI Studio quota) before re-running `backend/scripts/debug_visual_pipeline.py` to confirm live end-to-end visual accuracy on all 6 scenes.
