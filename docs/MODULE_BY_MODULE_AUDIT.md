# Phase 4.5 — Module-by-Module Code Audit

**Repository:** `https://github.com/pratik-0302/Real-Time-Multimodal-Voice-Agent-`
**Branch:** `phase3-task2-integration`
**Environment:** Apple Silicon M1, 8 GB RAM, macOS ARM64, CPU-only, Python 3.13.7, React/TypeScript/Vite

---

## 1. Module Inventory

### Backend (`backend/app/`)

| Module | Responsibility | Dependencies | Existing Tests | Audit Status |
|---|---|---|---|---|
| `main.py` | FastAPI app, REST/WS endpoints, 3-lane `OutgoingEventQueue`, audio consumer loop, lifespan prewarm/shutdown | `fastapi`, `session`, `audio.*`, `video.frame_buffer`, `inference.*` | `test_websocket.py`, `test_phase3_7_hardening.py`, `test_phase4_5_audit_regressions.py` | Audited & Fixed |
| `session.py` | `SessionManager`, `SessionState`, `UtteranceBuffer` | `audio.*`, `video.frame_buffer`, `monitoring.metrics`, `playback.playback_state` | `test_utterance_queue.py`, `test_websocket.py`, `test_phase4_3_8_security_audit.py` | Audited |
| `audio/diagnostics.py` | `VADFrameDiagnostics` structured frame-level logger | `os`, `logging`, `audio.state_machine`, `audio.vad` | `test_diagnostics.py` | Audited |
| `audio/packet_parser.py` | 1040B binary PCM16 packet parser + `SequenceValidator` | `struct`, `numpy` | `test_audio_packet.py` | Audited |
| `audio/ring_buffer.py` | Fixed-capacity pre-roll `deque` | `collections.deque`, `audio.packet_parser` | `test_ring_buffer.py` | Audited |
| `audio/state_machine.py` | 4-state hysteresis VAD state machine + barge-in | `audio.packet_parser`, `audio.ring_buffer` | `test_state_machine.py` | Audited |
| `audio/vad.py` | `SileroOnnxVAD` and `EnergyVAD` | `numpy`, `onnxruntime` | `test_vad.py` | Audited |
| `video/frame_buffer.py` | 22B video packet parser, `VideoSequenceValidator`, `VideoFrameBuffer` | `struct`, `video.frame_signature` | `test_video_buffer.py`, `test_video_selection.py`, `test_phase2_validation.py` | Audited |
| `video/frame_signature.py` | PIL decode -> 32x32 grayscale + 64-bit dHash + MAD | `PIL.Image`, `numpy` | `test_frame_signature.py`, `test_phase4_5_audit_regressions.py` | Audited & Fixed |
| `monitoring/metrics.py` | `SessionMetrics` counters/histograms and `summarize_ns_to_ms` | `collections.deque`, `statistics` | `test_phase4_2_1_instrumentation.py`, `test_phase4_4_3_multimodal_reliability.py` | Audited |
| `playback/playback_state.py` | `PlaybackStateManager` turn-ID tracking & cancellation | `collections.deque` | `test_playback_state.py` | Audited |
| `inference/config.py` | Env config dataclasses, validation, safe redaction | `dataclasses`, `math`, `os`, `urllib.parse` | `test_vlm_provider.py`, `test_phase4_3_8_security_audit.py`, `test_phase4_5_audit_regressions.py` | Audited & Fixed |
| `inference/asr.py` | `MockASRProvider`, `GeminiASRProvider`, `MoonshineASRProvider`, `MoonshineStreamingSession` | `asyncio`, `httpx`, `numpy`, `moonshine_voice` | `test_phase4_3_2_local_asr_text_llm.py`, `test_phase4_3_5_incremental_asr.py`, `test_phase4_5_audit_regressions.py` | Audited & Fixed |
| `inference/text_llm.py` | `MockTextLLMProvider`, `GeminiTextLLMProvider`, `OpenAICompatibleTextLLMProvider` | `asyncio`, `httpx`, `json`, `random` | `test_phase4_2_3_text_first.py`, `test_phase4_3_3_groq_integration.py`, `test_phase4_3_6_resilience.py` | Audited & Fixed |
| `inference/vlm.py` | `MockVLMProvider`, `GeminiVLMProvider`, `PersistentGeminiVLMProvider` | `asyncio`, `httpx`, `struct`, `json` | `test_vlm_provider.py`, `test_phase4_2_2_vlm_optimization.py` | Audited |
| `inference/tts.py` | `MockTTSProvider`, `ElevenLabsTTSProvider`, `GeminiTTSProvider`, `PiperTTSProvider` | `asyncio`, `httpx`, `websockets`, `numpy`, `piper_tts` | `test_tts_provider.py`, `test_phase3_5_integration.py` | Audited |
| `inference/audio_framing.py` | 46-byte `"VA"` v1 binary TTS frame serialization/parsing | `struct`, `uuid`, `dataclasses` | `test_inference_pipeline.py` | Audited |
| `inference/visual_context.py` | `VisualContextManager` cache, freshness evaluator, generation guard, debounced refresh | `asyncio`, `logging`, `time`, `app.inference.vlm` | `test_phase4_4_2_visual_context_reliability.py`, `test_phase4_4_3_multimodal_reliability.py`, `test_phase4_5_audit_regressions.py` | Audited & Fixed |
| `inference/pipeline.py` | Multimodal `SessionInferenceCoordinator` | `asyncio`, `uuid`, `inference.*` | `test_inference_pipeline.py` | Audited |
| `inference/text_first_pipeline.py` | `TextFirstInferenceCoordinator` (Moonshine -> VisualContext -> TextLLM -> Piper) | `asyncio`, `re`, `collections.deque`, `inference.*` | `test_phase4_3_7_context_and_latency.py`, `test_phase4_4_2_visual_context_reliability.py`, `test_phase4_4_3_multimodal_reliability.py`, `test_phase4_5_audit_regressions.py` | Audited & Fixed |

### Frontend (`frontend/src/`)

| Module | Responsibility | Dependencies | Existing Tests | Audit Status |
|---|---|---|---|---|
| `App.tsx` | Top-level session orchestration, WS/capture/playback wiring, state & layout | `react`, `./audio/*`, `./video/*`, `./playback/*`, `./state/*`, `./components/*` | `frontend/tests/frontend.test.ts` (indirect) | Audited & Fixed |
| `sessionLifecycle.ts` | `safeCleanupResources`, `classifyStartupError` | None | `frontend/tests/frontend.test.ts` | Audited |
| `state/voiceUiState.ts` | Status map, formatting, `reduceConversationMessages`, `deriveVisualFreshnessFromEvent` | Type-only `audioSocket` | `frontend/tests/frontend.test.ts` | Audited & Fixed |
| `audio/audioCapture.ts` | `getUserMedia` mic capture + 16kHz `AudioWorkletNode` | `./audioWorklet` | `frontend/tests/frontend.test.ts` (mocked) | Audited & Fixed |
| `audio/audioPacket.ts` | 16B header + 512-sample LE PCM16 encoder | None | `frontend/tests/frontend.test.ts` | Audited |
| `audio/audioSocket.ts` | `/ws/audio/{id}?inference=1` client & JSON/binary dispatch | `./audioPacket`, `playbackState` | Type-checked (`tsc`) | Audited & Fixed |
| `audio/audioWorklet.ts` & `resamplerChunker.ts` | TS worklet wrapper & resampler (test-only; browser loads `public/pcmChunkProcessor.js`) | None | `frontend/tests/frontend.test.ts` | Audited |
| `video/frameEncoder.ts` & `videoCapture.ts` & `videoSocket.ts` | 2fps webcam canvas JPEG encoder, 22B packet, `/ws/video/{id}` WS client | Browser Canvas/MediaDevices | `frontend/tests/frontend.test.ts` | Audited & Fixed |
| `playback/playbackState.ts` & `streamingAudioPlayer.ts` | 46B `"VA"` v1 parser, Web Audio scheduler, barge-in flush, latency metrics | Web Audio API | `frontend/tests/frontend.test.ts` | Audited |
| `components/**` & `styles/theme.css` | Modular light-theme UI (`AppHeader`, `VoiceOrb`, `AudioWaveform`, `MicrophoneControl`, `CameraPreview`, `ConversationPanel`, `SessionMetrics`, `SettingsPanel`) | `react`, `voiceUiState` | Chrome 157 CDP responsive/modal check | Audited & Fixed |

---

## 2. Confirmed Bugs, Root Causes, Fixes & Regression Tests

| Module | Issue | Severity | Evidence | Fix | Regression Test |
|---|---|---|---|---|---|
| `backend/app/main.py` | `_app_lifespan` shutdown called nonexistent `sess.close()`, raising `AttributeError` when sessions were active | HIGH | `main.py:392` vs `session.py` (`mark_closed()`) | Replaced `sess.close()` with `sess.mark_closed()` | `test_lifespan_shutdown_cleans_active_sessions_without_attribute_error` |
| `backend/app/main.py` | `audio_websocket` `finally` called `await coordinator.stop()` without `suppress`, didn't monitor `writer_task` in `asyncio.wait`, and unguarded `websocket.close()` | HIGH | `main.py:989-1006, 1178-1188` | Added `writer_task` to `asyncio.wait`, guarded `websocket.close()` and `coordinator.stop()` with `suppress` | Verified by `test_websocket.py` + `tsc`/runtime |
| `backend/app/video/frame_signature.py` | Decoded image dimensions were unbounded (`img.size` never checked before `convert("L")`) | HIGH | `frame_signature.py:59-66` | Enforced `1 <= width, height <= 4096` before pixel allocation | `test_compute_frame_signature_rejects_oversized_dimensions` |
| `backend/app/inference/asr.py` | `MoonshineStreamingSession.mark_end_of_speech()` silently suppressed `QueueFull` when dropping EOS `None`, deadlocking `finish()` | HIGH | `asr.py:375-382` | Added `_enqueue_eos_sentinel()` to evict oldest audio chunk if full and guarantee `None` is enqueued | `test_moonshine_mark_end_of_speech_does_not_deadlock_when_queue_full` |
| `backend/app/inference/visual_context.py` | `_pending_scene_refresh` could be dropped if a non-scene-change frame arrived after a scene-change frame while an older refresh was in flight | HIGH | `visual_context.py:407-483` | Tracked `_pending_scene_seq` and bypassed interval/debounce skips for coalesced pending scene refreshes | `test_pending_scene_change_not_dropped_when_non_scene_frame_follows` |
| `frontend/src/audio/audioSocket.ts`, `videoSocket.ts` | `close()` left `onclose`/`onerror` attached, allowing delayed close events to corrupt a reconnected session | HIGH | `audioSocket.ts:240-243`, `videoSocket.ts:69-72` | Detached all WS event handlers before calling `sock.close()` | Verified via `npm test` & `tsc` |
| `frontend/src/App.tsx` | Async `handleStart()` / `startCameraIntoSession()` lacked cancellation generation checks against concurrent `handleStop()` / unmount | HIGH | `App.tsx:131-190, 336-375, 420-429` | Added `sessionGenerationRef` and `mountedRef` checks after every `await`, cleaning up leaked streams/sockets | Verified via `npm test` & `tsc` |
| `frontend/src/components/settings/SettingsPanel.tsx` | Modal lacked initial focus, `Tab` focus trap, and focus restoration on close | HIGH | `SettingsPanel.tsx:46-65` | Added focus capture/restore and `Tab`/`Shift+Tab` trapping inside modal | Verified via `npm run build` & Chrome check |
| `backend/app/inference/text_first_pipeline.py` | `_is_visual_query()` matched substrings inside words (`"weather"` -> `"wear"`, `"handle"` -> `"hand"`) | MEDIUM | `text_first_pipeline.py:98-103` | Replaced substring check with `\b` word-boundary regex `_VISUAL_QUERY_RE` | `test_is_visual_query_word_boundaries` |
| `backend/app/inference/text_first_pipeline.py` | Empty ASR transcript returned without closing `playback` turn or incrementing `inference_turns_completed` | MEDIUM | `text_first_pipeline.py:483-484` | Called `self._session.playback.on_playback_ended(turn.turn_id)` and incremented `inference_turns_completed` | `test_empty_asr_transcript_resets_playback_and_counts_completed` |
| `backend/app/inference/text_first_pipeline.py` | `asr_first_partial_ms` always evaluated to `0`; visual-query wait could double-wait (`2 * visual_query_max_wait_ms`) | MEDIUM | `text_first_pipeline.py:492-540` | Fixed `asr_first_partial_ms` calculation and bounded remaining on-demand wait by `visual_query_max_wait_ms - extra_wait_ms` | Verified in `test_phase4_4_3_multimodal_reliability.py` |
| `backend/app/inference/asr.py`, `text_llm.py`, `config.py` | Unhandled `json.JSONDecodeError` in Gemini SSE parsers; `GeminiTextLLMProvider` missed 429 mapping; `VISUAL_*_MS` env parsing outside `try/except ValueError` | MEDIUM | `asr.py:235`, `text_llm.py:211-250`, `config.py:385-390` | Added `JSONDecodeError` -> `ASRError`/`TextLLMError`, 429 -> `TextLLMRateLimitError`, and moved env `int()` inside `try/except` | `test_invalid_visual_wait_env_raises_provider_config_error` |
| `frontend/src/App.tsx`, `voiceUiState.ts`, `audioCapture.ts` | `SessionMetrics` missed `post_utterance_finalization_ms`, `pipeline_mode`, `llm_ttft_ms`; `short_utterance_rejected` left partial text; `vlm_completed` overwrote `"cancelled"`; `audioContext.close()` unguarded | MEDIUM | `App.tsx:263-295`, `voiceUiState.ts:267-305`, `audioCapture.ts:120` | Wired exact backend fields, dropped partials on `short_utterance_rejected`, guarded `"cancelled"` turns, guarded `audioContext.state !== "closed"` | `reduceConversationMessages drops partial on short_utterance_rejected and ignores late deltas after cancel` |

---

## 3. Remaining Known Risks & Non-Bug Improvements

1. **Global `_MOONSHINE_SYNTH_LOCK` and `_PIPER_SYNTH_LOCK` (`asr.py`, `tts.py` — MEDIUM/INFO, Phase 4.6 Hardened):** Process-wide `threading.Lock` serializes ONNX calls across sessions to prevent concurrent mutation of shared single-instance C++/ONNX model state. In Moonshine, `_MOONSHINE_SYNTH_LOCK` is held only per C-API call (`create_stream`/`add_audio`/`stop`/`close`), so concurrent sessions interleave cleanly (`76.99 ms` / `76.92 ms` 2-session total vs `73.8 ms` single-session). In Piper, `_synthesize_piper_pcm()` now checks `stop_flag.is_set()` before acquiring `_PIPER_SYNTH_LOCK`, at lock entry, and on every yielded chunk inside `voice.synthesize()`, aborting obsolete synthesis and releasing `_PIPER_SYNTH_LOCK` immediately (`0.02 ms` lock release in benchmark). True parallel execution within a single ONNX model instance would require per-worker model replicas (higher RAM on M1 8GB).
2. **Client playback confirmation & mid-session device switching (Phase 4.6–4.7 Completed):** `StreamingAudioPlayer` now emits `onPlaybackStarted` / `onPlaybackEnded` callbacks wired to `AudioSocketClient.notifyPlaybackStarted` / `notifyPlaybackEnded`, `SessionState.reset_audio_pipeline()` calls `self.playback.reset()` on WebSocket disconnect, and `App.tsx` supports live mic/camera hot-swapping with `initialSequence` continuity and `onEnded` track-removal cleanup (`stop()`).
3. **Auth & origin defaults (`main.py` — MEDIUM/INFO):** `API_AUTH_TOKEN` and `ALLOWED_WS_ORIGINS` default to empty (disabled for local dev); production deployments must set both and avoid `?token=` query params over non-TLS proxies.
4. **`purge_turn_audio_nowait` (`main.py:205` — MEDIUM):** Synchronous purge cannot acquire `asyncio.Condition` synchronously to call `notify_all()`; a queued binary writer waits at most up to `audio_backpressure_timeout_s` (`0.5s`) before waking.
5. **External live-credential test (`test_vlm_provider.py::test_live_gemini_vlm_optional`):** External Gemini network test depends on `GEMINI_API_KEY` and `GEMINI_MODEL` in the shell environment (`gemini-2.5-flash` timed out after 15s when `GEMINI_API_KEY` was exported by an earlier test).
