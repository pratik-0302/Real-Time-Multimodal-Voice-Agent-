# Phase 1 Streaming & Event Protocol

## Endpoints
- `POST /api/session` — create an isolated session (`session_id`)
- `GET /api/session/{session_id}` — inspect session state and metrics
- `DELETE /api/session/{session_id}` — terminate and clean up a session
- `GET /health` — service health check
- `GET /metrics` — aggregate runtime metrics
- `WS /ws/audio/{session_id}` — binary PCM16 audio + JSON control events
- `WS /ws/video/{session_id}` — binary encoded webcam frames

## Binary Audio Packet (`1040` bytes)
Big-endian 16-byte header + 1024-byte little-endian `pcm_s16le` payload (512 samples @ 16 kHz, 32 ms):

| Offset | Size | Type | Field |
|---:|---:|---|---|
| 0 | 4 | `uint32` | `sequence` |
| 4 | 8 | `uint64` | `timestamp_us` (`Math.round(performance.now() * 1000)`) |
| 12 | 4 | `uint32` | `payload_length` (`1024`) |
| 16 | 1024 | `int16[512]` | `pcm_s16le` samples |

## Binary Video Packet (`22 + N` bytes)
Big-endian 22-byte header + JPEG (`1`) or WebP (`2`) bytes:

| Offset | Size | Type | Field |
|---:|---:|---|---|
| 0 | 4 | `uint32` | `sequence` |
| 4 | 8 | `uint64` | `timestamp_us` |
| 12 | 2 | `uint16` | `width` |
| 14 | 2 | `uint16` | `height` |
| 16 | 1 | `uint8` | `format_code` (`1=image/jpeg`, `2=image/webp`) |
| 17 | 1 | `uint8` | `reserved` (`0`) |
| 18 | 4 | `uint32` | `payload_length` |
| 22 | `N` | `bytes` | Encoded image bytes |

## JSON Control Events (`/ws/audio/{session_id}`)
- **Client → Server:** `playback_started`, `playback_ended` (both include `session_id`, `turn_id`)
- **Server → Client:** `speech_start`, `speech_end`, `barge_in`, `stop_playback`, `audio_overflow`, `session_error`

## Clock-Domain Rule
Browser `timestamp_us` (`performance.now()`) and backend `time.perf_counter_ns()` use separate clock origins and must never be subtracted directly.
