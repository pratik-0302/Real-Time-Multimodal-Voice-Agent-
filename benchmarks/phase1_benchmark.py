"""Phase 1 latency benchmark for packet parsing, VAD, state machine, and barge-in."""

import statistics
import struct
import sys
import time
from pathlib import Path
from fastapi.testclient import TestClient
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.audio.packet_parser import EXPECTED_SAMPLES, parse_audio_packet
from app.audio.state_machine import SpeechStateMachine, VADConfig
from app.audio.vad import EnergyVAD
from app.main import app


def _make_packet(seq: int, timestamp_us: int, amplitude: int) -> bytes:
    samples = np.full(EXPECTED_SAMPLES, amplitude, dtype=np.int16)
    pcm = samples.astype("<i2").tobytes()
    header = struct.pack(">IQI", seq, timestamp_us, len(pcm))
    return header + pcm


def _summarize_ms(samples_ns: list[int]) -> dict[str, float]:
    ordered = sorted(samples_ns)
    n = len(ordered)
    p95_idx = min(n - 1, int(0.95 * (n - 1)))
    return {
        "mean_ms": round(statistics.mean(ordered) / 1_000_000.0, 4),
        "median_ms": round(statistics.median(ordered) / 1_000_000.0, 4),
        "p95_ms": round(ordered[p95_idx] / 1_000_000.0, 4),
        "max_ms": round(ordered[-1] / 1_000_000.0, 4),
    }


def benchmark_per_frame_pipeline(iterations: int = 500) -> dict[str, float]:
    vad = EnergyVAD()
    sm = SpeechStateMachine(VADConfig())
    raw_packet = _make_packet(0, 32_000, amplitude=3000)

    durations_ns: list[int] = []
    for i in range(iterations):
        t0 = time.perf_counter_ns()
        pkt = parse_audio_packet(raw_packet)
        res = vad.predict(pkt.samples_float32)
        sm.process_frame(pkt, res.probability, is_ai_playing=False)
        t1 = time.perf_counter_ns()
        durations_ns.append(t1 - t0)
        if i % 50 == 49:
            sm.reset()

    return _summarize_ms(durations_ns)


def benchmark_ws_barge_in_dispatch(trials: int = 20) -> dict[str, float]:
    client = TestClient(app)
    durations_ns: list[int] = []

    for trial in range(trials):
        session_id = client.post("/api/session").json()["session_id"]
        try:
            with client.websocket_connect(f"/ws/audio/{session_id}") as ws:
                ws.send_json(
                    {
                        "type": "playback_started",
                        "session_id": session_id,
                        "turn_id": f"turn_{trial:03d}",
                    }
                )
                ws.send_bytes(_make_packet(0, 32_000, amplitude=4000))
                t0 = time.perf_counter_ns()
                ws.send_bytes(_make_packet(1, 64_000, amplitude=4000))
                _start = ws.receive_json()
                barge_in = ws.receive_json()
                _stop = ws.receive_json()
                t1 = time.perf_counter_ns()
                assert barge_in["type"] == "barge_in"
                durations_ns.append(t1 - t0)
        finally:
            client.delete(f"/api/session/{session_id}")

    return _summarize_ms(durations_ns)


if __name__ == "__main__":
    frame_stats = benchmark_per_frame_pipeline()
    barge_in_stats = benchmark_ws_barge_in_dispatch()
    print("Phase 1 Benchmark Results (EnergyVAD local baseline)")
    print(f"  Per-frame parse+VAD+SM (target < 5 ms): {frame_stats}")
    print(f"  WS 2nd-frame -> barge_in dispatch (in-process): {barge_in_stats}")
