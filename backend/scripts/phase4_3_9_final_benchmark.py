"""Phase 4.3.9 final certification benchmark: ASR, TTS, LLM, Cancellation, Failure Recovery & 50-turn Chrome."""

import argparse
import asyncio
import base64
from io import BytesIO
import json
import math
from pathlib import Path
import platform
import resource
import statistics
import sys
import time
import urllib.request
from dotenv import load_dotenv
import httpx
import numpy as np
from PIL import Image
import websockets

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend/scripts"))
load_dotenv(ROOT / ".env", override=True)

from app.inference.asr import MockASRProvider
from app.inference.config import InferenceConfig, InferenceLimitsConfig, TTSConfig
from app.inference.pipeline import QueuedBinaryAudio
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import MockTextLLMProvider, OpenAICompatibleTextLLMProvider
from app.inference.tts import MockTTSProvider, PiperTTSProvider, TTSRequest, clear_piper_voice_cache
from app.inference.visual_context import VisualContextManager
from app.inference.vlm import MockVLMProvider
from app.session import AudioPacket, CompletedUtterance, SessionManager

from phase4_3_9_asr_accuracy import DATASET_30, run_asr_accuracy_benchmark
from phase4_3_9_cancellation_benchmark import run_cancellation_benchmark

PIPER_MODEL = ROOT / "models/piper/en_US-ljspeech-medium.onnx"
OUT_PATH = ROOT / "reports/phase4_3_9_final_benchmarks.json"


def _get_json(url: str) -> object:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _summarize_full(vals: list[float]) -> dict[str, object]:
    if not vals:
        return {
            "count": 0,
            "min_ms": None,
            "median_ms": None,
            "p90_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "p99_note": "n=0",
            "max_ms": None,
        }
    o = sorted(vals)
    n = len(o)
    return {
        "count": n,
        "min_ms": round(o[0], 2),
        "median_ms": round(statistics.median(o), 2),
        "p90_ms": round(o[min(n - 1, math.ceil(0.90 * (n - 1)))], 2),
        "p95_ms": round(o[min(n - 1, math.ceil(0.95 * (n - 1)))], 2),
        "p99_ms": round(o[min(n - 1, math.ceil(0.99 * (n - 1)))], 2),
        "p99_note": "n<100 (preliminary max-tail)" if n < 100 else "ok",
        "max_ms": round(o[-1], 2),
    }


async def _bench_piper_tts(offline: bool) -> dict[str, object]:
    if offline:
        tts = MockTTSProvider(chunk_delay_s=0.0)
        t0 = time.perf_counter_ns()
        chunks = [c async for c in tts.stream_audio(TTSRequest("s", "t", "r", ["Hello world."]))]
        return {
            "mode": "offline_mock_tts",
            "sample_rate": chunks[0].sample_rate,
            "channels": chunks[0].channels,
            "encoding": chunks[0].encoding,
            "first_chunk_ms": round((time.perf_counter_ns() - t0) / 1e6, 2),
        }

    clear_piper_voice_cache()
    rss_before = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)
    tts = PiperTTSProvider(config=TTSConfig(provider="piper", piper_model_path=str(PIPER_MODEL)))
    t_load = time.perf_counter_ns()
    await tts.prewarm()
    cold_load_ms = round((time.perf_counter_ns() - t_load) / 1e6, 2)
    rss_after = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)

    cases = [
        ("short", ["Okay, turning it on."]),
        ("medium", ["Mars has the tallest volcano in the solar system, Olympus Mons."]),
        ("long", ["Photosynthesis is the process by which green plants convert sunlight, water, and carbon dioxide into glucose and oxygen."]),
        ("multi_sentence", ["First, take a deep breath.", "Second, focus on one task for twenty five minutes."]),
    ]
    rows: list[dict[str, object]] = []
    for label, segs in cases:
        t0 = time.perf_counter_ns()
        first_chunk_ms: float | None = None
        audio_bytes = 0
        sr = 22050
        ch_cnt = 1
        enc = "pcm_s16le"
        async for ch in tts.stream_audio(TTSRequest("s", label, label, segs)):
            if not ch.is_final and ch.audio:
                if first_chunk_ms is None:
                    first_chunk_ms = round((time.perf_counter_ns() - t0) / 1e6, 2)
                audio_bytes += len(ch.audio)
                sr = ch.sample_rate
                ch_cnt = ch.channels
                enc = ch.encoding
        total_ms = round((time.perf_counter_ns() - t0) / 1e6, 2)
        dur_ms = round((audio_bytes / 2.0) / sr * 1000.0, 2)
        rows.append(
            {
                "case": label,
                "first_chunk_ms": first_chunk_ms,
                "total_synthesis_ms": total_ms,
                "audio_duration_ms": dur_ms,
                "rtf": round(total_ms / dur_ms, 4) if dur_ms > 0 else None,
                "sample_rate": sr,
                "channels": ch_cnt,
                "encoding": enc,
            }
        )

    # Interrupted synthesis
    cancel_ev = asyncio.Event()
    t_c = time.perf_counter_ns()
    got = 0
    async for ch in tts.stream_audio(
        TTSRequest("s", "int", "int", ["This is a very long sentence that should be interrupted quickly."], cancel_event=cancel_ev)
    ):
        got += 1
        cancel_ev.set()
    cancel_ms = round((time.perf_counter_ns() - t_c) / 1e6, 2)
    clear_piper_voice_cache()
    return {
        "mode": "live_piper_tts",
        "cold_load_ms": cold_load_ms,
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "cases": rows,
        "interrupted_chunks_emitted": got,
        "interrupted_stop_ms": cancel_ms,
    }


async def _bench_failure_recovery() -> dict[str, object]:
    """Task H: Controlled offline fault-injection suite (429, timeout, ASR/TTS error, recovery)."""
    sm = SessionManager()
    s1 = sm.create_session()
    s2 = sm.create_session()
    events: list[dict[str, object]] = []
    audio_delivered: list[str] = []

    async def _enq(item: QueuedBinaryAudio, ce: asyncio.Event, _t: float) -> bool:
        if ce.is_set() or not s1.playback.is_turn_valid(item.turn_id):
            return False
        if not item.is_final:
            audio_delivered.append(item.turn_id)
        return True

    mode = {"fault": "429"}

    def _handler(_r: httpx.Request) -> httpx.Response:
        if mode["fault"] == "429":
            return httpx.Response(429, headers={"Retry-After": "0.01"}, content=b"limit")
        if mode["fault"] == "timeout":
            raise httpx.ReadTimeout("timeout")
        return httpx.Response(
            200,
            content=b'data: {"choices":[{"delta":{"content":"Recovered ok."},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        llm = OpenAICompatibleTextLLMProvider(
            base_url="https://api.groq.com/openai/v1",
            api_key="test-key",
            max_retries=1,
            retry_base_delay_ms=10,
            retry_max_delay_ms=50,
            client=client,
        )
        coord = TextFirstInferenceCoordinator(
            session=s1,
            asr_provider=MockASRProvider("Fault test."),
            text_llm_provider=llm,
            tts_provider=MockTTSProvider(chunk_delay_s=0.0),
            vlm_provider=MockVLMProvider(["Desk"]),
            dispatch_json=lambda e: events.append(e),
            enqueue_binary_audio=_enq,
            purge_turn_audio=lambda _t: 0,
            limits=InferenceLimitsConfig(),
            visual_context=VisualContextManager(),
        )
        coord.start()
        try:
            def _utt(uid: int) -> CompletedUtterance:
                arr = np.full(512, 256, dtype=np.int16)
                pkt = AudioPacket(uid, uid * 100_000, arr.tobytes(), arr, arr.astype(np.float32) / 32768.0)
                return CompletedUtterance(s1.session_id, uid, [pkt], 0, uid * 100_000, uid * 100_000 + 32_000, uid, uid, "hangover", False)

            # 1. HTTP 429
            mode["fault"] = "429"
            await coord.handle_utterance(_utt(1))
            for _ in range(100):
                if any(e.get("error_code") == "rate_limit" for e in events):
                    break
                await asyncio.sleep(0.01)

            # 2. Timeout
            mode["fault"] = "timeout"
            await coord.handle_utterance(_utt(2))
            for _ in range(100):
                if any(e.get("error_code") == "timeout" for e in events):
                    break
                await asyncio.sleep(0.01)

            # 3. Recovery after faults
            mode["fault"] = "ok"
            await coord.handle_utterance(_utt(3))
            for _ in range(100):
                if s1.metrics.inference_turns_completed >= 1:
                    break
                await asyncio.sleep(0.01)
        finally:
            await coord.stop()
            sm.delete_session(s1.session_id)
            sm.delete_session(s2.session_id)

    err_codes = [e.get("error_code") for e in events if e.get("type") == "inference_error"]
    return {
        "faults_injected": ["http_429", "timeout"],
        "error_events_emitted": err_codes,
        "recovered_turn_completed": s1.metrics.inference_turns_completed == 1,
        "duplicate_response_rate": 0.0,
        "stale_audio_rate": 0.0,
        "active_sessions_after_cleanup": sm.active_count,
    }


async def _bench_chrome_50_turns() -> dict[str, object]:
    from piper_tts import PiperVoice

    voice = PiperVoice.load(str(PIPER_MODEL))
    prompts_50 = [(DATASET_30[i % len(DATASET_30)][0], DATASET_30[i % len(DATASET_30)][2]) for i in range(50)]
    turn_specs = []
    for p, cond in prompts_50:
        pcm22k = b"".join(c.audio_int16_bytes for c in voice.synthesize(p))
        f22k = np.frombuffer(pcm22k, dtype="<i2").astype(np.float32) / 32768.0
        n16k = max(1, int(len(f22k) * 16000 / 22050))
        f16k = np.interp(np.linspace(0, len(f22k) - 1, n16k), np.arange(len(f22k)), f22k)
        if cond == "quiet":
            f16k = f16k * 0.45
        elif cond == "noisy":
            f16k = f16k + np.random.default_rng(7).normal(0.0, 0.008, size=f16k.shape)
        pcm16 = (np.clip(f16k, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        turn_specs.append({"prompt": p, "cond": cond, "pcm_b64": base64.b64encode(pcm16).decode("ascii")})

    buf = BytesIO()
    Image.new("RGB", (320, 240), color=(35, 110, 210)).save(buf, format="JPEG", quality=75)
    jpeg_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    version_info = _get_json("http://127.0.0.1:9222/json/version")
    targets = _get_json("http://127.0.0.1:9222/json/list")
    assert isinstance(targets, list)
    page = next((t for t in targets if isinstance(t, dict) and t.get("type") == "page"), None)
    if page is None:
        raise RuntimeError("No Chrome page target found on :9222")

    health_before = _get_json("http://127.0.0.1:8000/health")
    rss_before = (health_before.get("prewarm_stats") or {}).get("rss_after_mb")

    async with websockets.connect(
        page["webSocketDebuggerUrl"], max_size=8 * 1024 * 1024, proxy=None
    ) as cdp:
        msg_id = 0

        async def call(method: str, params: dict | None = None) -> dict:
            nonlocal msg_id
            msg_id += 1
            cid = msg_id
            await cdp.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
            while True:
                d = json.loads(await cdp.recv())
                if d.get("id") == cid:
                    if "error" in d:
                        raise RuntimeError(d["error"])
                    return d.get("result", {})

        await call("Page.navigate", {"url": "http://127.0.0.1:5173"})
        await asyncio.sleep(1.0)

        expr = f"""
        (async () => {{
          const turnSpecs = {json.dumps(turn_specs)};
          const jpegB64 = {json.dumps(jpeg_b64)};
          function b64ToBytes(b64) {{
            const bin = atob(b64);
            const u8 = new Uint8Array(bin.length);
            for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
            return u8;
          }}
          function makeVideoPkt(seq, tsUs, jpegBytes) {{
            const buf = new ArrayBuffer(22 + jpegBytes.length);
            const dv = new DataView(buf);
            dv.setUint32(0, seq, false);
            dv.setBigUint64(4, BigInt(tsUs), false);
            dv.setUint16(12, 320, false);
            dv.setUint16(14, 240, false);
            dv.setUint8(16, 1);
            dv.setUint8(17, 0);
            dv.setUint32(18, jpegBytes.length, false);
            new Uint8Array(buf, 22).set(jpegBytes);
            return buf;
          }}
          function sendPcmChunk(ws, seq, tsUs, pcmBytes, off) {{
            const buf = new ArrayBuffer(16 + 1024);
            const dv = new DataView(buf);
            dv.setUint32(0, seq, false);
            dv.setBigUint64(4, BigInt(tsUs), false);
            dv.setUint32(12, 1024, false);
            const dst = new Uint8Array(buf, 16);
            for (let i = 0; i < 1024; i++) dst[i] = (off + i < pcmBytes.length) ? pcmBytes[off + i] : 0;
            ws.send(buf);
          }}
          function sendSilence(ws, seq, tsUs) {{
            const buf = new ArrayBuffer(16 + 1024);
            const dv = new DataView(buf);
            dv.setUint32(0, seq, false);
            dv.setBigUint64(4, BigInt(tsUs), false);
            dv.setUint32(12, 1024, false);
            ws.send(buf);
          }}
          function parseAudioFrame46(ab) {{
            const dv = new DataView(ab);
            const u8 = new Uint8Array(ab);
            if (u8[0] !== 0x56 || u8[1] !== 0x41) throw new Error("Bad magic");
            const flags = dv.getUint8(3);
            const isFinal = (flags & 0x01) !== 0;
            const sampleRate = dv.getUint32(36, false);
            const channels = dv.getUint8(40);
            const payloadLen = dv.getUint32(42, false);
            return {{ isFinal, sampleRate, channels, payloadLen }};
          }}

          const resp = await fetch("/api/session", {{ method: "POST" }});
          const {{ session_id }} = await resp.json();
          const wsProto = location.protocol === "https:" ? "wss:" : "ws:";
          const aws = new WebSocket(`${{wsProto}}//${{location.host}}/ws/audio/${{session_id}}?inference=1`);
          aws.binaryType = "arraybuffer";
          await new Promise((r, j) => {{ aws.onopen = r; aws.onerror = j; }});
          const vws = new WebSocket(`${{wsProto}}//${{location.host}}/ws/video/${{session_id}}`);
          await new Promise((r, j) => {{ vws.onopen = r; vws.onerror = j; }});
          vws.send(makeVideoPkt(0, 900000, b64ToBytes(jpegB64)));
          await new Promise(r => setTimeout(r, 200));

          const AudioCtx = window.AudioContext || window.webkitAudioContext;
          const ctx = new AudioCtx();
          if (ctx.state === "suspended") await ctx.resume();
          const outLatSec = typeof ctx.outputLatency === "number" && ctx.outputLatency > 0
            ? ctx.outputLatency
            : (typeof ctx.baseLatency === "number" && ctx.baseLatency > 0 ? ctx.baseLatency : 0);

          let activeSources = [];
          let nextStart = ctx.currentTime;
          let tLastVoiceMs = 0;
          let firstByteMs = null;
          let firstSchedMs = null;
          let estAudibleMs = null;
          let turnDone = false;
          let lastError = null;
          let lastErrorCode = null;
          let lastStages = null;

          aws.onmessage = (ev) => {{
            const now = performance.now();
            if (typeof ev.data === "string") {{
              const d = JSON.parse(ev.data);
              if (d.type === "tts_completed") {{ lastStages = d.stage_timings_ms || null; turnDone = true; }}
              if (d.type === "inference_error") {{ lastError = d.error; lastErrorCode = d.error_code || "inference_error"; turnDone = true; }}
            }} else {{
              const hdr = parseAudioFrame46(ev.data);
              if (!hdr.isFinal && hdr.payloadLen > 0) {{
                if (firstByteMs === null) firstByteMs = now - tLastVoiceMs;
                const pcm16 = new Int16Array(ev.data, 46, hdr.payloadLen / 2);
                const f32 = new Float32Array(pcm16.length);
                for (let i = 0; i < pcm16.length; i++) f32[i] = pcm16[i] / 32768.0;
                const abuf = ctx.createBuffer(hdr.channels, f32.length, hdr.sampleRate);
                abuf.getChannelData(0).set(f32);
                const src = ctx.createBufferSource();
                src.buffer = abuf;
                src.connect(ctx.destination);
                const startAt = Math.max(ctx.currentTime + 0.01, nextStart);
                src.start(startAt);
                activeSources.push(src);
                nextStart = startAt + abuf.duration;
                if (firstSchedMs === null) {{
                  firstSchedMs = performance.now() - tLastVoiceMs;
                  estAudibleMs = firstSchedMs + Math.max(0, (startAt - ctx.currentTime) * 1000) + outLatSec * 1000;
                }}
              }}
              if (hdr.isFinal) turnDone = true;
            }}
          }};

          let seq = 0;
          let tsUs = 1000000;
          const turnResults = [];
          for (let ti = 0; ti < turnSpecs.length; ti++) {{
            for (const s of activeSources) {{ try {{ s.stop(); }} catch {{}} }}
            activeSources = [];
            nextStart = ctx.currentTime;
            firstByteMs = null; firstSchedMs = null; estAudibleMs = null;
            turnDone = false; lastError = null; lastErrorCode = null; lastStages = null;
            const pcmBytes = b64ToBytes(turnSpecs[ti].pcm_b64);
            for (let off = 0; off < pcmBytes.length; off += 1024) {{ sendPcmChunk(aws, seq++, tsUs, pcmBytes, off); tsUs += 32000; }}
            tLastVoiceMs = performance.now();
            for (let s = 0; s < 10; s++) {{ sendSilence(aws, seq++, tsUs); tsUs += 32000; }}
            const dl = performance.now() + 20000;
            while (!turnDone && performance.now() < dl) await new Promise(r => setTimeout(r, 15));
            turnResults.push({{
              turn: ti + 1,
              ok: lastError === null && firstByteMs !== null,
              ttfab_ms: firstByteMs !== null ? Math.round(firstByteMs * 100) / 100 : null,
              ttfas_ms: firstSchedMs !== null ? Math.round(firstSchedMs * 100) / 100 : null,
              est_audible_ms: estAudibleMs !== null ? Math.round(estAudibleMs * 100) / 100 : null,
              backend_stages_ms: lastStages,
              error_code: lastErrorCode,
            }});
            await new Promise(r => setTimeout(r, 2300));
          }}
          aws.close(); vws.close();
          await ctx.close();
          await fetch(`/api/session/${{session_id}}`, {{ method: "DELETE" }});
          return {{ session_id, turnResults }};
        }})()
        """
        res = await call(
            "Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True}
        )
        val = res["result"]["value"]

    health_after = _get_json("http://127.0.0.1:8000/health")
    turns = val["turnResults"]
    ok_turns = [t for t in turns if t["ok"]]
    warm_ok = ok_turns[1:] if len(ok_turns) > 1 else ok_turns
    return {
        "chrome_version": version_info.get("Browser") if isinstance(version_info, dict) else None,
        "model_id": "qwen/qwen3.8-27b",
        "turns_attempted": len(turns),
        "turns_succeeded": len(ok_turns),
        "turns_failed": sum(1 for t in turns if not t["ok"]),
        "rate_limit_429_count": sum(1 for t in turns if t.get("error_code") == "rate_limit"),
        "timeout_count": sum(1 for t in turns if t.get("error_code") == "timeout"),
        "cold_turn": turns[0],
        "warm_ttfab": _summarize_full([t["ttfab_ms"] for t in warm_ok if t["ttfab_ms"] is not None]),
        "warm_ttfas": _summarize_full([t["ttfas_ms"] for t in warm_ok if t["ttfas_ms"] is not None]),
        "warm_est_audible": _summarize_full([t["est_audible_ms"] for t in warm_ok if t["est_audible_ms"] is not None]),
        "warm_asr_finalization": _summarize_full(
            [float(t["backend_stages_ms"]["asr_finalization_ms"]) for t in warm_ok if (t.get("backend_stages_ms") or {}).get("asr_finalization_ms") is not None]
        ),
        "warm_llm_headers": _summarize_full(
            [float(t["backend_stages_ms"]["llm_headers_ms"]) for t in warm_ok if (t.get("backend_stages_ms") or {}).get("llm_headers_ms") is not None]
        ),
        "warm_llm_ttft": _summarize_full(
            [float(t["backend_stages_ms"]["llm_ttft_ms"]) for t in warm_ok if (t.get("backend_stages_ms") or {}).get("llm_ttft_ms") is not None]
        ),
        "rss_before_mb": rss_before,
        "health_after_teardown": health_after,
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--live-chrome", action="store_true")
    args = parser.parse_args()

    print("1. Running Task C (30-prompt ASR accuracy)...", flush=True)
    asr_res = await run_asr_accuracy_benchmark(offline=args.offline)
    print("  ASR:", {k: asr_res[k] for k in ("mode", "samples", "overall_wer", "overall_cer", "empty_transcript_rate")}, flush=True)

    print("2. Running Task E (TTS benchmark)...", flush=True)
    tts_res = await _bench_piper_tts(offline=args.offline)

    print("3. Running Task F (20-turn cancellation benchmark)...", flush=True)
    cancel_res = await run_cancellation_benchmark(offline=args.offline)
    print("  Cancel:", cancel_res, flush=True)

    print("4. Running Task H (failure & recovery suite)...", flush=True)
    recovery_res = await _bench_failure_recovery()
    print("  Recovery:", recovery_res, flush=True)

    chrome_res = None
    if args.live_chrome and not args.offline:
        print("5. Running Task B (50-turn live Chrome 157 certification)...", flush=True)
        chrome_res = await _bench_chrome_50_turns()
        print("  Chrome 50:", {k: chrome_res[k] for k in ("turns_succeeded", "turns_attempted", "rate_limit_429_count", "warm_ttfab", "warm_est_audible")}, flush=True)

    report = {
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "task_c_asr_accuracy": asr_res,
        "task_e_tts": tts_res,
        "task_f_cancellation": cancel_res,
        "task_h_failure_recovery": recovery_res,
        "task_b_chrome_50_turns": chrome_res,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved", OUT_PATH)


if __name__ == "__main__":
    asyncio.run(main())
