"""Phase 4.3.7 benchmark: Groq stage breakdown, paced vs burst ASR, and 30-turn Chrome validation."""

import asyncio
import base64
from io import BytesIO
import json
import math
from pathlib import Path
import statistics
import time
import urllib.request
from dotenv import load_dotenv
import numpy as np
from PIL import Image
from piper_tts import PiperVoice
import websockets

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT / "backend"))
load_dotenv(ROOT / ".env", override=True)

from app.inference.asr import MoonshineASRProvider, clear_moonshine_cache
from app.inference.config import InferenceConfig
from app.inference.text_llm import OpenAICompatibleTextLLMProvider, TextLLMRequest

PIPER_MODEL = ROOT / "models/piper/en_US-ljspeech-medium.onnx"
OUT_PATH = ROOT / "reports/phase4_3_7_benchmarks.json"

NATURAL_TURNS_30 = [
    ("Turn on the desk lamp.", "normal"),
    ("What did I just ask you to turn on?", "follow_up"),
    ("Tell me a short fun fact about Mars.", "normal"),
    ("How long is a day on that planet?", "follow_up"),
    ("Count from one to five.", "rapid"),
    ("What is the capital of Japan?", "quiet"),
    ("Name two oceans on Earth.", "noisy"),
    ("I need a quick study tip. Give me one simple rule.", "multi_sentence"),
    ("Why does the sky look blue during the day?", "long"),
    ("Say okay.", "short"),
    ("What color is the scene in front of the camera?", "scene_a"),
    ("Is the scene bright or dark?", "scene_a"),
    ("Did the scene change just now?", "scene_b"),
    ("What color do you see now?", "scene_b"),
    ("Summarize what you see in one sentence.", "scene_b"),
    ("What is the fastest land animal?", "normal"),
    ("How fast can it run roughly?", "follow_up"),
    ("Name a fruit that is yellow.", "short"),
    ("Give me a healthy breakfast idea.", "normal"),
    ("Keep it even shorter next time, okay?", "follow_up"),
    ("What is two plus two?", "short"),
    ("Multiply that result by three.", "follow_up"),
    ("Why do leaves change color in autumn?", "long"),
    ("Give me one reason to drink water.", "quiet"),
    ("Name three primary colors.", "noisy"),
    ("What planet is closest to the Sun?", "normal"),
    ("Is it hotter than Earth?", "follow_up"),
    ("Tell me a one-sentence joke.", "normal"),
    ("Explain photosynthesis in one brief sentence.", "multi_sentence"),
    ("Thank you, say goodbye briefly.", "short"),
]


def _get_json(url: str) -> object:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _synth_16k_pcm16(voice: PiperVoice, text: str, mode: str = "normal") -> bytes:
    pcm22k = b"".join(c.audio_int16_bytes for c in voice.synthesize(text))
    f22k = np.frombuffer(pcm22k, dtype="<i2").astype(np.float32) / 32768.0
    n16k = max(1, int(len(f22k) * 16000 / 22050))
    f16k = np.interp(np.linspace(0, len(f22k) - 1, n16k), np.arange(len(f22k)), f22k)
    if mode == "quiet":
        f16k = f16k * 0.45
    elif mode == "noisy":
        rng = np.random.default_rng(42)
        f16k = f16k + rng.normal(0.0, 0.008, size=f16k.shape)
    return (np.clip(f16k, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def _summarize(vals: list[float]) -> dict[str, object]:
    if not vals:
        return {"count": 0, "median_ms": None, "p95_ms": None, "max_ms": None}
    ordered = sorted(vals)
    n = len(ordered)
    p95 = ordered[min(n - 1, math.ceil(0.95 * (n - 1)))]
    return {
        "count": n,
        "median_ms": round(statistics.median(ordered), 2),
        "p95_ms": round(p95, 2),
        "p95_note": "n<5" if n < 5 else "ok",
        "max_ms": round(ordered[-1], 2),
    }


async def _bench_asr_pacing(voice: PiperVoice, cfg: InferenceConfig) -> dict[str, object]:
    asr = MoonshineASRProvider(
        model_path=cfg.moonshine_model_path,
        model_arch=cfg.moonshine_model_arch,
        language=cfg.asr_language,
    )
    await asr.prewarm()
    phrases = [
        "Turn on the desk lamp.",
        "What is two plus two?",
        "Explain photosynthesis in one brief sentence.",
        "Tell me a short fun fact about Mars.",
        "What planet is closest to the Sun?",
    ]
    burst_ms: list[float] = []
    paced_ms: list[float] = []
    accuracy_checks: list[dict[str, object]] = []

    for mode_paced in (False, True):
        for p in phrases:
            pcm = _synth_16k_pcm16(voice, p)
            f32 = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            # Append 8 silent hangover frames (256ms)
            frames = [f32[off : off + 512] for off in range(0, len(f32), 512)]
            frames.extend([np.zeros(512, dtype=np.float32) for _ in range(8)])
            st = asr.create_streaming_session("bench", f"st_{mode_paced}_{p[:8]}")
            st.start()
            for fr in frames[:-1]:
                st.push_pcm_float32(fr)
                if mode_paced:
                    await asyncio.sleep(0.032)  # real-time 32 ms mic cadence
            st.push_pcm_float32(frames[-1])
            st.mark_end_of_speech()
            res = await st.finish()
            if mode_paced:
                paced_ms.append(res.post_utterance_finalization_ms)
                accuracy_checks.append({"expected": p, "paced_transcript": res.text})
            else:
                burst_ms.append(res.post_utterance_finalization_ms)
    return {
        "burst_fed_asr_finalization": _summarize(burst_ms),
        "paced_32ms_asr_finalization": _summarize(paced_ms),
        "accuracy_checks": accuracy_checks,
    }


async def _bench_groq_stages(cfg: InferenceConfig) -> dict[str, object]:
    llm = OpenAICompatibleTextLLMProvider(
        base_url=cfg.text_llm_base_url or "https://api.groq.com/openai/v1",
        api_key=cfg.text_llm_api_key,
        model="qwen/qwen3.8-27b",
        timeout_s=cfg.text_llm_timeout_s,
        max_tokens=cfg.text_llm_max_tokens,
    )
    rows: list[dict[str, object]] = []
    try:
        for idx in range(10):
            final_chunk = None
            async for ch in llm.stream_response(
                TextLLMRequest("s", f"t{idx}", f"r{idx}", f"Give a one-sentence fact #{idx + 1}.")
            ):
                if ch.is_final:
                    final_chunk = ch
            if final_chunk and final_chunk.timings_ms:
                rows.append(final_chunk.timings_ms)
            await asyncio.sleep(2.1)
    finally:
        await llm.aclose()
    warm = rows[1:] if len(rows) > 1 else rows
    return {
        "cold_probe": rows[0] if rows else None,
        "warm_headers_ms": _summarize([float(r["headers_ms"]) for r in warm]),
        "warm_first_byte_ms": _summarize([float(r["first_byte_ms"]) for r in warm]),
        "warm_ttft_ms": _summarize([float(r["ttft_ms"]) for r in warm]),
        "warm_inter_token_max_ms": _summarize([float(r["inter_token_max_ms"]) for r in warm]),
        "warm_total_ms": _summarize([float(r["total_ms"]) for r in warm]),
    }


def _make_jpeg_b64(rgb: tuple[int, int, int]) -> str:
    buf = BytesIO()
    Image.new("RGB", (320, 240), color=rgb).save(buf, format="JPEG", quality=75)
    return base64.b64encode(buf.getvalue()).decode("ascii")


async def _bench_chrome_30_turns(voice: PiperVoice) -> dict[str, object]:
    turn_specs = [
        {
            "prompt": p,
            "mode": m,
            "pcm_b64": base64.b64encode(_synth_16k_pcm16(voice, p, m)).decode("ascii"),
        }
        for p, m in NATURAL_TURNS_30
    ]
    jpeg_a = _make_jpeg_b64((25, 95, 220))
    jpeg_b = _make_jpeg_b64((220, 45, 35))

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
          const jpegA = {json.dumps(jpeg_a)};
          const jpegB = {json.dumps(jpeg_b)};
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

          let vSeq = 0;
          vws.send(makeVideoPkt(vSeq++, 900000, b64ToBytes(jpegA)));
          await new Promise(r => setTimeout(r, 250));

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
          let chunks = 0;
          let turnDone = false;
          let lastError = null;
          let lastErrorCode = null;
          let lastText = "";
          let lastStages = null;
          let visualFresh = null;

          aws.onmessage = (ev) => {{
            const now = performance.now();
            if (typeof ev.data === "string") {{
              const d = JSON.parse(ev.data);
              if (d.type === "inference_started") visualFresh = d.visual_context_fresh ?? null;
              if (d.type === "vlm_completed") lastText = d.text || "";
              if (d.type === "tts_completed") {{ lastStages = d.stage_timings_ms || null; turnDone = true; }}
              if (d.type === "inference_error") {{
                lastError = d.error;
                lastErrorCode = d.error_code || "inference_error";
                turnDone = true;
              }}
              if (d.type === "stop_playback" || d.type === "inference_cancelled") {{
                for (const s of activeSources) {{ try {{ s.stop(); }} catch {{}} }}
                activeSources = [];
                nextStart = ctx.currentTime;
              }}
            }} else {{
              const hdr = parseAudioFrame46(ev.data);
              if (!hdr.isFinal && hdr.payloadLen > 0) {{
                chunks++;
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
            const spec = turnSpecs[ti];
            if (spec.mode === "scene_b" && ti === 12) {{
              vws.send(makeVideoPkt(vSeq++, tsUs, b64ToBytes(jpegB)));
              await new Promise(r => setTimeout(r, 250));
            }}
            for (const s of activeSources) {{ try {{ s.stop(); }} catch {{}} }}
            activeSources = [];
            nextStart = ctx.currentTime;
            firstByteMs = null; firstSchedMs = null; estAudibleMs = null;
            chunks = 0; turnDone = false; lastError = null; lastErrorCode = null;
            lastText = ""; lastStages = null; visualFresh = null;

            const pcmBytes = b64ToBytes(spec.pcm_b64);
            for (let off = 0; off < pcmBytes.length; off += 1024) {{
              sendPcmChunk(aws, seq++, tsUs, pcmBytes, off);
              tsUs += 32000;
            }}
            tLastVoiceMs = performance.now();
            for (let s = 0; s < 10; s++) {{
              sendSilence(aws, seq++, tsUs);
              tsUs += 32000;
            }}
            const dl = performance.now() + 20000;
            while (!turnDone && performance.now() < dl) await new Promise(r => setTimeout(r, 15));
            turnResults.push({{
              turn: ti + 1,
              mode: spec.mode,
              prompt: spec.prompt,
              ok: lastError === null && firstByteMs !== null,
              ttfab_ms: firstByteMs !== null ? Math.round(firstByteMs * 100) / 100 : null,
              ttfas_ms: firstSchedMs !== null ? Math.round(firstSchedMs * 100) / 100 : null,
              est_audible_ms: estAudibleMs !== null ? Math.round(estAudibleMs * 100) / 100 : null,
              visual_context_fresh: visualFresh,
              backend_stages_ms: lastStages,
              error_code: lastErrorCode,
              error: lastError,
              response: lastText,
            }});
            await new Promise(r => setTimeout(r, 2200));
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
        "warm_ttfab_summary": _summarize([t["ttfab_ms"] for t in warm_ok if t["ttfab_ms"] is not None]),
        "warm_ttfas_summary": _summarize([t["ttfas_ms"] for t in warm_ok if t["ttfas_ms"] is not None]),
        "warm_est_audible_summary": _summarize([t["est_audible_ms"] for t in warm_ok if t["est_audible_ms"] is not None]),
        "warm_asr_final_summary": _summarize(
            [
                float(t["backend_stages_ms"]["asr_finalization_ms"])
                for t in warm_ok
                if (t.get("backend_stages_ms") or {}).get("asr_finalization_ms") is not None
            ]
        ),
        "warm_llm_ttft_summary": _summarize(
            [
                float(t["backend_stages_ms"]["llm_ttft_ms"])
                for t in warm_ok
                if (t.get("backend_stages_ms") or {}).get("llm_ttft_ms") is not None
            ]
        ),
        "warm_llm_headers_summary": _summarize(
            [
                float(t["backend_stages_ms"]["llm_headers_ms"])
                for t in warm_ok
                if (t.get("backend_stages_ms") or {}).get("llm_headers_ms") is not None
            ]
        ),
        "rss_before_mb": rss_before,
        "health_after_teardown": health_after,
        "turns": turns,
    }


async def main() -> None:
    cfg = InferenceConfig.from_env()
    voice = PiperVoice.load(str(PIPER_MODEL))

    print("1. Benchmarking Moonshine ASR burst vs 32ms real-time pacing...", flush=True)
    asr_pacing = await _bench_asr_pacing(voice, cfg)
    print("  ASR pacing:", asr_pacing["burst_fed_asr_finalization"], "vs", asr_pacing["paced_32ms_asr_finalization"], flush=True)

    print("2. Benchmarking Groq qwen/qwen3.8-27b stage breakdown (10 turns)...", flush=True)
    groq_stages = await _bench_groq_stages(cfg)
    print("  Groq stages:", groq_stages["warm_headers_ms"], "ttft:", groq_stages["warm_ttft_ms"], flush=True)

    print("3. Benchmarking 30-turn live Chrome 157 pipeline...", flush=True)
    chrome_30 = await _bench_chrome_30_turns(voice)
    print(
        f"  Chrome 30: ok={chrome_30['turns_succeeded']}/{chrome_30['turns_attempted']} "
        f"warm_ttfab={chrome_30['warm_ttfab_summary']} turn27={chrome_30['turns'][26]['response']!r}",
        flush=True,
    )

    clear_moonshine_cache()
    report = {
        "asr_pacing_comparison": asr_pacing,
        "groq_stage_breakdown": groq_stages,
        "chrome_157_30_turns": chrome_30,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved", OUT_PATH)


if __name__ == "__main__":
    asyncio.run(main())
