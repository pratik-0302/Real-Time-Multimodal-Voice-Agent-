"""Phase 4.3.6 repeatable 30-turn naturally paced Chrome 157 real-world benchmark."""

import asyncio
import base64
from io import BytesIO
import json
import math
from pathlib import Path
import statistics
import time
import urllib.request

import numpy as np
from PIL import Image
from piper_tts import PiperVoice
import websockets

ROOT = Path(__file__).resolve().parents[2]
PIPER_MODEL = ROOT / "models/piper/en_US-ljspeech-medium.onnx"
OUT_PATH = ROOT / "reports/phase4_3_6_browser_benchmarks.json"

NATURAL_TURNS_30 = [
    # Basic + conversational context
    ("Turn on the desk lamp.", "normal"),
    ("What did I just ask you to turn on?", "follow_up"),
    ("Tell me a short fun fact about Mars.", "normal"),
    ("How long is a day on that planet?", "follow_up"),
    ("Count from one to five.", "rapid"),
    # Audio variations (quiet, noise, multi-sentence)
    ("What is the capital of Japan?", "quiet"),
    ("Name two oceans on Earth.", "noisy"),
    ("I need a quick study tip. Give me one simple rule.", "multi_sentence"),
    ("Why does the sky look blue during the day?", "long"),
    ("Say okay.", "short"),
    # Multimodal / visual context
    ("What color is the scene in front of the camera?", "scene_a"),
    ("Is the scene bright or dark?", "scene_a"),
    ("Did the scene change just now?", "scene_b"),
    ("What color do you see now?", "scene_b"),
    ("Summarize what you see in one sentence.", "scene_b"),
    # General knowledge + follow-ups
    ("What is the fastest land animal?", "normal"),
    ("How fast can it run roughly?", "follow_up"),
    ("Name a fruit that is yellow.", "short"),
    ("Give me a healthy breakfast idea.", "normal"),
    ("Keep it even shorter next time, okay?", "follow_up"),
    # Second half (21..30)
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


def _synth_16k_pcm16(voice: PiperVoice, text: str, mode: str) -> bytes:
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


def _make_jpeg_b64(rgb: tuple[int, int, int]) -> str:
    buf = BytesIO()
    Image.new("RGB", (320, 240), color=rgb).save(buf, format="JPEG", quality=75)
    return base64.b64encode(buf.getvalue()).decode("ascii")


async def main() -> None:
    voice = PiperVoice.load(str(PIPER_MODEL))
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
          let cancelAckMs = null;
          let cancelStartMs = 0;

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
                if (cancelStartMs > 0 && cancelAckMs === null) cancelAckMs = now - cancelStartMs;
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
          const checkpoints = {{}};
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
              chunks,
              visual_context_fresh: visualFresh,
              backend_stages_ms: lastStages,
              error_code: lastErrorCode,
              error: lastError,
              response: lastText,
            }});
            if (ti === 9 || ti === 29) {{
              const m = await (await fetch("/metrics")).json();
              checkpoints[`after_${{ti + 1}}`] = m;
            }}
            // Natural ~2.2s pacing between turns to stay under Groq 30 RPM free tier
            await new Promise(r => setTimeout(r, 2200));
          }}

          // Barge-in during TTS playback
          firstByteMs = null; chunks = 0; turnDone = false; cancelAckMs = null;
          const bBytes = b64ToBytes(turnSpecs[2].pcm_b64);
          for (let off = 0; off < bBytes.length; off += 1024) {{ sendPcmChunk(aws, seq++, tsUs, bBytes, off); tsUs += 32000; }}
          tLastVoiceMs = performance.now();
          for (let s = 0; s < 10; s++) {{ sendSilence(aws, seq++, tsUs); tsUs += 32000; }}
          const bdl = performance.now() + 10000;
          while (chunks === 0 && !turnDone && performance.now() < bdl) await new Promise(r => setTimeout(r, 10));
          cancelStartMs = performance.now();
          for (const s of activeSources) {{ try {{ s.stop(); }} catch {{}} }}
          activeSources = [];
          const cancelLocalMs = Math.round((performance.now() - cancelStartMs) * 100) / 100;
          const b2Bytes = b64ToBytes(turnSpecs[9].pcm_b64);
          for (let off = 0; off < b2Bytes.length; off += 1024) {{ sendPcmChunk(aws, seq++, tsUs, b2Bytes, off); tsUs += 32000; }}
          for (let s = 0; s < 10; s++) {{ sendSilence(aws, seq++, tsUs); tsUs += 32000; }}
          const bdl2 = performance.now() + 6000;
          while (cancelAckMs === null && performance.now() < bdl2) await new Promise(r => setTimeout(r, 10));

          aws.close(); vws.close();
          await ctx.close();
          await fetch(`/api/session/${{session_id}}`, {{ method: "DELETE" }});

          // Reconnect check with a fresh session
          const r2 = await fetch("/api/session", {{ method: "POST" }});
          const s2 = (await r2.json()).session_id;
          const aws2 = new WebSocket(`${{wsProto}}//${{location.host}}/ws/audio/${{s2}}?inference=1`);
          await new Promise((r, j) => {{ aws2.onopen = r; aws2.onerror = j; }});
          aws2.close();
          await fetch(`/api/session/${{s2}}`, {{ method: "DELETE" }});

          return {{
            session_id,
            reconnect_session_id: s2,
            turnResults,
            checkpoints,
            cancelLocalMs,
            cancelServerAckMs: cancelAckMs !== null ? Math.round(cancelAckMs * 100) / 100 : null,
          }};
        }})()
        """
        res = await call(
            "Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True}
        )
        val = res["result"]["value"]

    health_after = _get_json("http://127.0.0.1:8000/health")
    turns = val["turnResults"]
    ok_turns = [t for t in turns if t["ok"]]
    warm_ok = [t for t in ok_turns[1:]] if len(ok_turns) > 1 else ok_turns
    rate_limit_count = sum(1 for t in turns if t.get("error_code") == "rate_limit")
    timeout_count = sum(1 for t in turns if t.get("error_code") == "timeout")
    failed_count = sum(1 for t in turns if not t["ok"])

    report = {
        "chrome_version": version_info.get("Browser") if isinstance(version_info, dict) else None,
        "model_id": "qwen/qwen3.8-27b",
        "turns_attempted": len(turns),
        "turns_succeeded": len(ok_turns),
        "turns_failed": failed_count,
        "rate_limit_429_count": rate_limit_count,
        "timeout_count": timeout_count,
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
        "cancel_local_ms": val["cancelLocalMs"],
        "cancel_server_ack_ms": val["cancelServerAckMs"],
        "reconnect_verified": bool(val.get("reconnect_session_id")),
        "rss_before_mb": rss_before,
        "health_after_teardown": health_after,
        "turns": turns,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH}")
    print(
        f"Summary: ok={len(ok_turns)}/{len(turns)} 429={rate_limit_count} to={timeout_count} "
        f"cold={turns[0]['ttfab_ms']}ms warm_ttfab={report['warm_ttfab_summary']} "
        f"warm_audible={report['warm_est_audible_summary']}"
    )


if __name__ == "__main__":
    asyncio.run(main())
