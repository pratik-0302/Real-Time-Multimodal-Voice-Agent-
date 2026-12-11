"""Repeatable Chrome 157 CDP end-to-end benchmark for Phase 4.3.4."""

import asyncio
import base64
from io import BytesIO
import json
import math
from pathlib import Path
import statistics
import urllib.request

import numpy as np
from PIL import Image
from piper_tts import PiperVoice
import websockets

ROOT = Path(__file__).resolve().parents[2]
PIPER_MODEL = ROOT / "models/piper/en_US-ljspeech-medium.onnx"


def _get_json(url: str) -> object:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _synth_16k_b64(voice: PiperVoice, text: str) -> str:
    pcm22k = b"".join(c.audio_int16_bytes for c in voice.synthesize(text))
    f22k = np.frombuffer(pcm22k, dtype="<i2").astype(np.float32) / 32768.0
    n16k = max(1, int(len(f22k) * 16000 / 22050))
    f16k = np.interp(np.linspace(0, len(f22k) - 1, n16k), np.arange(len(f22k)), f22k)
    pcm16 = (np.clip(f16k, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    return base64.b64encode(pcm16).decode("ascii")


def summarize_ms(vals: list[float]) -> dict[str, object]:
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


async def run_chrome_benchmark(
    frontend_url: str = "http://127.0.0.1:5173",
    cdp_url: str = "http://127.0.0.1:9222/json/list",
    label: str = "chrome_157",
) -> dict[str, object]:
    voice = PiperVoice.load(str(PIPER_MODEL))
    prompts = [
        "Turn on the desk lamp.",
        "What is next to the laptop?",
        "Tell me a short fun fact about Mars.",
        "How many objects are on the table?",
        "What color is the notebook?",
        "Give me one study tip for staying focused.",
        "Is the room well lit right now?",
        "What plant is near the window?",
        "Explain briefly why the sky looks blue.",
        "Say goodbye briefly.",
    ]
    pcm_b64s = [_synth_16k_b64(voice, p) for p in prompts]

    buf = BytesIO()
    Image.new("RGB", (320, 240), color=(35, 110, 210)).save(buf, format="JPEG", quality=75)
    jpeg_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    targets = _get_json(cdp_url)
    assert isinstance(targets, list)
    page = next((t for t in targets if isinstance(t, dict) and t.get("type") == "page"), None)
    if page is None:
        raise RuntimeError(f"No Chrome page target found at {cdp_url}")

    health_info = _get_json("http://127.0.0.1:8000/health")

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
                data = json.loads(await cdp.recv())
                if data.get("id") == cid:
                    if "error" in data:
                        raise RuntimeError(data["error"])
                    return data.get("result", {})

        await call("Page.navigate", {"url": frontend_url})
        await asyncio.sleep(1.0)

        expr = f"""
        (async () => {{
          const pcmB64s = {json.dumps(pcm_b64s)};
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
          // Exact 46-byte parser matching frontend/src/playback/streamingAudioPlayer.ts
          function parseAudioFrame46(ab) {{
            if (ab.byteLength < 46) throw new Error("Frame < 46 bytes");
            const dv = new DataView(ab);
            const u8 = new Uint8Array(ab);
            if (u8[0] !== 0x56 || u8[1] !== 0x41) throw new Error("Bad magic");
            const version = dv.getUint8(2);
            if (version !== 1) throw new Error("Bad version " + version);
            const flags = dv.getUint8(3);
            const isFinal = (flags & 0x01) !== 0;
            const turnSeq = dv.getUint32(4, false);
            const chunkSeq = dv.getUint32(24, false);
            const sampleRate = dv.getUint32(36, false);
            const channels = dv.getUint8(40);
            const encodingCode = dv.getUint8(41);
            const payloadLen = dv.getUint32(42, false);
            if (payloadLen !== ab.byteLength - 46) throw new Error("Length mismatch");
            return {{ isFinal, turnSeq, chunkSeq, sampleRate, channels, encodingCode, payloadLen }};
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
          // Give background VisualContextManager a moment to populate if enabled
          await new Promise(r => setTimeout(r, 200));

          const AudioCtx = window.AudioContext || window.webkitAudioContext;
          const ctx = new AudioCtx();
          if (ctx.state === "suspended") await ctx.resume();
          const outLatSec = typeof ctx.outputLatency === "number" && ctx.outputLatency > 0
            ? ctx.outputLatency
            : (typeof ctx.baseLatency === "number" && ctx.baseLatency > 0 ? ctx.baseLatency : 0);
          const outLatSource = typeof ctx.outputLatency === "number" && ctx.outputLatency > 0
            ? "outputLatency"
            : (typeof ctx.baseLatency === "number" && ctx.baseLatency > 0 ? "baseLatency" : "none");

          let activeSources = [];
          let nextStart = ctx.currentTime;
          let tLastVoiceMs = 0;
          let firstByteMs = null;
          let firstSchedMs = null;
          let estAudibleMs = null;
          let chunks = 0;
          let turnDone = false;
          let lastError = null;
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
              if (d.type === "tts_completed") {{
                lastStages = d.stage_timings_ms || null;
                turnDone = true;
              }}
              if (d.type === "inference_error") {{ lastError = d.error; turnDone = true; }}
              if (d.type === "stop_playback" || d.type === "inference_cancelled") {{
                if (cancelStartMs > 0 && cancelAckMs === null) cancelAckMs = now - cancelStartMs;
                for (const s of activeSources) {{ try {{ s.stop(); }} catch {{}} }}
                activeSources = [];
                nextStart = ctx.currentTime;
              }}
            }} else {{
              const ab = ev.data;
              const hdr = parseAudioFrame46(ab);
              if (!hdr.isFinal && hdr.payloadLen > 0) {{
                chunks++;
                if (firstByteMs === null) firstByteMs = now - tLastVoiceMs;
                const pcm16 = new Int16Array(ab, 46, hdr.payloadLen / 2);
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
          for (let ti = 0; ti < pcmB64s.length; ti++) {{
            for (const s of activeSources) {{ try {{ s.stop(); }} catch {{}} }}
            activeSources = [];
            nextStart = ctx.currentTime;
            firstByteMs = null; firstSchedMs = null; estAudibleMs = null;
            chunks = 0; turnDone = false; lastError = null; lastText = "";
            lastStages = null; visualFresh = null;
            const pcmBytes = b64ToBytes(pcmB64s[ti]);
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
            while (!turnDone && performance.now() < dl) await new Promise(r => setTimeout(r, 10));
            const schedOverhead = (firstSchedMs !== null && firstByteMs !== null)
              ? Math.round((firstSchedMs - firstByteMs) * 100) / 100
              : null;
            turnResults.push({{
              turn: ti + 1,
              ttfab_ms: firstByteMs !== null ? Math.round(firstByteMs * 100) / 100 : null,
              ttfas_ms: firstSchedMs !== null ? Math.round(firstSchedMs * 100) / 100 : null,
              sched_overhead_ms: schedOverhead,
              est_audible_ms: estAudibleMs !== null ? Math.round(estAudibleMs * 100) / 100 : null,
              chunks,
              visual_context_fresh: visualFresh,
              backend_stages_ms: lastStages,
              error: lastError,
              response: lastText,
            }});
            await new Promise(r => setTimeout(r, 150));
          }}

          // Barge-in during TTS playback
          firstByteMs = null; chunks = 0; turnDone = false; cancelAckMs = null;
          const bBytes = b64ToBytes(pcmB64s[2]);
          for (let off = 0; off < bBytes.length; off += 1024) {{ sendPcmChunk(aws, seq++, tsUs, bBytes, off); tsUs += 32000; }}
          tLastVoiceMs = performance.now();
          for (let s = 0; s < 10; s++) {{ sendSilence(aws, seq++, tsUs); tsUs += 32000; }}
          const bdl = performance.now() + 10000;
          while (chunks === 0 && !turnDone && performance.now() < bdl) await new Promise(r => setTimeout(r, 10));
          cancelStartMs = performance.now();
          for (const s of activeSources) {{ try {{ s.stop(); }} catch {{}} }}
          activeSources = [];
          const cancelLocalMs = Math.round((performance.now() - cancelStartMs) * 100) / 100;
          // Trigger server-side barge-in with new speech
          const b2Bytes = b64ToBytes(pcmB64s[9]);
          for (let off = 0; off < b2Bytes.length; off += 1024) {{ sendPcmChunk(aws, seq++, tsUs, b2Bytes, off); tsUs += 32000; }}
          for (let s = 0; s < 10; s++) {{ sendSilence(aws, seq++, tsUs); tsUs += 32000; }}
          const bdl2 = performance.now() + 5000;
          while (cancelAckMs === null && performance.now() < bdl2) await new Promise(r => setTimeout(r, 10));

          aws.close(); vws.close();
          await ctx.close();
          return {{
            session_id,
            output_latency_ms: Math.round(outLatSec * 1000 * 100) / 100,
            output_latency_source: outLatSource,
            turnResults,
            cancelLocalMs,
            cancelServerAckMs: cancelAckMs !== null ? Math.round(cancelAckMs * 100) / 100 : null,
          }};
        }})()
        """
        res = await call(
            "Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True}
        )
        val = res["result"]["value"]
        turns = val["turnResults"]
        warm = turns[1:]
        return {
            "label": label,
            "session_id": val["session_id"],
            "health": health_info,
            "output_latency_ms": val["output_latency_ms"],
            "output_latency_source": val["output_latency_source"],
            "cold_turn": turns[0],
            "warm_ttfab_summary": summarize_ms([t["ttfab_ms"] for t in warm if t["ttfab_ms"] is not None]),
            "warm_ttfas_summary": summarize_ms([t["ttfas_ms"] for t in warm if t["ttfas_ms"] is not None]),
            "warm_sched_overhead_summary": summarize_ms(
                [t["sched_overhead_ms"] for t in warm if t["sched_overhead_ms"] is not None]
            ),
            "warm_est_audible_summary": summarize_ms(
                [t["est_audible_ms"] for t in warm if t["est_audible_ms"] is not None]
            ),
            "cancel_local_ms": val["cancelLocalMs"],
            "cancel_server_ack_ms": val["cancelServerAckMs"],
            "turns": turns,
        }


if __name__ == "__main__":
    out = asyncio.run(run_chrome_benchmark())
    print(json.dumps(out, indent=2))
