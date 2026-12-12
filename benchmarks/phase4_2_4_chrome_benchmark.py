"""Phase 4.2.4 live Chrome 157 end-to-end benchmark (PersistentGeminiVLM + PiperTTS)."""

import asyncio
from io import BytesIO
import json
import math
from pathlib import Path
import statistics
import urllib.request
from PIL import Image
import websockets

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "reports/phase4_2_4_final_benchmarks.json"


def _get_json(url: str):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=5) as r:
        return json.loads(r.read().decode())


def _summarize(vals: list[float]) -> dict[str, object]:
    if not vals:
        return {"count": 0, "median_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": None}
    ordered = sorted(vals)
    n = len(ordered)
    return {
        "count": n,
        "median_ms": round(statistics.median(ordered), 2),
        "p95_ms": round(ordered[min(n - 1, math.ceil(0.95 * (n - 1)))], 2),
        "p99_ms": round(ordered[min(n - 1, math.ceil(0.99 * (n - 1)))], 2),
        "max_ms": round(ordered[-1], 2),
    }


def _jpeg_b64_list() -> list[str]:
    import base64

    out = []
    for rgb in [(30, 100, 220), (220, 40, 40)]:
        buf = BytesIO()
        Image.new("RGB", (320, 240), color=rgb).save(buf, format="JPEG", quality=75)
        out.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    return out


async def main() -> None:
    targets = _get_json("http://127.0.0.1:9222/json/list")
    page = next((t for t in targets if t.get("type") == "page"), None)
    if page is None:
        raise RuntimeError("No Chrome 157 page target found on :9222")

    jpegs = _jpeg_b64_list()
    async with websockets.connect(
        page["webSocketDebuggerUrl"], max_size=4 * 1024 * 1024, proxy=None
    ) as cdp:
        msg_id = 0

        async def call(method: str, params: dict | None = None):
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

        await call("Page.navigate", {"url": "http://127.0.0.1:5173"})
        await asyncio.sleep(1.0)

        expr = f"""
        (async () => {{
          const jpegs = {json.dumps(jpegs)};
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
          function sendAudioChunk(ws, seq, tsUs, amp) {{
            const buf = new ArrayBuffer(16 + 1024);
            const dv = new DataView(buf);
            dv.setUint32(0, seq, false);
            dv.setBigUint64(4, BigInt(tsUs), false);
            dv.setUint32(12, 1024, false);
            for (let i = 0; i < 512; i++) {{
              const s = amp === 0 ? 0 : Math.round(amp * Math.sin((2 * Math.PI * 220 * i) / 16000));
              dv.setInt16(16 + i * 2, s, true);
            }}
            ws.send(buf);
          }}

          const resp = await fetch("/api/session", {{ method: "POST" }});
          const {{ session_id }} = await resp.json();
          const wsProto = location.protocol === "https:" ? "wss:" : "ws:";
          const vws = new WebSocket(`${{wsProto}}//${{location.host}}/ws/video/${{session_id}}`);
          await new Promise((r, j) => {{ vws.onopen = r; vws.onerror = j; }});
          vws.send(makeVideoPkt(0, 900000, b64ToBytes(jpegs[0])));

          const aws = new WebSocket(`${{wsProto}}//${{location.host}}/ws/audio/${{session_id}}?inference=1`);
          aws.binaryType = "arraybuffer";
          await new Promise((r, j) => {{ aws.onopen = r; aws.onerror = j; }});

          const AudioCtx = window.AudioContext || window.webkitAudioContext;
          const ctx = new AudioCtx();
          if (ctx.state === "suspended") await ctx.resume();

          let turnResolvers = null;
          let activeSources = [];
          let nextStart = ctx.currentTime;
          let tLastVoiceMs = 0;
          let firstByteMs = null;
          let firstSchedMs = null;
          let estAudibleMs = null;
          let chunks = 0;

          const evLog = [];
          aws.onmessage = (ev) => {{
            const now = performance.now();
            if (typeof ev.data === "string") {{
              const d = JSON.parse(ev.data);
              evLog.push({{ type: d.type, reason: d.reason || null, turn_id: d.turn_id || null }});
              if (d.type === "tts_completed" && turnResolvers) turnResolvers.doneJson = true;
              if (d.type === "inference_cancelled" && turnResolvers) turnResolvers.cancelled = true;
              if (d.type === "inference_error" && turnResolvers) turnResolvers.error = d.error;
              if (turnResolvers && ((turnResolvers.doneJson && turnResolvers.doneFinal) || turnResolvers.error || turnResolvers.cancelled)) {{
                turnResolvers.resolve();
              }}
            }} else {{
              const buf = ev.data;
              const dv = new DataView(buf);
              const flags = dv.getUint8(3);
              const sr = dv.getUint32(36, false);
              const payloadLen = dv.getUint32(42, false);
              if (payloadLen > 0) {{
                chunks += 1;
                if (firstByteMs === null) firstByteMs = now;
                const pcm = new Int16Array(buf, 46, payloadLen / 2);
                const ab = ctx.createBuffer(1, pcm.length, sr);
                const ch0 = ab.getChannelData(0);
                for (let i = 0; i < pcm.length; i++) ch0[i] = pcm[i] / 32768.0;
                const src = ctx.createBufferSource();
                src.buffer = ab;
                src.connect(ctx.destination);
                const when = Math.max(ctx.currentTime, nextStart);
                src.start(when);
                activeSources.push(src);
                nextStart = when + ab.duration;
                if (firstSchedMs === null) {{
                  firstSchedMs = performance.now();
                  estAudibleMs = firstSchedMs + Math.max(0, (when - ctx.currentTime) * 1000);
                }}
              }}
              if ((flags & 1) === 1 && turnResolvers) {{
                turnResolvers.doneFinal = true;
                if (turnResolvers.doneJson) turnResolvers.resolve();
              }}
            }}
          }};

          const turns = [];
          let seq = 0;
          let tsUs = 1500000;

          for (let t = 0; t < 5; t++) {{
            if (t === 3) {{
              vws.send(makeVideoPkt(1, tsUs - 50000, b64ToBytes(jpegs[1])));
            }}
            firstByteMs = null; firstSchedMs = null; estAudibleMs = null; chunks = 0;
            nextStart = ctx.currentTime;
            const p = new Promise((resolve) => {{
              turnResolvers = {{ resolve, doneJson: false, doneFinal: false, error: null, cancelled: false }};
            }});
            for (let i = 0; i < 12; i++) sendAudioChunk(aws, seq++, (tsUs += 32000), 9000);
            tLastVoiceMs = performance.now();
            for (let i = 0; i < 12; i++) sendAudioChunk(aws, seq++, (tsUs += 32000), 0);
            await Promise.race([p, new Promise(r => setTimeout(r, 12000))]);
            turns.push({{
              turn: t + 1,
              cold: t === 0,
              chunks,
              ttfab_ms: firstByteMs !== null ? +(firstByteMs - tLastVoiceMs).toFixed(2) : null,
              ttfas_ms: firstSchedMs !== null ? +(firstSchedMs - tLastVoiceMs).toFixed(2) : null,
              est_ttfap_ms: estAudibleMs !== null ? +(estAudibleMs - tLastVoiceMs).toFixed(2) : null,
              error: turnResolvers.error,
            }});
            tsUs += 500000;
          }}

          // Barge-in / cancellation test on turn 6
          firstByteMs = null;
          const pCancel = new Promise((resolve) => {{
            turnResolvers = {{ resolve, doneJson: false, doneFinal: false, error: null, cancelled: false }};
          }});
          for (let i = 0; i < 12; i++) sendAudioChunk(aws, seq++, (tsUs += 32000), 9000);
          for (let i = 0; i < 12; i++) sendAudioChunk(aws, seq++, (tsUs += 32000), 0);
          const tCancelStart = performance.now();
          while (firstByteMs === null && (performance.now() - tCancelStart) < 6000) {{
            await new Promise(r => setTimeout(r, 10));
          }}
          const tCancelReq = performance.now();
          aws.send(JSON.stringify({{ type: "cancel_response", reason: "barge_in_test" }}));
          for (const s of activeSources) {{ try {{ s.stop(); s.disconnect(); }} catch {{}} }}
          activeSources = [];
          await Promise.race([pCancel, new Promise(r => setTimeout(r, 2000))]);
          const cancelMs = +(performance.now() - tCancelReq).toFixed(2);

          const st = await (await fetch(`/api/session/${{session_id}}`)).json();
          aws.close(); vws.close(); await ctx.close();
          await fetch(`/api/session/${{session_id}}`, {{ method: "DELETE" }});

          return {{ session_id, turns, cancelMs, evLog, backend_metrics: st.metrics }};
        }})()
        """
        res = await call(
            "Runtime.evaluate",
            {"expression": expr, "awaitPromise": True, "returnByValue": True},
        )
        raw = res["result"]["value"]
        warm_ttfab = [t["ttfab_ms"] for t in raw["turns"] if not t["cold"] and t["ttfab_ms"] is not None]
        warm_ttfas = [t["ttfas_ms"] for t in raw["turns"] if not t["cold"] and t["ttfas_ms"] is not None]
        out = {
            "mode": "Chrome 157 + PersistentGeminiVLMProvider (gemini-3.5-flash-lite) + PiperTTSProvider",
            "turns": raw["turns"],
            "evLog": raw["evLog"],
            "warm_browser_ttfab": _summarize(warm_ttfab),
            "warm_browser_ttfas": _summarize(warm_ttfas),
            "barge_in_cancel_ms": raw["cancelMs"],
            "backend_stage_metrics": {
                "vad_inference": raw["backend_metrics"]["vad_inference"],
                "vlm_ttft": raw["backend_metrics"]["vlm_ttft"],
                "vlm_first_sentence": raw["backend_metrics"]["vlm_first_sentence"],
                "tts_synthesis_ttfb": raw["backend_metrics"]["tts_synthesis_ttfb"],
                "pipeline_first_audio_enqueue": raw["backend_metrics"]["pipeline_first_audio_enqueue"],
                "audio_ws_queue_wait": raw["backend_metrics"]["audio_ws_queue_wait"],
                "ws_binary_send": raw["backend_metrics"]["ws_binary_send"],
                "inference_turns_started": raw["backend_metrics"]["inference_turns_started"],
                "inference_turns_completed": raw["backend_metrics"]["inference_turns_completed"],
                "inference_turns_cancelled": raw["backend_metrics"]["inference_turns_cancelled"],
                "inference_errors": raw["backend_metrics"]["inference_errors"],
            },
        }
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
