"""Phase 4.7 Task 4: Real Chrome 157 End-to-End Browser Validation via CDP."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import struct
import sys
import time
import urllib.request

import numpy as np
import websockets

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.inference.config import TTSConfig  # noqa: E402
from app.inference.tts import PiperTTSProvider, _synthesize_piper_pcm  # noqa: E402


def _http_get_json(url: str) -> object:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_put_json(url: str) -> object:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, method="PUT")
    with opener.open(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


async def _cdp_call(ws, msg_id: int, method: str, params: dict | None = None) -> dict:
    await ws.send(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
    while True:
        raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
        data = json.loads(raw)
        if data.get("id") == msg_id:
            if "error" in data:
                raise RuntimeError(f"CDP error for {method}: {data['error']}")
            return data.get("result", {})


async def _cdp_eval(ws, msg_id_ref: list[int], expr: str, await_promise: bool = True):
    msg_id_ref[0] += 1
    res = await _cdp_call(
        ws,
        msg_id_ref[0],
        "Runtime.evaluate",
        {
            "expression": expr,
            "awaitPromise": await_promise,
            "returnByValue": True,
        },
    )
    if "exceptionDetails" in res:
        raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
    return res.get("result", {}).get("value")


def _build_speech_pcm16_chunks(tts: PiperTTSProvider, text: str) -> list[list[int]]:
    """Synthesize real speech via Piper, resample to 16 kHz, and split into 512-sample chunks."""
    pcm_bytes, src_sr, _ = _synthesize_piper_pcm(tts._voice, text)
    f32 = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if src_sr != 16000 and len(f32) > 0:
        target_len = max(1, int(round(len(f32) * (16000.0 / src_sr))))
        x_old = np.linspace(0.0, 1.0, len(f32), endpoint=False)
        x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
        f32 = np.interp(x_new, x_old, f32).astype(np.float32)
    # Add 400ms trailing silence (13 frames) so VAD triggers hangover reliably
    f32 = np.concatenate([f32, np.zeros(13 * 512, dtype=np.float32)])
    i16 = np.clip(f32 * 32767.0, -32768, 32767).astype(np.int16)
    chunks: list[list[int]] = []
    for offset in range(0, len(i16), 512):
        seg = i16[offset : offset + 512]
        if len(seg) < 512:
            seg = np.pad(seg, (0, 512 - len(seg)))
        chunks.append(seg.tolist())
    return chunks


async def main() -> None:
    tts = PiperTTSProvider(
        TTSConfig(
            provider="piper",
            piper_model_path=str(ROOT / "models" / "piper" / "en_US-ljspeech-medium.onnx"),
        )
    )
    await tts.prewarm()

    speech_q1 = _build_speech_pcm16_chunks(tts, "What is two plus two?")
    speech_q2 = _build_speech_pcm16_chunks(tts, "What color do you see on my screen right now?")
    speech_q3 = _build_speech_pcm16_chunks(tts, "Count from one to ten slowly.")
    speech_q4 = _build_speech_pcm16_chunks(tts, "Say hello briefly.")

    target = _http_put_json("http://127.0.0.1:9222/json/new?about:blank")
    ws_url = target["webSocketDebuggerUrl"]
    target_id = target["id"]
    msg_id = [0]
    results: dict[str, object] = {"target_url": "http://127.0.0.1:5173", "steps": {}}

    try:
        async with websockets.connect(ws_url, max_size=16 * 1024 * 1024, proxy=None) as ws:
            await _cdp_call(ws, 1, "Page.enable")
            await _cdp_call(ws, 2, "Runtime.enable")
            msg_id[0] = 2

            # Inject deterministic media device + WebSocket spy BEFORE page scripts run
            init_script = r"""
            (() => {
              window.__e2e = {
                sceneLabel: "BLUE SQUARE",
                sceneBg: "#1d4ed8",
                audioWs: null,
                videoWs: null,
                wsOpened: [],
                wsClosed: [],
                jsonEvents: [],
                binaryFramesRx: 0,
                firstAudioRxMs: null,
                firstAudioScheduledMs: null,
                firstAudioAudibleMs: null,
                tracksCreated: [],
                tracksStopped: 0,
                audioContextsClosed: 0,
                audioSeqOverride: 0,
              };

              // Spy WebSocket to observe browser-side audio/control events & allow injecting spoken PCM frames
              const OrigWS = window.WebSocket;
              window.WebSocket = function(url, protocols) {
                const sock = protocols ? new OrigWS(url, protocols) : new OrigWS(url);
                window.__e2e.wsOpened.push(url);
                if (url.includes("/ws/audio/")) {
                  window.__e2e.audioWs = sock;
                  const origSend = sock.send.bind(sock);
                  sock.send = (data) => {
                    if (data instanceof ArrayBuffer && data.byteLength === 1040) {
                      if (window.__e2e.injectingSpeech) {
                        return;
                      }
                      const dv = new DataView(data);
                      const nextSeq = window.__e2e.audioSeqOverride || 0;
                      const nowUs = BigInt(Math.round(performance.now() * 1000));
                      const nextTs = window.__e2e.audioTsOverride && window.__e2e.audioTsOverride >= nowUs
                        ? window.__e2e.audioTsOverride
                        : nowUs;
                      dv.setUint32(0, nextSeq, false);
                      dv.setBigUint64(4, nextTs, false);
                      window.__e2e.audioSeqOverride = nextSeq + 1;
                      window.__e2e.audioTsOverride = nextTs + 32000n;
                    }
                    return origSend(data);
                  };
                  window.__e2e.origAudioSend = origSend;
                  sock.addEventListener("message", (ev) => {
                    if (typeof ev.data === "string") {
                      try {
                        const parsed = JSON.parse(ev.data);
                        window.__e2e.jsonEvents.push({ t: performance.now(), ev: parsed });
                      } catch {}
                    } else if (ev.data instanceof ArrayBuffer) {
                      window.__e2e.binaryFramesRx += 1;
                      if (window.__e2e.firstAudioRxMs === null) {
                        window.__e2e.firstAudioRxMs = performance.now();
                      }
                    }
                  });
                } else if (url.includes("/ws/video/")) {
                  window.__e2e.videoWs = sock;
                }
                sock.addEventListener("close", () => {
                  window.__e2e.wsClosed.push(url);
                });
                return sock;
              };
              window.WebSocket.prototype = OrigWS.prototype;
              window.WebSocket.CONNECTING = OrigWS.CONNECTING;
              window.WebSocket.OPEN = OrigWS.OPEN;
              window.WebSocket.CLOSING = OrigWS.CLOSING;
              window.WebSocket.CLOSED = OrigWS.CLOSED;

              // Spy AudioContext.close
              const origClose = AudioContext.prototype.close;
              AudioContext.prototype.close = function() {
                window.__e2e.audioContextsClosed += 1;
                return origClose.apply(this, arguments);
              };

              // Synthetic MediaDevices with 2 mics + 2 cameras
              const fakeDevices = [
                { deviceId: "mic-1", kind: "audioinput", label: "Built-in Mic", groupId: "g1", toJSON() { return this; } },
                { deviceId: "mic-2", kind: "audioinput", label: "USB Headset Mic", groupId: "g2", toJSON() { return this; } },
                { deviceId: "cam-1", kind: "videoinput", label: "FaceTime HD Camera", groupId: "g3", toJSON() { return this; } },
                { deviceId: "cam-2", kind: "videoinput", label: "External 4K Camera", groupId: "g4", toJSON() { return this; } },
              ];

              function makeAudioTrack(deviceId) {
                const ctx = new AudioContext({ sampleRate: 16000 });
                const dest = ctx.createMediaStreamDestination();
                const track = dest.stream.getAudioTracks()[0];
                const origStop = track.stop.bind(track);
                track.stop = () => {
                  window.__e2e.tracksStopped += 1;
                  ctx.close().catch(() => {});
                  return origStop();
                };
                track.getSettings = () => ({ deviceId, sampleRate: 16000, channelCount: 1 });
                window.__e2e.tracksCreated.push({ kind: "audio", deviceId, track });
                return track;
              }

              function makeVideoTrack(deviceId) {
                const canvas = document.createElement("canvas");
                canvas.width = 640;
                canvas.height = 480;
                const c2d = canvas.getContext("2d");
                const draw = () => {
                  c2d.fillStyle = window.__e2e.sceneBg;
                  c2d.fillRect(0, 0, 640, 480);
                  c2d.fillStyle = "#ffffff";
                  c2d.font = "bold 48px sans-serif";
                  c2d.fillText(window.__e2e.sceneLabel, 120, 240);
                };
                draw();
                const timer = setInterval(draw, 250);
                const stream = canvas.captureStream(4);
                const track = stream.getVideoTracks()[0];
                const origStop = track.stop.bind(track);
                track.stop = () => {
                  clearInterval(timer);
                  window.__e2e.tracksStopped += 1;
                  return origStop();
                };
                track.getSettings = () => ({ deviceId, width: 640, height: 480 });
                window.__e2e.tracksCreated.push({ kind: "video", deviceId, track });
                return track;
              }

              navigator.mediaDevices.enumerateDevices = async () => fakeDevices;
              navigator.mediaDevices.getUserMedia = async (constraints) => {
                const tracks = [];
                if (constraints?.audio) {
                  const devId = typeof constraints.audio === "object" && constraints.audio.deviceId?.exact
                    ? constraints.audio.deviceId.exact
                    : "mic-1";
                  tracks.push(makeAudioTrack(devId));
                }
                if (constraints?.video) {
                  const devId = typeof constraints.video === "object" && constraints.video.deviceId?.exact
                    ? constraints.video.deviceId.exact
                    : "cam-1";
                  tracks.push(makeVideoTrack(devId));
                }
                return new MediaStream(tracks);
              };

              window.__e2e.sendSpeechChunks = async (chunks) => {
                const sock = window.__e2e.audioWs;
                if (!sock || sock.readyState !== 1) throw new Error("audioWs not open");
                window.__e2e.injectingSpeech = true;
                window.__e2e.firstAudioRxMs = null;
                let seq = window.__e2e.audioSeqOverride || 0;
                const baseNowUs = BigInt(Math.round(performance.now() * 1000));
                let tsUs = window.__e2e.audioTsOverride && window.__e2e.audioTsOverride > baseNowUs
                  ? window.__e2e.audioTsOverride
                  : baseNowUs;
                const tSendStart = performance.now();
                try {
                  for (const samples of chunks) {
                    const buf = new ArrayBuffer(1040);
                    const dv = new DataView(buf);
                    dv.setUint32(0, seq++, false);
                    dv.setBigUint64(4, tsUs, false);
                    dv.setUint32(12, 1024, false);
                    const pcmView = new Int16Array(buf, 16, 512);
                    pcmView.set(samples);
                    window.__e2e.origAudioSend(buf);
                    tsUs += 32000n;
                    await new Promise((r) => setTimeout(r, 12));
                  }
                  window.__e2e.audioSeqOverride = seq;
                  window.__e2e.audioTsOverride = tsUs;
                } finally {
                  window.__e2e.injectingSpeech = false;
                }
                return tSendStart;
              };
            })();
            """
            msg_id[0] += 1
            await _cdp_call(
                ws,
                msg_id[0],
                "Page.addScriptToEvaluateOnNewDocument",
                {"source": init_script},
            )
            msg_id[0] += 1
            await _cdp_call(ws, msg_id[0], "Page.navigate", {"url": "http://127.0.0.1:5173"})
            await asyncio.sleep(1.5)

            # 1-3: Start voice session (mic + camera enabled by default)
            await _cdp_eval(
                ws,
                msg_id,
                """
                (() => {
                  const btn = Array.from(document.querySelectorAll('button')).find(b => b.textContent.includes('Start Voice Session'));
                  if (!btn) throw new Error('Start Session button not found');
                  btn.click();
                  return true;
                })()
                """,
                await_promise=False,
            )
            await asyncio.sleep(1.5)

            session_state = await _cdp_eval(
                ws,
                msg_id,
                """
                (() => ({
                  wsOpenedCount: window.__e2e.wsOpened.length,
                  audioOpen: window.__e2e.audioWs?.readyState === 1,
                  videoOpen: window.__e2e.videoWs?.readyState === 1,
                  tracksCreated: window.__e2e.tracksCreated.map(t => ({ kind: t.kind, deviceId: t.deviceId })),
                  bodyText: document.body.innerText.slice(0, 400),
                }))()
                """,
                await_promise=False,
            )
            results["steps"]["1_to_3_start_mic_camera"] = session_state

            # 4-5: Ask a normal question and receive streamed audio
            t_q1_start = await _cdp_eval(
                ws, msg_id, f"window.__e2e.sendSpeechChunks({json.dumps(speech_q1)})"
            )
            # Wait for tts_completed or up to 10s
            q1_res = await _cdp_eval(
                ws,
                msg_id,
                """
                new Promise((resolve) => {
                  const deadline = performance.now() + 12000;
                  const tick = () => {
                    const done = window.__e2e.jsonEvents.find(x => x.ev.type === 'tts_completed' || x.ev.type === 'inference_error');
                    if (done || performance.now() > deadline) {
                      const rx = window.__e2e.firstAudioRxMs;
                      const firstSched = window.__e2e.jsonEvents.find(x => x.ev.type === 'tts_started')?.t ?? null;
                      resolve({
                        doneEvent: done?.ev ?? null,
                        binaryFramesRx: window.__e2e.binaryFramesRx,
                        firstAudioRxMs: rx,
                        firstTtsStartedMs: firstSched,
                        transcriptCount: window.__e2e.jsonEvents.filter(x => x.ev.type === 'vlm_completed').length,
                        recentEvents: window.__e2e.jsonEvents.slice(-8).map(x => x.ev.type),
                      });
                      return;
                    }
                    setTimeout(tick, 100);
                  };
                  tick();
                })
                """,
            )
            results["steps"]["4_to_5_normal_question_streamed_audio"] = {
                "send_start_ms": t_q1_start,
                **q1_res,
            }

            # 6-8: Ask camera question, change scene, check visual freshness
            await _cdp_eval(
                ws,
                msg_id,
                """
                (() => {
                  window.__e2e.sceneLabel = "RED CIRCLE";
                  window.__e2e.sceneBg = "#dc2626";
                  return true;
                })()
                """,
                await_promise=False,
            )
            await asyncio.sleep(2.5)
            prev_ev_len = await _cdp_eval(ws, msg_id, "window.__e2e.jsonEvents.length", await_promise=False)
            await _cdp_eval(ws, msg_id, f"window.__e2e.sendSpeechChunks({json.dumps(speech_q2)})")
            q2_res = await _cdp_eval(
                ws,
                msg_id,
                f"""
                new Promise((resolve) => {{
                  const deadline = performance.now() + 12000;
                  const tick = () => {{
                    const slice = window.__e2e.jsonEvents.slice({prev_ev_len});
                    const started = slice.find(x => x.ev.type === 'inference_started')?.ev ?? null;
                    const done = slice.find(x => x.ev.type === 'tts_completed' || x.ev.type === 'inference_error')?.ev ?? null;
                    if (done || performance.now() > deadline) {{
                      resolve({{ started, done }});
                      return;
                    }}
                    setTimeout(tick, 100);
                  }};
                  tick();
                }})
                """,
            )
            results["steps"]["6_to_8_camera_question_and_scene_change"] = q2_res

            # 9-10: Interrupt spoken output and ask follow-up
            prev_ev_len = await _cdp_eval(ws, msg_id, "window.__e2e.jsonEvents.length", await_promise=False)
            await _cdp_eval(ws, msg_id, f"window.__e2e.sendSpeechChunks({json.dumps(speech_q3)})")
            # Send interrupt / cancel_response as soon as binary audio starts arriving or after 400ms
            interrupt_res = await _cdp_eval(
                ws,
                msg_id,
                f"""
                new Promise((resolve) => {{
                  const t0 = performance.now();
                  const waitAudio = () => {{
                    const slice = window.__e2e.jsonEvents.slice({prev_ev_len});
                    if (slice.some(x => x.ev.type === 'tts_started') || performance.now() - t0 > 3000) {{
                      window.__e2e.audioWs.send(JSON.stringify({{ type: 'cancel_response', reason: 'e2e_barge_in' }}));
                      setTimeout(() => {{
                        const post = window.__e2e.jsonEvents.slice({prev_ev_len});
                        resolve({{
                          cancelledEvent: post.find(x => x.ev.type === 'inference_cancelled')?.ev ?? null,
                          stopPlaybackEvent: post.find(x => x.ev.type === 'stop_playback')?.ev ?? null,
                        }});
                      }}, 300);
                      return;
                    }}
                    setTimeout(waitAudio, 30);
                  }};
                  waitAudio();
                }})
                """,
            )
            prev_ev_len = await _cdp_eval(ws, msg_id, "window.__e2e.jsonEvents.length", await_promise=False)
            await _cdp_eval(ws, msg_id, f"window.__e2e.sendSpeechChunks({json.dumps(speech_q4)})")
            followup_res = await _cdp_eval(
                ws,
                msg_id,
                f"""
                new Promise((resolve) => {{
                  const deadline = performance.now() + 12000;
                  const tick = () => {{
                    const slice = window.__e2e.jsonEvents.slice({prev_ev_len});
                    const done = slice.find(x => x.ev.type === 'tts_completed' || x.ev.type === 'inference_error')?.ev ?? null;
                    if (done || performance.now() > deadline) {{
                      resolve({{ done }});
                      return;
                    }}
                    setTimeout(tick, 100);
                  }};
                  tick();
                }})
                """,
            )
            results["steps"]["9_to_10_interrupt_and_followup"] = {
                "interrupt": interrupt_res,
                "followup": followup_res,
            }

            # 11-12: Open Settings and switch mic + camera mid-session
            switch_res = await _cdp_eval(
                ws,
                msg_id,
                """
                (async () => {
                  const settingsBtn = document.querySelector('button[aria-label*="Settings"], button[title*="Settings"], button:has(svg)');
                  const allBtns = Array.from(document.querySelectorAll('button'));
                  const gear = allBtns.find(b => (b.getAttribute('aria-label') || '').toLowerCase().includes('setting') || b.textContent.toLowerCase().includes('setting'));
                  gear?.click();
                  await new Promise(r => setTimeout(r, 150));
                  const selects = Array.from(document.querySelectorAll('select'));
                  if (selects.length >= 2) {
                    const fireChange = (sel, val) => {
                      const setter = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set;
                      setter.call(sel, val);
                      sel.dispatchEvent(new Event('change', { bubbles: true }));
                    };
                    fireChange(selects[0], 'mic-2');
                    await new Promise(r => setTimeout(r, 200));
                    fireChange(selects[1], 'cam-2');
                    await new Promise(r => setTimeout(r, 200));
                  }
                  const closeBtn = Array.from(document.querySelectorAll('button')).find(b => b.textContent.includes('Close') || (b.getAttribute('aria-label') || '').toLowerCase().includes('close'));
                  closeBtn?.click();
                  return {
                    selectCount: selects.length,
                    tracksCreated: window.__e2e.tracksCreated.map(t => ({ kind: t.kind, deviceId: t.deviceId })),
                    tracksStopped: window.__e2e.tracksStopped,
                  };
                })()
                """,
            )
            results["steps"]["11_to_12_hot_swap_mic_and_camera"] = switch_res

            # 13: Simulate device ended event -> notice appears
            ended_res = await _cdp_eval(
                ws,
                msg_id,
                """
                (async () => {
                  const lastCam = [...window.__e2e.tracksCreated].reverse().find(t => t.kind === 'video');
                  lastCam?.track.dispatchEvent(new Event('ended'));
                  await new Promise(r => setTimeout(r, 150));
                  return {
                    hasNotice: document.body.innerText.includes('Camera disconnected') || document.body.innerText.includes('disconnected'),
                  };
                })()
                """,
            )
            results["steps"]["13_device_disconnect_notice"] = ended_res

            # 14: WS disconnect & reconnect button
            ws_reconn_res = await _cdp_eval(
                ws,
                msg_id,
                """
                (async () => {
                  window.__e2e.audioWs?.close();
                  await new Promise(r => setTimeout(r, 250));
                  const hasReconnect = Array.from(document.querySelectorAll('button')).some(b => b.textContent.includes('Reconnect'));
                  const recBtn = Array.from(document.querySelectorAll('button')).find(b => b.textContent.includes('Reconnect'));
                  recBtn?.click();
                  await new Promise(r => setTimeout(r, 1000));
                  return {
                    hadReconnectButton: hasReconnect,
                    audioOpenAfterReconnect: window.__e2e.audioWs?.readyState === 1,
                    wsOpenedCount: window.__e2e.wsOpened.length,
                  };
                })()
                """,
            )
            results["steps"]["14_ws_disconnect_and_reconnect"] = ws_reconn_res

            # 15: End session and verify cleanup
            end_res = await _cdp_eval(
                ws,
                msg_id,
                """
                (async () => {
                  const stopBtn = Array.from(document.querySelectorAll('button')).find(b => b.textContent.includes('Stop Session'));
                  stopBtn?.click();
                  await new Promise(r => setTimeout(r, 500));
                  return {
                    tracksStopped: window.__e2e.tracksStopped,
                    tracksCreatedCount: window.__e2e.tracksCreated.length,
                    audioContextsClosed: window.__e2e.audioContextsClosed,
                  };
                })()
                """,
            )
            results["steps"]["15_end_session_cleanup"] = end_res

        # Verify backend /metrics has 0 active sessions
        metrics_after = _http_get_json("http://127.0.0.1:8000/metrics")
        results["backend_metrics_after_end"] = metrics_after
    finally:
        try:
            _http_get_json(f"http://127.0.0.1:9222/json/close/{target_id}")
        except Exception:
            pass

    out_path = ROOT / "reports" / "phase4_7_chrome_e2e.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
