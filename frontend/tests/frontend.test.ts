import test from "node:test";
import assert from "node:assert/strict";
import {
  AUDIO_HEADER_BYTES,
  AUDIO_PACKET_BYTES,
  createAudioPacket,
} from "../src/audio/audioPacket.ts";
import { PcmResamplerChunker } from "../src/audio/resamplerChunker.ts";
import { PlaybackStateController } from "../src/playback/playbackState.ts";
import {
  AUDIO_FRAME_HEADER_SIZE,
  StreamingAudioPlayer,
  parseBinaryAudioFrame,
} from "../src/playback/streamingAudioPlayer.ts";
import {
  classifyStartupError,
  safeCleanupResources,
} from "../src/sessionLifecycle.ts";
import {
  createVideoPacket,
  VIDEO_HEADER_BYTES,
} from "../src/video/frameEncoder.ts";

test("16 kHz: 4x128 blocks produce one 512-sample chunk with 32 ms frame step", () => {
  const chunker = new PcmResamplerChunker();
  const block = new Float32Array(128).fill(0.25);

  const chunks = [];
  for (let b = 0; b < 8; b++) {
    chunks.push(...chunker.processBlock(block, b * 128, 16000));
  }

  assert.equal(chunks.length, 2);
  assert.equal(new Int16Array(chunks[0].pcmBuffer).length, 512);
  assert.equal(chunks[0].startFrame, 0);
  assert.equal(chunks[1].startFrame, 512);
  const deltaUs = ((chunks[1].startFrame - chunks[0].startFrame) / 16000) * 1_000_000;
  assert.equal(deltaUs, 32000);
});

for (const rate of [16000, 44100, 48000]) {
  test(`${rate} Hz resampling preserves continuity, chunk size, and monotonic timestamps`, () => {
    const chunker = new PcmResamplerChunker();
    const totalInputSamples = rate; // 1.0 second
    const blockSize = 128;
    const chunks = [];

    let frameOffset = 0;
    while (frameOffset < totalInputSamples) {
      const len = Math.min(blockSize, totalInputSamples - frameOffset);
      const block = new Float32Array(len);
      for (let i = 0; i < len; i++) {
        // Smooth linear ramp to verify no boundary discontinuity.
        block[i] = ((frameOffset + i) / totalInputSamples) * 0.5;
      }
      chunks.push(...chunker.processBlock(block, frameOffset, rate));
      frameOffset += len;
    }

    // 1 second @ 16 kHz = 16000 samples -> floor(16000 / 512) = 31 chunks (15872 samples)
    assert.ok(chunks.length >= 30 && chunks.length <= 31);
    for (let i = 0; i < chunks.length; i++) {
      const pcm = new Int16Array(chunks[i].pcmBuffer);
      assert.equal(pcm.length, 512);
      if (i > 0) {
        assert.ok(chunks[i].startFrame > chunks[i - 1].startFrame);
        const deltaMs =
          ((chunks[i].startFrame - chunks[i - 1].startFrame) / rate) * 1000;
        assert.ok(Math.abs(deltaMs - 32) < 0.25, `Expected ~32 ms, got ${deltaMs}`);
      }
      // Verify ramp monotonicity across chunk and block boundaries.
      for (let j = 1; j < pcm.length; j++) {
        assert.ok(pcm[j] >= pcm[j - 1]);
      }
    }
  });
}

test("createAudioPacket encodes big-endian header and little-endian PCM16 payload", () => {
  const pcm = new Int16Array(512);
  pcm[0] = -1234;
  pcm[511] = 2345;
  const buf = createAudioPacket(42, 987654321n, pcm);
  assert.equal(buf.byteLength, AUDIO_PACKET_BYTES);

  const view = new DataView(buf);
  assert.equal(view.getUint32(0, false), 42);
  assert.equal(view.getBigUint64(4, false), 987654321n);
  assert.equal(view.getUint32(12, false), 1024);
  assert.equal(view.getInt16(AUDIO_HEADER_BYTES, true), -1234);
  assert.equal(view.getInt16(AUDIO_HEADER_BYTES + 511 * 2, true), 2345);
});

test("createVideoPacket encodes 22-byte big-endian header", () => {
  const payload = new Uint8Array([0xff, 0xd8, 0xff, 0xe0]).buffer;
  const buf = createVideoPacket({
    sequence: 9,
    timestampUs: 123456n,
    width: 640,
    height: 480,
    format: "image/webp",
    payload,
  });

  const view = new DataView(buf);
  assert.equal(buf.byteLength, VIDEO_HEADER_BYTES + 4);
  assert.equal(view.getUint32(0, false), 9);
  assert.equal(view.getBigUint64(4, false), 123456n);
  assert.equal(view.getUint16(12, false), 640);
  assert.equal(view.getUint16(14, false), 480);
  assert.equal(view.getUint8(16), 2);
  assert.equal(view.getUint8(17), 0);
  assert.equal(view.getUint32(18, false), 4);
});

test("PlaybackStateController stops only the targeted turn and rejects cancelled turns", () => {
  const stopped: string[] = [];
  const makeFakeSource = (id: string) =>
    ({
      stop: () => stopped.push(id),
      disconnect: () => {},
      onended: null,
    }) as unknown as AudioBufferSourceNode;

  const ctrl = new PlaybackStateController();
  assert.equal(ctrl.markStarted("turn_001"), true);
  assert.equal(ctrl.registerSource("turn_001", makeFakeSource("s1")), true);
  assert.equal(ctrl.registerSource("turn_002", makeFakeSource("s2")), true);

  ctrl.stopAndFlush("turn_001");
  assert.deepEqual(stopped, ["s1"]);
  assert.equal(ctrl.isTurnValid("turn_001"), false);
  assert.equal(ctrl.isTurnValid("turn_002"), true);
  assert.equal(ctrl.registerSource("turn_001", makeFakeSource("s1_late")), false);
  assert.equal(ctrl.markStarted("turn_001"), false);
});

test("safeCleanupResources runs all cleanup hooks even when one throws", async () => {
  const ran: string[] = [];
  const errors = await safeCleanupResources({
    stopAudioCapture: async () => {
      ran.push("audioCap");
      throw new Error("mic close failed");
    },
    stopVideoCapture: () => ran.push("videoCap"),
    closeAudioSocket: () => ran.push("audioWs"),
    closeVideoSocket: () => ran.push("videoWs"),
    deleteSession: async () => {
      ran.push("deleteSession");
    },
  });

  assert.deepEqual(ran, [
    "audioCap",
    "videoCap",
    "audioWs",
    "videoWs",
    "deleteSession",
  ]);
  assert.equal(errors.length, 1);
  assert.match(errors[0], /audioCapture: mic close failed/);
});

test("classifyStartupError formats permission and device errors cleanly", () => {
  const denied = new DOMException("User denied mic", "NotAllowedError");
  assert.match(classifyStartupError(denied), /Permission denied/);

  const missing = new DOMException("No camera", "NotFoundError");
  assert.match(classifyStartupError(missing), /Media device not found/);
});

function buildBinaryAudioPacket(opts: {
  magic?: string;
  version?: number;
  isFinal?: boolean;
  turnSeq?: number;
  requestUuidByte?: number;
  chunkSeq?: number;
  sampleRate?: number;
  channels?: number;
  encodingCode?: number;
  payloadLenField?: number;
  payloadBytes?: Uint8Array;
}): ArrayBuffer {
  const payload = opts.payloadBytes ?? new Uint8Array([0x10, 0x00, 0x20, 0x00]);
  const buf = new ArrayBuffer(AUDIO_FRAME_HEADER_SIZE + payload.byteLength);
  const view = new DataView(buf);
  const out = new Uint8Array(buf);
  const magic = opts.magic ?? "VA";
  out[0] = magic.charCodeAt(0);
  out[1] = magic.charCodeAt(1);
  view.setUint8(2, opts.version ?? 1);
  view.setUint8(3, opts.isFinal ? 1 : 0);
  view.setUint32(4, opts.turnSeq ?? 1, false);
  out.fill(opts.requestUuidByte ?? 0xaa, 8, 24);
  view.setUint32(24, opts.chunkSeq ?? 0, false);
  view.setBigUint64(28, 123456n, false);
  view.setUint32(36, opts.sampleRate ?? 24000, false);
  view.setUint8(40, opts.channels ?? 1);
  view.setUint8(41, opts.encodingCode ?? 1);
  view.setUint32(42, opts.payloadLenField ?? payload.byteLength, false);
  out.set(payload, AUDIO_FRAME_HEADER_SIZE);
  return buf;
}

test("parseBinaryAudioFrame validates 46-byte headers and rejects malformed frames", () => {
  const valid = buildBinaryAudioPacket({ turnSeq: 2, chunkSeq: 0 });
  const parsed = parseBinaryAudioFrame(valid);
  assert.equal(parsed.turnSeq, 2);
  assert.equal(parsed.chunkSeq, 0);
  assert.equal(parsed.sampleRate, 24000);
  assert.equal(parsed.encoding, "pcm_s16le");
  assert.equal(parsed.isFinal, false);

  assert.throws(() => parseBinaryAudioFrame(new ArrayBuffer(10)), /too short/);
  assert.throws(() => parseBinaryAudioFrame(buildBinaryAudioPacket({ magic: "XX" })), /magic/);
  assert.throws(() => parseBinaryAudioFrame(buildBinaryAudioPacket({ version: 2 })), /version/);
  assert.throws(
    () => parseBinaryAudioFrame(buildBinaryAudioPacket({ payloadLenField: 99 })),
    /payload_len mismatch/
  );
  assert.throws(
    () =>
      parseBinaryAudioFrame(
        buildBinaryAudioPacket({ payloadBytes: new Uint8Array([1, 2, 3]) })
      ),
    /aligned/
  );
});

test("StreamingAudioPlayer enforces chunk sequence, stale turn rejection, final marker, and timings", () => {
  const ctrl = new PlaybackStateController();
  const player = new StreamingAudioPlayer(ctrl);
  const reqId = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    .replace(/^(.{8})(.{4})(.{4})(.{4})(.{12})$/, "$1-$2-$3-$4-$5");

  player.startTurn("turn_001", 1, reqId);

  // Chunk 0 accepted
  const res0 = player.handleBinaryFrame(buildBinaryAudioPacket({ turnSeq: 1, chunkSeq: 0 }));
  assert.equal(res0.accepted, true);
  assert.ok(player.currentLatencyMetrics?.firstAudioReceivedMs !== null);
  assert.ok(player.currentLatencyMetrics?.firstAudioScheduledMs !== null);
  assert.ok(player.currentLatencyMetrics?.estimatedFirstAudibleMs !== null);

  // Missing chunk 1 (jumping to 2) rejected
  const resGap = player.handleBinaryFrame(buildBinaryAudioPacket({ turnSeq: 1, chunkSeq: 2 }));
  assert.equal(resGap.accepted, false);
  assert.match(resGap.reason ?? "", /chunk_seq_mismatch/);

  // Stale turn rejected
  const resStale = player.handleBinaryFrame(buildBinaryAudioPacket({ turnSeq: 9, chunkSeq: 0 }));
  assert.equal(resStale.accepted, false);
  assert.equal(resStale.reason, "stale_or_cancelled_turn");

  // Final marker at chunkSeq=1 accepted and marks turn ended
  const resFinal = player.handleBinaryFrame(
    buildBinaryAudioPacket({
      turnSeq: 1,
      chunkSeq: 1,
      isFinal: true,
      payloadBytes: new Uint8Array(0),
    })
  );
  assert.equal(resFinal.accepted, true);
  assert.equal(ctrl.isPlaying, false);

  // Cancellation blocks subsequent audio for cancelled turn
  player.startTurn("turn_002", 2, reqId);
  player.cancelTurn("turn_002");
  const resAfterCancel = player.handleBinaryFrame(
    buildBinaryAudioPacket({ turnSeq: 2, chunkSeq: 0 })
  );
  assert.equal(resAfterCancel.accepted, false);
});

test("StreamingAudioPlayer defers markEnded until scheduled audio completes and isolates turns", async () => {
  const ctrl = new PlaybackStateController();
  let stoppedCount = 0;
  let fakeNow = 1000;
  let fakeCtxTime = 0;

  const fakeAudioCtx = {
    get currentTime() {
      return fakeCtxTime;
    },
    baseLatency: 0.01,
    destination: {},
    createBuffer(channels: number, length: number, sampleRate: number) {
      return {
        duration: length / sampleRate,
        copyToChannel() {},
      };
    },
    createBufferSource() {
      return {
        buffer: null,
        connect() {},
        start() {},
        stop() {
          stoppedCount += 1;
        },
        disconnect() {},
        onended: null,
      };
    },
    async close() {},
  } as unknown as AudioContext;

  const player = new StreamingAudioPlayer(ctrl, {
    nowMs: () => fakeNow,
    audioContext: fakeAudioCtx,
  });

  const reqId = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    .replace(/^(.{8})(.{4})(.{4})(.{4})(.{12})$/, "$1-$2-$3-$4-$5");

  // 1. Final marker arrives while 60 ms of audio is still scheduled
  //    24000 Hz * 0.06s = 1440 samples = 2880 bytes PCM16
  const payload60ms = new Uint8Array(2880);
  player.startTurn("turn_001", 1, reqId);
  player.handleBinaryFrame(
    buildBinaryAudioPacket({ turnSeq: 1, chunkSeq: 0, sampleRate: 24000, payloadBytes: payload60ms })
  );
  assert.equal(ctrl.isPlaying, true);

  player.handleBinaryFrame(
    buildBinaryAudioPacket({
      turnSeq: 1,
      chunkSeq: 1,
      isFinal: true,
      payloadBytes: new Uint8Array(0),
    })
  );
  // Still playing right after isFinal arrives!
  assert.equal(ctrl.isPlaying, true);

  // After scheduled 60 ms elapses, playback completes normally
  await new Promise((r) => setTimeout(r, 85));
  assert.equal(ctrl.isPlaying, false);

  // 2. Cancellation before scheduled playback completes stops immediately and prevents delayed completion on turn_003
  player.startTurn("turn_002", 2, reqId);
  player.handleBinaryFrame(
    buildBinaryAudioPacket({ turnSeq: 2, chunkSeq: 0, sampleRate: 24000, payloadBytes: payload60ms })
  );
  player.handleBinaryFrame(
    buildBinaryAudioPacket({
      turnSeq: 2,
      chunkSeq: 1,
      isFinal: true,
      payloadBytes: new Uint8Array(0),
    })
  );
  assert.equal(ctrl.isPlaying, true);
  player.cancelTurn("turn_002");
  assert.equal(ctrl.isPlaying, false);
  assert.equal(stoppedCount, 1);

  // Start turn_003 while turn_002's old scheduled window would have elapsed; turn_003 stays playing
  player.startTurn("turn_003", 3, reqId);
  player.handleBinaryFrame(
    buildBinaryAudioPacket({ turnSeq: 3, chunkSeq: 0, sampleRate: 24000, payloadBytes: payload60ms })
  );
  await new Promise((r) => setTimeout(r, 85));
  assert.equal(ctrl.isPlaying, true);
  assert.equal(ctrl.currentTurnId, "turn_003");
  await player.close();
});

test("StreamingAudioPlayer handles empty final marker, already-elapsed audio, multi-chunk schedule, and no-AudioContext fallback", async () => {
  const ctrl = new PlaybackStateController();
  let fakeNow = 1000;
  let fakeCtxTime = 0;

  const fakeAudioCtx = {
    get currentTime() {
      return fakeCtxTime;
    },
    baseLatency: 0.01,
    destination: {},
    createBuffer(channels: number, length: number, sampleRate: number) {
      return {
        duration: length / sampleRate,
        copyToChannel() {},
      };
    },
    createBufferSource() {
      return {
        buffer: null,
        connect() {},
        start() {},
        stop() {},
        disconnect() {},
        onended: null,
      };
    },
    async close() {},
  } as unknown as AudioContext;

  const reqId = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    .replace(/^(.{8})(.{4})(.{4})(.{4})(.{12})$/, "$1-$2-$3-$4-$5");

  // 1. Empty final marker ends immediately
  const player = new StreamingAudioPlayer(ctrl, {
    nowMs: () => fakeNow,
    audioContext: fakeAudioCtx,
  });
  player.startTurn("turn_empty", 1, reqId);
  const emptyRes = player.handleBinaryFrame(
    buildBinaryAudioPacket({ turnSeq: 1, chunkSeq: 0, isFinal: true, payloadBytes: new Uint8Array(0) })
  );
  assert.equal(emptyRes.accepted, true);
  assert.equal(ctrl.isPlaying, false);

  // 2. Final marker after scheduled audio already elapsed ends immediately
  const payload40ms = new Uint8Array(1920); // 24000 Hz * 0.04s * 2B
  player.startTurn("turn_elapsed", 2, reqId);
  player.handleBinaryFrame(
    buildBinaryAudioPacket({ turnSeq: 2, chunkSeq: 0, sampleRate: 24000, payloadBytes: payload40ms })
  );
  assert.equal(ctrl.isPlaying, true);
  fakeCtxTime = 0.05; // > 0.04s scheduled end
  player.handleBinaryFrame(
    buildBinaryAudioPacket({ turnSeq: 2, chunkSeq: 1, isFinal: true, payloadBytes: new Uint8Array(0) })
  );
  assert.equal(ctrl.isPlaying, false);

  // 3. Multiple chunks + AudioContext unavailable fallback
  const fallbackPlayer = new StreamingAudioPlayer(ctrl, {
    nowMs: () => fakeNow,
    audioContext: null,
  });
  fallbackPlayer.startTurn("turn_fallback", 3, reqId);
  fallbackPlayer.handleBinaryFrame(
    buildBinaryAudioPacket({ turnSeq: 3, chunkSeq: 0, sampleRate: 24000, payloadBytes: payload40ms })
  );
  fakeNow += 10;
  fallbackPlayer.handleBinaryFrame(
    buildBinaryAudioPacket({ turnSeq: 3, chunkSeq: 1, sampleRate: 24000, payloadBytes: payload40ms })
  );
  fallbackPlayer.handleBinaryFrame(
    buildBinaryAudioPacket({ turnSeq: 3, chunkSeq: 2, isFinal: true, payloadBytes: new Uint8Array(0) })
  );
  assert.equal(ctrl.isPlaying, true);
  await new Promise((r) => setTimeout(r, 95));
  assert.equal(ctrl.isPlaying, false);
  await fallbackPlayer.close();
  await player.close();
});

test("pcmChunkProcessor.js exists in public/ and parses as valid JS without TS syntax", async () => {
  const fs = await import("node:fs");
  const path = await import("node:path");
  const url = await import("node:url");
  const here = path.dirname(url.fileURLToPath(import.meta.url));
  const workletPath = path.resolve(here, "../public/pcmChunkProcessor.js");
  const src = fs.readFileSync(workletPath, "utf-8");
  assert.match(src, /registerProcessor\("pcm-chunk-processor",\s*PcmChunkProcessor\)/);
  assert.doesNotMatch(src, /import\s+.*resamplerChunker/);
  // Valid JS syntax check via Function constructor (mocking AudioWorkletProcessor global)
  new Function("AudioWorkletProcessor", "registerProcessor", "sampleRate", "currentFrame", src);
});

test("StreamingAudioPlayer.cancelTurn ignores stale turnId without clearing active completion timer", async () => {
  const ctrl = new PlaybackStateController();
  let fakeNow = 2000;
  let fakeCtxTime = 0;

  const fakeAudioCtx = {
    get currentTime() {
      return fakeCtxTime;
    },
    baseLatency: 0.01,
    destination: {},
    createBuffer(channels: number, length: number, sampleRate: number) {
      return { duration: length / sampleRate, copyToChannel() {} };
    },
    createBufferSource() {
      return {
        buffer: null,
        connect() {},
        start() {},
        stop() {},
        disconnect() {},
        onended: null,
      };
    },
    async close() {},
  } as unknown as AudioContext;

  const player = new StreamingAudioPlayer(ctrl, {
    nowMs: () => fakeNow,
    audioContext: fakeAudioCtx,
  });
  const reqId = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa";
  const payload60ms = new Uint8Array(Math.floor(24000 * 0.06) * 2);

  player.startTurn("turn_2", 2, reqId);
  player.handleBinaryFrame(
    buildBinaryAudioPacket({ turnSeq: 2, chunkSeq: 0, sampleRate: 24000, payloadBytes: payload60ms })
  );
  player.handleBinaryFrame(
    buildBinaryAudioPacket({ turnSeq: 2, chunkSeq: 1, isFinal: true, payloadBytes: new Uint8Array(0) })
  );
  assert.equal(ctrl.isPlaying, true);

  // Late cancellation for an older turn must NOT cancel turn_2's scheduled completion
  player.cancelTurn("turn_1");
  assert.equal(ctrl.isPlaying, true);

  await new Promise((r) => setTimeout(r, 95));
  assert.equal(ctrl.isPlaying, false);
  await player.close();
});
