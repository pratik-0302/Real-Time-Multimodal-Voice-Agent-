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
