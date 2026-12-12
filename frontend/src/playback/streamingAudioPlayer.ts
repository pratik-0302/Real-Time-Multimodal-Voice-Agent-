/**
 * Browser-side 46-byte binary TTS frame parser and Web Audio API streaming player.
 */

import { PlaybackStateController } from "./playbackState.ts";

export const AUDIO_FRAME_HEADER_SIZE = 46;
export const AUDIO_FRAME_VERSION = 1;
export const MAX_TTS_BINARY_PAYLOAD_BYTES = 256 * 1024;
export const SUPPORTED_SAMPLE_RATES = new Set([16000, 22050, 24000, 44100, 48000]);
export const SUPPORTED_CHANNELS = new Set([1, 2]);

export type AudioEncoding = "pcm_s16le" | "pcm_f32le";

export interface ParsedBinaryAudioFrame {
  version: number;
  isFinal: boolean;
  turnSeq: number;
  requestId: string;
  chunkSeq: number;
  timestampUs: bigint;
  sampleRate: number;
  channels: number;
  encoding: AudioEncoding;
  payload: Uint8Array;
}

export interface BrowserTurnLatencyMetrics {
  turnId: string;
  requestId: string;
  lastVoicedSampleMs: number | null;
  firstAudioReceivedMs: number | null;
  firstAudioScheduledMs: number | null;
  estimatedFirstAudibleMs: number | null;
  ttfabRecvMs: number | null;
  ttfapEstMs: number | null;
  cancellationLatencyMs: number | null;
  outputLatencySource: "outputLatency" | "baseLatency" | "none";
}

function formatUuid(bytes: Uint8Array): string {
  const hex: string[] = [];
  for (let i = 0; i < 16; i += 1) {
    hex.push(bytes[i].toString(16).padStart(2, "0"));
  }
  return (
    `${hex.slice(0, 4).join("")}-` +
    `${hex.slice(4, 6).join("")}-` +
    `${hex.slice(6, 8).join("")}-` +
    `${hex.slice(8, 10).join("")}-` +
    `${hex.slice(10, 16).join("")}`
  );
}

export function parseBinaryAudioFrame(buffer: ArrayBuffer): ParsedBinaryAudioFrame {
  if (buffer.byteLength < AUDIO_FRAME_HEADER_SIZE) {
    throw new Error(
      `Binary audio frame too short: ${buffer.byteLength} bytes (expected >= ${AUDIO_FRAME_HEADER_SIZE})`
    );
  }
  const view = new DataView(buffer);
  const bytes = new Uint8Array(buffer);

  if (bytes[0] !== 0x56 || bytes[1] !== 0x41) {
    throw new Error(`Invalid binary audio magic: ${bytes[0]},${bytes[1]}`);
  }
  const version = view.getUint8(2);
  if (version !== AUDIO_FRAME_VERSION) {
    throw new Error(`Unsupported binary audio protocol version: ${version}`);
  }
  const flags = view.getUint8(3);
  const isFinal = (flags & 0x01) !== 0;
  const turnSeq = view.getUint32(4, false);
  const requestId = formatUuid(bytes.subarray(8, 24));
  const chunkSeq = view.getUint32(24, false);
  const timestampUs = view.getBigUint64(28, false);
  const sampleRate = view.getUint32(36, false);
  const channels = view.getUint8(40);
  const encodingCode = view.getUint8(41);
  const payloadLen = view.getUint32(42, false);

  const encoding: AudioEncoding | null =
    encodingCode === 1 ? "pcm_s16le" : encodingCode === 2 ? "pcm_f32le" : null;
  if (!encoding) {
    throw new Error(`Unsupported binary audio encoding code: ${encodingCode}`);
  }
  if (!SUPPORTED_SAMPLE_RATES.has(sampleRate)) {
    throw new Error(`Unsupported TTS sample rate: ${sampleRate}`);
  }
  if (!SUPPORTED_CHANNELS.has(channels)) {
    throw new Error(`Unsupported TTS channel count: ${channels}`);
  }

  const actualPayloadLen = buffer.byteLength - AUDIO_FRAME_HEADER_SIZE;
  if (payloadLen !== actualPayloadLen) {
    throw new Error(
      `Binary audio payload_len mismatch: header=${payloadLen}, actual=${actualPayloadLen}`
    );
  }
  if (isFinal) {
    if (payloadLen !== 0) {
      throw new Error(`Final audio marker must have payload_len=0 (got ${payloadLen})`);
    }
  } else {
    if (payloadLen === 0) {
      throw new Error("Non-final audio frame must have non-empty payload");
    }
    if (payloadLen > MAX_TTS_BINARY_PAYLOAD_BYTES) {
      throw new Error(`Audio payload (${payloadLen}) exceeds max (${MAX_TTS_BINARY_PAYLOAD_BYTES})`);
    }
    const bytesPerSample = encoding === "pcm_s16le" ? 2 : 4;
    const align = bytesPerSample * channels;
    if (payloadLen % align !== 0) {
      throw new Error(
        `Audio payload (${payloadLen}) is not aligned to ${align}-byte ${encoding} frames`
      );
    }
  }

  return {
    version,
    isFinal,
    turnSeq,
    requestId,
    chunkSeq,
    timestampUs,
    sampleRate,
    channels,
    encoding,
    payload: bytes.subarray(AUDIO_FRAME_HEADER_SIZE),
  };
}

export function decodePcmToChannelArrays(
  payload: Uint8Array,
  channels: number,
  encoding: AudioEncoding
): Float32Array<ArrayBuffer>[] {
  const bytesPerSample = encoding === "pcm_s16le" ? 2 : 4;
  const frameCount = payload.byteLength / (bytesPerSample * channels);
  const out = Array.from(
    { length: channels },
    () => new Float32Array(new ArrayBuffer(frameCount * 4))
  );
  const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);

  if (encoding === "pcm_s16le") {
    for (let i = 0; i < frameCount; i += 1) {
      for (let ch = 0; ch < channels; ch += 1) {
        const offset = (i * channels + ch) * 2;
        out[ch][i] = view.getInt16(offset, true) / 32768.0;
      }
    }
  } else {
    for (let i = 0; i < frameCount; i += 1) {
      for (let ch = 0; ch < channels; ch += 1) {
        const offset = (i * channels + ch) * 4;
        out[ch][i] = view.getFloat32(offset, true);
      }
    }
  }
  return out;
}

export interface StreamingAudioPlayerOptions {
  nowMs?: () => number;
  audioContext?: AudioContext | null;
  onPlaybackStarted?: (turnId: string) => void;
  onPlaybackEnded?: (turnId: string) => void;
}

export class StreamingAudioPlayer {
  private readonly playback: PlaybackStateController;
  private readonly nowMs: () => number;
  private onPlaybackStarted?: (turnId: string) => void;
  private onPlaybackEnded?: (turnId: string) => void;
  private startedEmittedForTurn: string | null = null;
  private endedEmittedForTurn: string | null = null;
  private audioCtx: AudioContext | null = null;
  private activeTurnId: string | null = null;
  private activeTurnSeq: number | null = null;
  private activeRequestId: string | null = null;
  private expectedChunkSeq = 0;
  private finalReceived = false;
  private nextPlayTime = 0;
  private scheduledEndPerfMs = 0;
  private turnGeneration = 0;
  private completionTimer: ReturnType<typeof setTimeout> | null = null;
  private lastVoicedSampleMs: number | null = null;
  private latency: BrowserTurnLatencyMetrics | null = null;

  constructor(playback: PlaybackStateController, options: StreamingAudioPlayerOptions = {}) {
    this.playback = playback;
    this.nowMs = options.nowMs ?? (() => performance.now());
    this.onPlaybackStarted = options.onPlaybackStarted;
    this.onPlaybackEnded = options.onPlaybackEnded;
    if (options.audioContext !== undefined) {
      this.audioCtx = options.audioContext;
    }
  }

  setLifecycleCallbacks(callbacks: {
    onPlaybackStarted?: (turnId: string) => void;
    onPlaybackEnded?: (turnId: string) => void;
  }): void {
    this.onPlaybackStarted = callbacks.onPlaybackStarted;
    this.onPlaybackEnded = callbacks.onPlaybackEnded;
  }

  get currentLatencyMetrics(): BrowserTurnLatencyMetrics | null {
    return this.latency ? { ...this.latency } : null;
  }

  private clearCompletionTimer(): void {
    if (this.completionTimer !== null) {
      clearTimeout(this.completionTimer);
      this.completionTimer = null;
    }
  }

  private finalizePlayback(turnId: string, generation: number): void {
    if (generation !== this.turnGeneration || this.activeTurnId !== turnId) {
      return;
    }
    this.clearCompletionTimer();
    this.playback.markEnded(turnId);
    if (this.endedEmittedForTurn !== turnId) {
      this.endedEmittedForTurn = turnId;
      this.onPlaybackEnded?.(turnId);
    }
  }

  recordLastVoicedSample(ms: number): void {
    this.lastVoicedSampleMs = ms;
    if (this.latency && this.latency.lastVoicedSampleMs === null) {
      this.latency.lastVoicedSampleMs = ms;
    }
  }

  startTurn(turnId: string, turnSeq: number, requestId: string): void {
    if (this.activeTurnId !== null && this.activeTurnId !== turnId) {
      this.playback.stopAndFlush(this.activeTurnId);
    }
    this.clearCompletionTimer();
    this.turnGeneration += 1;
    this.activeTurnId = turnId;
    this.activeTurnSeq = turnSeq;
    this.activeRequestId = requestId;
    this.expectedChunkSeq = 0;
    this.finalReceived = false;
    this.nextPlayTime = this.audioCtx ? this.audioCtx.currentTime : 0;
    this.scheduledEndPerfMs = this.nowMs();
    this.latency = {
      turnId,
      requestId,
      lastVoicedSampleMs: this.lastVoicedSampleMs,
      firstAudioReceivedMs: null,
      firstAudioScheduledMs: null,
      estimatedFirstAudibleMs: null,
      ttfabRecvMs: null,
      ttfapEstMs: null,
      cancellationLatencyMs: null,
      outputLatencySource: "none",
    };
  }

  async ensureAudioContext(): Promise<AudioContext | null> {
    if (typeof AudioContext === "undefined") {
      return null;
    }
    if (!this.audioCtx) {
      this.audioCtx = new AudioContext();
    }
    if (this.audioCtx.state === "suspended") {
      await this.audioCtx.resume();
    }
    return this.audioCtx;
  }

  handleBinaryFrame(buffer: ArrayBuffer): { accepted: boolean; reason?: string } {
    const frame = parseBinaryAudioFrame(buffer);
    if (
      this.activeTurnId === null ||
      this.activeTurnSeq !== frame.turnSeq ||
      this.activeRequestId !== frame.requestId ||
      !this.playback.isTurnValid(this.activeTurnId)
    ) {
      return { accepted: false, reason: "stale_or_cancelled_turn" };
    }
    if (this.finalReceived) {
      return { accepted: false, reason: "chunk_after_final" };
    }
    if (frame.chunkSeq !== this.expectedChunkSeq) {
      return {
        accepted: false,
        reason: `chunk_seq_mismatch:expected=${this.expectedChunkSeq},got=${frame.chunkSeq}`,
      };
    }

    const now = this.nowMs();
    if (this.latency && this.latency.firstAudioReceivedMs === null && !frame.isFinal) {
      this.latency.firstAudioReceivedMs = now;
      if (this.latency.lastVoicedSampleMs !== null) {
        this.latency.ttfabRecvMs = now - this.latency.lastVoicedSampleMs;
      }
    }

    this.expectedChunkSeq += 1;
    if (frame.isFinal) {
      this.finalReceived = true;
      const turnId = this.activeTurnId;
      const gen = this.turnGeneration;
      const remainingMs = this.audioCtx
        ? Math.max(0, (this.nextPlayTime - this.audioCtx.currentTime) * 1000)
        : Math.max(0, this.scheduledEndPerfMs - now);

      if (remainingMs <= 0) {
        this.finalizePlayback(turnId, gen);
      } else {
        this.clearCompletionTimer();
        this.completionTimer = setTimeout(() => {
          this.finalizePlayback(turnId, gen);
        }, remainingMs);
      }
      return { accepted: true };
    }

    if (this.playback.markStarted(this.activeTurnId) && this.startedEmittedForTurn !== this.activeTurnId) {
      this.startedEmittedForTurn = this.activeTurnId;
      this.onPlaybackStarted?.(this.activeTurnId);
    }
    const channelArrays = decodePcmToChannelArrays(
      frame.payload,
      frame.channels,
      frame.encoding
    );
    const frameCount = channelArrays[0]?.length ?? 0;
    const chunkDurationMs = frameCount > 0 ? (frameCount / frame.sampleRate) * 1000 : 0;

    if (frameCount > 0 && this.audioCtx) {
      const audioBuffer = this.audioCtx.createBuffer(
        frame.channels,
        frameCount,
        frame.sampleRate
      );
      for (let ch = 0; ch < frame.channels; ch += 1) {
        audioBuffer.copyToChannel(channelArrays[ch], ch);
      }
      const source = this.audioCtx.createBufferSource();
      source.buffer = audioBuffer;
      source.connect(this.audioCtx.destination);
      if (this.playback.registerSource(this.activeTurnId, source)) {
        const startAt = Math.max(this.audioCtx.currentTime, this.nextPlayTime);
        source.start(startAt);
        this.nextPlayTime = startAt + audioBuffer.duration;
        this.scheduledEndPerfMs = Math.max(now, this.scheduledEndPerfMs) + chunkDurationMs;
        this.recordScheduledTiming();
      }
    } else if (frameCount > 0) {
      this.scheduledEndPerfMs = Math.max(now, this.scheduledEndPerfMs) + chunkDurationMs;
      this.recordScheduledTiming();
    }

    return { accepted: true };
  }

  private recordScheduledTiming(): void {
    if (!this.latency || this.latency.firstAudioScheduledMs !== null) {
      return;
    }
    const scheduledMs = this.nowMs();
    this.latency.firstAudioScheduledMs = scheduledMs;
    if (this.audioCtx && typeof (this.audioCtx as unknown as { outputLatency?: number }).outputLatency === "number") {
      const outLat = (this.audioCtx as unknown as { outputLatency: number }).outputLatency * 1000;
      this.latency.estimatedFirstAudibleMs = scheduledMs + outLat;
      this.latency.outputLatencySource = "outputLatency";
    } else if (this.audioCtx && typeof this.audioCtx.baseLatency === "number") {
      this.latency.estimatedFirstAudibleMs = scheduledMs + this.audioCtx.baseLatency * 1000;
      this.latency.outputLatencySource = "baseLatency";
    } else {
      this.latency.estimatedFirstAudibleMs = scheduledMs;
      this.latency.outputLatencySource = "none";
    }
    if (this.latency.lastVoicedSampleMs !== null && this.latency.estimatedFirstAudibleMs !== null) {
      this.latency.ttfapEstMs =
        this.latency.estimatedFirstAudibleMs - this.latency.lastVoicedSampleMs;
    }
  }

  cancelTurn(turnId?: string): void {
    if (turnId && this.activeTurnId && turnId !== this.activeTurnId) {
      this.playback.stopAndFlush(turnId);
      return;
    }
    const cancelReqMs = this.nowMs();
    this.clearCompletionTimer();
    this.turnGeneration += 1;
    this.playback.stopAndFlush(turnId);
    const cancelDoneMs = this.nowMs();
    if (this.latency && (!turnId || turnId === this.latency.turnId)) {
      this.latency.cancellationLatencyMs = cancelDoneMs - cancelReqMs;
    }
    if (!turnId || turnId === this.activeTurnId) {
      this.activeTurnId = null;
      this.activeTurnSeq = null;
      this.activeRequestId = null;
    }
  }

  async close(): Promise<void> {
    this.cancelTurn();
    if (this.audioCtx) {
      const ctx = this.audioCtx;
      this.audioCtx = null;
      await ctx.close();
    }
  }
}
