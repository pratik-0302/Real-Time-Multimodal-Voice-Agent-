/**
 * AudioWorkletProcessor that accumulates 128-sample Web Audio render quanta
 * into 512-sample (32 ms @ 16 kHz) signed PCM16 chunks.
 *
 * Captures the audio-thread frame index (currentFrame) for accurate capture
 * timing and preserves the previous block's final sample across resampling boundaries.
 */

declare class AudioWorkletProcessor {
  readonly port: MessagePort;
  constructor();
  process(
    inputs: Float32Array[][],
    outputs: Float32Array[][],
    parameters: Record<string, Float32Array>
  ): boolean;
}

declare function registerProcessor(
  name: string,
  processorCtor: typeof AudioWorkletProcessor
): void;

declare const sampleRate: number;
declare const currentFrame: number;

const TARGET_SAMPLE_RATE = 16000;
const CHUNK_SAMPLES = 512;

export interface WorkletChunkMessage {
  pcmBuffer: ArrayBuffer;
  startFrame: number;
  sampleRate: number;
}

class PcmChunkProcessor extends AudioWorkletProcessor {
  private readonly buffer = new Int16Array(CHUNK_SAMPLES);
  private writeIndex = 0;
  private chunkStartFrame: number | null = null;
  private resamplePhase = 0;
  private prevBlockLastSample = 0;
  private hasPrevSample = false;

  process(inputs: Float32Array[][]): boolean {
    const input = inputs[0];
    if (!input || input.length === 0) {
      return true;
    }

    const channelData = input[0];
    if (!channelData || channelData.length === 0) {
      return true;
    }

    if (sampleRate === TARGET_SAMPLE_RATE) {
      for (let i = 0; i < channelData.length; i++) {
        if (this.chunkStartFrame === null) {
          this.chunkStartFrame = currentFrame + i;
        }
        this.writeInt16(channelData[i]);
      }
    } else {
      const ratio = sampleRate / TARGET_SAMPLE_RATE;
      while (this.resamplePhase < channelData.length) {
        let interpolated: number;
        if (this.resamplePhase < 0 && this.hasPrevSample) {
          const frac = this.resamplePhase + 1;
          interpolated =
            this.prevBlockLastSample +
            frac * (channelData[0] - this.prevBlockLastSample);
        } else {
          const idx = Math.max(0, Math.floor(this.resamplePhase));
          const frac = this.resamplePhase - idx;
          const s0 = channelData[idx];
          const s1 = idx + 1 < channelData.length ? channelData[idx + 1] : s0;
          interpolated = s0 + frac * (s1 - s0);
        }

        if (this.chunkStartFrame === null) {
          this.chunkStartFrame = currentFrame + Math.max(0, this.resamplePhase);
        }
        this.writeInt16(interpolated);
        this.resamplePhase += ratio;
      }

      this.prevBlockLastSample = channelData[channelData.length - 1];
      this.hasPrevSample = true;
      this.resamplePhase -= channelData.length;
    }

    return true;
  }

  private writeInt16(sample: number): void {
    const clamped = Math.max(-1, Math.min(1, sample));
    this.buffer[this.writeIndex++] =
      clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);

    if (this.writeIndex === CHUNK_SAMPLES) {
      const chunk = this.buffer.slice();
      const msg: WorkletChunkMessage = {
        pcmBuffer: chunk.buffer,
        startFrame: this.chunkStartFrame ?? currentFrame,
        sampleRate,
      };
      this.port.postMessage(msg, [chunk.buffer]);
      this.writeIndex = 0;
      this.chunkStartFrame = null;
    }
  }
}

registerProcessor("pcm-chunk-processor", PcmChunkProcessor);
