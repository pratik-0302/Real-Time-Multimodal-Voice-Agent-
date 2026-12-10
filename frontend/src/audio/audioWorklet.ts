/**
 * AudioWorkletProcessor that accumulates 128-sample Web Audio render quanta
 * into 512-sample (32 ms @ 16 kHz) signed PCM16 chunks.
 *
 * Runs on the dedicated Web Audio rendering thread — no network or blocking work.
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

const TARGET_SAMPLE_RATE = 16000;
const CHUNK_SAMPLES = 512;

class PcmChunkProcessor extends AudioWorkletProcessor {
  private readonly buffer = new Int16Array(CHUNK_SAMPLES);
  private writeIndex = 0;
  private resamplePhase = 0;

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
      this.pushSamples(channelData);
    } else {
      // Linear resampling fallback when browser ignores 16 kHz AudioContext request.
      const ratio = sampleRate / TARGET_SAMPLE_RATE;
      while (this.resamplePhase < channelData.length) {
        const idx = Math.floor(this.resamplePhase);
        const frac = this.resamplePhase - idx;
        const s0 = channelData[idx];
        const s1 = idx + 1 < channelData.length ? channelData[idx + 1] : s0;
        const interpolated = s0 + frac * (s1 - s0);
        this.writeInt16(interpolated);
        this.resamplePhase += ratio;
      }
      this.resamplePhase -= channelData.length;
    }

    return true;
  }

  private pushSamples(samples: Float32Array): void {
    for (let i = 0; i < samples.length; i++) {
      this.writeInt16(samples[i]);
    }
  }

  private writeInt16(sample: number): void {
    const clamped = Math.max(-1, Math.min(1, sample));
    this.buffer[this.writeIndex++] =
      clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);

    if (this.writeIndex === CHUNK_SAMPLES) {
      const chunk = this.buffer.slice();
      this.port.postMessage(chunk.buffer, [chunk.buffer]);
      this.writeIndex = 0;
    }
  }
}

registerProcessor("pcm-chunk-processor", PcmChunkProcessor);
