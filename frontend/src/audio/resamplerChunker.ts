/**
 * Pure PCM16 chunker and linear resampler for 16 kHz / 44.1 kHz / 48 kHz inputs.
 * Maintains continuous source-frame accounting (without clamping negative phases)
 * and preserves the previous block's final sample across block boundaries.
 */

export const TARGET_SAMPLE_RATE = 16000;
export const CHUNK_SAMPLES = 512;

export interface EmittedPcmChunk {
  pcmBuffer: ArrayBuffer;
  startFrame: number;
  sampleRate: number;
}

export class PcmResamplerChunker {
  private readonly buffer = new Int16Array(CHUNK_SAMPLES);
  private writeIndex = 0;
  private chunkStartSourceFrame: number | null = null;
  private resamplePhase = 0;
  private prevBlockLastSample = 0;
  private hasPrevSample = false;

  processBlock(
    channelData: Float32Array,
    blockStartFrame: number,
    inputSampleRate: number
  ): EmittedPcmChunk[] {
    const emitted: EmittedPcmChunk[] = [];
    if (channelData.length === 0) {
      return emitted;
    }

    if (inputSampleRate === TARGET_SAMPLE_RATE) {
      for (let i = 0; i < channelData.length; i++) {
        if (this.chunkStartSourceFrame === null) {
          this.chunkStartSourceFrame = blockStartFrame + i;
        }
        const chunk = this.writeInt16(channelData[i], inputSampleRate);
        if (chunk) {
          emitted.push(chunk);
        }
      }
      return emitted;
    }

    const ratio = inputSampleRate / TARGET_SAMPLE_RATE;
    while (this.resamplePhase < channelData.length) {
      let interpolated: number;
      if (this.resamplePhase < 0 && this.hasPrevSample) {
        const frac = this.resamplePhase + 1;
        interpolated =
          this.prevBlockLastSample +
          frac * (channelData[0] - this.prevBlockLastSample);
      } else {
        const idx = Math.floor(this.resamplePhase);
        const frac = this.resamplePhase - idx;
        const s0 = channelData[idx];
        const s1 = idx + 1 < channelData.length ? channelData[idx + 1] : s0;
        interpolated = s0 + frac * (s1 - s0);
      }

      if (this.chunkStartSourceFrame === null) {
        // Preserve continuous source position even when resamplePhase < 0.
        this.chunkStartSourceFrame = blockStartFrame + this.resamplePhase;
      }

      const chunk = this.writeInt16(interpolated, inputSampleRate);
      if (chunk) {
        emitted.push(chunk);
      }
      this.resamplePhase += ratio;
    }

    this.prevBlockLastSample = channelData[channelData.length - 1];
    this.hasPrevSample = true;
    this.resamplePhase -= channelData.length;
    return emitted;
  }

  private writeInt16(
    sample: number,
    inputSampleRate: number
  ): EmittedPcmChunk | null {
    const clamped = Math.max(-1, Math.min(1, sample));
    this.buffer[this.writeIndex++] =
      clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);

    if (this.writeIndex === CHUNK_SAMPLES) {
      const chunk = this.buffer.slice();
      const result: EmittedPcmChunk = {
        pcmBuffer: chunk.buffer,
        startFrame: this.chunkStartSourceFrame ?? 0,
        sampleRate: inputSampleRate,
      };
      this.writeIndex = 0;
      this.chunkStartSourceFrame = null;
      return result;
    }
    return null;
  }
}
