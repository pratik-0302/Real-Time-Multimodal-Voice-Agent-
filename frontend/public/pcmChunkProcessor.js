/**
 * Self-contained AudioWorkletProcessor producing 512-sample 16 kHz PCM16 chunks.
 * Matches PcmResamplerChunker behavior for Vite dev and production builds.
 */
const TARGET_SAMPLE_RATE = 16000;
const CHUNK_SAMPLES = 512;

class PcmChunkProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.pending = new Int16Array(CHUNK_SAMPLES);
    this.pendingCount = 0;
    this.chunkStartFrame = 0;
    this.resamplePhase = 0;
    this.lastSample = 0;
    this.hasLastSample = false;
  }

  floatToInt16(sample) {
    const clamped = Math.max(-1, Math.min(1, sample));
    return clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0 || !input[0] || input[0].length === 0) {
      return true;
    }

    const channelData = input[0];
    const step = sampleRate / TARGET_SAMPLE_RATE;

    if (step === 1) {
      for (let i = 0; i < channelData.length; i++) {
        if (this.pendingCount === 0) {
          this.chunkStartFrame = currentFrame + i;
        }
        this.pending[this.pendingCount++] = this.floatToInt16(channelData[i]);
        if (this.pendingCount === CHUNK_SAMPLES) {
          const out = new Int16Array(this.pending);
          this.port.postMessage(
            { pcmBuffer: out.buffer, startFrame: this.chunkStartFrame, sampleRate: TARGET_SAMPLE_RATE },
            [out.buffer]
          );
          this.pendingCount = 0;
        }
      }
      return true;
    }

    while (this.resamplePhase < channelData.length) {
      const idx = Math.floor(this.resamplePhase);
      const frac = this.resamplePhase - idx;
      const s0 = channelData[idx];
      const s1 = idx + 1 < channelData.length ? channelData[idx + 1] : s0;
      const interpolated = s0 + (s1 - s0) * frac;

      if (this.pendingCount === 0) {
        this.chunkStartFrame = Math.round((currentFrame + this.resamplePhase) / step);
      }
      this.pending[this.pendingCount++] = this.floatToInt16(interpolated);
      if (this.pendingCount === CHUNK_SAMPLES) {
        const out = new Int16Array(this.pending);
        this.port.postMessage(
          { pcmBuffer: out.buffer, startFrame: this.chunkStartFrame, sampleRate: TARGET_SAMPLE_RATE },
          [out.buffer]
        );
        this.pendingCount = 0;
      }
      this.resamplePhase += step;
    }

    this.resamplePhase -= channelData.length;
    this.lastSample = channelData[channelData.length - 1];
    this.hasLastSample = true;
    return true;
  }
}

registerProcessor("pcm-chunk-processor", PcmChunkProcessor);
