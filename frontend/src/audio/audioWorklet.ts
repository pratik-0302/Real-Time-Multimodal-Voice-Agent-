/**
 * AudioWorkletProcessor delegating to PcmResamplerChunker for 512-sample PCM16 chunks.
 */

import { EmittedPcmChunk, PcmResamplerChunker } from "./resamplerChunker";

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

export type WorkletChunkMessage = EmittedPcmChunk;

class PcmChunkProcessor extends AudioWorkletProcessor {
  private readonly chunker = new PcmResamplerChunker();

  process(inputs: Float32Array[][]): boolean {
    const input = inputs[0];
    if (!input || input.length === 0 || !input[0] || input[0].length === 0) {
      return true;
    }

    const chunks = this.chunker.processBlock(input[0], currentFrame, sampleRate);
    for (const chunk of chunks) {
      this.port.postMessage(chunk, [chunk.pcmBuffer]);
    }
    return true;
  }
}

registerProcessor("pcm-chunk-processor", PcmChunkProcessor);
