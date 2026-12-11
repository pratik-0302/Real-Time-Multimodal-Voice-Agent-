/**
 * Continuous microphone capture using getUserMedia + Web Audio AudioWorklet.
 * Derives microsecond capture timestamps from the worklet's audio-clock frame index
 * anchored to performance.now() so main-thread scheduling jitter does not skew timing.
 */

import type { WorkletChunkMessage } from "./audioWorklet";

export interface AudioChunkEvent {
  sequence: number;
  timestampUs: bigint;
  pcmData: Int16Array;
}

export interface AudioCaptureSettings {
  sampleRate?: number;
  channelCount?: number;
  echoCancellation?: boolean;
  noiseSuppression?: boolean;
  autoGainControl?: boolean;
}

export interface AudioCaptureController {
  settings: AudioCaptureSettings;
  stop: () => Promise<void>;
}

export async function startAudioCapture(
  onChunk: (event: AudioChunkEvent) => void,
  workletUrl: string | URL = "/pcmChunkProcessor.js"
): Promise<AudioCaptureController> {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      channelCount: 1,
      sampleRate: 16000,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    },
    video: false,
  });

  const audioTrack = stream.getAudioTracks()[0];
  const rawSettings = audioTrack.getSettings();
  const settings: AudioCaptureSettings = {
    sampleRate: rawSettings.sampleRate,
    channelCount: rawSettings.channelCount,
    echoCancellation: rawSettings.echoCancellation,
    noiseSuppression: rawSettings.noiseSuppression,
    autoGainControl: rawSettings.autoGainControl,
  };

  const audioContext = new AudioContext({ sampleRate: 16000 });
  let source: MediaStreamAudioSourceNode | null = null;
  let workletNode: AudioWorkletNode | null = null;
  try {
    await audioContext.audioWorklet.addModule(workletUrl);

    source = audioContext.createMediaStreamSource(stream);
    workletNode = new AudioWorkletNode(audioContext, "pcm-chunk-processor", {
      numberOfInputs: 1,
      numberOfOutputs: 0,
      channelCount: 1,
    });

    let sequence = 0;
    let audioClockOriginUs: number | null = null;

    workletNode.port.onmessage = (event: MessageEvent<WorkletChunkMessage>) => {
      const { pcmBuffer, startFrame, sampleRate } = event.data;
      const frameTimeUs = (startFrame / sampleRate) * 1_000_000;
      if (audioClockOriginUs === null) {
        // Anchor audio-thread frame clock to browser monotonic performance.now() once.
        audioClockOriginUs = performance.now() * 1000 - frameTimeUs;
      }
      const timestampUs = BigInt(Math.max(0, Math.round(audioClockOriginUs + frameTimeUs)));
      const pcmData = new Int16Array(pcmBuffer);
      onChunk({
        sequence: sequence++,
        timestampUs,
        pcmData,
      });
    };

    source.connect(workletNode);

    if (audioContext.state === "suspended") {
      await audioContext.resume();
    }
  } catch (err) {
    if (workletNode) {
      workletNode.port.onmessage = null;
      workletNode.disconnect();
    }
    source?.disconnect();
    stream.getTracks().forEach((track) => track.stop());
    await audioContext.close().catch(() => {});
    throw err;
  }

  return {
    settings,
    stop: async () => {
      if (workletNode) {
        workletNode.port.onmessage = null;
        workletNode.disconnect();
      }
      source?.disconnect();
      stream.getTracks().forEach((track) => track.stop());
      await audioContext.close();
    },
  };
}
