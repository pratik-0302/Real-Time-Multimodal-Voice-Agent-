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

export interface AudioCaptureOptions {
  deviceId?: string;
  initialSequence?: number;
  onEnded?: () => void;
}

export async function startAudioCapture(
  onChunk: (event: AudioChunkEvent) => void,
  workletUrl: string | URL = "/pcmChunkProcessor.js",
  options: AudioCaptureOptions = {}
): Promise<AudioCaptureController> {
  const audioConstraints: MediaTrackConstraints = {
    channelCount: 1,
    sampleRate: 16000,
    echoCancellation: true,
    noiseSuppression: true,
    autoGainControl: true,
  };
  if (options.deviceId) {
    audioConstraints.deviceId = { exact: options.deviceId };
  }

  const stream = await navigator.mediaDevices.getUserMedia({
    audio: audioConstraints,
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
  let intentionallyStopped = false;
  const handleTrackEnded = () => {
    if (!intentionallyStopped) {
      options.onEnded?.();
    }
  };
  try {
    await audioContext.audioWorklet.addModule(workletUrl);

    source = audioContext.createMediaStreamSource(stream);
    workletNode = new AudioWorkletNode(audioContext, "pcm-chunk-processor", {
      numberOfInputs: 1,
      numberOfOutputs: 0,
      channelCount: 1,
    });

    let sequence = options.initialSequence ?? 0;
    let audioClockOriginUs: number | null = null;

    audioTrack.addEventListener("ended", handleTrackEnded);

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
    intentionallyStopped = true;
    audioTrack.removeEventListener("ended", handleTrackEnded);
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
      intentionallyStopped = true;
      audioTrack.removeEventListener("ended", handleTrackEnded);
      if (workletNode) {
        workletNode.port.onmessage = null;
        workletNode.disconnect();
      }
      source?.disconnect();
      stream.getTracks().forEach((track) => track.stop());
      if (audioContext.state !== "closed") {
        await audioContext.close().catch(() => {});
      }
    },
  };
}
