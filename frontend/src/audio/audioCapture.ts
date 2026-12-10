/**
 * Continuous microphone capture using getUserMedia + Web Audio AudioWorklet.
 * Produces 512-sample (32 ms) PCM16 mono chunks at 16 kHz with monotonic timestamps.
 */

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
  workletUrl: string | URL = new URL("./audioWorklet.ts", import.meta.url)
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
  await audioContext.audioWorklet.addModule(workletUrl);

  const source = audioContext.createMediaStreamSource(stream);
  const workletNode = new AudioWorkletNode(audioContext, "pcm-chunk-processor", {
    numberOfInputs: 1,
    numberOfOutputs: 0,
    channelCount: 1,
  });

  let sequence = 0;
  workletNode.port.onmessage = (event: MessageEvent<ArrayBuffer>) => {
    const timestampUs = BigInt(Math.round(performance.now() * 1000));
    const pcmData = new Int16Array(event.data);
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

  return {
    settings,
    stop: async () => {
      workletNode.port.onmessage = null;
      source.disconnect();
      workletNode.disconnect();
      stream.getTracks().forEach((track) => track.stop());
      await audioContext.close();
    },
  };
}
