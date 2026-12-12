/**
 * Independent webcam capture controller running decoupled from the audio pipeline.
 */

import {
  CanvasFrameEncoder,
  EncodedVideoFrame,
  VideoEncodingFormat,
} from "./frameEncoder";

export interface VideoCaptureOptions {
  captureFps?: number;
  transmitFps?: number;
  width?: number;
  height?: number;
  format?: VideoEncodingFormat;
  quality?: number;
  previewElement?: HTMLVideoElement;
  deviceId?: string;
  initialSequence?: number;
  onEnded?: () => void;
}

export interface VideoCaptureController {
  stream: MediaStream;
  stop: () => void;
}

export async function startVideoCapture(
  onFrame: (frame: EncodedVideoFrame) => void,
  options: VideoCaptureOptions = {}
): Promise<VideoCaptureController> {
  const captureFps = options.captureFps ?? 15;
  const transmitFps = options.transmitFps ?? 2;
  const format = options.format ?? "image/jpeg";
  const quality = options.quality ?? 0.75;

  const videoConstraints: MediaTrackConstraints = {
    frameRate: { ideal: captureFps, max: captureFps },
    width: { ideal: options.width ?? 640 },
    height: { ideal: options.height ?? 480 },
  };
  if (options.deviceId) {
    videoConstraints.deviceId = { exact: options.deviceId };
  }

  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: videoConstraints,
  });

  const videoEl = options.previewElement ?? document.createElement("video");
  videoEl.muted = true;
  videoEl.playsInline = true;
  videoEl.srcObject = stream;
  try {
    await videoEl.play();
  } catch (err) {
    stream.getTracks().forEach((track) => track.stop());
    videoEl.srcObject = null;
    throw err;
  }

  const encoder = new CanvasFrameEncoder();
  let sequence = options.initialSequence ?? 0;
  let encodingInFlight = false;
  let stopped = false;

  const videoTrack = stream.getVideoTracks()[0];
  const handleTrackEnded = () => {
    if (!stopped) {
      stopped = true;
      window.clearInterval(timerId);
      options.onEnded?.();
    }
  };
  videoTrack?.addEventListener("ended", handleTrackEnded);

  const intervalMs = Math.max(1, Math.round(1000 / transmitFps));
  const timerId = window.setInterval(async () => {
    if (stopped || encodingInFlight || videoEl.readyState < 2) {
      return;
    }
    encodingInFlight = true;
    try {
      const encoded = await encoder.encodeVideoElement(
        videoEl,
        sequence,
        format,
        quality
      );
      if (encoded && !stopped) {
        sequence++;
        onFrame(encoded);
      }
    } finally {
      encodingInFlight = false;
    }
  }, intervalMs);

  return {
    stream,
    stop: () => {
      stopped = true;
      videoTrack?.removeEventListener("ended", handleTrackEnded);
      window.clearInterval(timerId);
      stream.getTracks().forEach((track) => track.stop());
      videoEl.srcObject = null;
    },
  };
}
