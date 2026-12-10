/**
 * Canvas-based webcam frame encoder and binary video packet builder.
 *
 * Binary packet layout (22-byte big-endian header + encoded image bytes):
 *   [0..3]    uint32  sequence
 *   [4..11]   uint64  timestamp_us (browser performance.now() * 1000)
 *   [12..13]  uint16  width
 *   [14..15]  uint16  height
 *   [16]      uint8   format (1 = image/jpeg, 2 = image/webp)
 *   [17]      uint8   reserved (0)
 *   [18..21]  uint32  payload_length
 *   [22..]    bytes   encoded image payload
 */

export type VideoEncodingFormat = "image/jpeg" | "image/webp";

export const VIDEO_HEADER_BYTES = 22;

export interface EncodedVideoFrame {
  sequence: number;
  timestampUs: bigint;
  width: number;
  height: number;
  format: VideoEncodingFormat;
  payload: ArrayBuffer;
}

export class CanvasFrameEncoder {
  private canvas: HTMLCanvasElement | OffscreenCanvas | null = null;
  private ctx:
    | CanvasRenderingContext2D
    | OffscreenCanvasRenderingContext2D
    | null = null;

  async encodeVideoElement(
    video: HTMLVideoElement,
    sequence: number,
    format: VideoEncodingFormat = "image/jpeg",
    quality = 0.75
  ): Promise<EncodedVideoFrame | null> {
    const width = video.videoWidth;
    const height = video.videoHeight;
    if (width === 0 || height === 0) {
      return null;
    }

    const timestampUs = BigInt(Math.round(performance.now() * 1000));
    this.ensureCanvas(width, height);
    if (!this.ctx || !this.canvas) {
      return null;
    }

    this.ctx.drawImage(video, 0, 0, width, height);

    let blob: Blob | null = null;
    if (typeof OffscreenCanvas !== "undefined" && this.canvas instanceof OffscreenCanvas) {
      blob = await this.canvas.convertToBlob({ type: format, quality });
    } else if (this.canvas instanceof HTMLCanvasElement) {
      blob = await new Promise<Blob | null>((resolve) =>
        (this.canvas as HTMLCanvasElement).toBlob(resolve, format, quality)
      );
    }

    if (!blob) {
      return null;
    }

    const payload = await blob.arrayBuffer();
    return {
      sequence,
      timestampUs,
      width,
      height,
      format,
      payload,
    };
  }

  private ensureCanvas(width: number, height: number): void {
    if (!this.canvas) {
      if (typeof OffscreenCanvas !== "undefined") {
        this.canvas = new OffscreenCanvas(width, height);
        this.ctx = this.canvas.getContext("2d");
      } else {
        const el = document.createElement("canvas");
        el.width = width;
        el.height = height;
        this.canvas = el;
        this.ctx = el.getContext("2d");
      }
      return;
    }

    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
  }
}

export function createVideoPacket(frame: EncodedVideoFrame): ArrayBuffer {
  const payloadBytes = new Uint8Array(frame.payload);
  const buffer = new ArrayBuffer(VIDEO_HEADER_BYTES + payloadBytes.byteLength);
  const view = new DataView(buffer);

  view.setUint32(0, frame.sequence, false);
  view.setBigUint64(4, frame.timestampUs, false);
  view.setUint16(12, frame.width, false);
  view.setUint16(14, frame.height, false);
  view.setUint8(16, frame.format === "image/webp" ? 2 : 1);
  view.setUint8(17, 0);
  view.setUint32(18, payloadBytes.byteLength, false);

  new Uint8Array(buffer, VIDEO_HEADER_BYTES).set(payloadBytes);
  return buffer;
}
