/**
 * Binary audio packet encoder/decoder for Phase 1.
 *
 * Packet layout (1040 bytes total):
 *   [0..3]    uint32 big-endian  sequence
 *   [4..11]   uint64 big-endian  timestamp_us (browser performance.now() * 1000)
 *   [12..15]  uint32 big-endian  payload_length (1024 bytes)
 *   [16..1039] int16 little-endian PCM payload (512 samples @ 16 kHz)
 */

export const AUDIO_HEADER_BYTES = 16;
export const AUDIO_SAMPLES_PER_CHUNK = 512;
export const AUDIO_PAYLOAD_BYTES = AUDIO_SAMPLES_PER_CHUNK * 2;
export const AUDIO_PACKET_BYTES = AUDIO_HEADER_BYTES + AUDIO_PAYLOAD_BYTES;

export function createAudioPacket(
  sequence: number,
  timestampUs: bigint,
  pcmData: Int16Array
): ArrayBuffer {
  if (pcmData.length !== AUDIO_SAMPLES_PER_CHUNK) {
    throw new RangeError(
      `Expected ${AUDIO_SAMPLES_PER_CHUNK} PCM samples, got ${pcmData.length}`
    );
  }
  if (sequence < 0 || sequence > 0xffffffff) {
    throw new RangeError(`Sequence out of uint32 range: ${sequence}`);
  }
  if (timestampUs < 0n) {
    throw new RangeError(`Timestamp must be non-negative: ${timestampUs}`);
  }

  const buffer = new ArrayBuffer(AUDIO_PACKET_BYTES);
  const view = new DataView(buffer);

  view.setUint32(0, sequence, false);
  view.setBigUint64(4, timestampUs, false);
  view.setUint32(12, AUDIO_PAYLOAD_BYTES, false);

  // Write explicit little-endian PCM16 so wire format is platform-independent.
  for (let i = 0; i < AUDIO_SAMPLES_PER_CHUNK; i++) {
    view.setInt16(AUDIO_HEADER_BYTES + i * 2, pcmData[i], true);
  }

  return buffer;
}
