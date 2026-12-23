/** Unit tests for the bridge's WAV validator. */
import { describe, it, expect } from "vitest";
import { validateWav, WavError } from "./bridge.ts";

interface WavOptions {
  audioFormat?: number;
  channels?: number;
  sampleRate?: number;
  bits?: number;
  /** Overrides the declared 'data' chunk length (defaults to the PCM length). */
  declaredDataLength?: number;
  /** Inserts an odd-sized LIST chunk before 'data' to exercise padding. */
  extraChunk?: boolean;
  /** Puts 'data' before 'fmt ' (chunk order must not matter). */
  dataFirst?: boolean;
}

/**
 * Build a RIFF/WAVE file around the given PCM bytes as a proper chunk stream:
 * [RIFF header][fmt ][optional odd-sized LIST][data][PCM].
 */
function buildWav(pcm: Buffer, options: WavOptions = {}): Buffer {
  const audioFormat = options.audioFormat ?? 1;
  const channels = options.channels ?? 1;
  const sampleRate = options.sampleRate ?? 16000;
  const bits = options.bits ?? 16;
  const blockAlign = channels * (bits / 8);
  const byteRate = sampleRate * blockAlign;
  const dataSize = options.declaredDataLength ?? pcm.length;

  const fmt = Buffer.alloc(24);
  fmt.write("fmt ", 0, "latin1");
  fmt.writeUInt32LE(16, 4);
  fmt.writeUInt16LE(audioFormat, 8);
  fmt.writeUInt16LE(channels, 10);
  fmt.writeUInt32LE(sampleRate, 12);
  fmt.writeUInt32LE(byteRate, 16);
  fmt.writeUInt16LE(blockAlign, 20);
  fmt.writeUInt16LE(bits, 22);

  const data = Buffer.alloc(8 + pcm.length);
  data.write("data", 0, "latin1");
  data.writeUInt32LE(dataSize, 4);
  pcm.copy(data, 8);

  // Odd-sized chunk payload: chunk = id(4) + size(4) + payload(3) + padding(1),
  // so the next chunk header starts one byte after the payload ends.
  const list = Buffer.alloc(4 + 4 + 3 + 1);
  list.write("LIST", 0, "latin1");
  list.writeUInt32LE(3, 4);
  list.write("TAG", 8, "latin1");
  list.write("x", 11, "latin1");

  const riff = Buffer.alloc(12);
  riff.write("RIFF", 0, "latin1");
  riff.writeUInt32LE(4 + fmt.length + (options.extraChunk ? list.length : 0) + data.length, 4);
  riff.write("WAVE", 8, "latin1");

  if (options.dataFirst) {
    return Buffer.concat([riff, data, options.extraChunk ? list : Buffer.alloc(0), fmt]);
  }
  return Buffer.concat([riff, fmt, options.extraChunk ? list : Buffer.alloc(0), data]);
}

const PCM = Buffer.from([0x01, 0x02, 0x03, 0x04, 0x05, 0x06]);

describe("validateWav", () => {
  it("returns the raw PCM bytes of a valid 16 kHz mono 16-bit PCM file", () => {
    const pcm = validateWav(buildWav(PCM));
    expect(pcm.equals(PCM)).toBe(true);
  });

  it("ignores chunk order (data before fmt)", () => {
    const pcm = validateWav(buildWav(PCM, { dataFirst: true }));
    expect(pcm.equals(PCM)).toBe(true);
  });

  it("skips an odd-sized extra chunk via word alignment", () => {
    const pcm = validateWav(buildWav(PCM, { extraChunk: true }));
    expect(pcm.equals(PCM)).toBe(true);
  });

  it("clamps a declared data length larger than the real payload", () => {
    const wav = buildWav(PCM, { declaredDataLength: 10_000 });
    const pcm = validateWav(wav);
    expect(pcm.length).toBe(PCM.length);
    expect(pcm.equals(PCM)).toBe(true);
  });

  it("uses a declared data length smaller than the real payload", () => {
    const wav = buildWav(Buffer.from([1, 2, 3, 4, 5, 6, 7, 8]), { declaredDataLength: 4 });
    const pcm = validateWav(wav);
    expect(pcm.equals(Buffer.from([1, 2, 3, 4]))).toBe(true);
  });

  it("rejects a non-RIFF file", () => {
    expect(() => validateWav(Buffer.from("OGGGSom...".padEnd(64, "\0"), "latin1"))).toThrow(WavError);
    expect(() => validateWav(Buffer.from("OGGGSom...".padEnd(64, "\0"), "latin1"))).toThrow(/RIFF/i);
  });

  it("rejects a RIFF file that is not WAVE", () => {
    const buf = Buffer.alloc(44);
    buf.write("RIFF", 0, "latin1");
    buf.write("AVI ", 8, "latin1");
    expect(() => validateWav(buf)).toThrow(/WAVE/i);
  });

  it("rejects a file too small to be a WAV", () => {
    expect(() => validateWav(Buffer.from("RIFF", "latin1"))).toThrow(/too small/i);
  });

  it("rejects non-PCM audio format", () => {
    expect(() => validateWav(buildWav(PCM, { audioFormat: 3 }))).toThrow(/PCM \(format 1\)/i);
    expect(() => validateWav(buildWav(PCM, { audioFormat: 0xfffe }))).toThrow(/format 65534/i);
  });

  it("rejects multi-channel audio", () => {
    expect(() => validateWav(buildWav(PCM, { channels: 2 }))).toThrow(/mono/i);
  });

  it("rejects the wrong sample rate", () => {
    expect(() => validateWav(buildWav(PCM, { sampleRate: 44100 }))).toThrow(/16000 Hz/i);
    expect(() => validateWav(buildWav(PCM, { sampleRate: 48000 }))).toThrow(/48000 Hz/i);
  });

  it("rejects the wrong bit depth", () => {
    expect(() => validateWav(buildWav(PCM, { bits: 32 }))).toThrow(/16-bit/i);
    expect(() => validateWav(buildWav(PCM, { bits: 8 }))).toThrow(/8-bit/i);
  });

  it("rejects a file with no fmt chunk", () => {
    const buf = Buffer.alloc(20);
    buf.write("RIFF", 0, "latin1");
    buf.writeUInt32LE(12, 4);
    buf.write("WAVE", 8, "latin1");
    buf.write("data", 12, "latin1");
    buf.writeUInt32LE(0, 16);
    expect(() => validateWav(buf)).toThrow(/fmt/i);
  });

  it("rejects a file with no data chunk", () => {
    const wav = buildWav(PCM);
    // Zero out the 'data' chunk id so it is not found.
    wav.write("XXXX", 36, "latin1");
    expect(() => validateWav(wav)).toThrow(/data/i);
  });
});