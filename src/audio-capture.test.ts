import { Downsampler, toPcm16 } from "./audio-capture";

const SAMPLE_RATE = 16000;

describe("Downsampler", () => {
  it("throws when source rate is not above target rate", () => {
    expect(() => new Downsampler(SAMPLE_RATE, SAMPLE_RATE)).toThrow("Downsampler needs a source rate above the target rate");
    expect(() => new Downsampler(8000, SAMPLE_RATE)).toThrow("Downsampler needs a source rate above the target rate");
  });

  it("downsamples 48 kHz to 16 kHz (ratio 3)", () => {
    const downsampler = new Downsampler(48000, SAMPLE_RATE);
    // 4800 samples at 48kHz = 100ms, should produce 1600 samples at 16kHz
    const input = new Float32Array(4800).fill(0.5);
    const output = downsampler.process(input);
    expect(output.length).toBe(1600);
    // Each output should be the average of 3 input samples = 0.5
    for (let i = 0; i < output.length; i++) {
      expect(output[i]).toBeCloseTo(0.5, 5);
    }
  });

  it("downsamples 44.1 kHz to 16 kHz (ratio 2.75625)", () => {
    const downsampler = new Downsampler(44100, SAMPLE_RATE);
    // 4410 samples at 44.1kHz = 100ms, should produce ~1600 samples at 16kHz
    const input = new Float32Array(4410).fill(0.25);
    const output = downsampler.process(input);
    expect(output.length).toBe(1600);
    for (let i = 0; i < output.length; i++) {
      expect(output[i]).toBeCloseTo(0.25, 5);
    }
  });

  it("maintains state across multiple process calls", () => {
    const downsampler = new Downsampler(48000, SAMPLE_RATE);
    // First block: 2400 samples (50ms at 48kHz)
    const input1 = new Float32Array(2400).fill(1.0);
    const output1 = downsampler.process(input1);
    // Second block: 2400 samples
    const input2 = new Float32Array(2400).fill(1.0);
    const output2 = downsampler.process(input2);
    // Combined should be same as single 4800-sample block
    const combined = new Float32Array(output1.length + output2.length);
    combined.set(output1, 0);
    combined.set(output2, output1.length);
    expect(combined.length).toBe(1600);
    for (let i = 0; i < combined.length; i++) {
      expect(combined[i]).toBeCloseTo(1.0, 5);
    }
  });

  it("handles non-multiple block sizes correctly", () => {
    const downsampler = new Downsampler(48000, SAMPLE_RATE);
    // Process 1000 samples (not a clean multiple of 3)
    const input = new Float32Array(1000).fill(0.75);
    const output = downsampler.process(input);
    // 1000/3 = 333.33, so 333 or 334 output samples
    expect(output.length).toBeGreaterThanOrEqual(333);
    expect(output.length).toBeLessThanOrEqual(334);
    for (let i = 0; i < output.length; i++) {
      expect(output[i]).toBeCloseTo(0.75, 5);
    }
  });
});

describe("toPcm16", () => {
  it("converts Float32Array [-1, 1] to Int16Array", () => {
    const samples = new Float32Array([-1, -0.5, 0, 0.5, 1]);
    const { pcm, level } = toPcm16(samples);
    expect(pcm).toBeInstanceOf(Int16Array);
    expect(pcm.length).toBe(5);
    expect(pcm[0]).toBe(-32768);
    expect(pcm[1]).toBe(-16384);
    expect(pcm[2]).toBe(0);
    expect(pcm[3]).toBe(16383); // 0.5 * 32767
    expect(pcm[4]).toBe(32767);
  });

  it("clamps values outside [-1, 1] range", () => {
    const samples = new Float32Array([-2, -1.5, 1.5, 2]);
    const { pcm } = toPcm16(samples);
    expect(pcm[0]).toBe(-32768);
    expect(pcm[1]).toBe(-32768);
    expect(pcm[2]).toBe(32767);
    expect(pcm[3]).toBe(32767);
  });

  it("returns level 0 for silent input", () => {
    const samples = new Float32Array(1600).fill(0);
    const { level } = toPcm16(samples);
    expect(level).toBe(0);
  });

  it("returns level 1 for full-scale input", () => {
    const samples = new Float32Array(1600).fill(1);
    const { level } = toPcm16(samples);
    expect(level).toBe(1);
  });

  it("returns level between 0 and 1 for partial amplitude", () => {
    const samples = new Float32Array(1600).fill(0.3);
    const { level } = toPcm16(samples);
    expect(level).toBeGreaterThan(0);
    expect(level).toBeLessThan(1);
  });

  it("handles empty array", () => {
    const samples = new Float32Array(0);
    const { pcm, level } = toPcm16(samples);
    expect(pcm.length).toBe(0);
    expect(level).toBe(0);
  });
});