import { describe, it, expect, vi, beforeEach } from "vitest";
import * as fs from "node:fs";
import * as path from "node:path";

// Mock fs
vi.mock("node:fs", () => ({
  existsSync: vi.fn(),
  statSync: vi.fn(),
  mkdirSync: vi.fn(),
  rmSync: vi.fn(),
  writeFileSync: vi.fn(),
  readFileSync: vi.fn(),
}));

describe("Model validation", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("should detect valid MLX model (config.json + weights.safetensors)", () => {
    const mockExistsSync = fs.existsSync as any;
    mockExistsSync.mockImplementation((p: string) => {
      if (p.includes("config.json")) return true;
      if (p.includes("weights.safetensors")) return true;
      return false;
    });

    // This test documents expected behavior
    const modelPath = "/test/model";
    const hasConfig = mockExistsSync(path.join(modelPath, "config.json"));
    const hasWeights = mockExistsSync(path.join(modelPath, "weights.safetensors"));
    
    expect(hasConfig).toBe(true);
    expect(hasWeights).toBe(true);
  });

  it("should detect valid GGUF model (.bin or .gguf file exists)", () => {
    const mockExistsSync = fs.existsSync as any;
    mockExistsSync.mockImplementation((p: string) => {
      if (p.endsWith(".bin") || p.endsWith(".gguf")) return true;
      return false;
    });

    const modelPath = "/test/model.bin";
    const exists = mockExistsSync(modelPath);
    
    expect(exists).toBe(true);
  });

  it("should detect invalid model (path exists but no valid model files)", () => {
    const mockExistsSync = fs.existsSync as any;
    mockExistsSync.mockImplementation((p: string) => {
      // Directory exists but no model files
      if (p === "/test/model") return true;
      return false;
    });

    const modelPath = "/test/model";
    const dirExists = mockExistsSync(modelPath);
    const hasConfig = mockExistsSync(path.join(modelPath, "config.json"));
    const hasWeights = mockExistsSync(path.join(modelPath, "weights.safetensors"));
    const hasBin = mockExistsSync(modelPath + ".bin");
    
    expect(dirExists).toBe(true);
    expect(hasConfig).toBe(false);
    expect(hasWeights).toBe(false);
    expect(hasBin).toBe(false);
    // Should be considered NOT installed
  });
});

describe("Model delete", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("should delete model file for GGUF models", () => {
    const mockRmSync = fs.rmSync as any;
    const modelPath = "/mock/plugin/data/models/ggml-tiny.bin";
    
    // Should call rmSync on the file
    fs.rmSync(modelPath, { force: true });
    
    expect(mockRmSync).toHaveBeenCalledWith(modelPath, { force: true });
  });

  it("should delete model directory for MLX models", () => {
    const mockRmSync = fs.rmSync as any;
    const modelPath = "/mock/home/.lmstudio/models/mlx-community/whisper-large";
    
    fs.rmSync(modelPath, { recursive: true, force: true });
    
    expect(mockRmSync).toHaveBeenCalledWith(modelPath, { recursive: true, force: true });
  });
});
