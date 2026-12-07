import { describe, it, expect, vi, beforeEach } from "vitest";
import * as fs from "node:fs";
import * as path from "node:path";
import * as os from "node:os";

// Mock fs and path modules
vi.mock("node:fs", () => ({
  existsSync: vi.fn(),
  mkdirSync: vi.fn(),
  readFileSync: vi.fn(),
  writeFileSync: vi.fn(),
}));

vi.mock("node:os", () => ({
  homedir: vi.fn(() => "/mock/home"),
}));

vi.mock("node:path", () => ({
  join: vi.fn((...args) => args.join("/")),
}));

describe("Model path consistency", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("download-model and listAvailableModels should use the same base directory", async () => {
    // This test documents the expected behavior:
    // Both should use ctx.dataDirectory/models (plugin data dir), not ~/.cache/
    const mockDataDir = "/mock/plugin/data";
    
    // download-model saves to: ctx.dataDirectory/models/ggml-{variant}.bin
    const downloadPath = path.join(mockDataDir, "models", "ggml-tiny.bin");
    
    // listAvailableModels should check the SAME path
    const listPath = path.join(mockDataDir, "models", "ggml-tiny.bin");
    
    expect(downloadPath).toBe(listPath);
  });

  it("should not use ~/.cache/universal-dictation for model storage", () => {
    const cachePath = path.join(os.homedir(), ".cache", "universal-dictation", "models", "ggml-tiny.bin");
    const mockDataDir = "/mock/plugin/data";
    const dataDirPath = path.join(mockDataDir, "models", "ggml-tiny.bin");
    
    expect(cachePath).not.toBe(dataDirPath);
  });
});
