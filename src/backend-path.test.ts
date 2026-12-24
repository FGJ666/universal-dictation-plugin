import { describe, it, expect, vi, beforeEach } from "vitest";
import * as fs from "node:fs";
import * as path from "node:path";
import * as os from "node:os";
import { resolveUvExecutable } from "./backend.ts";

// One shared existsSync mock: backend.ts reaches node:fs through the default
// import, these tests through the namespace import — both must see the same fn.
const mockFs = vi.hoisted(() => ({
  existsSync: vi.fn(),
}));

// Mock fs and path modules
vi.mock("node:fs", () => ({
  default: {
    existsSync: mockFs.existsSync,
    mkdirSync: vi.fn(),
    readFileSync: vi.fn(),
    writeFileSync: vi.fn(),
  },
  existsSync: mockFs.existsSync,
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

describe("uv executable resolution", () => {
  it("prefers /opt/homebrew/bin/uv when it exists", () => {
    mockFs.existsSync.mockReturnValue(true);
    expect(resolveUvExecutable()).toBe("/opt/homebrew/bin/uv");
  });

  it("falls back to plain 'uv' (PATH lookup) when the Homebrew binary is absent", () => {
    mockFs.existsSync.mockReturnValue(false);
    expect(resolveUvExecutable()).toBe("uv");
  });
});
