import { describe, it, expect } from "vitest";
import { parseSettings, parseSettingsPatch, DEFAULT_SETTINGS, type Settings } from "./contract.ts";

describe("parseSettings", () => {
  it("parses valid settings", () => {
    const input = {
      revision: 1,
      replaceBuiltIn: true,
      backend: "whisper-mlx" as const,
      modelPath: "/test/path",
      modelVariant: "large-v3",
      pythonPath: "",
      futureContextMs: 320,
      language: "host",
      preload: true,
      unloadAfterMinutes: 30,
      precision: "float16" as const,
    };
    const result = parseSettings(input);
    expect(result.revision).toBe(1);
    expect(result.modelPath).toBe("/test/path");
  });

  it("ignores unknown fields (like old modelSize) instead of throwing", () => {
    const input = {
      revision: 1,
      replaceBuiltIn: true,
      backend: "whisper-mlx" as const,
      modelPath: "/test/path",
      modelVariant: "large-v3",
      pythonPath: "",
      futureContextMs: 320,
      language: "host",
      preload: true,
      unloadAfterMinutes: 30,
      precision: "float16" as const,
      modelSize: "small", // old field that should be ignored
    };
    const result = parseSettings(input);
    expect(result.revision).toBe(1);
    expect(result.modelPath).toBe("/test/path");
    // modelSize should not be in result
    expect((result as any).modelSize).toBeUndefined();
  });

  it("parseSettingsPatch ignores unknown fields", () => {
    const patch = parseSettingsPatch({
      modelPath: "/new/path",
      modelSize: "small", // should be ignored
    });
    expect(patch.modelPath).toBe("/new/path");
    expect((patch as any).modelSize).toBeUndefined();
  });
});
