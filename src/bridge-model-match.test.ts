/** Unit tests for the bridge's model-field matching logic. */
import { describe, it, expect } from "vitest";
import { matchRequestedModel } from "./bridge.ts";
import type { ModelOption } from "./contract.ts";

const CURRENT = "/Users/test/.lmstudio/models/aystream/GigaAM-v4-e2e-rnnt-mlx";

const MODELS: ModelOption[] = [
  {
    id: "whisper-cpp-small",
    label: "Whisper Small (GGUF, ~244 MB) ✓",
    path: "/data/plugins/universal-dictation/models/ggml-small.bin",
    backend: "whisper-cpp",
    variant: "small",
    sizeBytes: 244,
    installed: true,
    source: "remote",
    downloadUrl: "https://example.com/small.bin",
  },
  {
    id: "whisper-cpp-tiny",
    label: "Whisper Tiny (GGUF, ~75 MB)",
    path: "/data/plugins/universal-dictation/models/ggml-tiny.bin",
    backend: "whisper-cpp",
    variant: "tiny",
    sizeBytes: 75,
    installed: false,
    source: "remote",
    downloadUrl: "https://example.com/tiny.bin",
  },
  {
    id: "local-aystream-GigaAM-v4-e2e-rnnt-mlx",
    label: "aystream/GigaAM-v4-e2e-rnnt-mlx (MLX, local) ✓",
    path: CURRENT,
    backend: "gigaam",
    installed: true,
    source: "local",
  },
];

describe("matchRequestedModel", () => {
  it("treats an empty model as 'use the current model'", () => {
    expect(matchRequestedModel("", CURRENT, MODELS)).toEqual({ kind: "current" });
    expect(matchRequestedModel("   ", CURRENT, MODELS)).toEqual({ kind: "current" });
  });

  it("matches the current model by exact basename, case-insensitively", () => {
    expect(matchRequestedModel("GigaAM-v4-e2e-rnnt-mlx", CURRENT, MODELS)).toEqual({ kind: "current" });
    expect(matchRequestedModel("gigaam-v4-e2e-rnnt-mlx", CURRENT, MODELS)).toEqual({ kind: "current" });
    expect(matchRequestedModel("GIGAAM-V4-E2E-RNNT-MLX", CURRENT, MODELS)).toEqual({ kind: "current" });
  });

  it("does not match the current model by an arbitrary substring", () => {
    // The 'med' → 'ggml-medium.bin' class of bug: a fragment of the basename
    // must never resolve to the current model.
    expect(matchRequestedModel("gigaam", CURRENT, MODELS)).toBeNull();
    expect(matchRequestedModel("rnnt", CURRENT, MODELS)).toBeNull();
    expect(matchRequestedModel("med", "/models/ggml-medium.bin", [])).toBeNull();
  });

  it("matches the current model by its full path", () => {
    expect(matchRequestedModel(CURRENT, CURRENT, MODELS)).toEqual({ kind: "current" });
  });

  it("hot-swaps to an installed model matched by id", () => {
    const result = matchRequestedModel("whisper-cpp-small", CURRENT, MODELS);
    expect(result).toEqual({ kind: "swap", path: MODELS[0]?.path });
  });

  it("hot-swaps to an installed model matched by basename", () => {
    const result = matchRequestedModel("ggml-small.bin", CURRENT, MODELS);
    expect(result).toEqual({ kind: "swap", path: MODELS[0]?.path });
  });

  it("hot-swaps to an installed model matched by its label (✓ suffix stripped)", () => {
    const result = matchRequestedModel("Whisper Small (GGUF, ~244 MB)", CURRENT, MODELS);
    expect(result).toEqual({ kind: "swap", path: MODELS[0]?.path });
  });

  it("hot-swaps to a local MLX model matched by its org/name key", () => {
    const result = matchRequestedModel("aystream/GigaAM-v4-e2e-rnnt-mlx", "/other/model.gguf", MODELS);
    expect(result).toEqual({ kind: "swap", path: CURRENT });
  });

  it("rejects a model that is not in the list", () => {
    expect(matchRequestedModel("definitely-not-a-model", CURRENT, MODELS)).toBeNull();
  });

  it("rejects a remote model that was never downloaded", () => {
    // whisper-cpp-tiny is in the list but installed=false: hot-swap is impossible.
    expect(matchRequestedModel("whisper-cpp-tiny", CURRENT, MODELS)).toBeNull();
    expect(matchRequestedModel("ggml-tiny.bin", CURRENT, MODELS)).toBeNull();
  });

  it("prefers the current model over a list match", () => {
    // MODELS[2] is the current model's own list entry (matched here by its
    // org/name key): an exact match on the current model is never a swap.
    expect(matchRequestedModel("aystream/GigaAM-v4-e2e-rnnt-mlx", CURRENT, MODELS)).toEqual({
      kind: "current",
    });
  });

  it("reports ambiguity when a name matches several installed models", () => {
    const twin: ModelOption = {
      ...MODELS[0]!,
      id: "whisper-cpp-small-copy",
      label: "Whisper Small (GGUF, copy)",
      path: "/elsewhere/ggml-small.bin",
    };
    // Both entries answer to the basename "ggml-small.bin": picking one
    // silently could hot-swap to the wrong model.
    expect(matchRequestedModel("ggml-small.bin", CURRENT, [MODELS[0]!, twin])).toEqual({
      kind: "ambiguous",
      paths: [MODELS[0]!.path, twin.path],
    });
  });

  it("returns null when there is no current model and nothing matches", () => {
    expect(matchRequestedModel("whatever", "", [])).toBeNull();
  });
});