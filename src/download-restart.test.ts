/**
 * Regression tests for the built-in GGUF download / engine-restart defect.
 *
 * `download-model` used to write the .bin, repoint settings.modelPath at it and
 * save, but never restart the running engine. Dictation therefore kept using
 * the *previous* model (e.g. MLX) while the status card described the new one.
 *
 * These tests drive activate()'s real handlers against the controllable fake
 * worker (see __test-helpers__/fake-child.ts) and a stubbed global fetch, so the
 * genuine DictationClient lifecycle runs underneath.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import {
  fakeChildren,
  lastFakeChild,
  resetFakeChildren,
  setDefaultBehavior,
  type FakeChild,
} from "./__test-helpers__/fake-child.ts";

// DictationClient spawns the worker via child_process.spawn; swap in a
// controllable fake so the real DictationClient logic still runs.
vi.mock("node:child_process", async () => {
  const helper = await import("./__test-helpers__/fake-child.ts");
  const spawn = (..._args: unknown[]) => helper.spawnFakeChild();
  return { spawn, default: { spawn } };
});

import { activate } from "./backend.ts";

const repoRoot = path.resolve(fileURLToPath(new URL("..", import.meta.url)));

const tick = () => new Promise<void>((resolve) => process.nextTick(resolve));
async function flush(times = 12): Promise<void> {
  for (let i = 0; i < times; i++) await tick();
}

/** A well-behaved worker: loads on request, exits 0 on shutdown. */
function cleanWorker(request: Record<string, unknown>, child: FakeChild): void {
  if (request.type === "load") child.reply({ type: "loaded", load_ms: 5 });
  else if (request.type === "shutdown") child.emitExit(0, null);
}

function writeSettings(dataDir: string, modelDir: string): void {
  fs.writeFileSync(
    path.join(dataDir, "settings.json"),
    JSON.stringify({
      revision: 1,
      replaceBuiltIn: true,
      backend: "whisper-mlx",
      modelPath: modelDir,
      modelVariant: "large-v3",
      pythonPath: "/usr/bin/python3",
      futureContextMs: 320,
      language: "host",
      preload: false,
      unloadAfterMinutes: 30,
      precision: "float16",
      bridgeEnabled: false,
    })
  );
}

function makeModelDir(root: string, name: string): string {
  const dir = path.join(root, name);
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, "config.json"), "{}");
  fs.writeFileSync(path.join(dir, "model.safetensors"), "");
  return dir;
}

/** A fetch stub resolving a successful model download carrying `bytes`. */
function stubSuccessfulDownload(bytes: Buffer): void {
  const body = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => ({ ok: true, status: 200, arrayBuffer: async () => body }))
  );
}

describe("download-model", () => {
  let root: string;
  let dataDir: string;
  let modelDir: string;
  let handlers: Map<string, (input?: unknown) => unknown>;
  let controller: AbortController;
  let dispose: () => Promise<void>;

  const call = (name: string, input?: unknown): unknown =>
    (handlers.get(name) as (input?: unknown) => unknown)(input);
  const status = async (): Promise<any> => (await call("status")) as any;
  const downloadPath = () => path.join(dataDir, "models", "ggml-tiny.bin");

  beforeEach(async () => {
    resetFakeChildren();
    root = fs.mkdtempSync(path.join(os.tmpdir(), "ud-download-"));
    dataDir = path.join(root, "data");
    fs.mkdirSync(dataDir, { recursive: true });
    modelDir = makeModelDir(root, "model");
    writeSettings(dataDir, modelDir);

    handlers = new Map();
    controller = new AbortController();
    const ctx = {
      manifest: {},
      directory: repoRoot,
      dataDirectory: dataDir,
      signal: controller.signal,
      cleanup: () => {},
      events: { on: () => () => {}, emit: () => {} },
      handle(name: string, fn: (input?: unknown) => unknown) {
        handlers.set(name, fn);
        return () => handlers.delete(name);
      },
    };
    dispose = (await activate(ctx as never)) as () => Promise<void>;
  });

  afterEach(async () => {
    vi.unstubAllGlobals();
    try {
      await dispose();
    } catch {
      /* dispose runs the same shutdown path under test; ignore its rejection */
    }
    fs.rmSync(root, { recursive: true, force: true });
  });

  it("restarts a running engine and reports the new modelPath with no error", async () => {
    setDefaultBehavior(cleanWorker);
    await call("warm");
    await flush();
    expect((await status()).engine.state).toBe("ready");
    const previous = lastFakeChild()!;

    stubSuccessfulDownload(Buffer.from("GGUF-DATA"));
    const result = (await call("download-model", { modelId: "whisper-cpp-tiny" })) as any;

    // A fresh worker was spawned to load the newly downloaded model.
    expect(fakeChildren().length).toBe(2);
    expect(lastFakeChild()).not.toBe(previous);
    expect(result.settings.modelPath).toBe(downloadPath());
    expect(result.modelInstalled).toBe(true);
    expect(result.engine.state).toBe("ready");
    expect(result.engine.error).toBeUndefined();

    // The previous worker's clean exit finally arrives; it must not flip the
    // live engine into 'error'.
    previous.emitExit(0, null);
    await flush();
    const engine = (await status()).engine;
    expect(engine.state).toBe("ready");
    expect(engine.error).toBeUndefined();
  });

  it("persists settings without spawning a worker when no engine is running", async () => {
    setDefaultBehavior(cleanWorker);
    expect((await status()).engine.state).toBe("unloaded");

    stubSuccessfulDownload(Buffer.from("GGUF-DATA"));
    const result = (await call("download-model", { modelId: "whisper-cpp-tiny" })) as any;
    await flush();

    expect(fakeChildren().length).toBe(0);
    expect(result.settings.modelPath).toBe(downloadPath());
    expect(result.engine.state).toBe("unloaded");

    const onDisk = JSON.parse(fs.readFileSync(path.join(dataDir, "settings.json"), "utf8"));
    expect(onDisk.modelPath).toBe(downloadPath());
  });

  it("leaves settings and the previous engine untouched when the download fails", async () => {
    setDefaultBehavior(cleanWorker);
    await call("warm");
    await flush();
    const previous = lastFakeChild()!;
    const before = (await status()).settings.modelPath;
    const beforeRevision = (await status()).settings.revision;

    vi.stubGlobal("fetch", vi.fn(async () => ({ ok: false, status: 500 })));
    await expect(call("download-model", { modelId: "whisper-cpp-tiny" })).rejects.toThrow();
    await flush();

    expect(fs.existsSync(downloadPath())).toBe(false);
    expect(lastFakeChild()).toBe(previous);

    const after = await status();
    expect(after.settings.modelPath).toBe(before);
    expect(after.settings.revision).toBe(beforeRevision);
    expect(after.engine.state).toBe("ready");

    const onDisk = JSON.parse(fs.readFileSync(path.join(dataDir, "settings.json"), "utf8"));
    expect(onDisk.modelPath).toBe(before);
  });
});
