/**
 * RED tests for the engine exit/restart defect.
 *
 * The Python worker is intentionally shut down (code=0) but the UI is then told
 * the engine crashed: "Python process exited unexpectedly (code=0, signal=null)".
 *
 * These tests drive the *real* exit-emission path — DictationClient's
 * handleProcessExit -> onProcessExit -> backend engine state — against a fake
 * child process whose stdout/stderr/stdin and exit timing the test controls.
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
import { Sessions, type SessionEngine } from "./sessions.ts";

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

describe("engine lifecycle across an intentional worker shutdown", () => {
  let root: string;
  let dataDir: string;
  let modelDir: string;
  let handlers: Map<string, (input?: unknown) => unknown>;
  let controller: AbortController;
  let dispose: () => Promise<void>;

  const call = (name: string, input?: unknown): unknown =>
    (handlers.get(name) as (input?: unknown) => unknown)(input);
  const status = async (): Promise<any> => (await call("status")) as any;

  beforeEach(async () => {
    resetFakeChildren();
    root = fs.mkdtempSync(path.join(os.tmpdir(), "ud-engine-"));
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
    try {
      await dispose();
    } catch {
      /* dispose runs the same shutdown path under test; ignore its rejection */
    }
    fs.rmSync(root, { recursive: true, force: true });
  });

  it("restart-engine ends 'ready' with no error even though the previous worker exits cleanly", async () => {
    setDefaultBehavior(cleanWorker);
    await call("warm");
    await flush();
    expect((await status()).engine.state).toBe("ready");

    // The previous worker is being torn down: its clean exit is still in flight.
    const previous = lastFakeChild()!;
    previous.killed = true;

    await call("restart-engine");
    await flush();
    expect((await status()).engine.state).toBe("ready");

    // The intentional shutdown finally delivers its clean exit (code 0).
    previous.emitExit(0, null);
    await flush();

    const engine = (await status()).engine;
    expect(engine.state).toBe("ready");
    expect(engine.error).toBeUndefined();
  });

  it("a previously stopped worker's exit does not clear the current engine", async () => {
    setDefaultBehavior(cleanWorker);
    await call("warm");
    await flush();

    const previous = lastFakeChild()!;
    previous.killed = true;
    await call("restart-engine");
    await flush();

    const started = (await call("session-start", { owner: "owner-abcdefgh", language: "en" })) as { session: string };
    await flush();

    // The old worker's exit arrives after the new engine has taken over.
    previous.emitExit(0, null);
    await flush();

    const audio = Buffer.from(new Int16Array([1, 2, 3, 4]).buffer).toString("base64");
    const push = () => call("session-push", { session: started.session, audio, have: 0 });
    expect(push).not.toThrow();
  });

  it("an abnormal worker exit reports the tail of its stderr, not just code/signal", async () => {
    setDefaultBehavior(cleanWorker);
    await call("warm");
    await flush();

    const worker = lastFakeChild()!;
    worker.writeStderr(
      "2026-01-01 00:00:00 INFO starting worker\n" +
        "Traceback (most recent call last):\n" +
        "OSError: [Errno 28] No space left on device\n"
    );
    await flush();
    worker.emitExit(1, null);
    await flush();

    const engine = (await status()).engine;
    expect(engine.state).toBe("error");
    expect(engine.error).toContain("OSError");
    expect(engine.error).toContain("No space left on device");
  });
});

describe("sessions watchdog when the engine is gone", () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it("does not let 'Engine not running' escape the interval callback", async () => {
    vi.useFakeTimers();

    let engineGone = false;
    const engine: SessionEngine = {
      ensure: async () => {},
      post: (request) => {
        if (request.type === "start") return;
        if (engineGone) throw new Error("Engine not running");
      },
      keepAlive: () => {},
    };
    const sessions = new Sessions({
      engine,
      configuration: () => ({
        config: { modelPath: "/model", futureContextMs: 320, precision: "float16" },
        language: "en",
      }),
    });

    sessions.start("owner-12345678");
    await vi.advanceTimersByTimeAsync(0);
    // The engine vanishes while the session is still active.
    engineGone = true;

    let escaped: unknown;
    try {
      // Let the 2s watchdog tick past the idle timeout and try to reach the engine.
      vi.advanceTimersByTime(20_000);
    } catch (error) {
      escaped = error;
    }
    expect(escaped).toBeUndefined();

    engineGone = false;
    try {
      sessions.dispose();
    } catch {
      /* the same defect; the assertion above is the signal */
    }
  });
});
