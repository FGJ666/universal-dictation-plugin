/**
 * Integration tests for the native-mic bridge wiring in backend.ts, driven
 * through the real activate() + bridge HTTP server against a fake Python
 * worker: the busy gate against live panel sessions (finding A) and the
 * per-request model override (finding B).
 */
import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import * as fs from "node:fs";
import * as os from "node:os";
import net from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  fakeChildren,
  resetFakeChildren,
  setDefaultBehavior,
  type FakeChild,
} from "./__test-helpers__/fake-child.ts";
import type { ModelOption } from "./contract.ts";

const fixture = vi.hoisted(() => ({ home: "" }));

// scanLocalMlxModels reads ~/.lmstudio/models: point homedir at a per-test
// fixture so the scanned model list is deterministic.
vi.mock("node:os", async (importOriginal) => {
  const actual = await importOriginal<typeof import("node:os")>();
  const mocked = { ...actual, homedir: () => fixture.home };
  // backend.ts reaches node:os through the default import: point it at the
  // same overridden namespace.
  return { ...mocked, default: mocked };
});

// DictationClient spawns the worker via child_process.spawn; swap in a
// controllable fake so the real backend/bridge wiring still runs.
vi.mock("node:child_process", async () => {
  const helper = await import("./__test-helpers__/fake-child.ts");
  const spawn = (..._args: unknown[]) => helper.spawnFakeChild();
  return { spawn, default: { spawn } };
});

import { activate } from "./backend.ts";

const repoRoot = path.resolve(fileURLToPath(new URL("..", import.meta.url)));
const BOUNDARY = "----bridgeBackendTest9876543210";
const CONTENT_TYPE = `multipart/form-data; boundary=${BOUNDARY}`;

/** A worker that loads, shuts down cleanly and answers batch transcribes —
 * either immediately or by holding the reply until the test releases it. */
let holdTranscribes = false;
let heldTranscribe: { child: FakeChild; request: Record<string, unknown> } | undefined;
function bridgeWorker(request: Record<string, unknown>, child: FakeChild): void {
  if (request.type === "load") child.reply({ type: "loaded", load_ms: 5 });
  else if (request.type === "shutdown") child.emitExit(0, null);
  else if (request.type === "transcribe") {
    if (holdTranscribes) heldTranscribe = { child, request };
    else child.reply({ type: "transcribed", id: request.id, text: "batch text" });
  }
}

function writeSettings(dataDir: string, modelPath: string, bridgePort: number): void {
  fs.writeFileSync(
    path.join(dataDir, "settings.json"),
    JSON.stringify({
      revision: 1,
      replaceBuiltIn: true,
      backend: "whisper-mlx",
      modelPath,
      modelVariant: "large-v3",
      pythonPath: "/usr/bin/python3",
      futureContextMs: 320,
      language: "host",
      preload: false,
      unloadAfterMinutes: 30,
      precision: "float16",
      bridgeEnabled: true,
      bridgePort,
    }),
  );
}

/** A scanned LM Studio model: ~/.lmstudio/models/<org>/<name> with markers. */
function makeScannedModel(home: string, org: string, name: string): string {
  const dir = path.join(home, ".lmstudio", "models", org, name);
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, "config.json"), "{}");
  fs.writeFileSync(path.join(dir, "model.safetensors"), "");
  return dir;
}

async function freePort(): Promise<number> {
  const probe = net.createServer();
  await new Promise<void>((resolve, reject) => {
    probe.once("error", reject);
    probe.listen(0, "127.0.0.1", () => resolve());
  });
  const address = probe.address();
  const port = address && typeof address === "object" ? address.port : 0;
  await new Promise<void>((resolve) => probe.close(() => resolve()));
  return port;
}

async function waitFor(predicate: () => boolean | Promise<boolean>, timeoutMs = 3000): Promise<void> {
  const start = Date.now();
  while (!(await predicate())) {
    if (Date.now() - start > timeoutMs) throw new Error("condition not met within timeout");
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
}

function buildWav(): Buffer {
  const pcm = Buffer.from([0x01, 0x00, 0x02, 0x00]);
  const header = Buffer.alloc(44);
  header.write("RIFF", 0, "latin1");
  header.writeUInt32LE(36 + pcm.length, 4);
  header.write("WAVE", 8, "latin1");
  header.write("fmt ", 12, "latin1");
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(1, 22);
  header.writeUInt32LE(16000, 24);
  header.writeUInt32LE(32000, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write("data", 36, "latin1");
  header.writeUInt32LE(pcm.length, 40);
  return Buffer.concat([header, pcm]);
}

function buildTranscribeBody(model: string): Buffer {
  const chunks: Buffer[] = [];
  const fields: { name: string; filename?: string; data: string | Buffer }[] = [
    { name: "file", filename: "dictation.wav", data: buildWav() },
    { name: "model", data: model },
    { name: "response_format", data: "json" },
  ];
  for (const field of fields) {
    chunks.push(Buffer.from(`--${BOUNDARY}\r\n`, "utf8"));
    let disposition = `Content-Disposition: form-data; name="${field.name}"`;
    if (field.filename !== undefined) disposition += `; filename="${field.filename}"`;
    chunks.push(Buffer.from(`${disposition}\r\n\r\n`, "utf8"));
    chunks.push(Buffer.isBuffer(field.data) ? field.data : Buffer.from(field.data, "utf8"));
    chunks.push(Buffer.from("\r\n", "utf8"));
  }
  chunks.push(Buffer.from(`--${BOUNDARY}--\r\n`, "utf8"));
  return Buffer.concat(chunks);
}

describe("native-mic bridge wiring in the backend", () => {
  let root: string;
  let dataDir: string;
  let swapTarget: string;
  let missingModel: string;
  let bridgePort: number;
  let handlers: Map<string, (input?: unknown) => unknown>;
  let controller: AbortController;
  let dispose: () => Promise<void>;

  const call = (name: string, input?: unknown): unknown =>
    (handlers.get(name) as (input?: unknown) => unknown)(input);
  const status = async (): Promise<any> => (await call("status")) as any;

  async function health(): Promise<{ model: string | null }> {
    const response = await fetch(`http://127.0.0.1:${bridgePort}/health`);
    expect(response.status).toBe(200);
    return (await response.json()) as { model: string | null };
  }

  async function labelOf(modelPath: string): Promise<string> {
    const listed = (await call("list-models")) as { models: ModelOption[] };
    return listed.models.find((model) => model.path === modelPath)?.label ?? "";
  }

  function postTranscribe(model: string): Promise<Response> {
    return fetch(`http://127.0.0.1:${bridgePort}/v1/audio/transcriptions`, {
      method: "POST",
      headers: { "Content-Type": CONTENT_TYPE },
      body: new Uint8Array(buildTranscribeBody(model)),
    });
  }

  beforeEach(async () => {
    resetFakeChildren();
    holdTranscribes = false;
    heldTranscribe = undefined;
    root = fs.mkdtempSync(path.join(os.tmpdir(), "ud-bridge-"));
    dataDir = path.join(root, "data");
    fixture.home = path.join(root, "home");
    fs.mkdirSync(dataDir, { recursive: true });
    fs.mkdirSync(fixture.home, { recursive: true });
    swapTarget = makeScannedModel(fixture.home, "testorg", "swap-target");
    // The persisted model does not exist: modelInstalled and the ✓ marks are
    // observable signals of which path the backend currently considers "the"
    // model (persisted vs. runtime override).
    missingModel = path.join(root, "missing-model");
    bridgePort = await freePort();
    writeSettings(dataDir, missingModel, bridgePort);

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
    setDefaultBehavior(bridgeWorker);
  });

  afterEach(async () => {
    try {
      await dispose();
    } catch {
      /* dispose runs the same shutdown path under test; ignore its rejection */
    }
    fs.rmSync(root, { recursive: true, force: true });
  });

  it("refuses batch transcription with 503 while a panel session is live, and serves again after it ends", async () => {
    await waitFor(async () => (await status()).bridge?.listening === true);
    const started = call("session-start", { owner: "owner-12345678", language: "en" }) as {
      session: string;
    };
    await waitFor(async () => (await status()).engine.state === "ready");
    await waitFor(async () => (await status()).sessionActive === true);
    const engineChildren = fakeChildren().length;

    const busy = await postTranscribe("");
    expect(busy.status).toBe(503);
    expect(await busy.json()).toEqual({ error: "Bridge busy: panel dictation in progress" });

    const swapBlocked = await postTranscribe("testorg/swap-target");
    expect(swapBlocked.status).toBe(503);
    expect(await swapBlocked.json()).toEqual({ error: "Cannot hot-swap model while dictation is active" });

    // The gate fired before the worker was touched: no engine restart.
    expect(fakeChildren()).toHaveLength(engineChildren);

    call("session-cancel", { session: started.session });
    await waitFor(async () => (await status()).sessionActive === false);

    const served = await postTranscribe("");
    expect(served.status).toBe(200);
    expect(await served.json()).toEqual({ text: "batch text" });
    expect(fakeChildren()).toHaveLength(engineChildren);
  });

  it("scopes the model override to one request: panel and bridge agree during, persisted after", async () => {
    await waitFor(async () => (await status()).bridge?.listening === true);

    // Before any request: the persisted (missing) model is what everything reports.
    expect((await status()).modelInstalled).toBe(false);
    expect((await health()).model).toBe("missing-model");
    expect(await labelOf(swapTarget)).not.toContain("✓");

    holdTranscribes = true;
    const pending = postTranscribe("testorg/swap-target");
    await waitFor(() => heldTranscribe !== undefined);

    // While the request runs: the override is visible to panel and bridge...
    expect((await status()).modelInstalled).toBe(true);
    expect((await health()).model).toBe("swap-target");
    expect(await labelOf(swapTarget)).toContain("✓");
    // ...and the persisted setting is untouched.
    expect((await status()).settings.modelPath).toBe(missingModel);

    heldTranscribe!.child.reply({ type: "transcribed", id: heldTranscribe!.request.id, text: "held text" });
    const response = await pending;
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({ text: "held text" });

    // After the request settles: everything reverts to the persisted choice.
    expect((await status()).modelInstalled).toBe(false);
    expect((await health()).model).toBe("missing-model");
    expect(await labelOf(swapTarget)).not.toContain("✓");
    expect((await status()).settings.modelPath).toBe(missingModel);

    // A second swap request restarts the engine again: the first override did
    // not stick (a leaked override would make this a no-op swap).
    holdTranscribes = false;
    const second = await postTranscribe("testorg/swap-target");
    expect(second.status).toBe(200);
    expect(await second.json()).toEqual({ text: "batch text" });
    expect(fakeChildren()).toHaveLength(2);
  });
});
