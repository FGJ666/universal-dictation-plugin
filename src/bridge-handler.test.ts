/**
 * Unit tests for the bridge request handler with a stubbed worker: status
 * mapping, model-field semantics, health, routing and the 1 MiB response cap.
 */
import { describe, it, expect, vi } from "vitest";
import {
  createBridgeHandler,
  BRIDGE_RESPONSE_LIMIT,
  type BridgeDeps,
  type BridgeHttpRequest,
  type BridgeWorker,
} from "./bridge.ts";
import { TranscribeTimeoutError } from "./dictation-client.ts";
import { MAX_BATCH_PCM_BYTES, type ModelOption } from "./contract.ts";

const BOUNDARY = "----bridgeBoundaryTest1234567890";
const CONTENT_TYPE = `multipart/form-data; boundary=${BOUNDARY}`;
const CURRENT_MODEL = "/models/current/model.gguf";

const MODELS: ModelOption[] = [
  {
    id: "whisper-cpp-small",
    label: "Whisper Small (GGUF, ~244 MB) ✓",
    path: "/models/downloaded/ggml-small.bin",
    backend: "whisper-cpp",
    variant: "small",
    installed: true,
    source: "remote",
  },
  {
    id: "whisper-cpp-tiny",
    label: "Whisper Tiny (GGUF, ~75 MB)",
    path: "/models/downloaded/ggml-tiny.bin",
    backend: "whisper-cpp",
    variant: "tiny",
    installed: false,
    source: "remote",
  },
];

/** A valid 44-byte-header WAV around the given PCM bytes. */
function buildWav(pcm: Buffer): Buffer {
  const header = Buffer.alloc(44);
  header.write("RIFF", 0, "latin1");
  header.writeUInt32LE(36 + pcm.length, 4);
  header.write("WAVE", 8, "latin1");
  header.write("fmt ", 12, "latin1");
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20); // PCM
  header.writeUInt16LE(1, 22); // mono
  header.writeUInt32LE(16000, 24);
  header.writeUInt32LE(32000, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write("data", 36, "latin1");
  header.writeUInt32LE(pcm.length, 40);
  return Buffer.concat([header, pcm]);
}

function buildBody(fields: { name: string; filename?: string; data: Buffer | string }[]): Buffer {
  const chunks: Buffer[] = [];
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

const PCM = Buffer.from([0x01, 0x00, 0x02, 0x00, 0x03, 0x00]);

function transcribeRequest(overrides: Partial<BridgeHttpRequest> = {}): BridgeHttpRequest {
  return {
    method: "POST",
    path: "/v1/audio/transcriptions",
    contentType: CONTENT_TYPE,
    body: buildBody([
      { name: "file", filename: "dictation.wav", data: buildWav(PCM) },
      { name: "model", data: "" },
      { name: "response_format", data: "json" },
    ]),
    ...overrides,
  };
}

interface StubState {
  ensureWorkerCalls: (string | undefined)[];
  transcribeCalls: { pcmBase64: string; language: string }[];
  workerText: string;
  workerError?: Error;
}

function makeDeps(state: Partial<StubState> = {}, models: readonly ModelOption[] = MODELS): BridgeDeps & { state: StubState } {
  const full: StubState = {
    ensureWorkerCalls: [],
    transcribeCalls: [],
    workerText: "hello world",
    ...state,
  };
  const worker: BridgeWorker = {
    transcribe: async (pcmBase64: string, language: string) => {
      full.transcribeCalls.push({ pcmBase64, language });
      if (full.workerError) throw full.workerError;
      return full.workerText;
    },
  };
  const deps: BridgeDeps = {
    currentModelPath: () => CURRENT_MODEL,
    listModels: async () => models,
    health: () => ({ engine: "ready", model: "model.gguf" }),
    sessionActive: () => false,
    ensureWorker: async (modelPath?: string) => {
      full.ensureWorkerCalls.push(modelPath);
      return worker;
    },
    restoreModelOverride: () => {},
  };
  return Object.assign(deps, { state: full });
}

describe("bridge handler: routing", () => {
  it("answers GET /health with ok, engine state and the current model label", async () => {
    const deps = makeDeps();
    const handler = createBridgeHandler(deps);
    const response = await handler({ method: "GET", path: "/health", contentType: "", body: Buffer.alloc(0) });
    expect(response.status).toBe(200);
    expect(JSON.parse(response.body)).toEqual({ ok: true, engine: "ready", model: "model.gguf" });
  });

  it("answers GET /v1/health as well", async () => {
    const handler = createBridgeHandler(makeDeps());
    const response = await handler({ method: "GET", path: "/v1/health", contentType: "", body: Buffer.alloc(0) });
    expect(response.status).toBe(200);
    expect(JSON.parse(response.body).ok).toBe(true);
  });

  it("reports a null model label when no model is configured", async () => {
    const deps = makeDeps();
    deps.health = () => ({ engine: "unloaded", model: null });
    const handler = createBridgeHandler(deps);
    const response = await handler({ method: "GET", path: "/health", contentType: "", body: Buffer.alloc(0) });
    expect(JSON.parse(response.body)).toEqual({ ok: true, engine: "unloaded", model: null });
  });

  it("accepts both /v1/audio/transcriptions and /audio/transcriptions", async () => {
    const handler = createBridgeHandler(makeDeps());
    for (const route of ["/v1/audio/transcriptions", "/audio/transcriptions"]) {
      const response = await handler(transcribeRequest({ path: route }));
      expect(response.status).toBe(200);
      expect(JSON.parse(response.body)).toEqual({ text: "hello world" });
    }
  });

  it("tolerates a trailing slash on the route", async () => {
    const handler = createBridgeHandler(makeDeps());
    const response = await handler(transcribeRequest({ path: "/v1/audio/transcriptions/" }));
    expect(response.status).toBe(200);
  });

  it("returns 404 for unknown routes", async () => {
    const handler = createBridgeHandler(makeDeps());
    const response = await handler({ method: "GET", path: "/v1/models", contentType: "", body: Buffer.alloc(0) });
    expect(response.status).toBe(404);
    expect(JSON.parse(response.body).error).toBeTruthy();
  });

  it("returns 405 for a non-POST on the transcription route", async () => {
    const handler = createBridgeHandler(makeDeps());
    const response = await handler({ method: "GET", path: "/v1/audio/transcriptions", contentType: "", body: Buffer.alloc(0) });
    expect(response.status).toBe(405);
  });
});

describe("bridge handler: transcription", () => {
  it("returns exactly {\"text\":...} with the worker's text and forwards the raw PCM", async () => {
    const deps = makeDeps();
    const handler = createBridgeHandler(deps);
    const response = await handler(transcribeRequest());
    expect(response.status).toBe(200);
    expect(response.contentType).toBe("application/json");
    expect(JSON.parse(response.body)).toEqual({ text: "hello world" });
    // The worker receives the base64 of the 'data' chunk bytes (not the header).
    expect(deps.state.transcribeCalls).toHaveLength(1);
    expect(deps.state.transcribeCalls[0]?.pcmBase64).toBe(PCM.toString("base64"));
    expect(deps.state.transcribeCalls[0]?.language).toBe("");
    // Empty model => current model, no hot-swap.
    expect(deps.state.ensureWorkerCalls).toEqual([undefined]);
  });

  it("forwards the language field to the worker", async () => {
    const deps = makeDeps();
    const handler = createBridgeHandler(deps);
    const body = buildBody([
      { name: "file", filename: "dictation.wav", data: buildWav(PCM) },
      { name: "model", data: "" },
      { name: "language", data: "ru" },
    ]);
    const response = await handler(transcribeRequest({ body }));
    expect(response.status).toBe(200);
    expect(deps.state.transcribeCalls[0]?.language).toBe("ru");
  });

  it("uses the current model for a model matching its basename case-insensitively", async () => {
    const deps = makeDeps();
    const handler = createBridgeHandler(deps);
    const body = buildBody([
      { name: "file", filename: "dictation.wav", data: buildWav(PCM) },
      { name: "model", data: "MODEL.GGUF" },
    ]);
    const response = await handler(transcribeRequest({ body }));
    expect(response.status).toBe(200);
    expect(deps.state.ensureWorkerCalls).toEqual([undefined]);
  });

  it("hot-swaps to an installed model from the selector list without touching persisted settings", async () => {
    const deps = makeDeps();
    const handler = createBridgeHandler(deps);
    const body = buildBody([
      { name: "file", filename: "dictation.wav", data: buildWav(PCM) },
      { name: "model", data: "whisper-cpp-small" },
    ]);
    const response = await handler(transcribeRequest({ body }));
    expect(response.status).toBe(200);
    expect(deps.state.ensureWorkerCalls).toEqual(["/models/downloaded/ggml-small.bin"]);
    // The handler only ever asks for a worker; persisting is the caller's job
    // and the bridge never persists (runtime override only).
  });

  it("returns 400 with a pick-in-settings hint for an unknown model", async () => {
    const deps = makeDeps();
    const handler = createBridgeHandler(deps);
    const body = buildBody([
      { name: "file", filename: "dictation.wav", data: buildWav(PCM) },
      { name: "model", data: "some-random-model" },
    ]);
    const response = await handler(transcribeRequest({ body }));
    expect(response.status).toBe(400);
    expect(JSON.parse(response.body).error).toBe("model 'some-random-model' not found; pick it in Universal Dictation settings");
    expect(deps.state.ensureWorkerCalls).toHaveLength(0);
  });

  it("returns 400 when the file part is missing", async () => {
    const handler = createBridgeHandler(makeDeps());
    const body = buildBody([{ name: "model", data: "" }]);
    const response = await handler(transcribeRequest({ body }));
    expect(response.status).toBe(400);
    expect(JSON.parse(response.body).error).toMatch(/file/i);
  });

  it("returns 400 for a garbage (non-multipart) body", async () => {
    const handler = createBridgeHandler(makeDeps());
    const response = await handler(
      transcribeRequest({ contentType: "application/octet-stream", body: Buffer.from("not multipart", "utf8") }),
    );
    expect(response.status).toBe(400);
  });

  it("returns 400 with a clear message for an invalid WAV", async () => {
    const handler = createBridgeHandler(makeDeps());
    const body = buildBody([
      { name: "file", filename: "dictation.wav", data: Buffer.from("RIFF....AVI " + "x".repeat(36), "latin1") },
      { name: "model", data: "" },
    ]);
    const response = await handler(transcribeRequest({ body }));
    expect(response.status).toBe(400);
    expect(JSON.parse(response.body).error).toBeTruthy();
  });

  it("maps a worker transcribe error to 502", async () => {
    const deps = makeDeps({ workerError: new Error("CUDA went boom") });
    const handler = createBridgeHandler(deps);
    const response = await handler(transcribeRequest());
    expect(response.status).toBe(502);
    expect(JSON.parse(response.body)).toEqual({ error: "CUDA went boom" });
  });

  it("maps a worker timeout to 504", async () => {
    const deps = makeDeps({ workerError: new TranscribeTimeoutError() });
    const handler = createBridgeHandler(deps);
    const response = await handler(transcribeRequest());
    expect(response.status).toBe(504);
    expect(JSON.parse(response.body).error).toMatch(/timed out/i);
  });

  it("maps an ensureWorker failure (engine could not start) to 502", async () => {
    const deps = makeDeps();
    deps.ensureWorker = async () => {
      throw new Error("No suitable Python >=3.13 found.");
    };
    const handler = createBridgeHandler(deps);
    const response = await handler(transcribeRequest());
    expect(response.status).toBe(502);
    expect(JSON.parse(response.body).error).toMatch(/Python/i);
  });

  it("caps the response body at 1 MiB, still valid {\"text\":...}", async () => {
    const huge = "x".repeat(BRIDGE_RESPONSE_LIMIT + 5000);
    const deps = makeDeps({ workerText: huge });
    const handler = createBridgeHandler(deps);
    const response = await handler(transcribeRequest());
    expect(response.status).toBe(200);
    expect(Buffer.byteLength(response.body)).toBeLessThanOrEqual(BRIDGE_RESPONSE_LIMIT);
    const parsed = JSON.parse(response.body) as { text: string };
    expect(parsed.text.length).toBeGreaterThan(0);
    expect(parsed.text.length).toBeLessThan(huge.length);
  });
});

describe("bridge handler: serialization", () => {
  it("runs concurrent transcription requests one at a time (no swap races)", async () => {
    let active = 0;
    let maxActive = 0;
    const deps = makeDeps();
    deps.ensureWorker = async (modelPath?: string) => {
      deps.state.ensureWorkerCalls.push(modelPath);
      return {
        transcribe: async () => {
          active += 1;
          maxActive = Math.max(maxActive, active);
          await new Promise((resolve) => setTimeout(resolve, 20));
          active -= 1;
          return "done";
        },
      };
    };
    const handler = createBridgeHandler(deps);
    const requests = Array.from({ length: 4 }, () => transcribeRequest());
    const responses = await Promise.all(requests.map((request) => handler(request)));
    expect(responses.every((response) => response.status === 200)).toBe(true);
    expect(maxActive).toBe(1);
  });
});

describe("bridge handler: busy gate", () => {
  it("answers 503 while a panel streaming session is live, without touching the worker", async () => {
    const deps = makeDeps();
    deps.sessionActive = () => true;
    const handler = createBridgeHandler(deps);
    const response = await handler(transcribeRequest());
    expect(response.status).toBe(503);
    expect(JSON.parse(response.body)).toEqual({ error: "Bridge busy: panel dictation in progress" });
    expect(deps.state.ensureWorkerCalls).toHaveLength(0);
    expect(deps.state.transcribeCalls).toHaveLength(0);
  });

  it("refuses a model hot-swap with a dedicated message while dictation is active", async () => {
    const deps = makeDeps();
    deps.sessionActive = () => true;
    const handler = createBridgeHandler(deps);
    const body = buildBody([
      { name: "file", filename: "dictation.wav", data: buildWav(PCM) },
      { name: "model", data: "whisper-cpp-small" },
    ]);
    const response = await handler(transcribeRequest({ body }));
    expect(response.status).toBe(503);
    expect(JSON.parse(response.body)).toEqual({ error: "Cannot hot-swap model while dictation is active" });
    expect(deps.state.ensureWorkerCalls).toHaveLength(0);
  });
});

describe("bridge handler: per-request model override", () => {
  it("restores the model override when the request settles successfully", async () => {
    const deps = makeDeps();
    const restoreModelOverride = vi.fn();
    deps.restoreModelOverride = restoreModelOverride;
    const handler = createBridgeHandler(deps);
    const body = buildBody([
      { name: "file", filename: "dictation.wav", data: buildWav(PCM) },
      { name: "model", data: "whisper-cpp-small" },
    ]);
    const response = await handler(transcribeRequest({ body }));
    expect(response.status).toBe(200);
    expect(deps.state.ensureWorkerCalls).toEqual(["/models/downloaded/ggml-small.bin"]);
    expect(restoreModelOverride).toHaveBeenCalledTimes(1);
  });

  it("restores the model override even when transcription fails", async () => {
    const deps = makeDeps({ workerError: new Error("CUDA went boom") });
    const restoreModelOverride = vi.fn();
    deps.restoreModelOverride = restoreModelOverride;
    const handler = createBridgeHandler(deps);
    const response = await handler(transcribeRequest());
    expect(response.status).toBe(502);
    expect(restoreModelOverride).toHaveBeenCalledTimes(1);
  });
});

describe("bridge handler: PCM cap", () => {
  function wavRequest(pcm: Buffer): BridgeHttpRequest {
    return transcribeRequest({
      body: buildBody([
        { name: "file", filename: "dictation.wav", data: buildWav(pcm) },
        { name: "model", data: "" },
      ]),
    });
  }

  it("rejects PCM over the 10 minute limit with 413 before the worker round-trip", async () => {
    const deps = makeDeps();
    const handler = createBridgeHandler(deps);
    const response = await handler(wavRequest(Buffer.alloc(MAX_BATCH_PCM_BYTES + 2)));
    expect(response.status).toBe(413);
    expect(JSON.parse(response.body)).toEqual({ error: "Audio exceeds the 10 minute limit" });
    expect(deps.state.ensureWorkerCalls).toHaveLength(0);
    expect(deps.state.transcribeCalls).toHaveLength(0);
  });

  it("accepts PCM of exactly the 10 minute limit", async () => {
    const deps = makeDeps();
    const handler = createBridgeHandler(deps);
    const response = await handler(wavRequest(Buffer.alloc(MAX_BATCH_PCM_BYTES)));
    expect(response.status).toBe(200);
    expect(deps.state.transcribeCalls).toHaveLength(1);
  });
});

describe("bridge handler: ambiguous model name", () => {
  it("answers 400 when the name matches several installed models", async () => {
    const twin: ModelOption = {
      ...MODELS[0]!,
      id: "whisper-cpp-small-copy",
      label: "Whisper Small (GGUF, copy)",
      path: "/models/downloaded/other/ggml-small.bin",
    };
    const deps = makeDeps({}, [MODELS[0]!, twin]);
    const handler = createBridgeHandler(deps);
    const body = buildBody([
      { name: "file", filename: "dictation.wav", data: buildWav(PCM) },
      { name: "model", data: "ggml-small.bin" },
    ]);
    const response = await handler(transcribeRequest({ body }));
    expect(response.status).toBe(400);
    expect(JSON.parse(response.body).error).toMatch(/multiple installed models/i);
    expect(deps.state.ensureWorkerCalls).toHaveLength(0);
  });
});

describe("bridge handler: overall deadline", () => {
  it("answers 504 when the engine never becomes ready within the budget", async () => {
    const deps = makeDeps();
    // A cold start that never delivers 'loaded' — the gap the client's own
    // transcribe timer cannot cover because it arms only after ensureWorker.
    deps.ensureWorker = () => new Promise<BridgeWorker>(() => {});
    const handler = createBridgeHandler(deps, { requestTimeoutMs: 30 });
    await expect(handler(transcribeRequest())).rejects.toMatchObject({
      status: 504,
      message: "Transcription timed out",
    });
  });

  it("clears its deadline timer once the request settles (no leaks)", async () => {
    vi.useFakeTimers();
    try {
      const handler = createBridgeHandler(makeDeps(), { requestTimeoutMs: 60_000 });
      const response = await handler(transcribeRequest());
      expect(response.status).toBe(200);
      expect(vi.getTimerCount()).toBe(0);
    } finally {
      vi.useRealTimers();
    }
  });

  it("clears its deadline timer when the deadline fires (no leaks)", async () => {
    vi.useFakeTimers();
    try {
      const deps = makeDeps();
      deps.ensureWorker = () => new Promise<BridgeWorker>(() => {});
      const handler = createBridgeHandler(deps, { requestTimeoutMs: 1_000 });
      const pending = handler(transcribeRequest());
      // Attach the rejection expectation before firing the timer, so the
      // rejection is never briefly unhandled.
      const expectation = expect(pending).rejects.toMatchObject({ status: 504 });
      await vi.advanceTimersByTimeAsync(1_000);
      await expectation;
      expect(vi.getTimerCount()).toBe(0);
    } finally {
      vi.useRealTimers();
    }
  });
});