/** Integration tests for the loopback bridge HTTP server (real sockets). */
import { describe, it, expect, afterEach } from "vitest";
import { startBridgeServer, type BridgeDeps, type BridgeServerHandle } from "./bridge.ts";

const BOUNDARY = "----bridgeServerTest1234567890";
const CONTENT_TYPE = `multipart/form-data; boundary=${BOUNDARY}`;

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

function buildTranscribeBody(): Buffer {
  const chunks: Buffer[] = [];
  const fields: { name: string; filename?: string; data: string }[] = [
    { name: "file", filename: "dictation.wav", data: "" },
    { name: "model", data: "" },
    { name: "response_format", data: "json" },
  ];
  for (const field of fields) {
    chunks.push(Buffer.from(`--${BOUNDARY}\r\n`, "utf8"));
    let disposition = `Content-Disposition: form-data; name="${field.name}"`;
    if (field.filename !== undefined) disposition += `; filename="${field.filename}"`;
    chunks.push(Buffer.from(`${disposition}\r\n\r\n`, "utf8"));
    if (field.name === "file") {
      chunks.push(buildWav());
    } else {
      chunks.push(Buffer.from(field.data, "utf8"));
    }
    chunks.push(Buffer.from("\r\n", "utf8"));
  }
  chunks.push(Buffer.from(`--${BOUNDARY}--\r\n`, "utf8"));
  return Buffer.concat(chunks);
}

function makeDeps(): BridgeDeps {
  return {
    currentModelPath: () => "/models/current/model.gguf",
    listModels: async () => [],
    health: () => ({ engine: "ready", model: "model.gguf" }),
    ensureWorker: async () => ({
      transcribe: async () => "server round trip",
    }),
  };
}

const openHandles: BridgeServerHandle[] = [];

async function startServer(options: { port: number; bodyLimitBytes?: number }): Promise<BridgeServerHandle> {
  const handle = await startBridgeServer(makeDeps(), options);
  openHandles.push(handle);
  return handle;
}

afterEach(async () => {
  while (openHandles.length > 0) {
    const handle = openHandles.pop();
    if (handle) await handle.close();
  }
});

describe("bridge HTTP server", () => {
  it("binds loopback only and answers GET /health", async () => {
    const handle = await startServer({ port: 0 });
    expect(handle.listening()).toBe(true);
    expect(handle.port).toBeGreaterThan(0);
    expect(handle.error()).toBeUndefined();

    const response = await fetch(`http://127.0.0.1:${handle.port}/health`);
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({ ok: true, engine: "ready", model: "model.gguf" });
  });

  it("transcribes a multipart POST and returns exactly {\"text\":...}", async () => {
    const handle = await startServer({ port: 0 });
    const response = await fetch(`http://127.0.0.1:${handle.port}/v1/audio/transcriptions`, {
      method: "POST",
      headers: { "Content-Type": CONTENT_TYPE },
      body: new Uint8Array(buildTranscribeBody()),
    });
    expect(response.status).toBe(200);
    expect(response.headers.get("content-type")).toContain("application/json");
    expect(await response.json()).toEqual({ text: "server round trip" });
  });

  it("also serves /audio/transcriptions (no /v1 prefix)", async () => {
    const handle = await startServer({ port: 0 });
    const response = await fetch(`http://127.0.0.1:${handle.port}/audio/transcriptions`, {
      method: "POST",
      headers: { "Content-Type": CONTENT_TYPE },
      body: new Uint8Array(buildTranscribeBody()),
    });
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({ text: "server round trip" });
  });

  it("rejects bodies over the limit with 413", async () => {
    const handle = await startServer({ port: 0, bodyLimitBytes: 64 });
    const response = await fetch(`http://127.0.0.1:${handle.port}/v1/audio/transcriptions`, {
      method: "POST",
      headers: { "Content-Type": CONTENT_TYPE },
      body: new Uint8Array(Buffer.alloc(200, 0x41)),
    });
    expect(response.status).toBe(413);
    const parsed = (await response.json()) as { error: string };
    expect(parsed.error).toMatch(/limit/i);
  });

  it("rejects a second server on the same port with EADDRINUSE", async () => {
    const handle = await startServer({ port: 0 });
    await expect(startBridgeServer(makeDeps(), { port: handle.port })).rejects.toMatchObject({
      code: "EADDRINUSE",
    });
  });

  it("frees the port on close so it can be rebound", async () => {
    const handle = await startServer({ port: 0 });
    const port = handle.port;
    await handle.close();
    expect(handle.listening()).toBe(false);
    const reopened = await startBridgeServer(makeDeps(), { port });
    openHandles.push(reopened);
    expect(reopened.listening()).toBe(true);
    expect(reopened.port).toBe(port);
  });

  it("returns 404 for unknown routes over HTTP", async () => {
    const handle = await startServer({ port: 0 });
    const response = await fetch(`http://127.0.0.1:${handle.port}/nope`);
    expect(response.status).toBe(404);
  });
});