/** Integration tests for the loopback bridge HTTP server (real sockets). */
import { describe, it, expect, afterEach } from "vitest";
import net from "node:net";
import { EventEmitter } from "node:events";
import type { IncomingMessage } from "node:http";
import { startBridgeServer, readBody, type BridgeDeps, type BridgeServerHandle } from "./bridge.ts";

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
    sessionActive: () => false,
    ensureWorker: async () => ({
      transcribe: async () => "server round trip",
    }),
    restoreModelOverride: () => {},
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

/** Minimal raw HTTP/1.1 GET over a plain socket with full control of the Host
 * header (fetch refuses to let tests override it). */
function rawRequest(port: number, path: string, hostHeader: string | null): Promise<{ status: number; body: string }> {
  return new Promise((resolve, reject) => {
    const socket = net.createConnection(port, "127.0.0.1");
    socket.setEncoding("latin1");
    let raw = "";
    socket.on("data", (chunk: string) => {
      raw += chunk;
    });
    socket.on("end", () => {
      const [head = "", ...rest] = raw.split("\r\n\r\n");
      resolve({ status: Number(head.split(" ")[1]), body: rest.join("\r\n\r\n") });
    });
    socket.on("error", reject);
    const hostLine = hostHeader === null ? "" : `Host: ${hostHeader}\r\n`;
    socket.write(`GET ${path} HTTP/1.1\r\n${hostLine}Connection: close\r\n\r\n`);
  });
}

function fakeRequest(headers: Record<string, string>): IncomingMessage {
  const events = new EventEmitter();
  return Object.assign(events, { headers }) as unknown as IncomingMessage;
}

describe("readBody (unit)", () => {
  it("rejects an oversized declared body with 413 without reading it", async () => {
    const req = fakeRequest({ "content-length": "1000" });
    await expect(readBody(req, 64)).rejects.toMatchObject({ status: 413 });
  });

  it("rejects a body that overflows mid-stream", async () => {
    const req = fakeRequest({});
    const pending = readBody(req, 8);
    req.emit("data", Buffer.alloc(4, 0x41));
    req.emit("data", Buffer.alloc(8, 0x41));
    await expect(pending).rejects.toMatchObject({ status: 413 });
  });

  it("resolves with the buffered bytes on a normal end", async () => {
    const req = fakeRequest({});
    const pending = readBody(req, 64);
    req.emit("data", Buffer.from("abc"));
    req.emit("end");
    await expect(pending).resolves.toEqual(Buffer.from("abc"));
  });

  it("rejects when the client vanishes mid-upload instead of hanging", async () => {
    const req = fakeRequest({});
    const pending = readBody(req, 64);
    req.emit("data", Buffer.from("abc"));
    req.emit("close");
    await expect(pending).rejects.toThrow(/closed/i);
  });
});

describe("bridge HTTP server: Host header guard", () => {
  it("rejects a foreign Host with 403 (DNS-rebinding protection)", async () => {
    const handle = await startServer({ port: 0 });
    const rejected = await rawRequest(handle.port, "/health", "evil.example.com");
    expect(rejected.status).toBe(403);
    expect(JSON.parse(rejected.body)).toEqual({ error: "Forbidden Host header" });
  });

  it("rejects a Host naming the wrong port, and a request with no Host at all", async () => {
    const handle = await startServer({ port: 0 });
    const wrongPort = await rawRequest(handle.port, "/health", `127.0.0.1:${handle.port + 1}`);
    expect(wrongPort.status).toBe(403);
    // Node's own parser rejects a Host-less HTTP/1.1 request with 400 before
    // the guard ever sees it; either way it never reaches a 2xx response.
    const missing = await rawRequest(handle.port, "/health", null);
    expect([400, 403]).toContain(missing.status);
  });

  it("accepts Host: 127.0.0.1:<port> and Host: localhost:<port>", async () => {
    const handle = await startServer({ port: 0 });
    const loopback = await rawRequest(handle.port, "/health", `127.0.0.1:${handle.port}`);
    expect(loopback.status).toBe(200);
    const localhost = await rawRequest(handle.port, "/health", `localhost:${handle.port}`);
    expect(localhost.status).toBe(200);
  });
});

describe("bridge HTTP server: oversized uploads", () => {
  it("responds 413 and destroys the request so the upload stops", async () => {
    const handle = await startServer({ port: 0, bodyLimitBytes: 64 });
    const socket = net.createConnection(handle.port, "127.0.0.1");
    socket.setEncoding("latin1");
    // The client never closes on its own: any 'close' is server-initiated.
    socket.on("error", () => {});
    const outcome = await new Promise<{ saw413: boolean; closed: boolean }>((resolve) => {
      let raw = "";
      let saw413 = false;
      socket.on("data", (chunk: string) => {
        raw += chunk;
        if (/ 413 /.test(raw)) saw413 = true;
      });
      socket.on("close", () => resolve({ saw413, closed: true }));
      // Declare a body far over the limit, send a slice of it, then stall.
      socket.write(
        `POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1:${handle.port}\r\n` +
          `Content-Type: ${CONTENT_TYPE}\r\nContent-Length: 100000\r\n\r\n` +
          Buffer.alloc(32, 0x41),
      );
      setTimeout(() => resolve({ saw413, closed: false }), 1500);
    });
    socket.destroy();
    expect(outcome.saw413).toBe(true);
    expect(outcome.closed).toBe(true);
  });

  it("answers every concurrent oversized upload with 413 and keeps serving", async () => {
    const handle = await startServer({ port: 0, bodyLimitBytes: 1024 });
    const post = (size: number) =>
      fetch(`http://127.0.0.1:${handle.port}/v1/audio/transcriptions`, {
        method: "POST",
        headers: { "Content-Type": CONTENT_TYPE },
        body: new Uint8Array(Buffer.alloc(size, 0x41)),
      });
    const oversized = await Promise.all([post(2000), post(2000), post(2000)]);
    expect(oversized.every((response) => response.status === 413)).toBe(true);
    // The queue survives failed body reads: a well-formed request still works.
    const valid = await fetch(`http://127.0.0.1:${handle.port}/v1/audio/transcriptions`, {
      method: "POST",
      headers: { "Content-Type": CONTENT_TYPE },
      body: new Uint8Array(buildTranscribeBody()),
    });
    expect(valid.status).toBe(200);
  });
});