/**
 * Native-mic bridge: an OpenAI-compatible ASR endpoint on loopback so
 * LearnHarness's native "Custom transcription server" dictation engine can
 * transcribe with this plugin's model.
 *
 * Wire protocol (verified against the shipped host bundle): per utterance the
 * host sends `POST {customBaseUrl}/audio/transcriptions` with multipart
 * FormData — file='dictation.wav' (RIFF/WAVE, PCM format 1, mono, 16000 Hz,
 * 16-bit LE, up to ~10 minutes), model=<free string, may be empty>,
 * response_format='json', optional language=<ISO 639-1>. It aborts at 300 s
 * and requires a response body of exactly {"text":"<string>"} (<= 1 MiB);
 * any non-OK status surfaces as "Custom transcription failed (NNN)".
 *
 * Everything here is side-effect free except startBridgeServer, so the parser,
 * validator, model matching and request handler are unit-testable with a
 * stubbed worker.
 */
import http from "node:http";
import type { IncomingMessage, ServerResponse } from "node:http";
import type { Socket } from "node:net";
import path from "node:path";
import { MAX_BATCH_PCM_BYTES, type ModelOption } from "./contract.ts";
import { TranscribeTimeoutError, TRANSCRIBE_TIMEOUT_MS } from "./dictation-client.ts";

/** The host sends at most ~19.2 MB (10 min of 16 kHz 16-bit mono); cap higher. */
export const BRIDGE_BODY_LIMIT = 32 * 1024 * 1024;
/** The host rejects response bodies larger than 1 MiB. */
export const BRIDGE_RESPONSE_LIMIT = 1024 * 1024;
/** Loopback only — the bridge must never be reachable from the network. */
export const BRIDGE_HOST = "127.0.0.1";

/** An HTTP-level failure that maps directly onto a response status. */
export class BridgeHttpError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = "BridgeHttpError";
    this.status = status;
  }
}

/* ---------------------------------------------------------------------------
 * Minimal multipart/form-data parser (buffer based, no new runtime deps)
 * ------------------------------------------------------------------------ */

export class MultipartError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "MultipartError";
  }
}

export interface MultipartPart {
  /** The Content-Disposition "name" parameter. */
  name: string;
  /** The Content-Disposition "filename" parameter, when present. */
  filename?: string;
  /** Raw part body with headers stripped. */
  data: Buffer;
}

const CRLFCRLF = Buffer.from("\r\n\r\n", "latin1");
const DASH = 0x2d; // '-'
const CR = 0x0d;
const LF = 0x0a;

function boundaryFromContentType(contentType: string): string | null {
  const quoted = /boundary="([^"]+)"/.exec(contentType);
  if (quoted?.[1]) return quoted[1];
  const bare = /boundary=([^;\r\n]+)/.exec(contentType);
  if (bare?.[1]) return bare[1].trim();
  return null;
}

/**
 * Parse a multipart/form-data body into its parts. The boundary comes from the
 * Content-Type header. A delimiter only counts when it is followed by CRLF (a
 * part separator) or "--" (the closing delimiter), so boundary-looking bytes
 * embedded in audio data are skipped; per RFC 2046 a well-formed sender never
 * emits the boundary inside a payload anyway. Malformed input throws
 * {@link MultipartError}, which the request handler maps to HTTP 400.
 */
export function parseMultipart(body: Buffer, contentType: string): MultipartPart[] {
  const boundary = boundaryFromContentType(contentType);
  if (!boundary) {
    throw new MultipartError("Content-Type is missing a multipart boundary.");
  }
  const delimiter = Buffer.from(`--${boundary}`, "latin1");

  const marks: { index: number; closing: boolean }[] = [];
  let cursor = 0;
  while (cursor + delimiter.length <= body.length) {
    const index = body.indexOf(delimiter, cursor);
    if (index === -1) break;
    const after = index + delimiter.length;
    const closing = body[after] === DASH && body[after + 1] === DASH;
    const crlf = body[after] === CR && body[after + 1] === LF;
    if (closing || crlf) {
      marks.push({ index, closing });
      cursor = after;
    } else {
      // Not a real delimiter (e.g. boundary bytes inside the payload): keep
      // searching past this match.
      cursor = index + 1;
    }
  }
  if (marks.length === 0) {
    throw new MultipartError("Request body does not contain the multipart boundary.");
  }

  const parts: MultipartPart[] = [];
  for (let i = 0; i < marks.length; i++) {
    const mark = marks[i];
    if (!mark || mark.closing) continue;
    const next = marks[i + 1];
    // Part body starts after the delimiter line's CRLF.
    const start = mark.index + delimiter.length + 2;
    // Part body ends before the next delimiter's preceding CRLF (or at EOF).
    let end = next ? next.index : body.length;
    if (next && end >= 2 && body[end - 2] === CR && body[end - 1] === LF) end -= 2;
    if (end < start) end = start;
    const chunk = body.subarray(start, end);

    const headerEnd = chunk.indexOf(CRLFCRLF);
    if (headerEnd === -1) {
      throw new MultipartError("Multipart part is missing its header section.");
    }
    const headerText = chunk.subarray(0, headerEnd).toString("utf8");
    const data = chunk.subarray(headerEnd + CRLFCRLF.length);

    const headers = new Map<string, string>();
    for (const line of headerText.split("\r\n")) {
      const colon = line.indexOf(":");
      if (colon > 0) headers.set(line.slice(0, colon).trim().toLowerCase(), line.slice(colon + 1).trim());
    }
    const disposition = headers.get("content-disposition") ?? "";
    const nameMatch = /name="([^"]*)"/.exec(disposition) ?? /name=([^;\s]+)/.exec(disposition);
    if (!nameMatch?.[1]) {
      throw new MultipartError("Multipart part is missing its Content-Disposition name.");
    }
    const filenameMatch = /filename="([^"]*)"/.exec(disposition);
    parts.push({ name: nameMatch[1], filename: filenameMatch?.[1], data });
  }
  return parts;
}

/** Text field value (trimmed), or "" when the field is absent or empty. */
export function textField(parts: readonly MultipartPart[], name: string): string {
  const part = parts.find((candidate) => candidate.name === name);
  if (!part) return "";
  return part.data.toString("utf8").trim();
}

/* ---------------------------------------------------------------------------
 * WAV validation
 * ------------------------------------------------------------------------ */

export class WavError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "WavError";
  }
}

/**
 * Validate a RIFF/WAVE file (PCM format 1, mono, 16000 Hz, 16-bit) and return
 * the raw PCM bytes of its 'data' chunk. The declared data length is clamped
 * to what is actually present. Anything else throws {@link WavError}, which
 * the request handler maps to HTTP 400.
 */
export function validateWav(buf: Buffer): Buffer {
  if (buf.length < 12) throw new WavError("Audio file is too small to be a WAV file.");
  if (buf.toString("latin1", 0, 4) !== "RIFF") throw new WavError("Audio file is not a RIFF file.");
  if (buf.toString("latin1", 8, 12) !== "WAVE") throw new WavError("RIFF file is not a WAVE file.");

  let format: { audioFormat: number; channels: number; sampleRate: number; bits: number } | null = null;
  let data: { offset: number; declaredLength: number } | null = null;

  let offset = 12;
  while (offset + 8 <= buf.length) {
    const id = buf.toString("latin1", offset, offset + 4);
    const size = buf.readUInt32LE(offset + 4);
    const bodyStart = offset + 8;
    if (id === "fmt ") {
      if (size < 16) throw new WavError("WAV 'fmt ' chunk is too small.");
      if (bodyStart + 16 > buf.length) throw new WavError("WAV 'fmt ' chunk extends past the end of the file.");
      format = {
        audioFormat: buf.readUInt16LE(bodyStart),
        channels: buf.readUInt16LE(bodyStart + 2),
        sampleRate: buf.readUInt32LE(bodyStart + 4),
        bits: buf.readUInt16LE(bodyStart + 14),
      };
    } else if (id === "data") {
      data = { offset: bodyStart, declaredLength: size };
    }
    // Chunks are word-aligned: skip the payload plus any padding byte.
    offset = bodyStart + size + (size % 2);
  }

  if (!format) throw new WavError("WAV file has no 'fmt ' chunk.");
  if (format.audioFormat !== 1) throw new WavError(`WAV audio must be PCM (format 1); got format ${format.audioFormat}.`);
  if (format.channels !== 1) throw new WavError(`WAV audio must be mono; got ${format.channels} channels.`);
  if (format.sampleRate !== 16000) throw new WavError(`WAV audio must be 16000 Hz; got ${format.sampleRate} Hz.`);
  if (format.bits !== 16) throw new WavError(`WAV audio must be 16-bit; got ${format.bits}-bit.`);
  if (!data) throw new WavError("WAV file has no 'data' chunk.");
  if (data.offset > buf.length) throw new WavError("WAV 'data' chunk extends past the end of the file.");

  // Use the declared length, clamped to the bytes actually present.
  const length = Math.min(data.declaredLength, buf.length - data.offset);
  return buf.subarray(data.offset, data.offset + length);
}

/* ---------------------------------------------------------------------------
 * Model matching for the bridge's `model` field
 * ------------------------------------------------------------------------ */

export type BridgeModelMatch =
  | { kind: "current" }
  | { kind: "swap"; path: string }
  // The name resolves to several installed models: the handler answers 400
  // rather than silently hot-swapping to one of them.
  | { kind: "ambiguous"; paths: string[] };

/** "~/.lmstudio/models/<org>/<name>" style paths also answer to "<org>/<name>". */
function localModelKey(modelPath: string): string | null {
  const segments = modelPath.split(/[\\/]/);
  if (segments.length < 2) return null;
  const org = segments[segments.length - 2];
  const name = segments[segments.length - 1];
  if (!org || !name) return null;
  return `${org}/${name}`;
}

/**
 * Resolve the bridge request's `model` field against the same list the model
 * selector uses (scanned ~/.lmstudio/models entries + downloaded plugin
 * models). An empty model, or one matching the currently configured model by
 * exact case-insensitive equality with its basename or full path, means "use
 * the current model" — never an arbitrary substring ("med" must not resolve to
 * a current "ggml-medium.bin"). An installed model that matches by id, label,
 * path, basename or org/name hot-swaps to its path; a name resolving to
 * several installed models is ambiguous rather than a silent first-wins pick.
 * Anything else — including remote entries that were never downloaded — is
 * null (HTTP 400).
 */
export function matchRequestedModel(
  requested: string,
  currentModelPath: string,
  models: readonly ModelOption[],
): BridgeModelMatch | null {
  const needle = requested.trim().toLowerCase();
  if (!needle) return { kind: "current" };

  const current = currentModelPath.trim();
  if (current) {
    const currentBase = path.basename(current).toLowerCase();
    // Exact equality only — a fragment of the basename must never resolve to
    // the current model.
    if (currentBase && needle === currentBase) return { kind: "current" };
    if (needle === current.toLowerCase()) return { kind: "current" };
  }

  const matches: string[] = [];
  for (const model of models) {
    // Only models already on disk can be hot-swapped; a remote entry that was
    // never downloaded is "not found" (the user picks it in settings, which
    // runs the download flow).
    if (!model.installed) continue;
    const label = model.label.replace(/\s*✓\s*$/, "").trim();
    const candidates = [model.id, label, model.path, path.basename(model.path)];
    const localKey = localModelKey(model.path);
    if (localKey) candidates.push(localKey);
    if (!candidates.some((candidate) => candidate.length > 0 && candidate.toLowerCase() === needle)) continue;
    if (current && model.path.toLowerCase() === current.toLowerCase()) {
      // The matched entry is the current model itself (e.g. by its list id):
      // that is "use the current model", not a swap onto itself.
      return { kind: "current" };
    }
    if (!matches.includes(model.path)) matches.push(model.path);
  }
  if (matches.length > 1) return { kind: "ambiguous", paths: matches };
  const first = matches[0];
  if (first !== undefined) return { kind: "swap", path: first };
  return null;
}

/* ---------------------------------------------------------------------------
 * Serialization queue
 * ------------------------------------------------------------------------ */

/**
 * Simple promise queue: every task runs after all previously queued tasks have
 * settled (success or failure), so concurrent transcribe requests — and any
 * engine swaps they trigger — cannot race.
 */
export class PromiseQueue {
  private tail: Promise<unknown> = Promise.resolve();

  run<T>(task: () => Promise<T>): Promise<T> {
    const result = this.tail.then(task, task);
    // Keep the chain alive regardless of this task's outcome; the caller owns
    // `result` and must handle its rejection.
    this.tail = result.then(
      () => undefined,
      () => undefined,
    );
    return result;
  }
}

/* ---------------------------------------------------------------------------
 * Request handler (worker stubbed in tests)
 * ------------------------------------------------------------------------ */

export interface BridgeHttpRequest {
  method: string;
  /** Raw request path (normalized internally). */
  path: string;
  /** Content-Type header value, "" when absent. */
  contentType: string;
  /**
   * Request body, or a thunk that reads it. The server passes a thunk so the
   * body is only buffered inside the serialized queue — concurrent uploads
   * cannot pile up unbounded memory outside the queue. Unit tests pass a
   * ready buffer.
   */
  body: Buffer | (() => Promise<Buffer>);
}

export interface BridgeHttpResponse {
  status: number;
  contentType: string;
  body: string;
}

/** The slice of the worker the bridge needs: one-shot batch transcription. */
export interface BridgeWorker {
  /** pcmBase64 is the raw 16-bit PCM bytes of the WAV 'data' chunk. */
  transcribe(pcmBase64: string, language: string): Promise<string>;
}

export interface BridgeHealth {
  engine: string;
  model: string | null;
}

export interface BridgeDeps {
  /** The model path the engine would use right now (persisted or runtime override). */
  currentModelPath(): string;
  /** The same list the model selector shows. */
  listModels(): Promise<readonly ModelOption[]>;
  health(): BridgeHealth;
  /**
   * True while a panel streaming session is live. The Python worker's single
   * stdio loop cannot serve a batch transcription and a live session at once,
   * so the bridge refuses (503) instead of stalling the session.
   */
  sessionActive(): boolean;
  /**
   * Return a running worker, starting the engine if needed. When modelPath is
   * given and differs from the current one, the engine is hot-swapped to it
   * first (runtime only — the caller must not persist it).
   */
  ensureWorker(modelPath?: string): Promise<BridgeWorker>;
  /**
   * Undo the runtime model override installed by the most recent ensureWorker
   * call. The bridge invokes this when a request settles so a hot-swap never
   * becomes sticky (per-request semantics).
   */
  restoreModelOverride(): void;
}

function json(status: number, value: unknown): BridgeHttpResponse {
  return { status, contentType: "application/json", body: JSON.stringify(value) };
}

function errorResponse(status: number, message: string): BridgeHttpResponse {
  return json(status, { error: message });
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function isHighSurrogate(code: number): boolean {
  return code >= 0xd800 && code <= 0xdbff;
}

/** The host requires {"text":"..."} with a body of at most 1 MiB. */
function successResponse(text: string): BridgeHttpResponse {
  let body = JSON.stringify({ text });
  if (Buffer.byteLength(body) > BRIDGE_RESPONSE_LIMIT) {
    // Trim the transcript rather than send a body LearnHarness would reject.
    let low = 0;
    let high = text.length;
    while (low < high) {
      const mid = Math.ceil((low + high) / 2);
      if (Buffer.byteLength(JSON.stringify({ text: text.slice(0, mid) })) <= BRIDGE_RESPONSE_LIMIT) low = mid;
      else high = mid - 1;
    }
    // Round the cut back to a code-point boundary: never end the transcript
    // with a lone high surrogate (JSON re-emits it as a \udXXX escape).
    while (low > 0 && isHighSurrogate(text.charCodeAt(low - 1))) low -= 1;
    console.warn(
      `[Universal Dictation] Transcription of ${text.length} characters exceeded the ` +
        `${BRIDGE_RESPONSE_LIMIT}-byte host limit; trimmed to ${low}.`,
    );
    body = JSON.stringify({ text: text.slice(0, low) });
  }
  return { status: 200, contentType: "application/json", body };
}

function normalizePath(pathname: string): string {
  if (pathname.length > 1) {
    const trimmed = pathname.replace(/\/+$/, "");
    return trimmed === "" ? "/" : trimmed;
  }
  return pathname;
}

function isTranscribeRoute(routePath: string): boolean {
  return routePath === "/v1/audio/transcriptions" || routePath === "/audio/transcriptions";
}

async function transcribeRequest(deps: BridgeDeps, request: BridgeHttpRequest): Promise<BridgeHttpResponse> {
  let body: Buffer;
  try {
    body = typeof request.body === "function" ? await request.body() : request.body;
  } catch (error) {
    // Body-cap overflow keeps its own status; anything else is a broken upload.
    if (error instanceof BridgeHttpError) throw error;
    return errorResponse(400, errorMessage(error));
  }

  let parts: MultipartPart[];
  try {
    parts = parseMultipart(body, request.contentType);
  } catch (error) {
    return errorResponse(400, errorMessage(error));
  }

  const filePart = parts.find((part) => part.name === "file");
  if (!filePart) {
    return errorResponse(400, "Missing 'file' part; upload the WAV as the multipart field 'file'.");
  }
  const model = textField(parts, "model");
  const language = textField(parts, "language");

  let pcm: Buffer;
  try {
    pcm = validateWav(filePart.data);
  } catch (error) {
    return errorResponse(400, errorMessage(error));
  }
  if (pcm.length > MAX_BATCH_PCM_BYTES) {
    // The same 10-minute ceiling the Python worker enforces — applied here so
    // an oversized upload never reaches the base64/worker round-trip.
    return errorResponse(413, "Audio exceeds the 10 minute limit");
  }

  let match: BridgeModelMatch | null;
  try {
    match = matchRequestedModel(model, deps.currentModelPath(), await deps.listModels());
  } catch (error) {
    return errorResponse(500, `Could not list models: ${errorMessage(error)}`);
  }
  if (!match) {
    return errorResponse(400, `model '${model}' not found; pick it in Universal Dictation settings`);
  }
  if (match.kind === "ambiguous") {
    return errorResponse(
      400,
      `model '${model}' matches multiple installed models (${match.paths.join(", ")}); use its full path`,
    );
  }
  if (deps.sessionActive()) {
    // The worker's stdio loop is single-threaded: a batch transcription cannot
    // run beside a live panel session without stalling it. Refuse before
    // touching the worker (mirrors the set-settings guard in backend.ts).
    return errorResponse(
      503,
      match.kind === "swap"
        ? "Cannot hot-swap model while dictation is active"
        : "Bridge busy: panel dictation in progress",
    );
  }

  let text: string;
  try {
    const worker = await deps.ensureWorker(match.kind === "swap" ? match.path : undefined);
    text = await worker.transcribe(pcm.toString("base64"), language);
  } catch (error) {
    if (error instanceof TranscribeTimeoutError) {
      return errorResponse(504, "Transcription timed out");
    }
    return errorResponse(502, errorMessage(error));
  } finally {
    // Per-request override semantics: the runtime model swap (if any) must not
    // outlive the request that asked for it.
    deps.restoreModelOverride();
  }
  return successResponse(text);
}

export interface BridgeHandlerOptions {
  /**
   * Overall per-request budget, armed at handler entry: it covers the queue
   * wait, the cold start (ensureWorker) and the batch transcription itself.
   * Defaults to the client's 280 s ({@link TRANSCRIBE_TIMEOUT_MS}) so the host
   * — which aborts at 300 s — always gets a clean 504 first.
   */
  requestTimeoutMs?: number;
}

/**
 * Build the pure request handler. Transcription requests are serialized
 * through a promise queue so engine swaps cannot race; health is answered
 * immediately.
 */
export function createBridgeHandler(
  deps: BridgeDeps,
  options: BridgeHandlerOptions = {},
): (request: BridgeHttpRequest) => Promise<BridgeHttpResponse> {
  const queue = new PromiseQueue();
  const requestTimeoutMs = options.requestTimeoutMs ?? TRANSCRIBE_TIMEOUT_MS;
  return async (request: BridgeHttpRequest): Promise<BridgeHttpResponse> => {
    const routePath = normalizePath(request.path);
    if (request.method === "GET" && (routePath === "/health" || routePath === "/v1/health")) {
      try {
        return json(200, { ok: true, ...deps.health() });
      } catch (error) {
        return errorResponse(500, errorMessage(error));
      }
    }
    if (isTranscribeRoute(routePath)) {
      if (request.method !== "POST") {
        return errorResponse(405, "Method not allowed; use POST.");
      }
      // One overall deadline per request, armed at handler entry and cleared
      // on every settle path — a hung cold start must not leave the host
      // waiting for its own 300 s abort.
      let timer: ReturnType<typeof setTimeout> | undefined;
      const deadline = new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new BridgeHttpError(504, "Transcription timed out")), requestTimeoutMs);
        timer.unref?.();
      });
      try {
        return await Promise.race([queue.run(() => transcribeRequest(deps, request)), deadline]);
      } finally {
        clearTimeout(timer);
      }
    }
    return errorResponse(404, "Not found");
  };
}

/* ---------------------------------------------------------------------------
 * Loopback HTTP server
 * ------------------------------------------------------------------------ */

export interface BridgeServerHandle {
  /** The port actually bound (differs from the requested one for port 0). */
  readonly port: number;
  listening(): boolean;
  /** Last listen/runtime error message, if any. */
  error(): string | undefined;
  close(): Promise<void>;
}

export interface BridgeServerOptions {
  /** Bind address; defaults to 127.0.0.1 (loopback only). */
  host?: string;
  port: number;
  /** Request body cap; defaults to {@link BRIDGE_BODY_LIMIT} (32 MB). */
  bodyLimitBytes?: number;
}

function sendJson(res: ServerResponse, status: number, body: string): void {
  try {
    res.writeHead(status, {
      "Content-Type": "application/json",
      "Content-Length": String(Buffer.byteLength(body)),
      "Cache-Control": "no-store",
    });
    res.end(body);
  } catch {
    // The connection is already gone; nothing to report.
  }
}

/**
 * Read the request body up to `limit` bytes. Throws {@link BridgeHttpError}
 * (413) on overflow — the server then responds and tears the request down so
 * the upload stops. Exported for unit testing.
 */
export async function readBody(req: IncomingMessage, limit: number): Promise<Buffer> {
  const limitMb = Math.round(limit / (1024 * 1024));
  const declared = Number(req.headers["content-length"]);
  if (Number.isFinite(declared) && declared > limit) {
    throw new BridgeHttpError(413, `Request body exceeds the ${limitMb} MB limit.`);
  }
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let size = 0;
    let overflowed = false;
    req.on("data", (chunk: Buffer) => {
      if (overflowed) return;
      size += chunk.length;
      if (size > limit) {
        overflowed = true;
        reject(new BridgeHttpError(413, `Request body exceeds the ${limitMb} MB limit.`));
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => {
      if (!overflowed) resolve(Buffer.concat(chunks));
    });
    req.on("error", (err) => {
      if (!overflowed) reject(err);
    });
    // A client that vanishes mid-upload must not leave this promise — and the
    // serialized queue that now awaits it — hanging forever.
    req.on("close", () => {
      if (!overflowed) reject(new Error("Request closed before the body was fully received."));
    });
  });
}

/**
 * Start the bridge HTTP server on loopback. Resolves once listening; rejects
 * on a listen failure (e.g. EADDRINUSE) so the caller can surface a clear
 * status without crashing the backend.
 */
export function startBridgeServer(deps: BridgeDeps, options: BridgeServerOptions): Promise<BridgeServerHandle> {
  const host = options.host ?? BRIDGE_HOST;
  const bodyLimit = options.bodyLimitBytes ?? BRIDGE_BODY_LIMIT;
  const handler = createBridgeHandler(deps);

  const server = http.createServer((req, res) => {
    void (async () => {
      try {
        // DNS-rebinding guard: only serve requests whose Host header names the
        // loopback bind address itself (127.0.0.1:<port> or localhost:<port>).
        // A remote page that resolves its own domain to 127.0.0.1 would
        // otherwise reach this always-on local service.
        const address = server.address();
        const boundPort = address && typeof address === "object" ? address.port : options.port;
        const hostHeader = (req.headers.host ?? "").toLowerCase();
        if (hostHeader !== `127.0.0.1:${boundPort}` && hostHeader !== `localhost:${boundPort}`) {
          sendJson(res, 403, JSON.stringify({ error: "Forbidden Host header" }));
          return;
        }
        const url = new URL(req.url ?? "/", `http://${req.headers.host ?? BRIDGE_HOST}`);
        const routePath = normalizePath(url.pathname);
        if (req.method === "POST" && isTranscribeRoute(routePath)) {
          // The body thunk is only invoked inside the handler's serialized
          // queue: at most one request body is buffered at a time, so a burst
          // of large uploads cannot pile up unbounded memory.
          const response = await handler({
            method: req.method,
            path: routePath,
            contentType: String(req.headers["content-type"] ?? ""),
            body: () => readBody(req, bodyLimit),
          });
          sendJson(res, response.status, response.body);
          return;
        }
        // Health and error routes need no body.
        const response = await handler({
          method: req.method ?? "GET",
          path: routePath,
          contentType: "",
          body: Buffer.alloc(0),
        });
        sendJson(res, response.status, response.body);
      } catch (error) {
        if (error instanceof BridgeHttpError) {
          sendJson(res, error.status, JSON.stringify({ error: error.message }));
          // 413 overflow: the client may still be streaming a body we will
          // never read. Tear the request down once the response has flushed
          // so the upload stops instead of filling the socket.
          if (error.status === 413) res.once("finish", () => req.destroy());
          return;
        }
        // Never let a handler failure crash the process.
        sendJson(res, 500, JSON.stringify({ error: "Internal bridge error" }));
      }
    })();
  });

  const sockets = new Set<Socket>();
  server.on("connection", (socket) => {
    sockets.add(socket);
    socket.on("close", () => sockets.delete(socket));
  });

  let listenError: string | undefined;
  let closed = false;

  const handle: BridgeServerHandle = {
    get port() {
      const address = server.address();
      return address && typeof address === "object" ? address.port : options.port;
    },
    listening: () => server.listening,
    error: () => listenError,
    close: () =>
      new Promise((resolve) => {
        closed = true;
        for (const socket of sockets) socket.destroy();
        if (!server.listening) {
          resolve();
          return;
        }
        server.close(() => resolve());
      }),
  };

  return new Promise<BridgeServerHandle>((resolve, reject) => {
    server.on("error", (error: NodeJS.ErrnoException) => {
      if (!server.listening) {
        // Listen failure (EADDRINUSE, EADDRNOTAVAIL, ...): surface to the caller.
        reject(error);
        return;
      }
      // Post-listen failures must not crash the backend either.
      listenError = error.message;
      console.error(`[Universal Dictation] Native dictation bridge server error: ${error.message}`);
    });

    server.listen(options.port, host, () => {
      if (closed) {
        // Deactivated while we were binding: tear straight back down.
        server.close(() => resolve(handle));
        return;
      }
      resolve(handle);
    });
  });
}