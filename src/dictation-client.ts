import { spawn, ChildProcess } from 'node:child_process';
import type { SpawnOptions } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { EventEmitter } from 'node:events';
import path from 'node:path';
import { toBase64 } from './sessions.js';

/**
 * The LearnHarness native-mic bridge aborts its HTTP request at 300 s, so a
 * one-shot transcription must answer well before that.
 */
export const TRANSCRIBE_TIMEOUT_MS = 280_000;

export class TranscribeTimeoutError extends Error {
  constructor() {
    super('Transcription timed out');
    this.name = 'TranscribeTimeoutError';
  }
}

export interface DictationClientOptions {
  /** Path to the Python server script (dictation_server.py) */
  serverScript: string;
  /** Model path (directory for MLX models, file for GGUF) */
  modelPath: string;
  /** Future context window in milliseconds (160, 320, 640) */
  futureContextMs?: number;
  /** Model precision: float16 or float32 */
  precision?: 'float16' | 'float32';
  /** Additional spawn options */
  spawnOptions?: SpawnOptions;
  /** uv executable path (auto-detected if not provided) */
  uvExecutable?: string;
  /** Plugin data directory. When set, uv creates its project environment at
   * <dataDirectory>/venv (UV_PROJECT_ENVIRONMENT) instead of the default
   * .venv next to the lockfile, so read-only installs keep working. */
  dataDirectory?: string;
  /** Use direct Python execution instead of uv run (for testing) */
  useDirectPython?: boolean;
  /** Python executable to use when useDirectPython is true */
  pythonExecutable?: string;
  /** One-shot transcription timeout (default {@link TRANSCRIBE_TIMEOUT_MS}). */
  transcribeTimeoutMs?: number;
}

export interface DictationEvents {
  onLoaded?: (loadMs: number) => void;
  onText?: (session: string, text: string, processed: number) => void;
  onDone?: (session: string, text: string, processed: number) => void;
  onSessionError?: (session: string, message: string) => void;
  onLoadError?: (message: string) => void;
  onProcessError?: (error: Error) => void;
  onStderr?: (data: string) => void;
  onProcessExit?: (code: number | null, signal: NodeJS.Signals | null) => void;
}

// Request types
interface LoadRequest {
  type: 'load';
  model_path: string;
  future_context_ms?: number;
  precision?: 'float16' | 'float32';
}
interface StartRequest { type: 'start'; session: string; language: string; }
interface AudioRequest { type: 'audio'; session: string; pcm16_base64: string; }
interface FinishRequest { type: 'finish'; session: string; }
interface CancelRequest { type: 'cancel'; session: string; }
interface ShutdownRequest { type: 'shutdown'; }
/** One-shot batch transcription for the native-mic bridge (no streaming session). */
interface TranscribeRequest { type: 'transcribe'; id: string; pcm_b64: string; language: string; }
type OutgoingRequest = LoadRequest | StartRequest | AudioRequest | FinishRequest | CancelRequest | ShutdownRequest | TranscribeRequest;

// Reply types
interface LoadedReply { type: 'loaded'; load_ms: number; }
interface TextReply { type: 'text'; session: string; text: string; processed: number; }
interface DoneReply { type: 'done'; session: string; text: string; processed: number; }
interface SessionErrorReply { type: 'session-error'; session: string; message: string; }
interface LoadErrorReply { type: 'load-error'; message: string; }
interface TranscribedReply { type: 'transcribed'; id: string; text: string; }
interface TranscribeErrorReply { type: 'transcribe-error'; id: string; message: string; }
type IncomingReply = LoadedReply | TextReply | DoneReply | SessionErrorReply | LoadErrorReply | TranscribedReply | TranscribeErrorReply;

export const isFiniteNonNegative = (n: unknown): n is number =>
  typeof n === 'number' && Number.isFinite(n) && n >= 0;

export const isNonEmptyString = (s: unknown): s is string =>
  typeof s === 'string' && s.length > 0;

export const isLoadedReply = (msg: unknown): msg is LoadedReply =>
  typeof msg === 'object' &&
  msg !== null &&
  (msg as Record<string, unknown>).type === 'loaded' &&
  'load_ms' in msg &&
  isFiniteNonNegative((msg as Record<string, unknown>).load_ms);

export const isTextReply = (msg: unknown): msg is TextReply =>
  typeof msg === 'object' &&
  msg !== null &&
  (msg as Record<string, unknown>).type === 'text' &&
  'session' in msg &&
  isNonEmptyString((msg as Record<string, unknown>).session) &&
  'text' in msg &&
  typeof (msg as Record<string, unknown>).text === 'string' &&
  'processed' in msg &&
  isFiniteNonNegative((msg as Record<string, unknown>).processed);

export const isDoneReply = (msg: unknown): msg is DoneReply =>
  typeof msg === 'object' &&
  msg !== null &&
  (msg as Record<string, unknown>).type === 'done' &&
  'session' in msg &&
  isNonEmptyString((msg as Record<string, unknown>).session) &&
  'text' in msg &&
  typeof (msg as Record<string, unknown>).text === 'string' &&
  'processed' in msg &&
  isFiniteNonNegative((msg as Record<string, unknown>).processed);

export const isSessionErrorReply = (msg: unknown): msg is SessionErrorReply =>
  typeof msg === 'object' &&
  msg !== null &&
  (msg as Record<string, unknown>).type === 'session-error' &&
  'session' in msg &&
  isNonEmptyString((msg as Record<string, unknown>).session) &&
  'message' in msg &&
  isNonEmptyString((msg as Record<string, unknown>).message);

export const isLoadErrorReply = (msg: unknown): msg is LoadErrorReply =>
  typeof msg === 'object' &&
  msg !== null &&
  (msg as Record<string, unknown>).type === 'load-error' &&
  'message' in msg &&
  isNonEmptyString((msg as Record<string, unknown>).message);

export const isTranscribedReply = (msg: unknown): msg is TranscribedReply =>
  typeof msg === 'object' &&
  msg !== null &&
  (msg as Record<string, unknown>).type === 'transcribed' &&
  'id' in msg &&
  isNonEmptyString((msg as Record<string, unknown>).id) &&
  'text' in msg &&
  typeof (msg as Record<string, unknown>).text === 'string';

export const isTranscribeErrorReply = (msg: unknown): msg is TranscribeErrorReply =>
  typeof msg === 'object' &&
  msg !== null &&
  (msg as Record<string, unknown>).type === 'transcribe-error' &&
  'id' in msg &&
  isNonEmptyString((msg as Record<string, unknown>).id) &&
  'message' in msg &&
  typeof (msg as Record<string, unknown>).message === 'string';

/**
 * Universal Dictation Client — spawns the Python worker via `uv run` against
 * the locked project environment (pyproject.toml + uv.lock ship next to
 * dictation_server.py) and communicates via JSONL over stdin/stdout.
 */
export class DictationClient extends EventEmitter {
  private child: ChildProcess | null = null;
  private readonly options: DictationClientOptions;
  private readonly events: DictationEvents;
  private activeSession: string | null = null;
  private stdoutBuffer = '';
  private loadPromise: Promise<number> | null = null;
  private loadResolve: ((ms: number) => void) | null = null;
  private loadReject: ((err: Error) => void) | null = null;
  private sessionPromises = new Map<string, { resolve: (text: string) => void; reject: (err: Error) => void }>();
  /** One-shot transcribe requests awaiting their correlated reply, keyed by request id. */
  private transcribePromises = new Map<string, { resolve: (text: string) => void; reject: (err: Error) => void; timer: ReturnType<typeof setTimeout> }>();
  private shutdownPromise: Promise<void> | null = null;
  private shutdownResolve: (() => void) | null = null;
  private readonly requestQueue: OutgoingRequest[] = [];
  private isProcessingQueue = false;
  /** Set once an intentional stop/shutdown begins, so a clean exit is not a crash. */
  private expectingExit = false;
  /** Bounded tail of the worker's stderr, kept to explain an unexpected exit. */
  private stderrTailBuffer = '';

  constructor(options: DictationClientOptions, events: DictationEvents = {}) {
    super();
    this.options = options;
    this.events = events;
  }

  isRunning(): boolean {
    return this.child !== null && !this.child.killed;
  }

  /** True once this worker has been intentionally asked to stop. */
  get exitExpected(): boolean {
    return this.expectingExit;
  }

  /** The last ~2 KB of the worker's stderr, for diagnosing an unexpected exit. */
  get stderrTail(): string {
    return this.stderrTailBuffer;
  }

  async start(): Promise<number> {
    if (this.isRunning()) {
      throw new Error('Client already started');
    }

    // A fresh worker is not being torn down and has produced no stderr yet.
    this.expectingExit = false;
    this.stderrTailBuffer = '';

    this.loadPromise = new Promise((resolve, reject) => {
      this.loadResolve = resolve;
      this.loadReject = reject;
    });

    let command: string;
    let args: string[];
    let spawnOptions: SpawnOptions;

    if (this.options.useDirectPython) {
      // Direct Python execution (for testing)
      command = this.options.pythonExecutable || 'python3';
      args = [this.options.serverScript];
      if (this.options.serverScript.endsWith('.py')) {
        args.unshift('-u');
      }
      spawnOptions = {
        ...this.options.spawnOptions,
        stdio: ['pipe', 'pipe', 'pipe'],
      };
    } else {
      // Locked project environment: pyproject.toml + uv.lock ship next to the
      // server script, so `uv run` installs the exact locked dependency set
      // instead of re-resolving ephemeral --with packages on every spawn.
      const uvExe = this.options.uvExecutable || 'uv';
      const serverDir = path.dirname(this.options.serverScript);
      const serverFile = path.basename(this.options.serverScript);

      command = uvExe;
      args = ['run', '--python', '3.13', 'python', '-u', serverFile];

      // Run from the server script's directory: uv discovers pyproject.toml +
      // uv.lock there, and local backend imports resolve against cwd.
      spawnOptions = {
        ...this.options.spawnOptions,
        cwd: serverDir,
        stdio: ['pipe', 'pipe', 'pipe'],
      };
      if (this.options.dataDirectory) {
        // uv would otherwise create .venv next to the lockfile inside the
        // (possibly read-only) install directory; keep it in plugin data.
        spawnOptions.env = {
          ...process.env,
          ...this.options.spawnOptions?.env,
          UV_PROJECT_ENVIRONMENT: path.join(this.options.dataDirectory, 'venv'),
        };
      }
    }

    this.child = spawn(command, args, spawnOptions);

    this.child.on('error', (err) => this.handleProcessError(err));
    this.child.on('exit', (code, signal) => this.handleProcessExit(code, signal));

    if (this.child.stdout) {
      this.child.stdout.on('data', (chunk) => this.handleStdout(chunk));
    }
    if (this.child.stderr) {
      this.child.stderr.on('data', (chunk) => this.handleStderr(chunk));
    }

    // Send load request
    this.sendRequest({
      type: 'load',
      model_path: this.options.modelPath,
      future_context_ms: this.options.futureContextMs,
      precision: this.options.precision,
    });

    return this.loadPromise;
  }

  async stop(): Promise<void> {
    this.expectingExit = true;
    if (!this.isRunning()) return;

    this.activeSession = null;
    this.sessionPromises.forEach(({ reject }) => reject(new Error('Client stopped')));
    this.sessionPromises.clear();
    this.rejectPendingTranscribes(new Error('Client stopped'));

    if (this.loadReject) {
      this.loadReject(new Error('Client stopped'));
      this.loadReject = null;
      this.loadResolve = null;
      this.loadPromise = null;
    }

    // Close stdin to signal graceful shutdown
    this.child?.stdin?.end();

    // Wait for exit with timeout, then force kill
    try {
      await Promise.race([
        this.waitForExit(),
        new Promise<void>((_, reject) => setTimeout(() => reject(new Error('Stop timeout')), 2000)),
      ]);
    } catch {
      // Force kill on timeout
      this.child?.kill('SIGKILL');
      await this.waitForExit();
    }
  }

  async restart(): Promise<number> {
    await this.stop();
    return this.start();
  }

  async shutdown(): Promise<void> {
    this.expectingExit = true;
    if (!this.isRunning()) return;

    // If stdin is not writable, the process has already exited or is closing
    if (!this.child?.stdin?.writable) {
      await this.stop();
      return;
    }

    this.shutdownPromise = new Promise((resolve) => {
      this.shutdownResolve = resolve;
    });

    this.sendRequest({ type: 'shutdown' });

    try {
      await Promise.race([
        this.shutdownPromise,
        new Promise<void>((_, reject) => setTimeout(() => reject(new Error('Shutdown timeout')), 5000)),
      ]);
    } catch {
      // Force stop on timeout
      await this.stop();
    }
  }

  async startSession(session: string, language: string): Promise<void> {
    if (!this.isRunning()) throw new Error('Client not running');
    if (this.activeSession) throw new Error(`Session ${this.activeSession} already active`);
    if (this.sessionPromises.has(session)) throw new Error(`Session ${session} already exists`);

    this.activeSession = session;
    this.sessionPromises.set(session, { resolve: () => {}, reject: () => {} }); // placeholder, will be set on finish/cancel

    this.sendRequest({ type: 'start', session, language });
  }

  async pushAudio(session: string, pcm16: Int16Array): Promise<void> {
    if (!this.isRunning()) throw new Error('Client not running');
    if (this.activeSession !== session) throw new Error(`No active session ${session}`);

    // Encode Int16Array to base64 for the Python worker
    const pcm16Base64 = toBase64(pcm16);
    this.sendRequest({ type: 'audio', session, pcm16_base64: pcm16Base64 });
  }

  async finish(session: string): Promise<string> {
    if (!this.isRunning()) throw new Error('Client not running');
    if (this.activeSession !== session) throw new Error(`No active session ${session}`);

    return new Promise((resolve, reject) => {
      this.sessionPromises.set(session, { resolve, reject });
      this.sendRequest({ type: 'finish', session });
    });
  }

  async cancel(session: string): Promise<void> {
    if (!this.isRunning()) throw new Error('Client not running');
    if (this.activeSession !== session) throw new Error(`No active session ${session}`);

    return new Promise((resolve, reject) => {
      this.sessionPromises.set(session, { resolve: () => resolve(), reject });
      this.sendRequest({ type: 'cancel', session });
    });
  }

  /**
   * One-shot batch transcription (native-mic bridge): send the raw 16-bit PCM
   * as base64 and await exactly one correlated {"type":"transcribed"} reply.
   * Streaming notifications for other sessions are ignored while waiting.
   */
  async transcribe(pcm16Base64: string, language: string): Promise<string> {
    if (!this.isRunning()) throw new Error('Client not running');

    const id = randomUUID();
    const timeoutMs = this.options.transcribeTimeoutMs ?? TRANSCRIBE_TIMEOUT_MS;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.transcribePromises.delete(id);
        reject(new TranscribeTimeoutError());
      }, timeoutMs);
      timer.unref?.();
      this.transcribePromises.set(id, { resolve, reject, timer });
      try {
        this.sendRequest({ type: 'transcribe', id, pcm_b64: pcm16Base64, language });
      } catch (err) {
        clearTimeout(timer);
        this.transcribePromises.delete(id);
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  /** Reject every in-flight one-shot transcription (worker gone / stopping). */
  private rejectPendingTranscribes(err: Error): void {
    for (const pending of this.transcribePromises.values()) {
      clearTimeout(pending.timer);
      pending.reject(err);
    }
    this.transcribePromises.clear();
  }

  private sendRequest(request: OutgoingRequest): void {
    if (!this.child?.stdin?.writable) {
      throw new Error('Process stdin not writable');
    }
    this.child.stdin.write(JSON.stringify(request) + '\n');
  }

  private handleStdout(chunk: Buffer): void {
    const data = this.stdoutBuffer + chunk.toString();
    const lines = data.split('\n');
    this.stdoutBuffer = lines.pop() || '';

    for (const line of lines) {
      if (!line.trim()) continue;
      try {
        const msg = JSON.parse(line);
        this.handleReply(msg);
      } catch (err) {
        this.emit('parseError', err, line);
      }
    }
  }

  private handleStderr(chunk: Buffer): void {
    // Never treat stderr as protocol - emit as separate stderr event
    const data = chunk.toString();
    // Keep only the most recent ~2 KB so an unexpected exit can explain itself.
    this.stderrTailBuffer = (this.stderrTailBuffer + data).slice(-2048);
    this.events.onStderr?.(data);
    this.emit('stderr', data);
  }

  private handleProcessError(err: Error): void {
    this.events.onProcessError?.(err);
    this.emit('processError', err);

    if (this.loadReject) {
      this.loadReject(err);
      this.loadReject = null;
      this.loadResolve = null;
      this.loadPromise = null;
    }
    this.sessionPromises.forEach(({ reject }) => reject(err));
    this.sessionPromises.clear();
    this.rejectPendingTranscribes(err);
  }

  private handleProcessExit(code: number | null, signal: NodeJS.Signals | null): void {
    this.events.onProcessExit?.(code, signal);
    this.emit('processExit', code, signal);

    this.child = null;
    this.activeSession = null;

    if (this.loadReject) {
      this.loadReject(new Error(`Process exited: code=${code}, signal=${signal}`));
      this.loadReject = null;
      this.loadResolve = null;
      this.loadPromise = null;
    }
    this.sessionPromises.forEach(({ reject }) => reject(new Error(`Process exited: code=${code}, signal=${signal}`)));
    this.sessionPromises.clear();
    this.rejectPendingTranscribes(new Error(`Process exited: code=${code}, signal=${signal}`));

    if (this.shutdownResolve) {
      this.shutdownResolve();
      this.shutdownResolve = null;
      this.shutdownPromise = null;
    }
  }

  private handleReply(msg: unknown): void {
    if (isLoadedReply(msg)) {
      this.events.onLoaded?.(msg.load_ms);
      this.emit('loaded', msg.load_ms);
      if (this.loadResolve) {
        this.loadResolve(msg.load_ms);
        this.loadResolve = null;
        this.loadReject = null;
        this.loadPromise = null;
      }
      return;
    }

    if (isLoadErrorReply(msg)) {
      this.events.onLoadError?.(msg.message);
      this.emit('loadError', msg.message);
      if (this.loadReject) {
        this.loadReject(new Error(msg.message));
        this.loadReject = null;
        this.loadResolve = null;
        this.loadPromise = null;
      }
      return;
    }

    if (isTextReply(msg)) {
      this.events.onText?.(msg.session, msg.text, msg.processed);
      this.emit('text', msg.session, msg.text, msg.processed);
      return;
    }

    if (isDoneReply(msg)) {
      this.events.onDone?.(msg.session, msg.text, msg.processed);
      this.emit('done', msg.session, msg.text, msg.processed);

      const promise = this.sessionPromises.get(msg.session);
      if (promise) {
        promise.resolve(msg.text);
        this.sessionPromises.delete(msg.session);
      }
      if (this.activeSession === msg.session) {
        this.activeSession = null;
      }
      return;
    }

    if (isSessionErrorReply(msg)) {
      this.events.onSessionError?.(msg.session, msg.message);
      this.emit('sessionError', msg.session, msg.message);

      const promise = this.sessionPromises.get(msg.session);
      if (promise) {
        promise.reject(new Error(msg.message));
        this.sessionPromises.delete(msg.session);
      }
      if (this.activeSession === msg.session) {
        this.activeSession = null;
      }
      return;
    }

    if (isTranscribedReply(msg)) {
      this.emit('transcribed', msg.id, msg.text);
      const pending = this.transcribePromises.get(msg.id);
      if (pending) {
        clearTimeout(pending.timer);
        this.transcribePromises.delete(msg.id);
        pending.resolve(msg.text);
      }
      return;
    }

    if (isTranscribeErrorReply(msg)) {
      this.emit('transcribeError', msg.id, msg.message);
      const pending = this.transcribePromises.get(msg.id);
      if (pending) {
        clearTimeout(pending.timer);
        this.transcribePromises.delete(msg.id);
        pending.reject(new Error(msg.message));
      }
      return;
    }

    // Unknown message type - ignore but log
    this.emit('unknownMessage', msg);
  }

  private async waitForExit(): Promise<void> {
    if (!this.child) return;
    return new Promise((resolve) => {
      const onExit = () => {
        this.child?.off('exit', onExit);
        resolve();
      };
      this.child?.on('exit', onExit);
      // Force resolve after timeout
      setTimeout(resolve, 1000);
    });
  }
}