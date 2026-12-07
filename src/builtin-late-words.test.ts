/**
 * RED/regression tests for the "last words recognised after LearnHarness
 * stopped waiting" notice.
 *
 * `LocalDictationSocket.finish()` races the worker's `session-finish` reply
 * against STOP_GRACE_MS (2.6 s). If the reply lands late, the words recognised
 * only after that are handed to `host.late()` instead of the input field.
 *
 * These tests drive the real socket against a fake host that records every
 * `call()`, `late()` and `note()`, and assert the words reach the transcript
 * (the Deepgram-style `Results` messages LearnHarness types) rather than the
 * late-words notice — including when the finish reply is slower than the grace,
 * as long as the worker sent the words it already had as a `text` reply first.
 */
import { describe, it, expect } from "vitest";
import { LocalDictationSocket, type BuiltinHost } from "./builtin.ts";

const LISTEN_URL = "wss://api.deepgram.com/v1/listen?encoding=linear16&sample_rate=16000&channels=1";

/** Records everything the socket asks the host to do. */
class FakeHost implements BuiltinHost {
  owner = "owner-abcdefgh";
  readonly lateCalls: string[] = [];
  readonly noteCalls: { text: string; tone?: string }[] = [];
  /** The engine's authoritative transcript (what the worker has recognised). */
  private text: string;

  constructor(
    private readonly streamed: string,
    private readonly options: { finishDelayMs: number; finishText: string; textReply?: string }
  ) {
    this.text = streamed;
  }

  enabled(): boolean {
    return true;
  }
  decided(): Promise<boolean> {
    return Promise.resolve(true);
  }
  installed(): Promise<boolean> {
    return Promise.resolve(true);
  }
  setUp(): void {}
  note(text: string, opts?: { tone?: "error" | "info" }): void {
    this.noteCalls.push({ text, tone: opts?.tone });
  }
  late(text: string): void {
    this.lateCalls.push(text);
  }

  async call<T>(operation: string, input?: unknown): Promise<T> {
    const have = Number((input as { have?: number } | undefined)?.have ?? 0);
    if (operation === "session-start") {
      return { session: "s1", state: "listening", text: "", length: 0, lagMs: 0 } as T;
    }
    if (operation === "session-push") {
      return { session: "s1", state: "listening", text: this.text.slice(have), length: this.text.length, lagMs: 0 } as T;
    }
    if (operation === "session-finish") {
      // The worker sends the words it already recognised as a `text` reply
      // before it starts the slower final decode.
      if (this.options.textReply !== undefined) this.text += this.options.textReply;
      await new Promise((resolve) => setTimeout(resolve, this.options.finishDelayMs));
      this.text = this.options.finishText;
      return { session: "s1", state: "ended", text: this.text.slice(have), length: this.text.length, lagMs: 0, reason: "finished" } as T;
    }
    if (operation === "session-cancel") {
      return { session: "s1", state: "ended", text: this.text, length: this.text.length, lagMs: 0, reason: "cancelled" } as T;
    }
    throw new Error(`unexpected operation ${operation}`);
  }
}

function openSocket(host: FakeHost): Promise<{ socket: LocalDictationSocket; results: string[] }> {
  const socket = new LocalDictationSocket(LISTEN_URL, host);
  const results: string[] = [];
  socket.onmessage = (event) => results.push((event as MessageEvent).data as string);
  return new Promise((resolve) => {
    const wait = () => (socket.readyState === LocalDictationSocket.OPEN ? resolve({ socket, results }) : setTimeout(wait, 1));
    wait();
  });
}

/** The words LearnHarness would type: every Results message's transcript. */
function typed(results: string[]): string {
  return results
    .map((raw) => (JSON.parse(raw) as { channel: { alternatives: { transcript: string }[] } }).channel.alternatives[0]!.transcript)
    .join(" ");
}

async function drive(host: FakeHost, settleMs: number): Promise<{ results: string[]; socket: LocalDictationSocket }> {
  const { socket, results } = await openSocket(host);
  socket.send(new Int16Array([1, 2, 3, 4, 5, 6, 7, 8]).buffer);
  await new Promise((resolve) => setTimeout(resolve, 10));
  socket.send(JSON.stringify({ type: "CloseStream" }));
  await new Promise((resolve) => setTimeout(resolve, settleMs));
  return { results, socket };
}

const STREAMED = "the transformer attention";
const FULL = "the transformer attention mechanism explains queries";

describe("finish within the stop grace", () => {
  it("puts the final words into the transcript and never uses late()", async () => {
    const host = new FakeHost(STREAMED, { finishDelayMs: 30, finishText: FULL });
    const { results, socket } = await drive(host, 120);
    expect(socket.readyState).toBe(LocalDictationSocket.CLOSED);
    expect(typed(results)).toBe(FULL);
    expect(host.lateCalls).toEqual([]);
    expect(host.noteCalls.filter((n) => n.tone === "error")).toEqual([]);
  });
});

describe("finish slower than the stop grace", () => {
  it("still types the words the worker sent before its final decode (no late notice)", async () => {
    // The final decode takes 2.8 s (> the 2.6 s grace), but the worker sends
    // the words it already recognised as a text reply at once. The socket pulls
    // them before closing, so they reach the input, not the late-words notice.
    const host = new FakeHost(STREAMED, {
      finishDelayMs: 2_800,
      textReply: " mechanism",
      finishText: FULL,
    });
    const { results, socket } = await drive(host, 3_000);
    expect(socket.readyState).toBe(LocalDictationSocket.CLOSED);
    expect(typed(results)).toContain("the transformer attention mechanism");
    // The final decode added "explains queries" after the grace; that tail is
    // the only thing the late notice may carry, never the words already typed.
    expect(host.lateCalls.join(" ")).not.toContain("mechanism");
  });
});
