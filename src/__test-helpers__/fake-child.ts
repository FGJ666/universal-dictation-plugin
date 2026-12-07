/** Test-only fake of a spawned Python worker (a ChildProcess-like EventEmitter).
 *
 * Tests install this via `vi.mock("node:child_process")` so the real
 * DictationClient exit-emission path is exercised against a child whose
 * stdout/stderr/stdin and exit timing the test fully controls. */
import { EventEmitter } from "node:events";
import { PassThrough } from "node:stream";

export type FakeChildBehavior = (request: Record<string, unknown>, child: FakeChild) => void;

export class FakeChild extends EventEmitter {
  readonly stdin: PassThrough;
  readonly stdout: PassThrough;
  readonly stderr: PassThrough;
  killed = false;
  pid = 4242;
  behavior: FakeChildBehavior | undefined;
  private buffer = "";

  constructor() {
    super();
    this.stdin = new PassThrough();
    this.stdout = new PassThrough();
    this.stderr = new PassThrough();
    this.stdin.on("data", (chunk: Buffer) => {
      this.buffer += chunk.toString();
      const lines = this.buffer.split("\n");
      this.buffer = lines.pop() ?? "";
      for (const line of lines) {
        if (!line.trim()) continue;
        let request: Record<string, unknown>;
        try {
          request = JSON.parse(line) as Record<string, unknown>;
        } catch {
          continue;
        }
        this.behavior?.(request, this);
      }
    });
  }

  /** Emit a JSONL reply on stdout, as the Python worker would. */
  reply(message: unknown): void {
    this.stdout.write(JSON.stringify(message) + "\n");
  }

  /** Emit raw bytes on stderr. */
  writeStderr(text: string): void {
    this.stderr.write(text);
  }

  /** Fire the real `exit` event the Node runtime would emit. */
  emitExit(code: number | null, signal: NodeJS.Signals | null = null): void {
    this.killed = true;
    this.emit("exit", code, signal);
  }

  kill(): boolean {
    this.killed = true;
    return true;
  }
}

const created: FakeChild[] = [];
let defaultBehavior: FakeChildBehavior | undefined;

export function setDefaultBehavior(behavior?: FakeChildBehavior): void {
  defaultBehavior = behavior;
}

/** Stand-in for child_process.spawn; records every child it hands out. */
export function spawnFakeChild(): FakeChild {
  const child = new FakeChild();
  child.behavior = (request, self) => defaultBehavior?.(request, self);
  created.push(child);
  return child;
}

export function fakeChildren(): FakeChild[] {
  return created;
}

export function lastFakeChild(): FakeChild | undefined {
  return created[created.length - 1];
}

export function resetFakeChildren(): void {
  created.length = 0;
  defaultBehavior = undefined;
}
