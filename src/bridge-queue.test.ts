/** Unit tests for the bridge's promise queue (transcribe serialization). */
import { describe, it, expect } from "vitest";
import { PromiseQueue } from "./bridge.ts";

const delay = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

describe("PromiseQueue", () => {
  it("runs tasks sequentially, never overlapping", async () => {
    const queue = new PromiseQueue();
    const events: string[] = [];

    const first = queue.run(async () => {
      events.push("first:start");
      await delay(30);
      events.push("first:end");
      return 1;
    });
    const second = queue.run(async () => {
      events.push("second:start");
      await delay(5);
      events.push("second:end");
      return 2;
    });

    const [a, b] = await Promise.all([first, second]);
    expect([a, b]).toEqual([1, 2]);
    expect(events).toEqual(["first:start", "first:end", "second:start", "second:end"]);
  });

  it("does not let a failing task block the next one", async () => {
    const queue = new PromiseQueue();
    const failing = queue.run(async () => {
      throw new Error("boom");
    });
    const following = queue.run(async () => "ok" as const);

    await expect(failing).rejects.toThrow("boom");
    await expect(following).resolves.toBe("ok");
  });

  it("returns each task's own result to its own caller", async () => {
    const queue = new PromiseQueue();
    const results = await Promise.all([
      queue.run(async () => "a"),
      queue.run(async () => "b"),
      queue.run(async () => "c"),
    ]);
    expect(results).toEqual(["a", "b", "c"]);
  });

  it("serializes a burst of concurrent transcribe-like tasks", async () => {
    const queue = new PromiseQueue();
    let active = 0;
    let maxActive = 0;
    const tasks = Array.from({ length: 8 }, (_, index) =>
      queue.run(async () => {
        active += 1;
        maxActive = Math.max(maxActive, active);
        await delay(5);
        active -= 1;
        return index;
      }),
    );
    const results = await Promise.all(tasks);
    expect(results).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
    expect(maxActive).toBe(1);
  });
});