/**
 * The catalog installer only distributes package-root files and assets/, so the
 * build ships the Python worker under assets/python/. resolveServerScript must
 * prefer that layout while still finding legacy installs that kept python/ at
 * the dist root (full-tree local installs), and must fall back to the modern
 * path when neither exists so the error message names the shipped location.
 */
import { describe, it, expect, beforeEach, afterEach } from "vitest";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { resolveServerScript } from "./backend.ts";

describe("resolveServerScript", () => {
  let root: string;

  beforeEach(() => {
    root = fs.mkdtempSync(path.join(os.tmpdir(), "ud-server-path-"));
  });

  afterEach(() => {
    fs.rmSync(root, { recursive: true, force: true });
  });

  it("prefers assets/python/dictation_server.py (catalog layout)", () => {
    fs.mkdirSync(path.join(root, "assets", "python"), { recursive: true });
    fs.writeFileSync(path.join(root, "assets", "python", "dictation_server.py"), "");
    fs.mkdirSync(path.join(root, "python"), { recursive: true });
    fs.writeFileSync(path.join(root, "python", "dictation_server.py"), "");
    expect(resolveServerScript(root)).toBe(path.join(root, "assets", "python", "dictation_server.py"));
  });

  it("falls back to top-level python/ for legacy full-dist installs", () => {
    fs.mkdirSync(path.join(root, "python"), { recursive: true });
    fs.writeFileSync(path.join(root, "python", "dictation_server.py"), "");
    expect(resolveServerScript(root)).toBe(path.join(root, "python", "dictation_server.py"));
  });

  it("names the assets path when the script is missing entirely", () => {
    expect(resolveServerScript(root)).toBe(path.join(root, "assets", "python", "dictation_server.py"));
  });
});
