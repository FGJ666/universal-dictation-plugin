/** Backend entry: settings, the speech engine and live sessions.
 * Runs in the LearnHarness server. Microphone audio arrives from this plugin's
 * own frontend over the local JSON bridge and is transcribed on this computer. */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { randomUUID } from "node:crypto";
import type { PluginBackendContext } from "learnharness-plugin-api";
import {
  DEFAULT_SETTINGS,
  parseSettings,
  parseSettingsPatch,
  sessionLanguage,
  type InstallProgress,
  type Settings,
  type Status,
} from "./contract.ts";
import { DictationClient, type DictationClientOptions, type DictationEvents } from "./dictation-client.ts";
import { Sessions, type SessionEngine } from "./sessions.ts";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Pick the uv `--with` dependency set for a model path.
 * GGUF (whisper.cpp) needs only pywhispercpp + numpy — no MLX, no git build.
 * Everything else is treated as MLX and gets the full Apple-Silicon set. */
export function dependenciesFor(modelPath: string): string[] {
  const lower = modelPath.toLowerCase();
  const looksGguf = lower.endsWith(".gguf") || lower.includes("gguf");
  if (looksGguf) return ["pywhispercpp", "numpy"];
  return [
    "mlx",
    "gigaam-mlx@git+https://github.com/aystream/gigaam-mlx.git@v0.4.1",
    "mlx-whisper",
    "pywhispercpp",
    "numpy",
  ];
}

export function activate(ctx: PluginBackendContext): () => void {
  const settingsFile = path.join(ctx.dataDirectory, "settings.json");
  let settings: Settings;
  try {
    settings = parseSettings(JSON.parse(fs.readFileSync(settingsFile, "utf8")));
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    settings = { ...DEFAULT_SETTINGS };
  }

  // Compute default model path if not set
  if (!settings.modelPath) {
    settings = { ...settings, modelPath: path.join(os.homedir(), ".lmstudio/models/aystream/GigaAM-v4-e2e-rnnt-mlx") };
  }

  const platformKey = `${process.platform}-${process.arch}`;
  let disposed = false;
  const assertActive = () => {
    if (disposed || ctx.signal.aborted) throw new Error("Universal dictation is disabled.");
  };

  // Coalesced status change hints
  let hint: ReturnType<typeof setTimeout> | undefined;
  const changed = () => {
    if (disposed || hint) return;
    hint = setTimeout(() => {
      hint = undefined;
      if (!disposed) ctx.events.emit("status");
    }, 200);
  };

  // Python executable discovery
  function discoverPython(configuredPath: string): string {
    if (configuredPath) return configuredPath;

    // Candidate Python executables in priority order
    const candidates: string[] = [
      // uv-managed Python 3.13+ (macOS Apple Silicon typical path)
      path.join(os.homedir(), ".local/share/uv/python/cpython-3.13-macos-aarch64-none/bin/python3.13"),
      path.join(os.homedir(), ".local/share/uv/python/cpython-3.12-macos-aarch64-none/bin/python3.12"),
      // Homebrew Python
      "/opt/homebrew/bin/python3.13",
      "/opt/homebrew/bin/python3.12",
      "/opt/homebrew/bin/python3",
      // System Python
      "/usr/local/bin/python3.13",
      "/usr/local/bin/python3.12",
      "/usr/local/bin/python3",
      // PATH search (generic)
      "python3.13",
      "python3.12",
      "python3",
    ];

    for (const candidate of candidates) {
      try {
        // Check if executable exists and is runnable
        fs.accessSync(candidate, fs.constants.X_OK);
        // Validate Python version >= 3.13
        const versionOutput = require("node:child_process").execFileSync(candidate, ["--version"], {
          encoding: "utf8",
          timeout: 5000,
        }).trim();
        const match = versionOutput.match(/Python (\d+)\.(\d+)/);
        if (match) {
          const major = parseInt(match[1], 10);
          const minor = parseInt(match[2], 10);
          if (major > 3 || (major === 3 && minor >= 13)) {
            return candidate;
          }
        }
        // If version check failed or version < 3.13, continue to next candidate
      } catch {
        // Try next candidate
      }
    }

    // No suitable Python found - provide actionable error
    throw new Error(
      "No suitable Python >=3.13 found. Install Python 3.13+ (e.g., via 'uv python install 3.13' or Homebrew), " +
        "or set 'pythonPath' in plugin settings to the correct executable."
    );
  }

  let pythonExecutable: string | undefined;
  let dictationClient: DictationClient | undefined;
  let engineState: "unloaded" | "loading" | "ready" | "error" = "unloaded";
  let engineError: string | undefined;
  let engineLoadMs: number | undefined;

  async function startEngine(): Promise<void> {
    if (engineState === "loading" || engineState === "ready") return;
    engineState = "loading";
    engineError = undefined;
    engineLoadMs = undefined;
    changed();

    const serverScript = path.join(ctx.directory, "python", "dictation_server.py");
    if (!fs.existsSync(serverScript)) {
      engineState = "error";
      engineError = `Python server script not found at ${serverScript}. Reinstall the plugin.`;
      changed();
      throw new Error(engineError);
    }

    pythonExecutable = discoverPython(settings.pythonPath);

    const events: DictationEvents = {
      onLoaded: (loadMs) => {
        engineState = "ready";
        engineLoadMs = loadMs;
        changed();
      },
      onLoadError: (message) => {
        engineState = "error";
        engineError = message;
        changed();
      },
      onProcessError: (err) => {
        // Log but don't change state unless process dies
        console.error("[Universal Dictation] Python process error:", err.message);
      },
      onProcessExit: (code, signal) => {
        if (engineState !== "unloaded") {
          engineState = "error";
          engineError = `Python process exited unexpectedly (code=${code}, signal=${signal})`;
          changed();
        }
        dictationClient = undefined;
      },
      onText: (session, text, processed) => {
        sessions.reply({ type: "text", session, text, processed });
      },
      onDone: (session, text, processed) => {
        sessions.reply({ type: "done", session, text, processed });
      },
      onSessionError: (session, message) => {
        sessions.reply({ type: "session-error", session, message });
      },
    };

    const clientOptions: DictationClientOptions = {
      serverScript,
      modelPath: settings.modelPath,
      futureContextMs: settings.futureContextMs,
      precision: settings.precision,
      uvExecutable: "/opt/homebrew/bin/uv",
      dependencies: dependenciesFor(settings.modelPath),
    };

    dictationClient = new DictationClient(clientOptions, events);

    try {
      await dictationClient.start();
    } catch (err) {
      engineState = "error";
      engineError = err instanceof Error ? err.message : String(err);
      dictationClient = undefined;
      changed();
      throw err;
    }
  }

  async function stopEngine(): Promise<void> {
    if (dictationClient) {
      await dictationClient.shutdown();
      dictationClient = undefined;
    }
    engineState = "unloaded";
    engineError = undefined;
    engineLoadMs = undefined;
    changed();
  }

  async function restartEngine(): Promise<void> {
    await stopEngine();
    await startEngine();
  }

  let sessions: Sessions;

  const engine: SessionEngine = {
    ensure: async (config) => {
      if (engineState === "unloaded" || engineState === "error") await startEngine();
    },
    post: (request, _transfer) => {
      if (!dictationClient) throw new Error("Engine not running");
      const { type, session, ...rest } = request;
      switch (type) {
        case "start":
          const language = rest.language as string;
          dictationClient.startSession(session, language).catch((err) =>
            sessions.reply({ type: "session-error", session, message: err.message })
          );
          break;
        case "audio":
          const pcm16 = decodeAudio(rest.pcm16_base64 as string);
          if (!pcm16) throw new Error("Invalid audio chunk.");
          dictationClient.pushAudio(session, pcm16).catch((err) =>
            sessions.reply({ type: "session-error", session, message: err.message })
          );
          break;
        case "finish":
          dictationClient.finish(session).catch((err) =>
            sessions.reply({ type: "session-error", session, message: err.message })
          );
          break;
        case "cancel":
          dictationClient.cancel(session).catch((err) =>
            sessions.reply({ type: "session-error", session, message: err.message })
          );
          break;
      }
    },
    keepAlive: () => {
      // DictationClient manages its own process lifecycle
    },
  };

  sessions = new Sessions({
    engine,
    configuration: (requested) => ({
      config: {
        modelPath: settings.modelPath,
        futureContextMs: settings.futureContextMs,
        precision: settings.precision,
      },
      language: sessionLanguage(settings.language, requested),
    }),
  });

  function status(): Status {
    const modelExists = fs.existsSync(settings.modelPath);
    return {
      settings: { ...settings },
      platform: { key: platformKey, supported: process.platform === "darwin" || process.platform === "linux" },
      modelInstalled: modelExists,
      install: { phase: "done", done: 0, total: 0 },
      engine: {
        state: engineState,
        error: engineError,
        loadMs: engineLoadMs,
      },
      sessionActive: sessions.active,
    };
  }

  function save(next: Settings): void {
    fs.mkdirSync(ctx.dataDirectory, { recursive: true });
    const temporary = path.join(ctx.dataDirectory, `.settings-${randomUUID()}.tmp`);
    try {
      fs.writeFileSync(temporary, JSON.stringify(next, null, 2) + "\n", { flag: "wx", mode: 0o600 });
      fs.renameSync(temporary, settingsFile);
    } finally {
      fs.rmSync(temporary, { force: true });
    }
    settings = next;
  }

  const unregister = [
    ctx.handle("status", () => {
      assertActive();
      return status();
    }),
    ctx.handle("set-settings", async (input: unknown) => {
      assertActive();
      const patch = parseSettingsPatch(input);
      const next: Settings = { ...settings, ...patch };
      const keys = Object.keys(patch) as (keyof typeof patch)[];
      if (!keys.some((key) => next[key] !== settings[key])) return status();
      if (settings.revision === Number.MAX_SAFE_INTEGER) throw new Error("Settings revision limit reached.");
      next.revision = settings.revision + 1;
      // Reload model if relevant settings changed (compute BEFORE save updates settings)
      const reload = (["modelPath", "futureContextMs", "precision"] as const).some((key) => next[key] !== settings[key]);
      if (reload && sessions.active) throw new Error("Stop dictating before changing this setting.");
      save(next);
      if (reload) {
        await stopEngine();
        if (next.preload) void startEngine().catch(() => undefined);
      }
      changed();
      return status();
    }),
    ctx.handle("warm", () => {
      assertActive();
      if (settings.modelPath && fs.existsSync(settings.modelPath)) {
        void startEngine().catch(() => undefined);
      }
      return status();
    }),
    ctx.handle("restart-engine", () => {
      assertActive();
      return restartEngine().then(() => status());
    }),
    ctx.handle("download-model", async (input: unknown) => {
      assertActive();
      const { size } = input as { size: string };
      if (!size || !["tiny", "small", "medium", "large"].includes(size)) {
        throw new Error("Invalid model size");
      }
      // Map model size to pywhispercpp model names (Hugging Face ggerganov/whisper.cpp)
      const modelNameMap: Record<string, string> = {
        tiny: "tiny",
        small: "small",
        medium: "medium",
        large: "large-v3", // latest large model
      };
      const modelName = modelNameMap[size];
      const url = `https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-${modelName}.bin`;
      const targetDir = path.join(ctx.dataDirectory, "models");
      fs.mkdirSync(targetDir, { recursive: true });
      const filePath = path.join(targetDir, `ggml-${modelName}.bin`);
      const response = await fetch(url);
      if (!response.ok) {
        throw new Error(`Failed to download model (HTTP ${response.status}): ${url}`);
      }
      const arrayBuffer = await response.arrayBuffer();
      fs.writeFileSync(filePath, Buffer.from(arrayBuffer));
      // Update settings to point to downloaded model
      settings = { ...settings, modelPath: filePath };
      await save(settings);
      changed();
      return status();
    }),
    ctx.handle("session-start", (input: unknown) => {
      assertActive();
      if (!isRecord(input)) throw new Error("Invalid request.");
      return sessions.start(input.owner, input.language);
    }),
    ctx.handle("session-push", (input: unknown) => {
      assertActive();
      if (!isRecord(input)) throw new Error("Invalid request.");
      return sessions.push(input.session, input.audio, input.have);
    }),
    ctx.handle("session-finish", (input: unknown) => {
      assertActive();
      if (!isRecord(input)) throw new Error("Invalid request.");
      return sessions.finish(input.session, input.audio, input.have);
    }),
    ctx.handle("session-cancel", (input: unknown) => {
      assertActive();
      if (!isRecord(input)) throw new Error("Invalid request.");
      return sessions.cancel(input.session);
    }),
  ];

  // Auto-start if preload
  if (settings.preload && settings.modelPath && fs.existsSync(settings.modelPath)) {
    void startEngine().catch(() => undefined);
  }

  return async () => {
    if (disposed) return;
    disposed = true;
    clearTimeout(hint);
    unregister.splice(0).forEach((dispose) => dispose());
    sessions.dispose();
    await stopEngine();
  };
}

function decodeAudio(value: unknown): Int16Array | undefined {
  if (value === undefined || value === null || value === "") return undefined;
  if (typeof value !== "string" || value.length > 1_400_000 || !/^[A-Za-z0-9+/]*={0,2}$/.test(value)) {
    throw new Error("Invalid audio chunk.");
  }
  const bytes = Buffer.from(value, "base64");
  if (bytes.length % 2 !== 0) throw new Error("Invalid audio chunk.");
  // Copy into its own buffer
  const pcm = new Int16Array(bytes.length / 2);
  for (let index = 0; index < pcm.length; index++) pcm[index] = bytes.readInt16LE(index * 2);
  return pcm;
}