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
  type ModelOption,
  type Settings,
  type Status,
} from "./contract.ts";
import { DictationClient, type DictationClientOptions, type DictationEvents } from "./dictation-client.ts";
import { startBridgeServer, type BridgeDeps, type BridgeServerHandle } from "./bridge.ts";
import { Sessions, type SessionEngine } from "./sessions.ts";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Check if a path is a valid model (MLX directory or GGUF file). */
export function isValidModel(modelPath: string): boolean {
  if (!fs.existsSync(modelPath)) return false;

  const stat = fs.statSync(modelPath);
  if (stat.isDirectory()) {
    // MLX model: directory with config.json + (weights.safetensors OR model.safetensors)
    const hasConfig = fs.existsSync(path.join(modelPath, "config.json"));
    const hasWeights = fs.existsSync(path.join(modelPath, "weights.safetensors")) || fs.existsSync(path.join(modelPath, "model.safetensors"));
    return hasConfig && hasWeights;
  } else if (stat.isFile()) {
    // GGUF model: .bin or .gguf file
    const lower = modelPath.toLowerCase();
    return lower.endsWith(".bin") || lower.endsWith(".gguf");
  }
  return false;
}

/** Known GGUF models from ggerganov/whisper.cpp on Hugging Face. */
const WHISPER_CPP_MODELS: readonly { id: string; label: string; variant: string; sizeBytes: number; url: string }[] = [
  { id: "whisper-cpp-tiny", label: "Whisper Tiny (GGUF, ~75 MB)", variant: "tiny", sizeBytes: 75 * 1024 * 1024, url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin" },
  { id: "whisper-cpp-small", label: "Whisper Small (GGUF, ~244 MB)", variant: "small", sizeBytes: 244 * 1024 * 1024, url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin" },
  { id: "whisper-cpp-medium", label: "Whisper Medium (GGUF, ~769 MB)", variant: "medium", sizeBytes: 769 * 1024 * 1024, url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.bin" },
  { id: "whisper-cpp-large-v3", label: "Whisper Large-v3 (GGUF, ~1.5 GB)", variant: "large-v3", sizeBytes: 1550 * 1024 * 1024, url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin" },
] as const;

/** Scan ~/.lmstudio/models for local MLX models. */
function scanLocalMlxModels(): ModelOption[] {
  const models: ModelOption[] = [];
  const lmstudioRoot = path.join(os.homedir(), ".lmstudio/models");
  if (!fs.existsSync(lmstudioRoot)) return models;

  try {
    const orgs = fs.readdirSync(lmstudioRoot, { withFileTypes: true });
    for (const org of orgs) {
      if (!org.isDirectory()) continue;
      const orgPath = path.join(lmstudioRoot, org.name);
      const modelDirs = fs.readdirSync(orgPath, { withFileTypes: true });
      for (const modelDir of modelDirs) {
        if (!modelDir.isDirectory()) continue;
        const modelPath = path.join(orgPath, modelDir.name);
        // Check for MLX model markers (config.json + weights.safetensors or model.safetensors)
        const hasConfig = fs.existsSync(path.join(modelPath, "config.json"));
        const hasWeights = fs.existsSync(path.join(modelPath, "weights.safetensors")) || fs.existsSync(path.join(modelPath, "model.safetensors"));
        if (!hasConfig || !hasWeights) continue;

        // Determine backend from model name/path
        const lowerName = modelDir.name.toLowerCase();
        let backend: ModelOption["backend"] = "whisper-mlx";
        if (lowerName.includes("gigaam")) backend = "gigaam";
        else if (lowerName.includes("whisper")) backend = "whisper-mlx";

        // Try to get size
        let sizeBytes: number | undefined;
        try {
          const stats = fs.statSync(path.join(modelPath, hasWeights ? (fs.existsSync(path.join(modelPath, "weights.safetensors")) ? "weights.safetensors" : "model.safetensors") : "config.json"));
          sizeBytes = stats.size;
        } catch {}

        models.push({
          id: `local-${org.name}-${modelDir.name}`,
          label: `${org.name}/${modelDir.name} (MLX, local)`,
          path: modelPath,
          backend,
          variant: undefined,
          sizeBytes,
          installed: true,
          source: "local",
        });
      }
    }
  } catch (error) {
    console.error("[Universal Dictation] Failed to scan local MLX models:", error);
  }
  return models;
}

/** Get all available models (remote GGUF + local MLX). */
export async function listAvailableModels(currentModelPath: string, dataDirectory: string): Promise<ModelOption[]> {
  const models: ModelOption[] = [];

  // Add remote GGUF models from whisper.cpp
  for (const m of WHISPER_CPP_MODELS) {
    const localPath = path.join(dataDirectory, "models", `ggml-${m.variant}.bin`);
    const installed = fs.existsSync(localPath);
    models.push({
      id: m.id,
      label: m.label + (installed ? " ✓" : ""),
      path: localPath,
      backend: "whisper-cpp",
      variant: m.variant,
      sizeBytes: m.sizeBytes,
      installed,
      source: "remote",
      downloadUrl: m.url,
    });
  }

  // Add local MLX models
  const localModels = scanLocalMlxModels();
  for (const m of localModels) {
    // Mark as installed if it matches current modelPath
    const isCurrent = m.path === currentModelPath || currentModelPath.startsWith(m.path);
    models.push({ ...m, installed: isCurrent || m.installed, label: m.label + (isCurrent ? " ✓" : "") });
  }

  return models;
}

/** Resolve the Python worker script inside the installed package.
 * Community-catalog installs distribute files at the package root and under
 * `assets/` only, so the shipped layout is `assets/python/`. The top-level
 * `python/` fallback keeps legacy builds (full-dist local installs) working. */
export function resolveServerScript(directory: string): string {
  const modern = path.join(directory, "assets", "python", "dictation_server.py");
  if (fs.existsSync(modern)) return modern;
  const legacy = path.join(directory, "python", "dictation_server.py");
  return fs.existsSync(legacy) ? legacy : modern;
}

/** Prefer the Homebrew uv when it is installed; otherwise fall back to a plain
 * PATH lookup so the worker still launches on machines without /opt/homebrew.
 * A caller-provided DictationClientOptions.uvExecutable still wins. */
export function resolveUvExecutable(): string {
  const homebrewUv = "/opt/homebrew/bin/uv";
  return fs.existsSync(homebrewUv) ? homebrewUv : "uv";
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
  /** Runtime-only model override used by the native-mic bridge; never persisted. */
  let runtimeModelPath: string | undefined;
  /** Restores the override installed by an in-flight bridge request (per-request semantics). */
  let pendingOverrideRestore: (() => void) | undefined;
  /** The model path the engine should use: the runtime override when set, else the persisted setting. */
  const effectiveModelPath = (): string => runtimeModelPath ?? settings.modelPath;
  /** Resolves when an in-flight startEngine() completes (success or failure). */
  let engineLoadWait: Promise<void> | undefined;

  async function startEngine(): Promise<void> {
    if (engineState === "loading" || engineState === "ready") {
      // A start is already in flight (preload/warm/bridge): wait for its
      // 'loaded' reply instead of spawning a second worker or returning early.
      if (engineState === "loading" && engineLoadWait) await engineLoadWait;
      return;
    }
    engineState = "loading";
    engineError = undefined;
    engineLoadMs = undefined;
    changed();

    const serverScript = resolveServerScript(ctx.directory);
    if (!fs.existsSync(serverScript)) {
      engineState = "error";
      engineError = `Python server script not found at ${serverScript}. Reinstall the plugin.`;
      changed();
      throw new Error(engineError);
    }

    pythonExecutable = discoverPython(settings.pythonPath);

    // The instance whose events these are; compared at exit time so a worker we
    // already replaced can never touch the live engine.
    let client: DictationClient | undefined;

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
        // A worker we already stopped/replaced is not the engine any more:
        // ignore its exit entirely so it cannot clobber the current one.
        if (dictationClient !== client) return;
        // An exit we asked for (stop/restart/dispose) is not a crash.
        if (client?.exitExpected) return;
        if (engineState !== "unloaded") {
          engineState = "error";
          const tail = client?.stderrTail ?? "";
          engineError = `Python process exited unexpectedly (code=${code}, signal=${signal})` + (tail ? `\n${tail}` : "");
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

    const modelPath = effectiveModelPath();
    const clientOptions: DictationClientOptions = {
      serverScript,
      modelPath,
      futureContextMs: settings.futureContextMs,
      precision: settings.precision,
      uvExecutable: resolveUvExecutable(),
      // All worker dependencies are pinned in python/uv.lock — the backend no
      // longer tweaks the uv package list per model. Point uv's project
      // environment at plugin data so read-only installs keep working.
      dataDirectory: ctx.dataDirectory,
    };

    client = new DictationClient(clientOptions, events);
    dictationClient = client;

    const loading = client.start().then(() => undefined);
    engineLoadWait = loading;
    try {
      await loading;
    } catch (err) {
      engineState = "error";
      engineError = err instanceof Error ? err.message : String(err);
      dictationClient = undefined;
      changed();
      throw err;
    } finally {
      if (engineLoadWait === loading) engineLoadWait = undefined;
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

  // --- Native-mic bridge ("Custom transcription server") -------------------
  // Serves an OpenAI-compatible /audio/transcriptions endpoint on loopback so
  // LearnHarness's native microphone can transcribe with this plugin's model.

  let bridge: BridgeServerHandle | undefined;
  let bridgeError: string | undefined;
  let bridgeTask: Promise<void> | undefined;

  const bridgeDeps: BridgeDeps = {
    currentModelPath: () => effectiveModelPath(),
    listModels: () => listAvailableModels(effectiveModelPath(), ctx.dataDirectory),
    health: () => ({
      engine: engineState,
      model: effectiveModelPath() ? path.basename(effectiveModelPath()) : null,
    }),
    // The bridge must not transcribe while a panel streaming session is live:
    // the worker's single stdio loop would stall the session.
    sessionActive: () => sessions.active,
    ensureWorker: async (modelPath?: string) => {
      if (modelPath !== undefined && path.resolve(modelPath) !== path.resolve(effectiveModelPath())) {
        // Hot-swap: replace the running engine with the requested model for
        // this request only. settings.modelPath (the persisted choice) is
        // left untouched — the override is runtime-only and is undone by
        // restoreModelOverride when the bridge settles the request.
        const previous = runtimeModelPath;
        runtimeModelPath = modelPath;
        const restore = () => {
          runtimeModelPath = previous;
          pendingOverrideRestore = undefined;
        };
        pendingOverrideRestore = restore;
        try {
          await restartEngine();
        } catch (error) {
          restore();
          throw error;
        }
      }
      if (engineState === "loading" && engineLoadWait && dictationClient) {
        // A start is already in flight (preload/warm): wait for its reply.
        await engineLoadWait;
      } else if (engineState === "unloaded" || engineState === "error" || !dictationClient) {
        // Not running (or state claims ready but the worker is gone, e.g. a
        // stale 'loaded' from a replaced worker): start it. The first cold
        // start can take several seconds while the model loads.
        if (engineState === "ready" || engineState === "loading") engineState = "error";
        await startEngine();
      }
      const client = dictationClient;
      if (!client) throw new Error("Engine not running");
      return {
        transcribe: (pcmBase64: string, language: string) => client.transcribe(pcmBase64, language),
      };
    },
    // Per-request override semantics: undo the runtime model swap once the
    // bridge request settles, so a hot-swap never leaks into later requests
    // or panel state.
    restoreModelOverride: () => {
      pendingOverrideRestore?.();
    },
  };

  /** (Re)bind the bridge server to match the current bridge settings. */
  function applyBridge(): Promise<void> {
    bridgeTask = (async () => {
      if (bridge) {
        const previous = bridge;
        bridge = undefined;
        await previous.close();
      }
      if (disposed || !settings.bridgeEnabled) return;
      try {
        const handle = await startBridgeServer(bridgeDeps, { port: settings.bridgePort });
        if (disposed) {
          await handle.close();
          return;
        }
        bridge = handle;
        bridgeError = undefined;
      } catch (error) {
        // EADDRINUSE & friends: surface a clear status, never crash the backend.
        bridgeError = error instanceof Error ? error.message : String(error);
        console.error(
          `[Universal Dictation] Native dictation bridge could not listen on 127.0.0.1:${settings.bridgePort}: ${bridgeError}`,
        );
      }
    })();
    return bridgeTask;
  }

  function status(): Status {
    // Effective path (runtime bridge override included) so the panel agrees
    // with what the bridge is actually using while an override request runs.
    const modelExists = isValidModel(effectiveModelPath());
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
      dataDirectory: ctx.dataDirectory,
      bridge: {
        enabled: settings.bridgeEnabled,
        port: settings.bridgePort,
        listening: bridge?.listening() ?? false,
        error: bridge ? bridge.error() : bridgeError,
      },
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
    // A persisted model change (settings UI, model download, model deletion)
    // always wins over a runtime bridge override.
    if (next.modelPath !== settings.modelPath) runtimeModelPath = undefined;
    settings = next;
  }

  const unregister = [
    ctx.handle("status", () => {
      assertActive();
      return status();
    }),
    ctx.handle("list-models", async () => {
      assertActive();
      // Effective path (runtime bridge override included): the ✓ marks must
      // agree with the bridge while an override request is in flight.
      return { models: await listAvailableModels(effectiveModelPath(), ctx.dataDirectory) };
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
      const bridgeChanged = next.bridgeEnabled !== settings.bridgeEnabled || next.bridgePort !== settings.bridgePort;
      save(next);
      if (reload) {
        await stopEngine();
        if (next.preload) void startEngine().catch(() => undefined);
      }
      if (bridgeChanged) await applyBridge();
      changed();
      return status();
    }),
    ctx.handle("warm", () => {
      assertActive();
      if (settings.modelPath && isValidModel(settings.modelPath)) {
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
      const { modelId } = input as { modelId: string };
      if (!modelId) {
        throw new Error("Missing modelId");
      }
      // Look up model in WHISPER_CPP_MODELS by modelId
      const modelInfo = WHISPER_CPP_MODELS.find((m) => m.id === modelId);
      if (!modelInfo) {
        throw new Error(`Unknown model: ${modelId}`);
      }
      const url = modelInfo.url;
      const targetDir = path.join(ctx.dataDirectory, "models");
      fs.mkdirSync(targetDir, { recursive: true });
      const fileName = `ggml-${modelInfo.variant}.bin`;
      const filePath = path.join(targetDir, fileName);
      const response = await fetch(url);
      if (!response.ok) {
        throw new Error(`Failed to download model (HTTP ${response.status}): ${url}`);
      }
      const arrayBuffer = await response.arrayBuffer();
      fs.writeFileSync(filePath, Buffer.from(arrayBuffer));
      // Persist the new model choice only once the file is safely on disk.
      settings = { ...settings, modelPath: filePath };
      await save(settings);
      // A running engine still holds the *previous* model in memory, so it would
      // keep transcribing with the old model while the status card describes the
      // new one. Restart it so the new model is actually in use. stopEngine marks
      // the shutdown intentional, so the old worker's clean exit is expected and
      // never reported as a crash. When no engine is running we only persist the
      // settings — we do not spawn a worker for a model the user has not chosen.
      if (engineState === "loading" || engineState === "ready") {
        await restartEngine();
      }
      changed();
      return status();
    }),
    ctx.handle("delete-model", async (input: unknown) => {
      assertActive();
      const { modelPath } = input as { modelPath?: string };
      // Use current modelPath if not provided
      const targetPath = modelPath ?? settings.modelPath;
      if (!targetPath) {
        throw new Error("Missing modelPath");
      }
      const resolvedModelPath = path.resolve(targetPath);
      const resolvedModelsDir = path.resolve(path.join(ctx.dataDirectory, "models"));
      // Allow deletion of models in plugin-managed GGUF directory OR MLX models (directories with config.json)
      const isPluginGguf = resolvedModelPath.startsWith(resolvedModelsDir + path.sep) && (targetPath.toLowerCase().endsWith(".bin") || targetPath.toLowerCase().endsWith(".gguf"));
      const isMlxDirectory = fs.existsSync(resolvedModelPath) && fs.statSync(resolvedModelPath).isDirectory() && fs.existsSync(path.join(resolvedModelPath, "config.json"));
      if (!isPluginGguf && !isMlxDirectory) {
        throw new Error("Cannot delete model: only plugin-managed GGUF models or valid MLX model directories can be deleted");
      }
      if (!fs.existsSync(resolvedModelPath)) {
        throw new Error("Model file not found");
      }
      // If the deleted file is the one the engine is currently running on, stop
      // the engine first: otherwise the status card would keep claiming a running
      // engine backed by a file that no longer exists.
      const removingCurrent = settings.modelPath !== "" && path.resolve(settings.modelPath) === resolvedModelPath;
      if (removingCurrent) await stopEngine();
      // Delete: file for GGUF, directory (recursive) for MLX
      const isDirectory = fs.statSync(resolvedModelPath).isDirectory();
      fs.rmSync(resolvedModelPath, { force: true, recursive: isDirectory });
      // If the deleted model was the current one, clear modelPath
      if (removingCurrent) {
        settings = { ...settings, modelPath: "" };
        await save(settings);
      }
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
  if (settings.preload && settings.modelPath && isValidModel(settings.modelPath)) {
    void startEngine().catch(() => undefined);
  }

  // Native-mic bridge: serve the "Custom transcription server" endpoint on
  // loopback so LearnHarness's own microphone can transcribe with this
  // plugin's model. Listen failures (e.g. EADDRINUSE) surface via status().
  if (settings.bridgeEnabled) void applyBridge();

  return async () => {
    if (disposed) return;
    disposed = true;
    clearTimeout(hint);
    unregister.splice(0).forEach((dispose) => dispose());
    sessions.dispose();
    await bridgeTask?.catch(() => undefined);
    if (bridge) {
      const handle = bridge;
      bridge = undefined;
      await handle.close();
    }
    runtimeModelPath = undefined;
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