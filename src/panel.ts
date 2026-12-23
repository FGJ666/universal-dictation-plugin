/** Settings page and status card. */
import type { PluginFrontendContext, PluginSettingsSchema, PluginWidgetHandle } from "learnharness-plugin-api";
import {
  AUTO_LANGUAGE,
  DEFAULT_SETTINGS,
  FUTURE_CONTEXT_LABELS,
  FUTURE_CONTEXT_OPTIONS,
  HOST_LANGUAGE,
  LIMITS,
  LANGUAGES,
  PRECISION_LABELS,
  PRECISION_MEMORY,
  PRECISIONS,
  type FutureContextMs,
  type ModelOption,
  type Precision,
  type Settings,
  type SettingsPatch,
  type Status,
} from "./contract.ts";

export interface StatusStore {
  current(): Status | undefined;
  refresh(): Promise<Status>;
  subscribe(listener: (status: Status) => void): () => void;
  publish(status: Status): void;
}

function node<K extends keyof HTMLElementTagNameMap>(tag: K, className = "", text?: string): HTMLElementTagNameMap[K] {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function formatBytes(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`;
  if (bytes >= 1e6) return `${Math.round(bytes / 1e6)} MB`;
  return `${Math.max(1, Math.round(bytes / 1e3))} kB`;
}

/** Show a transient toast message anchored to the settings panel. */
function showToast(container: HTMLElement, text: string, tone: "error" | "success" | "info" = "info"): void {
  const toast = node("div", `gigaam-toast gigaam-toast-${tone}`);
  toast.textContent = text;
  container.appendChild(toast);
  // Force reflow for animation
  toast.getBoundingClientRect();
  toast.classList.add("gigaam-toast-visible");
  setTimeout(() => {
    toast.classList.remove("gigaam-toast-visible");
    toast.addEventListener("transitionend", () => toast.remove(), { once: true });
  }, 3500);
}

const PHASES: Record<Status["install"]["phase"], string> = {
  idle: "",
  "downloading-model": "Downloading the model",
  "unpacking-model": "Verifying and unpacking the model",
  done: "",
  error: "",
};

/** Mount the live installation/status card. Returns cleanup. */
export function mountInstallation(
  container: HTMLElement,
  ctx: PluginFrontendContext,
  store: StatusStore,
  signal: AbortSignal,
  options: { onReady?: () => void } = {},
): () => void {
  const card = node("div", "gigaam-card");
  container.append(card);
  const widgets: PluginWidgetHandle<unknown>[] = [];
  let rendered = "";
  let wasReady: boolean | undefined;

  const act = async (operation: string, payload?: unknown) => {
    try {
      store.publish(await ctx.call<Status>(operation, payload));
    } catch (error) {
      await store.refresh().catch(() => undefined);
      throw error;
    }
  };

  /** Normalize a path (resolve . and .., remove duplicate slashes). */
  const normalizePath = (p: string): string => {
    const parts = p.split("/").filter((part) => part !== "" && part !== ".");
    const resolved: string[] = [];
    for (const part of parts) {
      if (part === "..") {
        resolved.pop();
      } else {
        resolved.push(part);
      }
    }
    return "/" + resolved.join("/");
  };

  /** Check if a model path is in the plugin-managed models directory. */
  const isPluginManagedModel = (modelPath: string, dataDirectory: string): boolean => {
    const modelsDir = dataDirectory.replace(/\/+$/, "") + "/models";
    const resolvedModelPath = normalizePath(modelPath);
    const resolvedModelsDir = normalizePath(modelsDir);
    return resolvedModelPath.startsWith(resolvedModelsDir + "/") || resolvedModelPath === resolvedModelsDir;
  };

  const button = (parent: HTMLElement, label: string, onClick: () => void | Promise<void>, variant: "default" | "outline" | "destructive" = "outline") => {
    const slot = node("span");
    parent.append(slot);
    widgets.push(ctx.ui.mountButton(slot, { label, onClick, variant, size: "sm" }, { signal }) as PluginWidgetHandle<unknown>);
  };

  function render(status: Status): void {
    const ready = status.modelInstalled;
    const install = status.install;
    const busy = install.phase !== "idle" && install.phase !== "done" && install.phase !== "error";
    const shape = JSON.stringify([status.platform, ready, busy ? install.phase : install, status.engine, status.settings.futureContextMs, status.settings.precision, status.settings.replaceBuiltIn]);
    if (shape === rendered) {
      const bar = card.querySelector<HTMLElement>(".gigaam-progress > i");
      const figures = card.querySelector<HTMLElement>(".gigaam-figures");
      if (bar && install.total > 0) bar.style.width = `${Math.min(100, (install.done / install.total) * 100).toFixed(1)}%`;
      if (figures && install.total > 0) figures.textContent = `${formatBytes(install.done)} of ${formatBytes(install.total)}`;
      return;
    }
    rendered = shape;
    widgets.splice(0).forEach((widget) => widget.dispose());
    card.replaceChildren();
    card.dataset.tone = "";

    if (!status.platform.supported) {
      card.dataset.tone = "error";
      card.append(
        node("div", "gigaam-state", "This computer is not supported"),
        node("p", "gigaam-muted", "On-device dictation requires macOS (Apple Silicon) or Linux with MLX support.")
      );
    } else if (busy) {
      card.append(node("div", "gigaam-state", `${PHASES[install.phase] || "Downloading the model"}…`));
      const progress = node("div", "gigaam-progress");
      progress.append(node("i"));
      const figures = node("p", "gigaam-muted gigaam-figures");
      const actions = node("div", "gigaam-actions");
      card.append(progress, figures, actions);
      if (install.phase !== "error") {
        button(actions, "Cancel", () => act("install-cancel"));
      }
      wasReady = false;
      render(status);
      return;
    } else if (!ready) {
      const modelPath = status.settings.modelPath;
      if (modelPath) {
        // Model path is set but model not installed
        if (install.phase === "error") {
          card.dataset.tone = "error";
          card.append(node("div", "gigaam-state", "Model not found at configured path"), node("p", "", install.error ?? "The model directory does not exist."));
        } else {
          card.append(node("div", "gigaam-state", "Model not found at configured path"));
        }
        card.append(
          node("p", "", "The configured model path does not exist on disk:"),
          node("p", "gigaam-code", modelPath),
          node("p", "gigaam-muted", "Choose a different model from the Settings → Model dropdown, or download one from the list.")
        );
      } else {
        // No model path selected
        card.append(node("div", "gigaam-state", "No model selected"));
        card.append(
          node("p", "", "On-device dictation transcribes speech locally using MLX or GGUF models. No audio leaves your device."),
          node("p", "gigaam-muted", "Choose a model from the Settings → Model dropdown, or download one from the list.")
        );
      }
      const actions = node("div", "gigaam-actions");
      card.append(actions);
      button(actions, "Retry", () => act("warm"), "default");
    } else {
      const engine = status.engine;
      const modelName = status.settings.modelPath.split("/").pop() || "on-device model";
      const line =
        engine.state === "ready"
          ? `Model loaded (took ${engine.loadMs !== undefined ? (engine.loadMs / 1000).toFixed(1) : "?"} s).`
          : engine.state === "loading"
          ? "Loading the model…"
          : engine.state === "error"
          ? engine.error ?? "The speech engine failed."
          : "The model is not loaded right now; it loads when you start dictating.";
      if (engine.state === "error") card.dataset.tone = "error";
      card.append(
        node("div", "gigaam-state", engine.state === "error" ? "Speech engine problem" : "Ready — dictation is transcribed on this computer"),
        node("p", engine.state === "error" ? "" : "gigaam-muted", line),
        node("p", "gigaam-muted", `Model: ${modelName}, ${status.settings.futureContextMs} ms future context, ${PRECISION_LABELS[status.settings.precision]}.`),
        node("p", "gigaam-muted", status.settings.replaceBuiltIn
          ? "LearnHarness's Dictate button uses it. No Deepgram key is needed."
          : 'LearnHarness\'s Dictate button is using Deepgram. Turn on "Replace built-in dictation" below to use on-device dictation instead.')
      );
      const actions = node("div", "gigaam-actions");
      card.append(actions);
      button(actions, "Restart engine", () => act("restart-engine"), "outline");

      // Delete model button (only for plugin-managed models)
      const isManaged = isPluginManagedModel(status.settings.modelPath, status.dataDirectory);
      if (isManaged) {
        button(actions, "Delete model", async () => {
          const confirmed = window.confirm(`Delete ${modelName}? This cannot be undone.`);
          if (!confirmed) return;
          try {
            showToast(card, `Deleting ${modelName}…`, "info");
            await act("delete-model", { modelPath: status.settings.modelPath });
            showToast(card, `Model "${modelName}" deleted`, "success");
          } catch (error) {
            showToast(card, `Delete failed: ${error instanceof Error ? error.message : String(error)}`, "error");
          }
        }, "destructive");
      }
    }
    if (wasReady === false && ready) options.onReady?.();
    wasReady = ready;
  }

  const unsubscribe = store.subscribe(render);
  const now = store.current();
  if (now) render(now);
  void store.refresh().catch((error) => {
    card.replaceChildren(node("div", "gigaam-state", "Could not read dictation status"), node("p", "", error instanceof Error ? error.message : String(error)));
  });
  return () => {
    unsubscribe();
    widgets.splice(0).forEach((widget) => widget.dispose());
    card.remove();
  };
}

/** First-run dialog: explain, then offer the closing action. */
export function openSetupDialog(
  ctx: PluginFrontendContext,
  store: StatusStore,
  signal: AbortSignal,
  after: { label: string; hint?: string; run?: () => void },
): void {
  const controller = new AbortController();
  const scope = AbortSignal.any([signal, controller.signal]);
  const dialog = ctx.ui.openDialog(
    {
      title: "Set up on-device dictation",
      content(container: HTMLElement, mountSignal: AbortSignal) {
        const panel = node("div", "gigaam-panel gigaam-dialog");
        panel.append(node("h2", "", "Set up on-device dictation"));
        container.append(panel);
        const slot = node("div");
        const actions = node("div", "gigaam-actions");
        panel.append(slot, actions);
        const offerNext = () => {
          if (actions.childElementCount) return;
          if (after.hint) actions.append(node("span", "gigaam-muted", after.hint));
          const next = node("span");
          actions.append(next);
          ctx.ui.mountButton(next, { label: after.label, variant: "default", size: "sm", onClick: () => { controller.abort(); after.run?.(); } }, { signal: mountSignal });
        };
        const cleanup = mountInstallation(slot, ctx, store, mountSignal, { onReady: offerNext });
        return () => { cleanup(); panel.remove(); };
      },
      onClose: () => controller.abort(),
    },
    { signal: scope }
  );
  scope.addEventListener("abort", () => dialog.dispose(), { once: true });
}

/** Open a dialog to select a model from available options (remote GGUF + local MLX). */
export async function openModelSelectorDialog(
  ctx: PluginFrontendContext,
  store: StatusStore,
  signal: AbortSignal,
): Promise<void> {
  const status = await store.refresh();
  const models = await ctx.call<{ models: ModelOption[] }>("list-models");
  const controller = new AbortController();
  const scope = AbortSignal.any([signal, controller.signal]);

  return new Promise((resolve) => {
    const dialog = ctx.ui.openDialog(
      {
        title: "Select a model",
        content(container: HTMLElement, mountSignal: AbortSignal) {
          const panel = node("div", "gigaam-panel gigaam-dialog");
          panel.append(node("h2", "", "Select a model"));
          container.append(panel);

          const description = node("p", "gigaam-muted", "Choose a model to use for on-device dictation. Remote models will be downloaded on first use.");
          panel.append(description);

          // Model list
          const list = node("div", "gigaam-model-list");
          panel.append(list);

          let selectedModel: ModelOption | null = null;
          let selectedElement: HTMLElement | null = null;

          for (const model of models.models) {
            const item = node("div", "gigaam-model-item");
            item.dataset.modelId = model.id;

            const info = node("div", "gigaam-model-info");
            const name = node("div", "gigaam-model-name", model.label);
            const meta = node("div", "gigaam-model-meta");
            const parts: string[] = [];
            if (model.backend) parts.push(model.backend.toUpperCase());
            if (model.variant) parts.push(model.variant);
            if (model.sizeBytes) parts.push(formatBytes(model.sizeBytes));
            if (model.source === "local") parts.push("local");
            else if (model.installed) parts.push("downloaded");
            meta.textContent = parts.join(" • ");
            info.append(name, meta);
            item.append(info);

            if (model.installed) {
              const badge = node("span", "gigaam-badge", "Installed");
              item.append(badge);
            }

            item.addEventListener("click", () => {
              if (selectedElement) selectedElement.classList.remove("selected");
              item.classList.add("selected");
              selectedElement = item;
              selectedModel = model;
            });

            // Pre-select current model
            if (model.path === status.settings.modelPath || status.settings.modelPath.startsWith(model.path)) {
              item.classList.add("selected");
              selectedElement = item;
              selectedModel = model;
            }

            list.append(item);
          }

          // Add custom model option
          const customItem = node("div", "gigaam-model-item gigaam-model-custom");
          customItem.innerHTML = `
            <div class="gigaam-model-info">
              <div class="gigaam-model-name">➕ Add custom model…</div>
              <div class="gigaam-model-meta">Enter a local path or a direct download URL (.gguf, .bin, or MLX model directory)</div>
            </div>
          `;
          customItem.addEventListener("click", () => {
            if (selectedElement) selectedElement.classList.remove("selected");
            customItem.classList.add("selected");
            selectedElement = customItem;
            selectedModel = null; // null means custom
            showCustomInput();
          });
          list.append(customItem);

          // Custom model input (hidden by default)
          const customInputContainer = node("div", "gigaam-custom-input");
          customInputContainer.style.display = "none";
          panel.append(customInputContainer);

          function showCustomInput(): void {
            customInputContainer.style.display = "block";
            customInputContainer.replaceChildren();
            customInputContainer.append(
              node("label", "", "Model path or URL"),
              node("p", "gigaam-muted", "Enter a local filesystem path (e.g., ~/.lmstudio/models/org/model) or a direct download URL to a .gguf/.bin file or MLX model directory.")
            );
            const input = node("input", "gigaam-custom-path") as HTMLInputElement;
            input.type = "text";
            input.placeholder = "/path/to/model or https://example.com/model.gguf";
            input.style.width = "100%";
            input.style.marginTop = "8px";
            input.style.marginBottom = "12px";
            customInputContainer.append(input);
            const confirmBtn = node("button", "gigaam-btn gigaam-btn-primary", "Use this model");
            confirmBtn.addEventListener("click", async () => {
              const value = input.value.trim();
              if (!value) return;
              controller.abort();
              // Update settings with custom path
              await ctx.call<Status>("set-settings", { modelPath: value });
              store.refresh();
              resolve();
            });
            customInputContainer.append(confirmBtn);
          }

          // Actions
          const actions = node("div", "gigaam-actions");
          panel.append(actions);

          const cancelBtn = node("span");
          actions.append(cancelBtn);
          ctx.ui.mountButton(cancelBtn, { label: "Cancel", variant: "ghost", size: "sm", onClick: () => { controller.abort(); resolve(); } }, { signal: mountSignal });

          const selectBtn = node("span");
          actions.append(selectBtn);
          ctx.ui.mountButton(selectBtn, {
            label: "Select",
            variant: "default",
            size: "sm",
            onClick: async () => {
              if (!selectedModel) return; // custom handled separately
              controller.abort();
              await ctx.call<Status>("set-settings", { modelPath: selectedModel.path });
              store.refresh();
              resolve();
            },
            disabled: !selectedModel,
          }, { signal: mountSignal });

          return () => { panel.remove(); };
        },
        onClose: () => controller.abort(),
      },
      { signal: scope }
    );

    scope.addEventListener("abort", () => {
      dialog.dispose();
      resolve();
    }, { once: true });
  });
}

/** Open a dialog to enter a custom model path or URL. */
async function openCustomModelDialog(
  ctx: PluginFrontendContext,
  store: StatusStore,
  signal: AbortSignal,
): Promise<void> {
  const controller = new AbortController();
  const scope = AbortSignal.any([signal, controller.signal]);

  return new Promise((resolve) => {
    const dialog = ctx.ui.openDialog(
      {
        title: "Custom model path or URL",
        content(container: HTMLElement, mountSignal: AbortSignal) {
          const panel = node("div", "gigaam-panel gigaam-dialog");
          panel.append(node("h2", "", "Custom model path or URL"));
          container.append(panel);

          panel.append(
            node("p", "gigaam-muted", "Enter a local filesystem path (e.g., ~/.lmstudio/models/org/model) or a direct download URL to a .gguf/.bin file or MLX model directory.")
          );

          const input = node("input", "gigaam-custom-path") as HTMLInputElement;
          input.type = "text";
          input.placeholder = "/path/to/model or https://example.com/model.gguf";
          input.style.width = "100%";
          input.style.marginTop = "8px";
          input.style.marginBottom = "12px";
          panel.append(input);

          const actions = node("div", "gigaam-actions");
          panel.append(actions);

          const cancelBtn = node("span");
          actions.append(cancelBtn);
          ctx.ui.mountButton(cancelBtn, { label: "Cancel", variant: "ghost", size: "sm", onClick: () => { controller.abort(); resolve(); } }, { signal: mountSignal });

          const confirmBtn = node("span");
          actions.append(confirmBtn);
          ctx.ui.mountButton(confirmBtn, {
            label: "Use this model",
            variant: "default",
            size: "sm",
            onClick: async () => {
              const value = input.value.trim();
              if (!value) return;
              controller.abort();
              await ctx.call<Status>("set-settings", { modelPath: value });
              store.refresh();
              resolve();
            },
          }, { signal: mountSignal });

          return () => { panel.remove(); };
        },
        onClose: () => controller.abort(),
      },
      { signal: scope }
    );

    scope.addEventListener("abort", () => {
      dialog.dispose();
      resolve();
    }, { once: true });
  });
}

function settingsRows(
  status: Status,
  change: (patch: SettingsPatch) => Promise<void>,
  modelOptions: ModelOption[] = [],
  ctx?: PluginFrontendContext,
  store?: StatusStore,
  signal?: AbortSignal,
  toastContainer?: HTMLElement,
): PluginSettingsSchema["rows"] {
  const settings: Settings = status.settings;
  return [
    {
      key: "replaceBuiltIn",
      type: "toggle",
      label: "Replace built-in dictation",
      value: settings.replaceBuiltIn,
      description:
        "LearnHarness's own Dictate button and shortcut transcribe on this computer instead of Deepgram. No Deepgram key is needed and no audio leaves your device. Turn off to go back to Deepgram.",
      onChange: (replaceBuiltIn: boolean) => change({ replaceBuiltIn }),
    },
    {
      key: "language",
      type: "dropdown",
      label: "Language",
      value: settings.language,
      description: "By default this follows Settings → Dictation → Language. Languages this model does not cover are detected automatically.",
      options: [
        { value: HOST_LANGUAGE, label: "Same as LearnHarness's Dictation language" },
        { value: AUTO_LANGUAGE, label: "Detect automatically" },
        ...LANGUAGES.map((language) => ({ value: language.code, label: language.label })),
      ],
      onChange: (language: string) => change({ language }),
    },
    {
      key: "futureContextMs",
      type: "dropdown",
      label: "Future context (responsiveness)",
      value: String(settings.futureContextMs),
      description: "How often new words appear. Larger steps are more accurate and use less CPU. Each choice is a native streaming option.",
      options: FUTURE_CONTEXT_OPTIONS.map((ms) => ({ value: String(ms), label: FUTURE_CONTEXT_LABELS[ms] })),
      onChange: (futureContextMs: string) => change({ futureContextMs: Number(futureContextMs) as FutureContextMs }),
    },
    {
      key: "precision",
      type: "dropdown",
      label: "Model precision",
      value: settings.precision,
      description: `Half precision uses ${PRECISION_MEMORY.float16} of memory. Full precision uses ${PRECISION_MEMORY.float32} and may be more accurate.`,
      options: PRECISIONS.map((precision) => ({ value: precision, label: PRECISION_LABELS[precision] })),
      onChange: (precision: string) => change({ precision: precision as Precision }),
    },
    {
      key: "preload",
      type: "toggle",
      label: "Load the model when LearnHarness starts",
      value: settings.preload,
      description: "Makes the first dictation instant. Off: the model loads when you first press Dictate, which takes a few seconds.",
      onChange: (preload: boolean) => change({ preload }),
    },
    {
      key: "unloadAfterMinutes",
      type: "number",
      label: "Release the model after idle minutes",
      value: settings.unloadAfterMinutes,
      min: LIMITS.unloadAfterMinutes.min,
      max: LIMITS.unloadAfterMinutes.max,
      step: 1,
      description: `The loaded model uses ${PRECISION_MEMORY[settings.precision]} of memory. It is released after this long without dictating and loads again on the next use. 0 keeps it loaded.`,
      onChange: (unloadAfterMinutes: number) => change({ unloadAfterMinutes }),
    },
    {
      key: "bridgeEnabled",
      type: "toggle",
      label: "Native dictation bridge (Custom transcription server)",
      value: settings.bridgeEnabled,
      description:
        "Lets LearnHarness's own microphone transcribe with this plugin's model. To use it, open LearnHarness Settings → Dictation → Custom transcription server and enter http://127.0.0.1:<port>/v1 — with the default port that is http://127.0.0.1:8770/v1. Audio stays on this computer.",
      onChange: (bridgeEnabled: boolean) => change({ bridgeEnabled }),
    },
    {
      key: "bridgePort",
      type: "number",
      label: "Native dictation bridge port",
      value: settings.bridgePort,
      min: LIMITS.bridgePort.min,
      max: LIMITS.bridgePort.max,
      step: 1,
      description:
        "Loopback port the native dictation bridge listens on (127.0.0.1 only). Enter http://127.0.0.1:<port>/v1 in LearnHarness Settings → Dictation → Custom transcription server, using this port — for example http://127.0.0.1:8770/v1 by default.",
      onChange: (bridgePort: number) => change({ bridgePort }),
    },
    {
      key: "modelPath",
      type: "dropdown",
      label: "Model",
      value: settings.modelPath || "",
      description: "Select a model for on-device dictation. Choose “Custom…” to enter a path or URL manually.",
      options: modelOptions.map((m) => ({ value: m.path, label: m.label })).concat([{ value: "__custom__", label: "➕ Custom model path or URL…" }]),
      onChange: async (modelPath: string) => {
        if (modelPath === "__custom__") {
          await openCustomModelDialog(ctx!, store!, signal!);
          store!.refresh();
          return;
        }
        const selectedModel = modelOptions.find((m) => m.path === modelPath);
        if (selectedModel && !selectedModel.installed) {
          const sizeLabel = selectedModel.sizeBytes ? formatBytes(selectedModel.sizeBytes) : "unknown size";
          const confirmed = window.confirm(`Download ${selectedModel.label} (${sizeLabel})?`);
          if (!confirmed) {
            return;
          }
          if (toastContainer) {
            showToast(toastContainer, `Downloading ${selectedModel.label}…`, "info");
          }
          try {
            await ctx!.call<Status>("download-model", { modelId: selectedModel.id });
            if (toastContainer) {
              showToast(toastContainer, `Model "${selectedModel.label}" downloaded successfully`, "success");
            }
            change({ modelPath: selectedModel.path });
          } catch (error) {
            if (toastContainer) {
              showToast(toastContainer, `Download failed: ${error instanceof Error ? error.message : String(error)}`, "error");
            }
          }
        } else {
          change({ modelPath });
        }
      },
    },
    {
      key: "pythonPath",
      type: "text",
      label: "Python executable (optional)",
      value: settings.pythonPath,
      description: "Path to Python 3.13+ with gigaam-mlx installed. Leave blank to auto-discover (python3.13, python3, uv).",
      validate: (value: string) => (value.length > 1024 || /[\0\r\n]/.test(value) ? "Enter a single path." : undefined),
      onChange: (pythonPath: string) => change({ pythonPath }),
    },
  ];
}

/** The plugin's Settings page body. */
export function mountSettings(container: HTMLElement, ctx: PluginFrontendContext, store: StatusStore, signal: AbortSignal): () => void {
  const panel = node("div", "gigaam-panel");
  const top = node("div");
  const rowsSlot = node("div");
  panel.append(top, rowsSlot);
  container.append(panel);
  const cleanupInstallation = mountInstallation(top, ctx, store, signal);

  let rows: PluginWidgetHandle<PluginSettingsSchema> | undefined;
  let modelOptions: ModelOption[] = [];

  const change = async (patch: SettingsPatch) => {
    store.publish(await ctx.call<Status>("set-settings", patch));
  };

  const apply = (status: Status) => {
    const schema = { rows: settingsRows(status, change, modelOptions, ctx, store, signal, panel) };
    if (rows) rows.update(schema);
    else rows = ctx.ui.mountSettingsRows(rowsSlot, schema, { signal });
  };

  // Fetch available models once
  ctx.call<{ models: ModelOption[] }>("list-models").then((result) => {
    modelOptions = result.models;
    // Re-apply to update the model dropdown
    const current = store.current();
    if (current) apply(current);
  }).catch((error) => {
    console.error("[Universal Dictation] Failed to fetch models:", error);
  });

  let last = "";
  const unsubscribe = store.subscribe((status) => {
    const shape = JSON.stringify([status.settings, status.engine]);
    if (shape === last) return;
    last = shape;
    apply(status);
  });
  const now = store.current();
  if (now) {
    last = JSON.stringify([now.settings, now.engine]);
    apply(now);
  }
  return () => {
    unsubscribe();
    rows?.dispose();
    cleanupInstallation();
    panel.remove();
  };
}