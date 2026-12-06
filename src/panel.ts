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
      card.append(node("div", "gigaam-state", `${PHASES[install.phase]}…`));
      const progress = node("div", "gigaam-progress");
      progress.append(node("i"));
      const figures = node("p", "gigaam-muted gigaam-figures");
      const actions = node("div", "gigaam-actions");
      card.append(progress, figures, actions);
      button(actions, "Cancel", () => act("install-cancel"));
      wasReady = false;
      render(status);
      return;
    } else if (!ready) {
      if (install.phase === "error") {
        card.dataset.tone = "error";
        card.append(node("div", "gigaam-state", "Model not found"), node("p", "", install.error ?? "The GigaAM model directory does not exist."));
      } else {
        card.append(node("div", "gigaam-state", "Model not installed"));
      }
      card.append(
        node("p", "", `On-device dictation transcribes speech locally using MLX or GGUF models. No audio leaves your device. The model must be at:`),
        node("p", "gigaam-code", status.settings.modelPath || "~/.lmstudio/models"),
        node("p", "gigaam-muted", "Install a model via LM Studio or place it at the path above, then click “Retry”.")
      );
      const actions = node("div", "gigaam-actions");
      card.append(actions);
      button(actions, "Retry", () => act("warm"), "default");
      button(actions, "Download model", () => act("download-model", { size: status.settings.modelSize }), "outline");
    } else {
      const engine = status.engine;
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
        node("p", "gigaam-muted", `Model: ${status.settings.modelPath.split("/").pop() || "on-device model"}, ${status.settings.futureContextMs} ms future context, ${PRECISION_LABELS[status.settings.precision]}.`),
        node("p", "gigaam-muted", status.settings.replaceBuiltIn
          ? "LearnHarness's Dictate button uses it. No Deepgram key is needed."
          : 'LearnHarness\'s Dictate button is using Deepgram. Turn on "Replace built-in dictation" below to use on-device dictation instead.')
      );
      const actions = node("div", "gigaam-actions");
      card.append(actions);
      button(actions, "Restart engine", () => act("restart-engine"), "outline");
      button(actions, "Download model", () => act("download-model", { size: status.settings.modelSize }), "outline");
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

function settingsRows(status: Status, change: (patch: SettingsPatch) => Promise<void>): PluginSettingsSchema["rows"] {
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
      key: "modelSize",
      type: "dropdown",
      label: "Whisper model size",
      value: settings.modelSize,
      description: "Select the Whisper model size to download when you press “Download model”.",
      options: [
        { value: "tiny", label: "Tiny (~150 MB)" },
        { value: "small", label: "Small (~500 MB)" },
        { value: "medium", label: "Medium (~1.5 GB)" },
        { value: "large", label: "Large (~3 GB)" },
      ],
      onChange: (modelSize: string) => change({ modelSize }),
    },
    {
      key: "modelPath",
      type: "text",
      label: "Model path",
      value: settings.modelPath || "",
      description: "Path to the GigaAM MLX model directory (config.json, tokenizer.model, weights.safetensors).",
      validate: (value: string) => (value.length > 4096 || /[\0\r\n]/.test(value) ? "Enter a single path." : undefined),
      onChange: (modelPath: string) => change({ modelPath }),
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
  const change = async (patch: SettingsPatch) => {
    store.publish(await ctx.call<Status>("set-settings", patch));
  };
  const apply = (status: Status) => {
    const schema = { rows: settingsRows(status, change) };
    if (rows) rows.update(schema);
    else rows = ctx.ui.mountSettingsRows(rowsSlot, schema, { signal });
  };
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