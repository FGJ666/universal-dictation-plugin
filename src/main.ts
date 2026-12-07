/** Frontend entry. One activation per LearnHarness window.
 *
 * Main job: make LearnHarness's own Dictate button transcribe on this computer
 * (src/builtin.ts). */
import type { PluginFrontendContext } from "learnharness-plugin-api";
import { installBuiltinReplacement } from "./builtin.ts";
import { MAX_PUSH_BASE64, type SessionUpdate, type Status } from "./contract.ts";
import { Hud } from "./hud.ts";
import { mountSettings, openSetupDialog, openModelSelectorDialog, type StatusStore } from "./panel.ts";

const MICROPHONE =
  '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" x2="12" y1="19" y2="22"/></svg>';

function toBase64(pcm: Int16Array): string {
  const bytes = new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength);
  let binary = "";
  for (let offset = 0; offset < bytes.length; offset += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + 0x8000));
  }
  return btoa(binary);
}

function concat(blocks: Int16Array[]): Int16Array {
  const merged = new Int16Array(blocks.reduce((sum, block) => sum + block.length, 0));
  let offset = 0;
  for (const block of blocks) {
    merged.set(block, offset);
    offset += block.length;
  }
  return merged;
}

function message(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** A per-window owner token; randomUUID needs a secure context, so fall back. */
function ownerToken(): string {
  if (typeof crypto.randomUUID === "function") return crypto.randomUUID();
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

export function activate(ctx: PluginFrontendContext): () => void {
  // Ensure openModelSelectorDialog is included in bundle (referenced from panel.ts callbacks)
  void openModelSelectorDialog;
  const signal = ctx.signal;
  let disposed = false;
  /** One owner per window: starting a dictation replaces this window's previous one. */
  const owner = ownerToken();

  /* ---- status shared by the action, the dialog and the settings page ---- */
  let status: Status | undefined;
  const listeners = new Set<(status: Status) => void>();
  const store: StatusStore = {
    current: () => status,
    publish(next) {
      if (disposed) return;
      status = next;
      for (const listener of [...listeners]) listener(next);
    },
    async refresh() {
      const next = await ctx.call<Status>("status");
      store.publish(next);
      return next;
    },
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
  const reread = () => {
    void store.refresh().catch(() => undefined);
  };

  /* ---- floating indicator ---- */
  const hud = new Hud(document, {
    done: () => {},
    cancel: () => {},
    dismiss: () => hud.hide(),
    async copy(text) {
      try {
        await navigator.clipboard.writeText(text);
        hud.copied();
      } catch {
        hud.message("Copying was blocked.", { tone: "error" });
      }
    },
  });

  function receive(session: { transcript: string; have: number }, update: SessionUpdate): void {
    if (!update.text) return;
    session.have = update.length;
    session.transcript += update.text;
  }

  function apply(session: { transcript: string; have: number; phase: string }, update: SessionUpdate): void {
    if (session.phase === "over") return;
    receive(session, update);
    if (update.state === "ended") {
      const text =
        update.reason === "limit"
          ? "Dictation stopped after 20 minutes."
          : update.reason === "idle"
          ? "Dictation stopped because this window stopped sending audio."
          : update.error ?? "Dictation stopped.";
      hud.message(text, { tone: update.reason === "limit" ? "info" : "error" });
      session.phase = "over";
      return;
    }
    if (session.phase !== "listening") return;
    if (update.state === "loading") hud.show("loading");
    else {
      hud.show("listening", update.lagMs > 4_000 ? "Catching up…" : "");
    }
  }

  const cleanups: (() => void)[] = [];

  /* The built-in Dictate button: answer its Deepgram requests on this computer. */
  cleanups.push(
    installBuiltinReplacement(window, {
      owner,
      enabled: () => !disposed && status?.settings.replaceBuiltIn === true,
      async decided() {
        if (!status) await Promise.race([store.refresh(), new Promise((resolve) => setTimeout(resolve, 5_000))]);
        return !disposed && status?.settings.replaceBuiltIn === true;
      },
      call: (operation, input) => ctx.call(operation, input),
      async installed() {
        let current = status ?? (await store.refresh());
        if (!current.modelInstalled) current = await store.refresh();
        return current.modelInstalled;
      },
      setUp: () => openSetupDialog(ctx, store, signal, { label: "Done", hint: "Ready. Press Dictate again to start." }),
      note: (text, options) => hud.message(text, options),
      late(text) {
        hud.message("These last words were recognised after LearnHarness stopped waiting:", { copy: text });
      },
    })
  );

  cleanups.push(ctx.registerSettings((container: HTMLElement, mountSignal: AbortSignal) => mountSettings(container, ctx, store, mountSignal)) as () => void);
  cleanups.push(ctx.onNotification((event: { topic: string }) => {
    if (event.topic === "status") reread();
  }));
  cleanups.push(ctx.onResync(reread));

  return () => {
    if (disposed) return;
    disposed = true;
    hud.dispose();
    cleanups.splice(0).reverse().forEach((dispose) => dispose());
    listeners.clear();
  };
}