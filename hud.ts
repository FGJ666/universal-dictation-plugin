/** Floating indicator for dictation state. */
export interface HudCallbacks {
  done: () => void;
  cancel: () => void;
  dismiss: () => void;
  copy(text: string): Promise<void>;
}

export class Hud {
  private root: HTMLElement;
  private dot: HTMLElement;
  private meter: HTMLElement;
  private meterBar: HTMLElement;
  private label: HTMLElement;
  private detail: HTMLElement;
  private doneBtn: HTMLButtonElement;
  private cancelBtn: HTMLButtonElement;
  private copyBtn: HTMLButtonElement;

  constructor(private doc: Document, private callbacks: HudCallbacks) {
    this.root = this.doc.createElement("div");
    this.root.className = "gigaam-hud";
    this.root.hidden = true;
    this.root.setAttribute("role", "status");
    this.root.setAttribute("aria-live", "polite");

    this.dot = this.doc.createElement("div");
    this.dot.className = "gigaam-hud-dot";
    this.root.appendChild(this.dot);

    this.meter = this.doc.createElement("div");
    this.meter.className = "gigaam-hud-meter";
    this.meterBar = this.doc.createElement("i");
    this.meter.appendChild(this.meterBar);
    this.root.appendChild(this.meter);

    this.label = this.doc.createElement("div");
    this.label.className = "gigaam-hud-label";
    this.root.appendChild(this.label);

    this.detail = this.doc.createElement("div");
    this.detail.className = "gigaam-hud-detail";
    this.root.appendChild(this.detail);

    this.doneBtn = this.doc.createElement("button");
    this.doneBtn.className = "gigaam-hud-button gigaam-hud-primary";
    this.doneBtn.textContent = "Done";
    this.doneBtn.addEventListener("click", () => this.callbacks.done());
    this.root.appendChild(this.doneBtn);

    this.cancelBtn = this.doc.createElement("button");
    this.cancelBtn.className = "gigaam-hud-button";
    this.cancelBtn.textContent = "Cancel";
    this.cancelBtn.addEventListener("click", () => this.callbacks.cancel());
    this.root.appendChild(this.cancelBtn);

    this.copyBtn = this.doc.createElement("button");
    this.copyBtn.className = "gigaam-hud-button gigaam-hud-close";
    this.copyBtn.textContent = "Copy";
    this.copyBtn.hidden = true;
    this.copyBtn.addEventListener("click", () => {
      const text = this.detail.textContent ?? "";
      if (text) this.callbacks.copy(text);
    });
    this.root.appendChild(this.copyBtn);

    this.doc.body.appendChild(this.root);
  }

  show(state: "starting" | "loading" | "listening" | "finishing" | "message", detail = ""): void {
    this.root.hidden = false;
    this.root.dataset.state = state;
    this.root.dataset.tone = "";
    this.label.textContent = state.charAt(0).toUpperCase() + state.slice(1);
    this.detail.textContent = detail;
    this.doneBtn.hidden = state !== "message";
    this.cancelBtn.hidden = state === "message";
    this.copyBtn.hidden = state !== "message";
    this.meter.hidden = state !== "listening";
  }

  hide(): void {
    this.root.hidden = true;
    this.root.dataset.state = "";
    this.root.dataset.tone = "";
    this.detail.textContent = "";
    this.copyBtn.hidden = true;
  }

  level(value: number): void {
    if (this.root.dataset.state === "listening") {
      this.meterBar.style.transform = `scaleX(${Math.max(0.04, Math.min(1, value))})`;
    }
  }

  message(text: string, options?: { tone?: "error" | "info"; copy?: string }): void {
    this.root.hidden = false;
    this.root.dataset.state = "message";
    this.root.dataset.tone = options?.tone ?? "";
    this.label.textContent = options?.tone === "error" ? "Error" : "Dictation";
    this.detail.textContent = text;
    this.doneBtn.hidden = true;
    this.cancelBtn.hidden = true;
    this.copyBtn.hidden = !options?.copy;
    this.meter.hidden = true;
  }

  copied(): void {
    const original = this.copyBtn.textContent;
    this.copyBtn.textContent = "Copied!";
    setTimeout(() => {
      this.copyBtn.textContent = original;
    }, 1_000);
  }

  dispose(): void {
    this.root.remove();
  }
}