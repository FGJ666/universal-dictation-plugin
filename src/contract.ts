/** Shared, side-effect-free contracts for the frontend and backend bundles. */

export const PLUGIN_NAME = "Universal dictation";
export const SAMPLE_RATE = 16_000;
/** Same cap VS Code applies to one built-in dictation session. */
export const MAX_SESSION_MS = 20 * 60_000;
/** A window that stops sending audio (closed, crashed, reloaded) loses its session. */
export const SESSION_IDLE_MS = 15_000;
/** Unprocessed audio beyond this means the computer cannot keep up in real time. */
export const MAX_LAG_MS = 45_000;
/** One bridge call may carry at most this much audio (base64 of 16-bit PCM). */
export const MAX_PUSH_BASE64 = 1_400_000;
/** Raw 16-bit PCM bytes of one batch transcription: 10 minutes at 16 kHz mono
 * (16000 samples/s x 2 bytes x 600 s). Mirrors MAX_BATCH_PCM_BYTES in
 * python/dictation_server.py; the native-mic bridge enforces the same ceiling
 * before the base64/worker round-trip. */
export const MAX_BATCH_PCM_BYTES = 19_200_000;

/* ----------------------------------------------------------------------------
 * Model backends supported by the universal dictation plugin
 * -------------------------------------------------------------------------- */

export const BACKENDS = ["gigaam", "whisper-mlx", "whisper-cpp"] as const;
export type Backend = (typeof BACKENDS)[number];
export function isBackend(value: unknown): value is Backend {
  return typeof value === "string" && (BACKENDS as readonly string[]).includes(value);
}
export const BACKEND_LABELS: Readonly<Record<Backend, string>> = {
  "gigaam": "GigaAM v4 (Russian/English, MLX)",
  "whisper-mlx": "Whisper (multilingual, MLX)",
  "whisper-cpp": "whisper.cpp (multilingual, GGUF)",
};

/* ----------------------------------------------------------------------------
 * Languages supported across all backends (Nova-3 monolingual codes)
 * -------------------------------------------------------------------------- */

export interface LanguageOption {
  code: string;
  label: string;
}

export const LANGUAGES: readonly LanguageOption[] = [
  { code: "multi", label: "Auto-detect (multilingual)" },
  { code: "af", label: "Afrikaans" },
  { code: "ar", label: "Arabic" },
  { code: "hy", label: "Armenian" },
  { code: "as", label: "Assamese" },
  { code: "be", label: "Belarusian" },
  { code: "bn", label: "Bengali" },
  { code: "bs", label: "Bosnian" },
  { code: "bg", label: "Bulgarian" },
  { code: "ca", label: "Catalan" },
  { code: "zh", label: "Chinese (Mandarin, Simplified)" },
  { code: "zh-TW", label: "Chinese (Mandarin, Traditional)" },
  { code: "zh-HK", label: "Chinese (Cantonese, Traditional)" },
  { code: "hr", label: "Croatian" },
  { code: "cs", label: "Czech" },
  { code: "da", label: "Danish" },
  { code: "nl", label: "Dutch" },
  { code: "en", label: "English" },
  { code: "et", label: "Estonian" },
  { code: "fi", label: "Finnish" },
  { code: "fr", label: "French" },
  { code: "ka", label: "Georgian" },
  { code: "de", label: "German" },
  { code: "de-CH", label: "German (Switzerland)" },
  { code: "el", label: "Greek" },
  { code: "gu", label: "Gujarati" },
  { code: "he", label: "Hebrew" },
  { code: "hi", label: "Hindi" },
  { code: "hu", label: "Hungarian" },
  { code: "id", label: "Indonesian" },
  { code: "it", label: "Italian" },
  { code: "ja", label: "Japanese" },
  { code: "kn", label: "Kannada" },
  { code: "kk", label: "Kazakh" },
  { code: "ko", label: "Korean" },
  { code: "lv", label: "Latvian" },
  { code: "lt", label: "Lithuanian" },
  { code: "mk", label: "Macedonian" },
  { code: "ms", label: "Malay" },
  { code: "mr", label: "Marathi" },
  { code: "ne", label: "Nepali" },
  { code: "no", label: "Norwegian" },
  { code: "fa", label: "Persian" },
  { code: "pl", label: "Polish" },
  { code: "pt", label: "Portuguese" },
  { code: "pa", label: "Punjabi" },
  { code: "ro", label: "Romanian" },
  { code: "ru", label: "Russian" },
  { code: "sr", label: "Serbian" },
  { code: "sk", label: "Slovak" },
  { code: "sl", label: "Slovenian" },
  { code: "es", label: "Spanish" },
  { code: "sw", label: "Swahili" },
  { code: "sv", label: "Swedish" },
  { code: "ta", label: "Tamil" },
  { code: "te", label: "Telugu" },
  { code: "th", label: "Thai" },
  { code: "tr", label: "Turkish" },
  { code: "uk", label: "Ukrainian" },
  { code: "ur", label: "Urdu" },
  { code: "vi", label: "Vietnamese" },
  { code: "cy", label: "Welsh" },
];

const LANGUAGE_CODES: ReadonlySet<string> = new Set(LANGUAGES.map((l) => l.code));
export const AUTO_LANGUAGE = "auto";
/** Setting value: take the language from LearnHarness's own Dictation setting. */
export const HOST_LANGUAGE = "host";

/** A language the engine can be started with. */
export function isLanguage(value: unknown): value is string {
  return value === AUTO_LANGUAGE || (typeof value === "string" && LANGUAGE_CODES.has(value));
}

/** Map a host language code to an engine language, defaulting to auto. */
export function mapHostLanguage(code: string | null | undefined): string {
  if (!code) return AUTO_LANGUAGE;
  const normalized = code.toLowerCase().replace(/_/g, "-");
  if (LANGUAGE_CODES.has(normalized)) return normalized;
  // Try prefix match for locale variants (e.g., "en-US" -> "en")
  const parts = normalized.split("-");
  const prefix = parts[0];
  if (prefix && LANGUAGE_CODES.has(prefix)) return prefix;
  return AUTO_LANGUAGE;
}

/* ----------------------------------------------------------------------------
 * Future context options (native streaming future_context_ms supports 160/320/640)
 * -------------------------------------------------------------------------- */

export const FUTURE_CONTEXT_OPTIONS = [160, 320, 640] as const;
export type FutureContextMs = (typeof FUTURE_CONTEXT_OPTIONS)[number];
export function isFutureContextMs(value: unknown): value is FutureContextMs {
  return typeof value === "number" && (FUTURE_CONTEXT_OPTIONS as readonly number[]).includes(value);
}
export const FUTURE_CONTEXT_LABELS: Readonly<Record<FutureContextMs, string>> = {
  160: "Fastest — text every 0.16 s, lowest accuracy",
  320: "Balanced — text every 0.32 s (recommended)",
  640: "Most accurate — text every 0.64 s, least CPU",
};

/* ----------------------------------------------------------------------------
 * Precision options
 * -------------------------------------------------------------------------- */

export const PRECISIONS = ["float16", "float32"] as const;
export type Precision = (typeof PRECISIONS)[number];
export function isPrecision(value: unknown): value is Precision {
  return typeof value === "string" && (PRECISIONS as readonly string[]).includes(value);
}
export const PRECISION_LABELS: Readonly<Record<Precision, string>> = {
  float16: "Half precision (recommended)",
  float32: "Full precision",
};
export const PRECISION_MEMORY: Readonly<Record<Precision, string>> = {
  float16: "about 500 MB",
  float32: "about 1 GB",
};

/* ----------------------------------------------------------------------------
 * Model-specific settings
 * -------------------------------------------------------------------------- */

export interface ModelConfig {
  /** Path to the model directory or file. */
  path: string;
  /** Backend-specific model variant (e.g., "large-v3" for Whisper). */
  variant?: string;
}

/** Model entry for the model selector UI. */
export interface ModelOption {
  /** Unique identifier for this model. */
  id: string;
  /** Human-readable label. */
  label: string;
  /** Path to the model (file or directory). */
  path: string;
  /** Backend type this model works with. */
  backend: "whisper-cpp" | "whisper-mlx" | "gigaam";
  /** Model variant/size (e.g., "large-v3", "tiny"). */
  variant?: string;
  /** Approximate size in bytes. */
  sizeBytes?: number;
  /** Whether this model is already downloaded/installed locally. */
  installed: boolean;
  /** Source of this model. */
  source: "remote" | "local";
  /** Download URL for remote models (optional). */
  downloadUrl?: string;
}

/* ----------------------------------------------------------------------------
 * Settings
 * -------------------------------------------------------------------------- */

export interface Settings {
  revision: number;
  /** Make LearnHarness's own Dictate button transcribe on this computer. */
  replaceBuiltIn: boolean;
  /** Selected backend. */
  backend: Backend;
  /** Path to the model directory or GGUF file. */
  modelPath: string;
  /** Model variant (e.g., "large-v3" for Whisper). */
  modelVariant: string;
  /** Python executable path. Empty = auto-discover. */
  pythonPath: string;
  /** Future context window in milliseconds. */
  futureContextMs: FutureContextMs;
  /** Language: "host" | "auto" | <language code> */
  language: string;
  /** Load the model when LearnHarness starts. */
  preload: boolean;
  /** Release the model after this many idle minutes. 0 keeps it loaded. */
  unloadAfterMinutes: number;
  /** Model precision. */
  precision: Precision;
  /** Serve the native-mic bridge for LearnHarness's "Custom transcription server" engine. */
  bridgeEnabled: boolean;
  /** Loopback port for the native-mic bridge HTTP server. */
  bridgePort: number;
}

export const DEFAULT_MODEL_PATH = (() => {
  // This is evaluated in the backend where os.homedir() is available.
  // Frontend receives status only; backend computes default.
  return "";
})();

export const DEFAULT_SETTINGS: Readonly<Settings> = Object.freeze({
  revision: 0,
  replaceBuiltIn: true,
  backend: "whisper-mlx",
  modelPath: DEFAULT_MODEL_PATH,
  modelVariant: "large-v3",
  pythonPath: "",
  futureContextMs: 320,
  language: HOST_LANGUAGE,
  preload: true,
  unloadAfterMinutes: 30,
  precision: "float16",
  bridgeEnabled: true,
  bridgePort: 8770,
});

export const LIMITS = {
  unloadAfterMinutes: { min: 0, max: 720 },
  bridgePort: { min: 1, max: 65535 },
} as const;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function integerIn(value: unknown, range: { min: number; max: number }, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value) || value < range.min || value > range.max) {
    throw new Error(`${name} must be a whole number from ${range.min} to ${range.max}.`);
  }
  return value;
}

export type SettingsPatch = Partial<Omit<Settings, "revision">>;

/** Strictly validate a partial change; unknown keys are refused, not ignored. */
export function parseSettingsPatch(value: unknown): SettingsPatch {
  if (!isRecord(value)) throw new Error("Settings change must be an object.");
  const patch: SettingsPatch = {};
  for (const [key, entry] of Object.entries(value)) {
    switch (key) {
      case "backend":
        if (!isBackend(entry)) throw new Error("Unsupported backend.");
        patch.backend = entry as Backend;
        break;
      case "language":
        if (entry !== HOST_LANGUAGE && !isLanguage(entry)) throw new Error("Unsupported language.");
        patch.language = entry as string;
        break;
      case "replaceBuiltIn":
        if (typeof entry !== "boolean") throw new Error("Replace built-in dictation must be on or off.");
        patch.replaceBuiltIn = entry;
        break;
      case "preload":
        if (typeof entry !== "boolean") throw new Error("Load at start must be on or off.");
        patch.preload = entry;
        break;
      case "futureContextMs":
        if (!isFutureContextMs(entry)) throw new Error("Unsupported future context setting.");
        patch.futureContextMs = entry as FutureContextMs;
        break;
      case "precision":
        if (!isPrecision(entry)) throw new Error("Unsupported model precision.");
        patch.precision = entry as Precision;
        break;
      case "unloadAfterMinutes":
        patch.unloadAfterMinutes = integerIn(entry, LIMITS.unloadAfterMinutes, "Unload delay");
        break;
      case "bridgeEnabled":
        if (typeof entry !== "boolean") throw new Error("Native dictation bridge must be on or off.");
        patch.bridgeEnabled = entry;
        break;
      case "bridgePort":
        patch.bridgePort = integerIn(entry, LIMITS.bridgePort, "Bridge port");
        break;
      case "modelPath":
        if (typeof entry !== "string" || entry.length > 4096 || /[\0\r\n]/.test(entry))
          throw new Error("Model path must be a single line of at most 4096 characters.");
        patch.modelPath = entry.trim();
        break;
      case "modelVariant":
        if (typeof entry !== "string" || entry.length > 128 || /[\0\r\n]/.test(entry))
          throw new Error("Model variant must be a single line of at most 128 characters.");
        patch.modelVariant = entry.trim();
        break;
      case "pythonPath":
        if (typeof entry !== "string" || entry.length > 1024 || /[\0\r\n]/.test(entry))
          throw new Error("Python path must be a single line of at most 1024 characters.");
        patch.pythonPath = entry.trim();
        break;
      default:
        // Ignore unknown fields (e.g., removed settings like modelSize) for backward compatibility
        break;
    }
  }
  return patch;
}

/** Read a saved record. A newer or malformed file is refused rather than rewritten. */
export function parseSettings(value: unknown): Settings {
  if (!isRecord(value)) throw new Error("Saved dictation settings are not an object.");
  const { revision, ...rest } = value;
  if (typeof revision !== "number" || !Number.isSafeInteger(revision) || revision < 0)
    throw new Error("Saved dictation settings have an invalid revision.");
  return { ...DEFAULT_SETTINGS, ...parseSettingsPatch(rest), revision };
}

/** The engine language for a session: an explicit choice in this plugin wins; otherwise whatever LearnHarness asked for, otherwise auto-detection. */
export function sessionLanguage(setting: string, requested: unknown): string {
  if (setting !== HOST_LANGUAGE) return isLanguage(setting) ? setting : AUTO_LANGUAGE;
  return isLanguage(requested) ? (requested as string) : AUTO_LANGUAGE;
}

/** The model can append a detected-language tag such as <en-US> in auto mode. */
const LANGUAGE_TAG = /<[a-z]{2,3}(?:-[A-Za-z]{2,4})?>/g;

/** Pure function of the raw recognizer text, so a growing input yields a growing output. */
export function normalizeTranscript(raw: string): string {
  return raw.replace(LANGUAGE_TAG, "").replace(/\s+/g, " ").replace(/^ /, "");
}

/** Never retract text already handed out: extend it with whatever is new. */
export function extendTranscript(previous: string, next: string): string {
  if (next.startsWith(previous)) return next;
  let common = 0;
  const limit = Math.min(previous.length, next.length);
  while (common < limit && previous.charCodeAt(common) === next.charCodeAt(common)) common++;
  return previous + next.slice(common);
}

/* ----------------------------------------------------------------------------
 * Frontend <-> backend bridge payloads (all JSON)
 * -------------------------------------------------------------------------- */

export interface InstallProgress {
  phase: "idle" | "downloading-model" | "unpacking-model" | "done" | "error";
  done: number;
  total: number;
  error?: string;
}

export interface BridgeStatus {
  enabled: boolean;
  port: number;
  listening: boolean;
  error?: string;
}

export interface Status {
  settings: Settings;
  platform: { key: string; supported: boolean };
  modelInstalled: boolean;
  install: InstallProgress;
  engine: {
    state: "unloaded" | "loading" | "ready" | "error";
    error?: string;
    loadMs?: number;
  };
  sessionActive: boolean;
  /** Plugin data directory (for frontend to check plugin-managed model paths). */
  dataDirectory: string;
  /** Native-mic bridge ("Custom transcription server") HTTP server state. */
  bridge?: BridgeStatus;
}

export type SessionState = "loading" | "listening" | "ended";
export interface SessionUpdate {
  session: string;
  state: SessionState;
  /** Transcript characters after the caller's `have` offset. */
  text: string;
  /** Total transcript length after this update. */
  length: number;
  /** Audio received but not yet transcribed. */
  lagMs: number;
  /** Present when state is "ended". */
  reason?: "finished" | "cancelled" | "limit" | "idle" | "too-slow" | "error";
  error?: string;
}