# Universal Dictation for LearnHarness

**English** · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md)

On-device dictation for LearnHarness. It runs MLX models (GigaAM, Whisper MLX) on Apple Silicon and GGUF models (whisper.cpp) everywhere else, and it picks the format from the model directory itself. Nothing gets sent over the network, so your audio stays on the machine.

## What it does

Supports two model families without you having to tell it which one you have:

- **MLX** — GigaAM, Whisper MLX. Needs Apple Silicon.
- **GGUF** — whisper.cpp models in `.bin` or `.gguf` format. Works on any platform with the right bindings.

It figures out the format by looking at the files, not by reading a config flag. Point it at a directory with `config.json` and `weights.safetensors` (or `model.safetensors`) and it loads MLX. Point it at a `.bin` or `.gguf` file and it loads whisper.cpp.

Language detection is on by default. You can also pick a specific language if auto-detection gets it wrong. There are 40+ supported.

## Install

Prebuilt `dist/` is available in **GitHub Releases** — download `universal-dictation-dist.zip` from the latest release, unzip into your LearnHarness plugins directory as `universal-dictation/dist/`:

```bash
# From a release asset (no Node/npm needed)
unzip universal-dictation-dist.zip -d "<plugins-dir>/universal-dictation/dist"
```

Or install from source (requires Node 20+, Python 3.13+):

```bash
git clone https://github.com/FGJ666/universal-dictation-plugin.git
cd universal-dictation-plugin
npm install
npm run build
cp -r dist "<plugins-dir>/universal-dictation/dist"
```

Or use the install script:

```bash
node universal-dictation-plugin/scripts/install-plugin-local.mjs "<plugins-dir>"
```

Restart LearnHarness (Cmd+Q, then open it again). Go to Settings, open Community plugins, and enable Universal Dictation.

## Models

### MLX (GigaAM, Whisper MLX)

Point the model path at a directory that contains `config.json`, `tokenizer.model`, and `weights.safetensors` (or `model.safetensors`). For example:

```
~/.lmstudio/models/aystream/GigaAM-v4-e2e-rnnt-mlx
```

Requires `gigaam-mlx` from GitHub (it is not on PyPI) and `mlx-whisper`.

### GGUF (whisper.cpp)

Point at a `.bin` or `.gguf` file, or a directory that contains one. Example:

```
~/.lmstudio/models/OllmOne/whisper-medium-GGUF/
```

Requires `pywhispercpp` or whisper.cpp Python bindings. If the bindings are missing, GGUF loading reports a clear error until you add them.

**Built-in model download:** In Settings → Model dropdown, remote GGUF models (tiny, small, medium, large-v3) show as "not installed". Selecting one prompts you to download it from the official `ggml-org/whisper.cpp` repository. The file is saved in the plugin's data directory and becomes available immediately.

## Settings

| Setting | What it does | Default |
|---|---|---|
| Replace built-in dictation | Uses LearnHarness's own Dictate button rather than Deepgram | On |
| Model | Dropdown with all detected models (local MLX + remote GGUF). Choose "Custom…" to enter a path manually. | — |
| Language | Auto, or a specific code like `ru` or `en` | Auto |
| Future context | How often new words appear. 160, 320, or 640 ms. | 320 ms |
| Precision | float16 uses less memory, float32 is slightly more accurate | float16 |
| Preload | Loads the model when LearnHarness starts | On |
| Unload after | Releases the model after this many idle minutes. 0 keeps it loaded. | 30 |

320 ms and float16 are the defaults because they hit the best balance between speed and accuracy on a laptop. If you have memory to spare and want maximum accuracy, switch to 640 ms and float32.

## Native dictation integration

LearnHarness 0.9.3's built-in dictation gained an engine selector with **Custom transcription server**: it POSTs OpenAI-style multipart audio to `{customBaseUrl}/audio/transcriptions` and expects `{"text":"..."}` back. This plugin serves exactly that endpoint on loopback, so LearnHarness's native microphone button transcribes with this plugin's model (GigaAM, Whisper MLX, whisper.cpp GGUF). The bridge listens on 127.0.0.1 only — audio never leaves the machine. The custom engine needs no API key, and the host gives it a 300-second timeout.

### Setting it up

1. Update LearnHarness to 0.9.3 or later.
2. Install and enable this plugin (see [Install](#install)).
3. In LearnHarness, open Settings → Dictation and choose the engine **Custom transcription server**.
4. Set the server URL to `http://127.0.0.1:8770/v1` — it must match the plugin's bridge port (default 8770).
5. Leave the model field empty, or see [The model field](#the-model-field) below.

The bridge is on by default (`bridgeEnabled: true`). The plugin settings rows are **Native dictation bridge (Custom transcription server)** and **Native dictation bridge port**.

The plugin ships a locked Python environment (`uv.lock`) with its assets, so the worker starts in seconds even on first run, and the gigaam-mlx/whisper dependencies are pinned and reproducible.

### Changing the port or disabling the bridge

- **Change the port:** set **Native dictation bridge port** in the plugin settings, then update the server URL in LearnHarness Settings → Dictation → Custom transcription server to `http://127.0.0.1:<new-port>/v1`.
- **Disable the bridge:** turn off **Native dictation bridge (Custom transcription server)** in the plugin settings. The plugin's own dictation panel keeps working.

### The model field

The model field in the Custom transcription server settings picks which model the bridge uses per request:

- **Empty, or matching the currently selected plugin model** → the bridge uses the model configured in the plugin.
- **The name of any model the plugin knows** — models scanned from `~/.lmstudio/models` plus models already downloaded by the plugin — matched case-insensitively by the exact model name, never as a substring → the bridge hot-swaps the engine to that model for the request, without changing your plugin setting. The first request after a swap takes 3–6 s extra while the model loads.
- **A name matching several known models** → the bridge replies with HTTP 400 (ambiguous) instead of guessing; give the model's full path.
- **An unknown name** → the bridge replies with HTTP 400 and a clear message.

You can check the engine state any time with `GET http://127.0.0.1:8770/health`, which returns the engine and model.

### Batch, not streaming

The native engine is batch: text arrives after you stop recording; there are no live partial transcripts. The plugin's own dictation panel still provides streaming partial transcripts — keep it open if you want to watch text appear as you speak.

### Why not LM Studio directly

LM Studio has no `/audio/transcriptions` endpoint and cannot load non-chat architectures such as `gigaam_mlx`, so pointing LearnHarness at a LM Studio URL cannot work. This bridge is the supported path to run the same models with the native microphone button.

### Troubleshooting

- **`EADDRINUSE`** — another process already uses the port. Change **Native dictation bridge port** in the plugin settings (and the server URL in LearnHarness).
- **"Custom transcription failed (NNN)"** — the status code says what went wrong:
  - **400** — unknown or ambiguous model name (see [The model field](#the-model-field)), or malformed audio.
  - **403** — foreign Host header; the bridge only serves requests addressed to `127.0.0.1`/`localhost`.
  - **413** — audio over the 10-minute limit; record a shorter clip.
  - **502** — the engine failed; check `GET /health` for the engine state.
  - **503** — a panel dictation session is active: the bridge and the streaming panel share one model process. Finish or cancel it, then retry.
  - **504** — transcription exceeded the 280 s budget; the engine may still finish, just retry.

## Using it

Enable the plugin, choose a model in Settings → Model, and press Dictate. Text shows up in the active field as you speak. No extra UI to learn.

### Managing models

- **Install a remote GGUF model:** In Settings → Model dropdown, pick a model marked "not installed" (tiny, small, medium, large-v3). Confirm the download — the plugin fetches it from `ggml-org/whisper.cpp` and stores it in its data directory.
- **Delete a downloaded model:** In the Installation card, when a plugin-managed model is loaded, a **Delete model** button appears next to "Restart engine". Click it, confirm, and the file is removed.
- **Custom models:** Choose "Custom…" in the Model dropdown to enter any local path or direct URL to a `.bin`, `.gguf`, or MLX model directory.
- **Dynamic validation:** The plugin checks model integrity on startup and when you press Dictate. If the configured path doesn't contain a valid model (missing `config.json` or weights for MLX, missing `.bin`/`.gguf` for GGUF), the Installation card shows "Model not found at configured path" with the actual path.

## Requirements

- Python 3.13 or newer
- `uv` (the plugin uses it to run the Python worker)
- Node 20 or newer
- For MLX: `gigaam-mlx`, `mlx-whisper`
- For GGUF: `pywhispercpp` or whisper.cpp bindings
- `numpy`

## License

GNU Affero General Public License v3.0 or later — see [LICENSE](LICENSE).
