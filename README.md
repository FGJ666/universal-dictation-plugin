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
