# Universal dictation plugin for LearnHarness

On-device dictation for LearnHarness. It runs MLX models (GigaAM, Whisper MLX) on Apple Silicon and GGUF models (whisper.cpp) everywhere else, and it picks the format from the model directory itself. Nothing gets sent over the network, so your audio stays on the machine.

## What it does

Supports two model families without you having to tell it which one you have:

- **MLX** — GigaAM, Whisper MLX. Needs Apple Silicon.
- **GGUF** — whisper.cpp models in `.gguf` format. Works on any platform with the right bindings.

It figures out the format by looking at the files, not by reading a config flag. Point it at a directory with `config.json` and `weights.safetensors` and it loads MLX. Point it at a `.gguf` file and it loads whisper.cpp.

Language detection is on by default. You can also pick a specific language if auto-detection gets it wrong. There are 40+ supported.

## Install

The repo ships a prebuilt `dist/`, so you can install without Node or npm. Clone it, then copy `dist/` into your LearnHarness plugins directory as `universal-dictation/dist/`:

```bash
git clone <this repo>
cp -r universal-dictation-plugin/dist "<plugins-dir>/universal-dictation/dist"
```

Or use the install script, which does the same copy safely:

```bash
node universal-dictation-plugin/scripts/install-plugin-local.mjs "<plugins-dir>"
```

If you want to build from source instead, you need Node 20+ and Python 3.13+:

```bash
cd universal-dictation-plugin
npm install
npm run build
```

Restart LearnHarness (Cmd+Q, then open it again). Go to Settings, open Community plugins, and enable Universal Dictation.

## Models

### MLX (GigaAM, Whisper MLX)

Point the model path at a directory that contains `config.json`, `tokenizer.model`, and `weights.safetensors`. For example:

```
~/.lmstudio/models/aystream/GigaAM-v4-e2e-rnnt-mlx
```

Requires `gigaam-mlx` from GitHub (it is not on PyPI) and `mlx-whisper`.

### GGUF (whisper.cpp)

Point at a `.gguf` file, or a directory that contains one. Example:

```
~/.lmstudio/models/OllmOne/whisper-medium-GGUF/
```

Requires `pywhispercpp` or whisper.cpp Python bindings. On this machine the bindings were not installed, so GGUF loading will report a clear error until you add them.

## Settings

| Setting | What it does | Default |
|---|---|---|
| Replace built-in dictation | Uses LearnHarness's own Dictate button rather than Deepgram | On |
| Language | Auto, or a specific code like `ru` or `en` | Auto |
| Future context | How often new words appear. 160, 320, or 640 ms. | 320 ms |
| Precision | float16 uses less memory, float32 is slightly more accurate | float16 |
| Preload | Loads the model when LearnHarness starts | On |
| Unload after | Releases the model after this many idle minutes. 0 keeps it loaded. | 30 |

320 ms and float16 are the defaults because they hit the best balance between speed and accuracy on a laptop. If you have memory to spare and want maximum accuracy, switch to 640 ms and float32.

## Using it

Enable the plugin, set the model path, and press Dictate. Text shows up in the active field as you speak. No extra UI to learn.

## Requirements

- Python 3.13 or newer
- `uv` (the plugin uses it to run the Python worker)
- Node 20 or newer
- For MLX: `gigaam-mlx`, `mlx-whisper`
- For GGUF: `pywhispercpp` or whisper.cpp bindings
- `numpy`

## License

MIT

---

# Плагин диктовки для LearnHarness

Диктовка на устройстве. Работает с MLX-моделями (GigaAM, Whisper MLX) на Apple Silicon и с GGUF-моделями (whisper.cpp) на любой другой машине. Формат определяется по содержимому папки с моделью, а не по настройке. Аудио не уходит в сеть.

## Что умеет

Две семьи моделей, и не нужно заранее знать, какая у вас:

- **MLX** — GigaAM, Whisper MLX. Только Apple Silicon.
- **GGUF** — модели whisper.cpp в формате `.gguf`. Работает везде, где есть нужные биндинги.

Формат определяется по файлам. Укажите папку с `config.json` и `weights.safetensors` — загрузится MLX. Укажите `.gguf` файл — загрузится whisper.cpp.

Автоопределение языка включено по умолчанию. Если оно ошибается, можно выбрать язык вручную. Поддерживается 40+ языков.

## Установка

В репозитории уже лежит готовый `dist/`, поэтому ставить можно без Node и npm. Склонируйте репозиторий и скопируйте `dist/` в папку плагинов LearnHarness как `universal-dictation/dist/`:

```bash
git clone <этот репозиторий>
cp -r universal-dictation-plugin/dist "<папка-плагинов>/universal-dictation/dist"
```

Или через скрипт установки — он делает то же копирование безопасно:

```bash
node universal-dictation-plugin/scripts/install-plugin-local.mjs "<папка-плагинов>"
```

Если хотите собрать из исходников, нужны Node 20+ и Python 3.13+:

```bash
cd universal-dictation-plugin
npm install
npm run build
```

Перезапустите LearnHarness (Cmd+Q, потом откройте снова). Зайдите в настройки, откройте Community plugins и включите Universal Dictation.

## Модели

### MLX (GigaAM, Whisper MLX)

Укажите папку, в которой лежат `config.json`, `tokenizer.model` и `weights.safetensors`. Например:

```
~/.lmstudio/models/aystream/GigaAM-v4-e2e-rnnt-mlx
```

Нужны `gigaam-mlx` с GitHub (в PyPI его нет) и `mlx-whisper`.

### GGUF (whisper.cpp)

Укажите `.gguf` файл или папку с ним. Например:

```
~/.lmstudio/models/OllmOne/whisper-medium-GGUF/
```

Нужны `pywhispercpp` или Python-биндинги whisper.cpp. На этой машине биндинги не установлены, поэтому загрузка GGUF покажет понятную ошибку, пока вы их не добавите.

## Настройки

| Параметр | Что делает | По умолчанию |
|---|---|---|
| Replace built-in dictation | Использовать встроенную кнопку Dictate вместо Deepgram | Вкл |
| Язык | Auto или конкретный код, например `ru` или `en` | Auto |
| Future context | Как часто появляются новые слова. 160, 320 или 640 мс. | 320 мс |
| Precision | float16 экономит память, float32 чуть точнее | float16 |
| Preload | Загружать модель при старте LearnHarness | Вкл |
| Unload after | Выгружать модель после стольких минут простоя. 0 — держать загруженной. | 30 |

320 мс и float16 стоят по умолчанию, потому что это лучший баланс скорости и точности на ноутбуке. Если памяти хватает и хочется максимума точности, поставьте 640 мс и float32.

## Как пользоваться

Включите плагин, укажите путь к модели, нажмите Dictate. Текст появляется в активном поле по мере речи. Отдельного интерфейса нет.

## Требования

- Python 3.13 или новее
- `uv` (плагин запускает через него Python-воркер)
- Node 20 или новее
- Для MLX: `gigaam-mlx`, `mlx-whisper`
- Для GGUF: `pywhispercpp` или биндинги whisper.cpp
- `numpy`

## Лицензия

MIT