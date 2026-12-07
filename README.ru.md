# Плагин диктовки для LearnHarness

[English](README.md) · **Русский** · [中文](README.zh.md) · [Español](README.es.md)

Диктовка на устройстве. Работает с MLX-моделями (GigaAM, Whisper MLX) на Apple Silicon и с GGUF-моделями (whisper.cpp) на любой другой машине. Формат определяется по содержимому папки с моделью, а не по настройке. Аудио не уходит в сеть.

## Что умеет

Две семьи моделей, и не нужно заранее знать, какая у вас:

- **MLX** — GigaAM, Whisper MLX. Только Apple Silicon.
- **GGUF** — модели whisper.cpp в формате `.bin` или `.gguf`. Работает везде, где есть нужные биндинги.

Формат определяется по файлам. Укажите папку с `config.json` и `weights.safetensors` (или `model.safetensors`) — загрузится MLX. Укажите `.bin` или `.gguf` файл — загрузится whisper.cpp.

Автоопределение языка включено по умолчанию. Если оно ошибается, можно выбрать язык вручную. Поддерживается 40+ языков.

## Установка

Готовый `dist/` есть в **GitHub Releases** — скачайте `universal-dictation-dist.zip` из последнего релиза, распакуйте в папку плагинов LearnHarness как `universal-dictation/dist/`:

```bash
# Из ассета релиза (без Node/npm)
unzip universal-dictation-dist.zip -d "<папка-плагинов>/universal-dictation/dist"
```

Или из исходников (нужен Node 20+, Python 3.13+):

```bash
git clone https://github.com/FGJ666/universal-dictation-plugin.git
cd universal-dictation-plugin
npm install
npm run build
cp -r dist "<папка-плагинов>/universal-dictation/dist"
```

Или через скрипт установки:

```bash
node universal-dictation-plugin/scripts/install-plugin-local.mjs "<папка-плагинов>"
```

Перезапустите LearnHarness (Cmd+Q, потом откройте снова). Зайдите в настройки, откройте Community plugins и включите Universal Dictation.

## Модели

### MLX (GigaAM, Whisper MLX)

Укажите папку, в которой лежат `config.json`, `tokenizer.model` и `weights.safetensors` (или `model.safetensors`). Например:

```
~/.lmstudio/models/aystream/GigaAM-v4-e2e-rnnt-mlx
```

Нужны `gigaam-mlx` с GitHub (в PyPI его нет) и `mlx-whisper`.

### GGUF (whisper.cpp)

Укажите `.bin` или `.gguf` файл или папку с ним. Например:

```
~/.lmstudio/models/OllmOne/whisper-medium-GGUF/
```

Нужны `pywhispercpp` или Python-биндинги whisper.cpp. Если биндингов нет, загрузка GGUF покажет понятную ошибку, пока вы их не добавите.

**Встроенная загрузка моделей:** В настройках → Model выпадающий список показывает удалённые GGUF-модели (tiny, small, medium, large-v3) как «not installed». При выборе такой модели появится подтверждение загрузки из официального репозитория `ggml-org/whisper.cpp`. Файл сохраняется в папке данных плагина и сразу становится доступен.

## Настройки

| Параметр | Что делает | По умолчанию |
|---|---|---|
| Replace built-in dictation | Использовать встроенную кнопку Dictate вместо Deepgram | Вкл |
| Model | Выпадающий список со всеми найденными моделями (локальные MLX + удалённые GGUF). Выберите «Custom…», чтобы ввести путь вручную. | — |
| Язык | Auto или конкретный код, например `ru` или `en` | Auto |
| Future context | Как часто появляются новые слова. 160, 320 или 640 мс. | 320 мс |
| Precision | float16 экономит память, float32 чуть точнее | float16 |
| Preload | Загружать модель при старте LearnHarness | Вкл |
| Unload after | Выгружать модель после стольких минут простоя. 0 — держать загруженной. | 30 |

320 мс и float16 стоят по умолчанию, потому что это лучший баланс скорости и точности на ноутбуке. Если памяти хватает и хочется максимума точности, поставьте 640 мс и float32.

## Как пользоваться

Включите плагин, выберите модель в Настройках → Model, нажмите Dictate. Текст появляется в активном поле по мере речи. Отдельного интерфейса нет.

### Управление моделями

- **Установить удалённую GGUF-модель:** В Настройках → Model выберите модель с пометкой «not installed» (tiny, small, medium, large-v3). Подтвердите загрузку — плагин скачает её из `ggml-org/whisper.cpp` и сохранит в своей папке данных.
- **Удалить загруженную модель:** В карточке Installation, когда загружена модель плагина, появляется кнопка **Delete model** рядом с «Restart engine». Нажмите, подтвердите — файл удалится.
- **Свои модели:** Выберите «Custom…» в списке Model, чтобы ввести любой локальный путь или прямой URL к `.bin`, `.gguf` или папке MLX-модели.
- **Динамическая валидация:** Плагин проверяет целостность модели при запуске и при нажатии Dictate. Если по настроенному пути нет валидной модели (нет `config.json` или весов для MLX, нет `.bin`/`.gguf` для GGUF), карточка Installation показывает «Model not found at configured path» с реальным путём.

## Требования

- Python 3.13 или новее
- `uv` (плагин запускает через него Python-воркер)
- Node 20 или новее
- Для MLX: `gigaam-mlx`, `mlx-whisper`
- Для GGUF: `pywhispercpp` или биндинги whisper.cpp
- `numpy`

## Лицензия

GNU Affero General Public License v3.0 или новее — см. [LICENSE](LICENSE).
