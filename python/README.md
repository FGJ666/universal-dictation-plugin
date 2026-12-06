# Universal Dictation Plugin — Python Worker

Python inference worker for the LearnHarness `universal-dictation` plugin. Implements a JSONL protocol over stdin/stdout for streaming speech recognition with support for multiple model formats:

- **MLX Models** (Apple Silicon): GigaAM via `gigaam-mlx`, Whisper via `mlx-whisper`
- **GGUF Models** (cross-platform): Whisper via `pywhispercpp` / `whisper.cpp`

## Features

- **Format Auto-Detection**: Automatically detects model format from folder contents
  - `config.json` + `weights.safetensors` → MLX
  - `.gguf` file → GGUF
- **MLX Sub-Detection**: `config.json` with `zapformer`/`gigaam` → GigaAM; `whisper` → Whisper MLX
- **Multi-Backend Routing**: Single JSONL interface, routes to appropriate backend
- **Streaming ASR**: 160/320/640ms future context windows (GigaAM), chunked processing (Whisper)
- **JSONL Protocol**: Line-delimited JSON over stdin/stdout (compatible with gigaam-dictation-plugin)
- **Model Reuse**: Single model load, multiple sessions
- **One Active Stream**: Enforces single concurrent session
- **Graceful Shutdown**: SIGTERM/SIGINT handling
- **Stderr-only Logging**: Stdout reserved for protocol messages
- **Test Mode**: Deterministic protocol testing without MLX/whisper.cpp/model weights
- **21+ Languages**: Full Whisper multilingual support (GigaAM: ru, en)

## Requirements

- **Python ≥ 3.13** (required by MLX for Apple Silicon)
- `mlx` ≥ 0.20.0
- `mlx-whisper` ≥ 0.1.0
- `pywhispercpp` ≥ 1.0.0
- `numpy` ≥ 1.26.0
- `gigaam-mlx` v0.4.1 (from GitHub, for GigaAM models)

```bash
# Install MLX and MLX Whisper
pip install mlx mlx-whisper

# Install pywhispercpp for GGUF models
pip install pywhispercpp

# Install gigaam-mlx for GigaAM models (from GitHub)
pip install git+https://github.com/aystream/gigaam-mlx@v0.4.1

# Install numpy
pip install numpy
```

## Model Formats

### MLX Models (Apple Silicon)

**GigaAM v4 e2e RNNT** (Zapformer encoder):
```
/path/to/gigaam-model/
├── config.json          # model_type: "zapformer" or "gigaam"
├── weights.safetensors
└── tokenizer.model
```

**Whisper MLX**:
```
/path/to/whisper-mlx-model/
├── config.json          # model_type: "whisper"
├── weights.safetensors
└── tokenizer.json (optional)
```

### GGUF Models (Cross-platform)

**Whisper GGUF** (whisper.cpp):
```
/path/to/model.gguf          # Single .gguf file
# OR
/path/to/gguf-models/
├── ggml-large-v3.gguf
└── ...other .gguf files
```

## Usage

### Start the Worker

```bash
# Production mode (requires Python 3.13+, MLX, pywhispercpp, model weights)
python dictation_server.py

# Test mode (no MLX/whisper.cpp/model required, for CI/protocol testing)
DICTATION_TEST_MODE=1 python dictation_server.py
```

### Protocol

**Input messages** (stdin, JSONL):

| Type | Fields | Description |
|------|--------|-------------|
| `load` | `model_path` (str), `future_context_ms?` (160/320/640, default 320), `precision?` (float16/float32, default float16), `language?` (str, default auto) | Load model from local path (auto-detects format) |
| `start` | `session` (str), `language` (str) | Start transcription session |
| `audio` | `session` (str), `pcm16_base64` (str) | Send PCM16 audio chunk (base64) |
| `finish` | `session` (str) | End session, return final transcript |
| `cancel` | `session` (str) | Cancel session, return partial transcript |
| `shutdown` | — | Terminate worker |

**Output messages** (stdout, JSONL):

| Type | Fields | Description |
|------|--------|-------------|
| `loaded` | `load_ms` (int), `format` (mlx/gguf), `model_type` (gigaam/whisper) | Model loaded successfully |
| `text` | `session` (str), `text` (str), `processed` (int) | Partial transcript |
| `done` | `session` (str), `text` (str), `processed` (int) | Final transcript |
| `session-error` | `session` (str), `message` (str) | Session-level error |
| `load-error` | `message` (str) | Model load error |

### Example Session

```json
{"type": "load", "model_path": "/path/to/gigaam-model", "future_context_ms": 320}
{"type": "loaded", "load_ms": 1234, "format": "mlx", "model_type": "gigaam"}

{"type": "start", "session": "s1", "language": "ru"}
{"type": "audio", "session": "s1", "pcm16_base64": "UklGRiQ..."}
{"type": "text", "session": "s1", "text": "привет", "processed": 1600}
{"type": "audio", "session": "s1", "pcm16_base64": "UklGRiQ..."}
{"type": "text", "session": "s1", "text": "мир", "processed": 3200}
{"type": "finish", "session": "s1"}
{"type": "done", "session": "s1", "text": "привет мир", "processed": 3200}
```

### Audio Format

- **Sample rate**: 16 kHz
- **Encoding**: PCM16 (signed 16-bit little-endian)
- **Transport**: Base64-encoded raw bytes in `pcm16_base64` field
- **Chunking**: Any size; stream handles buffering

## Language Support

| Backend | Languages |
|---------|-----------|
| GigaAM MLX | `ru`, `en` |
| Whisper MLX | 21+ languages: `en`, `zh`, `de`, `es`, `ru`, `ko`, `fr`, `ja`, `pt`, `tr`, `pl`, `ca`, `nl`, `ar`, `sv`, `it`, `id`, `hi`, `fi`, `vi`, `he`, `uk`, ... |
| Whisper GGUF | Same as Whisper MLX |

Use `"auto"` for model auto-detection (Whisper) or default (GigaAM).

## Testing

```bash
# Run all protocol/backend tests (deterministic, no model required)
DICTATION_TEST_MODE=1 python -m pytest tests/ -v

# Run specific test modules
DICTATION_TEST_MODE=1 python -m pytest tests/test_router.py -v
DICTATION_TEST_MODE=1 python -m pytest tests/test_mlx_backend.py -v
DICTATION_TEST_MODE=1 python -m pytest tests/test_gguf_backend.py -v
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    dictation_server.py                      │
│  ┌──────────────┐  ┌──────────────────┐  ┌──────────────┐  │
│  │  JSONL Parser│  │  Format Detector │  │   Router     │  │
│  │  (stdin)     │──│  (config.json/   │──│  (dispatch)  │  │
│  └──────────────┘  │   .gguf file)    │  └──────┬───────┘  │
│         │          └──────────────────┘         │          │
│         ▼                                       ▼          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │  JSONL Writer│  │  MLXBackend  │  │   GGUFBackend    │  │
│  │  (stdout)    │  │  (mlx_backend) │  │   (gguf_backend) │  │
│  └──────────────┘  └──────┬───────┘  └────────┬─────────┘  │
│                           │                     │            │
│                    ┌──────┴───────┐    ┌────────┴────────┐   │
│                    │ gigaam-mlx   │    │ pywhispercpp    │   │
│                    │ mlx-whisper  │    │ whisper.cpp     │   │
│                    └──────────────┘    └─────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

- **dictation_server.py**: Main entry point, JSONL protocol, format detection, routing
- **backends/mlx_backend.py**: GigaAM (gigaam-mlx) and Whisper MLX (mlx-whisper)
- **backends/gguf_backend.py**: Whisper GGUF (pywhispercpp/whisper.cpp)
- **tests/**: Comprehensive protocol and backend tests with mock mode

## Integration with LearnHarness

The Node.js adapter (`universal-dictation-plugin/`) spawns this worker as a child process and communicates via the JSONL protocol. The worker is model-agnostic — the model path is configured at runtime via the `load` message.

## License

MIT