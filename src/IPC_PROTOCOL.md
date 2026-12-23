# Universal Dictation IPC Protocol

This document specifies the JSONL-based IPC protocol between the Node.js client (`dictation-client.ts`) and the Python universal dictation server (`dictation_server.py`).

The server supports multiple backends:
- **GigaAM** (MLX, Russian/English)
- **Whisper MLX** (multilingual)
- **whisper.cpp** (GGUF, multilingual)

## Transport

- **stdin/stdout** of a spawned child process
- **Newline-delimited JSON (JSONL)** — one complete JSON object per line
- **UTF-8** encoding
- Python process must be spawned with `-u` (unbuffered) flag
- **stderr is never protocol** — used only for diagnostics/logging

## Spawning the Server

The client spawns the server via `uv run` against the **locked project
environment**: `python/pyproject.toml` and `python/uv.lock` ship next to
`dictation_server.py` (in `assets/python/`), so the dependency set is pinned
and installed from the lock instead of re-resolved on every spawn:

```bash
uv run --python 3.13 python -u dictation_server.py
```

Working directory: the directory containing `dictation_server.py`, where uv
discovers `pyproject.toml` + `uv.lock`. When a data directory is available the
client sets `UV_PROJECT_ENVIRONMENT=<dataDirectory>/venv`, keeping the
uv-managed venv in plugin data instead of next to the (possibly read-only)
lockfile.

---

## Request Types (Node → Python)

All requests have a `type` field.

### `load`

Load the ASR model into memory. Must be sent first after process spawn.

```json
{
  "type": "load",
  "model_path": "/absolute/path/to/model",
  "future_context_ms": 200,
  "precision": "float16"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `type` | `"load"` | yes | Request discriminator |
| `model_path` | string | yes | Absolute path to the model directory (MLX) or GGUF file (whisper.cpp) |
| `future_context_ms` | number | no | Future context window in milliseconds (160, 320, 640; default: 320) |
| `precision` | string | no | Model precision: `float16` or `float32` (default: `float16`) |

### `start`

Begin a new transcription session.

```json
{
  "type": "start",
  "session": "session-123",
  "language": "en"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `type` | `"start"` | yes | Request discriminator |
| `session` | string | yes | Unique session identifier (UUID recommended) |
| `language` | string | yes | Language code (e.g., `"en"`, `"ru"`, `"auto"`, `"multi"`) |

**Constraint**: Only one active session at a time. A new `start` must not be sent before the previous session completes with `done` or `session-error`.

### `audio`

Push PCM16 audio data for the active session.

```json
{
  "type": "audio",
  "session": "session-123",
  "pcm16_base64": "base64-encoded-pcm16-data"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `type` | `"audio"` | yes | Request discriminator |
| `session` | string | yes | Must match active session |
| `pcm16_base64` | string | yes | Base64-encoded Int16Array (little-endian, 16kHz mono) |

**Encoding**: `Buffer.from(int16Array.buffer).toString('base64')`

### `finish`

Signal end of audio for the active session and request final transcription.

```json
{
  "type": "finish",
  "session": "session-123"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `type` | `"finish"` | yes | Request discriminator |
| `session` | string | yes | Must match active session |

### `cancel`

Abort the active session immediately.

```json
{
  "type": "cancel",
  "session": "session-123"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `type` | `"cancel"` | yes | Request discriminator |
| `session` | string | yes | Must match active session |

### `shutdown`

Gracefully terminate the Python process. No further requests after this.

```json
{
  "type": "shutdown"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `type` | `"shutdown"` | yes | Request discriminator |

---

## Reply Types (Python → Node)

All replies have a `type` field.

### `loaded`

Model loaded successfully.

```json
{
  "type": "loaded",
  "load_ms": 1250
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `type` | `"loaded"` | yes | Reply discriminator |
| `load_ms` | number | yes | Time taken to load model in milliseconds |

### `text`

Interim/partial transcription result (streaming).

```json
{
  "type": "text",
  "session": "session-123",
  "text": "partial transcription",
  "processed": 42
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `type` | `"text"` | yes | Reply discriminator |
| `session` | string | yes | Session this result belongs to |
| `text` | string | yes | Current transcription text |
| `processed` | number | yes | Number of audio samples processed (cumulative for the session) |

### `done`

Final transcription result for a session (sent after `finish` or `cancel`).

```json
{
  "type": "done",
  "session": "session-123",
  "text": "final transcription",
  "processed": 1200
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `type` | `"done"` | yes | Reply discriminator |
| `session` | string | yes | Session this result belongs to |
| `text` | string | yes | Final transcription text |
| `processed` | number | yes | Total audio samples processed |

### `session-error`

Error during an active session.

```json
{
  "type": "session-error",
  "session": "session-123",
  "message": "Audio processing failed: OOM"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `type` | `"session-error"` | yes | Reply discriminator |
| `session` | string | yes | Session that encountered the error |
| `message` | string | yes | Human-readable error description |

### `load-error`

Error during model loading (in response to `load`).

```json
{
  "type": "load-error",
  "message": "Model not found at /path/to/model"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `type` | `"load-error"` | yes | Reply discriminator |
| `message` | string | yes | Human-readable error description |

---

## Sequence Diagrams

### Normal Operation

```
Node                                    Python
  |                                      |
  |--- load {model_path} -------------->|
  |                                      |
  |<-- loaded {load_ms} ----------------|
  |                                      |
  |--- start {session, language} ------>|
  |                                      |
  |<-- text {session, text, processed} -|  (streaming, 0..N times)
  |                                      |
  |--- audio {session, pcm16_base64} -->|  (0..N times)
  |                                      |
  |--- finish {session} --------------->|
  |                                      |
  |<-- done {session, text, processed} -|
  |                                      |
  |--- shutdown ----------------------->|
  |                                      |
  |         (process exits)             |
```

### Error During Load

```
Node                                    Python
  |                                      |
  |--- load {model_path} -------------->|
  |                                      |
  |<-- load-error {message} ------------|
  |                                      |
  |         (process may exit)          |
```

### Session Error

```
Node                                    Python
  |                                      |
  |--- start {session, language} ------>|
  |                                      |
  |<-- text {session, ...} -------------|  (optional)
  |                                      |
  |--- audio {session, ...} ----------->|
  |                                      |
  |<-- session-error {session, msg} ----|
  |                                      |
  |         (session ends)              |
```

### Cancel

```
Node                                    Python
  |                                      |
  |--- start {session, language} ------>|
  |                                      |
  |--- audio {session, ...} ----------->|  (0..N)
  |                                      |
  |--- cancel {session} --------------->|
  |                                      |
  |<-- done {session, text, processed} -|  (text may be empty)
  |                                      |
```

---

## Validation Rules

### Client → Server

- `load` must be first request after spawn
- `start` requires no active session
- `audio`/`finish`/`cancel` require matching active session
- `shutdown` ends all communication
- Unknown request types should be ignored by server

### Server → Client

- `loaded` must have `load_ms` (number ≥ 0)
- `text`/`done` must have `session` (string), `text` (string), `processed` (number ≥ 0)
- `session-error` must have `session` (string), `message` (string)
- `load-error` must have `message` (string)
- Replies for unknown session should be ignored by client

---

## Error Handling

| Scenario | Behavior |
|----------|----------|
| Process crashes before `loaded` | `onLoadError` / `onProcessExit` |
| Process crashes during session | `onSessionError` for active session, then `onProcessExit` |
| Invalid JSON on stdout | `parseError` event, line logged, continue |
| Data on stderr | `onProcessError` with Error, **never parsed as protocol** |
| Request sent to dead process | Promise rejects with `Error('Client not running')` |
| Duplicate session ID | `startSession` throws `Error('Session already active')` |

---

## Concurrency Model

- **Single active session** — enforced by client
- **Request serialization** — client queues requests, sends sequentially
- **Reply ordering** — server must reply in order for a given session
- **Backpressure** — client relies on Node stream `drain` events; Python should read stdin continuously

---

## Versioning

This protocol is **version 1**. Breaking changes require a new protocol version field in `load` request and `loaded` reply.

```json
{ "type": "load", "model_path": "...", "protocol_version": 1 }
{ "type": "loaded", "load_ms": 100, "protocol_version": 1 }
```

---

## Model Backend Detection

The Python server auto-detects the backend from the `model_path`:
- Directory with `config.json` + `weights.safetensors` → GigaAM or Whisper MLX
- File ending in `.gguf` → whisper.cpp
- Directory with MLX Whisper structure → Whisper MLX