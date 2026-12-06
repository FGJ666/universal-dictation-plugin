# Universal Dictation Audio Protocol

## Overview

This document describes the audio capture pipeline for the `universal-dictation` plugin. It produces **16 kHz mono 16-bit PCM** (`Int16Array`) suitable for streaming to a speech recognition backend (GigaAM, Whisper MLX, or whisper.cpp).

---

## Data Flow

```
Microphone (getUserMedia)
      │
      ▼
AudioContext (requested @ 16 kHz, falls back to device rate)
      │
      ├─► AudioWorklet (preferred)  ──► 1024-sample Float32Array batches
      │          │
      │          └─► postMessage (transferable ArrayBuffer)
      │
      └─► ScriptProcessor fallback (deprecated, same output shape)
                │
                ▼
         Downsampler (if context.sampleRate > 16 kHz)
                │
                ▼
         toPcm16()  ──► { pcm: Int16Array, level: number }
                │
                ▼
         CaptureEvents.samples(pcm, level)
```

---

## Output Format

| Property | Type | Description |
|----------|------|-------------|
| `pcm` | `Int16Array` | 16 kHz mono signed 16-bit PCM, little-endian |
| `level` | `number` | Loudness 0–1 (perceptual-ish, `sqrt(rms) * 1.8` clamped) |

**Chunk size**: ~100–200 ms of audio (1600–3200 samples at 16 kHz). The AudioWorklet emits 1024-sample Float32 blocks; after downsampling and `toPcm16`, each delivery is typically 100–200 ms.

---

## API

### `startCapture(workletUrl, events, signal?)`

```ts
interface CaptureEvents {
  samples(pcm: Int16Array, level: number): void;
  lost(message: string): void;
}

interface Capture {
  stop(): void; // idempotent
}

async function startCapture(
  workletUrl: URL,
  events: CaptureEvents,
  signal?: AbortSignal
): Promise<Capture>;
```

- **`workletUrl`**: Absolute URL to `pcm-worklet.js` (same origin).
- **`events.samples`**: Called for each non-empty PCM chunk.
- **`events.lost`**: Called once if the microphone track ends unexpectedly.
- **`signal`**: Optional `AbortSignal`; calling `abort()` invokes `stop()`.

### `stop()`

Idempotent. Releases the `MediaStream`, closes the `AudioContext`, and removes the abort listener.

---

## AudioWorklet: `universal-dictation-pcm`

Registered name: `"universal-dictation-pcm"`

**Input**: 1 channel (mono), float32 samples at `AudioContext.sampleRate`.

**Behavior**: Buffers incoming samples into 1024-sample Float32Arrays and posts each full buffer to the main thread via `port.postMessage(buffer, [buffer.buffer])` (transferable, zero-copy).

**Output**: None (`numberOfOutputs: 0`).

---

## Downsampling

If the `AudioContext` cannot be created at 16 kHz (e.g., Safari, some Firefox configurations), it runs at the device rate (typically 44.1 kHz or 48 kHz). The `Downsampler` class performs **box-filtered decimation**:

- **Ratio**: `sourceRate / 16000`
- **Method**: Each output sample = mean of `ratio` consecutive input samples.
- **Stateful**: Carries partial windows across `process()` calls so chunk boundaries do not cause artifacts.
- **Anti-aliasing**: Sufficient for speech recognition; no separate low-pass filter needed.

**Supported source rates**: Any rate > 16 kHz (tested: 44.1 kHz, 48 kHz).

---

## PCM Conversion (`toPcm16`)

```ts
function toPcm16(samples: Float32Array): { pcm: Int16Array; level: number }
```

1. **Clamp** each sample to `[-1, 1]`.
2. **Scale**:
   - Negative: `value * 32768` → range `[-32768, 0]`
   - Positive: `value * 32767` → range `[0, 32767]`
3. **Level (loudness)**:
   - `rms = sqrt(mean(samples²))`
   - `level = min(1, sqrt(rms) * 1.8)`
   - Quiet speech (~0.1 RMS) → level ~0.57; full scale → 1.

---

## Error Handling

| DOMException | User-facing message |
|--------------|---------------------|
| `NotAllowedError`, `SecurityError` | "Microphone access was denied. Allow microphone access for universal-dictation in your system settings and try again." |
| `NotFoundError`, `OverconstrainedError` | "No microphone was found." |
| `NotReadableError` | "The microphone is in use by another application or could not be opened." |
| Other | "The microphone could not be started: <message>" |

Additional errors:
- Context sample rate < 16 kHz → `"Unsupported audio sample rate (${rate} Hz)."`
- Aborted before start → `"Dictation was cancelled."`

---

## Constraints & Guarantees

- **No `window.fetch` / `WebSocket`**: This component is purely local capture.
- **No private host APIs**: Uses only standard Web Audio / MediaDevices APIs.
- **Scoped to plugin lifecycle**: `startCapture` → `Capture.stop()` (or `AbortSignal`).
- **Idempotent stop**: Multiple calls safe; `AbortSignal` listener uses `{ once: true }`.
- **Microphone loss detection**: `MediaStreamTrack.onended` fires `events.lost` exactly once.
- **No global pollution**: All symbols exported from `audio-capture.ts`; worklet registers only its processor name.

---

## Testing

Pure functions are unit-tested without a browser:

- `Downsampler`: ratio math, state across blocks, non-multiple block sizes.
- `toPcm16`: clamping, scaling, level calculation, empty input.

Run with: `npm test` (Vitest/Jest compatible).