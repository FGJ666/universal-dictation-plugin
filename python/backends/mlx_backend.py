#!/usr/bin/env python3
"""
MLX Backend for Universal Dictation Plugin.

Handles GigaAM (via gigaam-mlx) and Whisper MLX (via mlx-whisper).
Supports test mode for deterministic testing without MLX dependencies.

JSONL protocol messages (internal, not over stdin/stdout):
  load(model_path, future_context_ms?, precision?) -> {type: 'loaded', load_ms, model_type} | {type: 'load-error', message}
  start_session(session, language) -> None | {type: 'session-error', session, message}
  process_audio(session, pcm16_base64) -> {type: 'text', session, text, processed} | {type: 'session-error', session, message}
  finish_session(session) -> {type: 'done', session, text, processed} | {type: 'session-error', session, message}
  cancel_session(session) -> {type: 'done', session, text, processed} | {type: 'session-error', session, message}
  shutdown() -> None
  get_supported_languages() -> list[str]
"""
import base64
import json
import logging
import os
import time
import traceback
from pathlib import Path
from typing import Any, Optional

import numpy as np

try:
    from .transcript_cleanup import clean_transcript
except ImportError:  # pragma: no cover - direct script execution
    from transcript_cleanup import clean_transcript

# Test mode: simulate model without MLX/gigaam-mlx/mlx-whisper
TEST_MODE = os.environ.get("DICTATION_TEST_MODE") == "1" or os.environ.get("MLX_TEST_MODE") == "1"

# Configure logging to stderr only
logging.basicConfig(
    level=logging.DEBUG if TEST_MODE else logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    stream=__import__("sys").stderr,
)
log = logging.getLogger(__name__)


class MockStream:
    """Mock stream for test mode - simulates streaming transcription."""

    def __init__(self, model_type: str = "gigaam"):
        self.buffer = ""
        self.model_type = model_type

    def transcribe_partial(self, audio: np.ndarray) -> str:
        # Simulate partial transcription: emit text after ~1600 samples (100ms)
        self.buffer += "x" * (len(audio) // 1600)
        if len(self.buffer) > 3:
            result = self.buffer[:3]
            self.buffer = self.buffer[3:]
            return result
        return ""

    def flush(self) -> str:
        result = self.buffer
        self.buffer = ""
        if self.model_type == "gigaam":
            return result or "тестовая транскрипция"
        else:
            return result or "test transcription"

    def release(self) -> str:
        """Nothing is held back in the mock stream."""
        return ""


class MLXBackend:
    """MLX backend supporting GigaAM and Whisper models."""

    # GigaAM supports 160/320/640ms future context
    GIGAAM_VALID_FUTURE_CONTEXT_MS = {160, 320, 640}
    # Whisper MLX typically uses chunk-based processing
    WHISPER_VALID_FUTURE_CONTEXT_MS = {160, 320, 640, 0}  # 0 = no streaming constraint

    VALID_PRECISION = {"float16", "float32"}

    # Language support
    GIGAAM_LANGUAGES = ["ru", "en"]
    WHISPER_LANGUAGES = [
        "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl",
        "ca", "nl", "ar", "sv", "it", "id", "hi", "fi", "vi", "he", "uk",
        "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur", "hr",
        "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn",
        "sr", "az", "sl", "kn", "et", "mk", "br", "eu", "is", "hy", "ne",
        "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si", "km", "sn",
        "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi",
        "lo", "uz", "fo", "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my",
        "bo", "tl", "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su",
    ]

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.model_path: Optional[str] = None
        self.model_type: Optional[str] = None  # "gigaam" or "whisper"
        self.future_context_ms: int = 320
        self.precision: str = "float16"
        self.stream = None
        self.current_session: Optional[str] = None
        self.session_language: Optional[str] = None
        self.session_processed_samples: int = 0
        self._load_start_time: Optional[float] = None

    def detect_model_type(self, model_path: str) -> str:
        """Detect MLX model type from config.json."""
        config_path = Path(model_path) / "config.json"
        if not config_path.exists():
            return "unknown"

        try:
            with open(config_path) as f:
                config = json.load(f)
        except Exception as e:
            log.warning(f"Failed to parse config.json: {e}")
            return "unknown"

        model_type = config.get("model_type", "").lower()
        architectures = config.get("architectures", [])
        arch_str = " ".join(architectures).lower()

        if "zapformer" in model_type or "gigaam" in model_type or "gigaam" in arch_str:
            return "gigaam"
        if "whisper" in model_type or "whisper" in arch_str:
            return "whisper"
        return "unknown"

    def get_supported_languages(self) -> list[str]:
        """Return list of supported language codes."""
        if self.model_type == "gigaam":
            return self.GIGAAM_LANGUAGES.copy()
        return self.WHISPER_LANGUAGES.copy()

    def load(self, model_path: str, future_context_ms: int = 320, precision: str = "float16") -> dict:
        """Load model from local path."""
        # Detect model type first to use correct validation
        self.model_type = self.detect_model_type(model_path)
        log.info(f"Detected model type: {self.model_type}")

        # Validate future_context_ms based on model type
        if self.model_type == "whisper":
            valid_contexts = self.WHISPER_VALID_FUTURE_CONTEXT_MS
        else:
            valid_contexts = self.GIGAAM_VALID_FUTURE_CONTEXT_MS
        if future_context_ms not in valid_contexts:
            return {
                "type": "load-error",
                "message": f"invalid future_context_ms: {future_context_ms}, must be one of {sorted(valid_contexts)}",
            }

        if precision not in self.VALID_PRECISION:
            return {
                "type": "load-error",
                "message": f"invalid precision: {precision}, must be one of {sorted(self.VALID_PRECISION)}",
            }

        # If same model already loaded, reuse it
        if (
            self.model is not None
            and self.model_path == model_path
            and self.future_context_ms == future_context_ms
            and self.precision == precision
        ):
            log.info(f"Reusing already loaded model from {model_path} with precision={precision}")
            return {"type": "loaded", "load_ms": 0, "model_type": self.model_type}

        self._load_start_time = time.perf_counter()
        self.model_path = model_path
        self.future_context_ms = future_context_ms
        self.precision = precision

        if TEST_MODE:
            # Simulate model loading
            self.model = object()  # sentinel
            self.tokenizer = object()  # sentinel
            load_ms = int((time.perf_counter() - self._load_start_time) * 1000)
            log.info(f"[TEST MODE] {self.model_type} model loaded in {load_ms}ms")
            return {"type": "loaded", "load_ms": load_ms, "model_type": self.model_type}

        # If MLX Whisper model uses model.safetensors but mlx_whisper expects weights.safetensors,
        # copy the file to the expected name (non-destructive if already exists).
        if self.model_type == "whisper":
            model_dir = Path(model_path)
            target = model_dir / "weights.safetensors"
            if not target.exists():
                candidates = list(model_dir.glob("*.safetensors"))
                if candidates:
                    # Use the first one (typically model.safetensors)
                    src = candidates[0]
                    try:
                        import shutil
                        shutil.copy2(src, target)
                        log.info(f"Copied {src.name} -> weights.safetensors for mlx-whisper")
                    except Exception as e:
                        log.warning(f"Could not copy safetensors file: {e}")

        try:
            if self.model_type == "gigaam":
                from gigaam_mlx import load_model

                log.info(f"Loading GigaAM model from {model_path} with dtype={precision}")
                self.model, self.tokenizer = load_model("rnnt", repo_id=model_path, dtype=precision)
            elif self.model_type == "whisper":
                from mlx_whisper.load_models import load_model

                log.info(f"Loading Whisper MLX model from {model_path}")
                self.model = load_model(model_path)
                self.tokenizer = None  # mlx-whisper doesn't use separate tokenizer
            else:
                raise ValueError(f"Unsupported MLX model type: {self.model_type}")

            load_ms = int((time.perf_counter() - self._load_start_time) * 1000)
            log.info(f"Model loaded in {load_ms}ms")
            return {"type": "loaded", "load_ms": load_ms, "model_type": self.model_type}
        except Exception as e:
            log.error(f"Failed to load model: {e}\n{traceback.format_exc()}")
            self.model = None
            self.tokenizer = None
            self.model_type = None
            return {"type": "load-error", "message": str(e)}

    def start_session(self, session: str, language: str) -> Optional[dict]:
        """Start a new transcription session."""
        if not session:
            return {"type": "session-error", "session": session or "", "message": "missing session"}
        if not language:
            return {"type": "session-error", "session": session, "message": "missing language"}

        if self.model is None:
            return {"type": "session-error", "session": session, "message": "model not loaded"}

        if self.stream is not None:
            return {"type": "session-error", "session": session, "message": "session already active"}

        # Validate language
        supported = self.get_supported_languages()
        if language != "auto" and language not in supported:
            log.warning(f"Language '{language}' not in supported list, using anyway")

        try:
            if TEST_MODE:
                self.stream = MockStream(self.model_type or "gigaam")
            else:
                if self.model_type == "gigaam":
                    self.stream = self.model.create_stream(self.tokenizer, future_context_ms=self.future_context_ms)
                elif self.model_type == "whisper":
                    # mlx-whisper uses different API - we'll simulate streaming via chunked processing
                    self.stream = WhisperStream(self.model, language=language, model_path=self.model_path or "")
                else:
                    raise ValueError(f"Unknown model type: {self.model_type}")

            self.current_session = session
            self.session_language = language
            self.session_processed_samples = 0
            log.info(f"Started session {session} with language {language}, model_type={self.model_type}")
            return None
        except Exception as e:
            log.error(f"Failed to start session: {e}\n{traceback.format_exc()}")
            self.stream = None
            self.current_session = None
            self.session_language = None
            return {"type": "session-error", "session": session, "message": str(e)}

    def process_audio(self, session: str, pcm16_base64: str) -> dict:
        """Process audio chunk."""
        if self.stream is None or self.current_session != session:
            return {"type": "session-error", "session": session or "", "message": "no active session"}

        if pcm16_base64 is None:
            return {"type": "session-error", "session": session, "message": "missing pcm16_base64"}

        if not isinstance(pcm16_base64, str):
            return {"type": "session-error", "session": session, "message": "pcm16_base64 must be a string"}

        try:
            pcm_bytes = base64.b64decode(pcm16_base64, validate=True)
        except Exception as e:
            return {"type": "session-error", "session": session, "message": f"invalid base64: {e}"}

        if len(pcm_bytes) % 2 != 0:
            return {"type": "session-error", "session": session, "message": "pcm16_base64 length must be even (16-bit samples)"}

        # Convert to numpy float32 array [-1.0, 1.0]
        pcm16 = np.frombuffer(pcm_bytes, dtype=np.int16)
        audio_float = pcm16.astype(np.float32) / 32768.0

        try:
            text = self.stream.transcribe_partial(audio_float)
            processed = len(pcm16)
            self.session_processed_samples += processed

            if text:
                log.debug(f"Partial: {text}")
                return {"type": "text", "session": session, "text": text, "processed": self.session_processed_samples}
            else:
                return {"type": "text", "session": session, "text": "", "processed": self.session_processed_samples}
        except Exception as e:
            log.error(f"Audio processing error: {e}\n{traceback.format_exc()}")
            return {"type": "session-error", "session": session, "message": str(e)}

    def finish_session(self, session: str, emit=None) -> dict:
        """Finish session and return final transcript.

        ``emit``, when given, is called with any reply that must reach the
        client before ``done``. The words already recognised but held back are
        emitted as a ``text`` reply first, so a client whose stop grace is about
        to expire still receives them; the final decode then only contributes
        words it newly finds.
        """
        if self.stream is None or self.current_session != session:
            return {"type": "session-error", "session": session or "", "message": "no active session"}

        try:
            # Only the Whisper stream holds a word back; GigaAM streams have no
            # such method and need no early text.
            release = getattr(self.stream, "release", None)
            held = release() if callable(release) else ""
            if held and emit is not None:
                emit({"type": "text", "session": session, "text": held, "processed": self.session_processed_samples})
            final_text = self.stream.flush()
            processed = self.session_processed_samples
            log.info(f"Session {session} finished: {final_text}")

            self.stream = None
            self.current_session = None
            self.session_language = None
            self.session_processed_samples = 0
            return {"type": "done", "session": session, "text": final_text, "processed": processed}
        except Exception as e:
            log.error(f"Finish error: {e}\n{traceback.format_exc()}")
            self.stream = None
            self.current_session = None
            self.session_language = None
            self.session_processed_samples = 0
            return {"type": "session-error", "session": session, "message": str(e)}

    def cancel_session(self, session: str) -> dict:
        """Cancel current session."""
        if self.stream is None or self.current_session != session:
            return {"type": "session-error", "session": session or "", "message": "no active session"}

        try:
            final_text = self.stream.flush()
            processed = self.session_processed_samples
            log.info(f"Session {session} cancelled: {final_text}")

            self.stream = None
            self.current_session = None
            self.session_language = None
            self.session_processed_samples = 0
            return {"type": "done", "session": session, "text": final_text, "processed": processed}
        except Exception as e:
            log.error(f"Cancel error: {e}\n{traceback.format_exc()}")
            self.stream = None
            self.current_session = None
            self.session_language = None
            self.session_processed_samples = 0
            return {"type": "session-error", "session": session, "message": str(e)}

    # Batch transcription feeds 100 ms chunks (1600 samples at 16 kHz) through
    # the same stream machinery the streaming sessions use.
    BATCH_CHUNK_SAMPLES = 1600

    def transcribe_batch(self, audio: np.ndarray, language: Optional[str] = None) -> dict:
        """Transcribe a complete float32 buffer in one synchronous call.

        ``audio`` is a float32 array in [-1.0, 1.0] at 16 kHz mono. Returns
        ``{"type": "transcribed", "text": ...}`` or
        ``{"type": "transcribe-error", "message": ...}``; the router attaches
        the request id. Language ''/auto/multi normalizes to autodetect exactly
        like the streaming path, and region codes (zh-TW) reduce to the base.
        """
        if self.model is None:
            return {"type": "transcribe-error", "message": "model not loaded"}

        try:
            if self.model_type == "gigaam":
                text = self._batch_gigaam(audio)
            elif self.model_type == "whisper":
                text = self._batch_whisper(audio, language)
            else:
                return {"type": "transcribe-error", "message": f"Unsupported MLX model type: {self.model_type}"}
            return {"type": "transcribed", "text": text}
        except Exception as e:
            log.error(f"Batch transcribe error: {e}\n{traceback.format_exc()}")
            return {"type": "transcribe-error", "message": str(e)}

    def _batch_gigaam(self, audio: np.ndarray) -> str:
        """Feed the whole buffer through a GigaAM stream and collect the text."""
        if TEST_MODE:
            stream = MockStream("gigaam")
        else:
            stream = self.model.create_stream(self.tokenizer, future_context_ms=self.future_context_ms)

        parts: list[str] = []
        for start in range(0, len(audio), self.BATCH_CHUNK_SAMPLES):
            piece = stream.transcribe_partial(audio[start:start + self.BATCH_CHUNK_SAMPLES])
            if piece:
                parts.append(piece)
        final = stream.flush()
        if final:
            parts.append(final)
        return clean_transcript("".join(parts).strip())

    def _batch_whisper(self, audio: np.ndarray, language: Optional[str]) -> str:
        """Decode the whole buffer with mlx-whisper in one call."""
        if TEST_MODE:
            stream = MockStream("whisper")
            for start in range(0, len(audio), self.BATCH_CHUNK_SAMPLES):
                stream.transcribe_partial(audio[start:start + self.BATCH_CHUNK_SAMPLES])
            return stream.flush().strip()

        import mlx_whisper

        kwargs: dict = {"fp16": True}
        normalized = normalize_whisper_language(language)
        if normalized is not None:
            kwargs["language"] = normalized
        result = mlx_whisper.transcribe(audio, path_or_hf_repo=self.model_path or "", **kwargs)
        text = result.get("text", "") if isinstance(result, dict) else ""
        return clean_transcript(str(text).strip())

    def shutdown(self) -> None:
        """Shutdown the backend."""
        log.info("MLX Backend shutdown requested")
        if self.stream:
            try:
                self.stream.flush()
            except Exception:
                pass
        self.stream = None
        self.model = None
        self.tokenizer = None
        self.model_type = None
        self.model_path = None


# Language codes that mean "let the model detect the language". The plugin and
# LearnHarness (which mirrors Deepgram) both use "multi" for auto-detect, but
# mlx-whisper instead expects None and rejects any code outside its own table
# (including "multi" and region codes like "zh-TW"). Passing one of those through
# makes mlx_whisper.transcribe raise ValueError, which _transcribe_buffer
# swallows -> every partial and the final flush return "" and no transcript is
# ever delivered. GigaAM ignores the language code, so only the Whisper MLX path
# was affected.
WHISPER_AUTO_LANGUAGE_CODES = {"", "auto", "multi"}


def normalize_whisper_language(language: Optional[str]) -> Optional[str]:
    """Map a plugin/host language code to one mlx-whisper accepts, or None (auto)."""
    if not language:
        return None
    code = language.strip().lower().replace("_", "-")
    if code in WHISPER_AUTO_LANGUAGE_CODES:
        return None
    base = code.split("-", 1)[0]
    try:
        from mlx_whisper.tokenizer import LANGUAGES

        return base if base in LANGUAGES else None
    except Exception:
        # mlx-whisper not importable yet: the base code is what it expects.
        return base


class WhisperStream:
    """Stream wrapper for mlx-whisper to simulate a streaming interface.

    mlx-whisper has no streaming API: every call decodes a zero-padded 30 s
    window, so a call costs roughly the same (~1 s here, ~2 s while the language
    is still being auto-detected) whatever the buffer length. To keep up with
    speech and keep the transcript well formed we

      * decode the first time after a short window, so words appear while the
        user is still speaking (a 2-4 s dictation must show text before it ends);
      * drive the cadence by backpressure: wait max(MIN_INTERVAL,
        BACKPRESSURE_FACTOR * last_decode_seconds) of NEW audio, so a slow decode
        can never push the next one further behind than it can recover;
      * decode only the *uncommitted* window (buffer[window_start:]) and commit
        it (freeze its words, advance window_start) on a long pause or when the
        window would overflow, which keeps every decode cheap and the text stable;
      * hand back only the words past a monotonic word cursor (never characters,
        so a re-punctuated prefix can never glue two words together), holding the
        last word back until the next decode confirms it.

    Stopping has its own path: ``release`` hands over the held-back words at once
    (no decode) and the final ``flush`` only decodes audio that arrived after the
    last decode, so the stop reply answers well inside LearnHarness's 2.6 s grace.
    """

    SAMPLE_RATE = 16000
    # First decode after ~1 s of audio so words appear while the user speaks,
    # even for a short 2-3 s dictation (the first call also warms up MLX).
    FIRST_INTERVAL_SECONDS = 1.0
    # Never decode more often than this (in seconds of audio), even when fast.
    MIN_INTERVAL_SECONDS = 1.5
    # Backpressure: wait this many times the previous decode's measured wall time
    # before decoding again, so the loop keeps up with real time.
    BACKPRESSURE_FACTOR = 1.5
    # Decode at most this many seconds of uncommitted audio per window; a longer
    # window is committed so the per-call cost stays bounded.
    MAX_WINDOW_SECONDS = 10.0
    # Trailing silence that ends a window (commit the words heard so far).
    PAUSE_SECONDS = 0.5
    SILENCE_RMS = 0.005

    def __init__(self, model, language: str = "auto", model_path: str = ""):
        self.model = model
        self.language = normalize_whisper_language(language)
        self.model_path = model_path
        self.buffer = np.array([], dtype=np.float32)  # All accumulated audio
        self.window_start = 0  # Sample index where the open (uncommitted) window begins
        self.committed_words: list = []  # Frozen words of buffer[:window_start]
        self.window_words: list = []  # Words of the latest decode of buffer[window_start:]
        self.sent_words = 0  # Words already handed out (monotonic cursor)
        self.last_decode_seconds = 0.0  # Measured wall time of the last decode
        self.last_transcribe_samples = 0  # Buffer length at the last decode

    def _interval_samples(self) -> int:
        """New audio to wait for before the next decode, from measured backpressure."""
        if self.last_decode_seconds == 0.0:  # nothing measured yet: show text early
            return int(self.FIRST_INTERVAL_SECONDS * self.SAMPLE_RATE)
        seconds = max(self.MIN_INTERVAL_SECONDS, self.BACKPRESSURE_FACTOR * self.last_decode_seconds)
        return int(seconds * self.SAMPLE_RATE)

    def transcribe_partial(self, audio: np.ndarray) -> str:
        """Accumulate audio and decode once enough NEW audio has arrived."""
        self.buffer = np.concatenate([self.buffer, audio])
        if len(self.buffer) - self.last_transcribe_samples >= self._interval_samples():
            return self._decode_window(final=False)
        return ""

    def flush(self) -> str:
        """Decode the remaining audio, commit it, and return the last words."""
        return self._decode_window(final=True)

    def release(self) -> str:
        """Return the words already recognised but held back, without decoding.

        ``_emit`` holds the newest word until a later decode confirms its
        punctuation. When the caller is about to stop, those words are safe to
        hand over at once: the final decode can then only add words after them.
        This lets a client whose stop grace is about to expire put the words it
        already has into the input before the slower final decode finishes.
        """
        return self._emit(final=True)

    def _decode_window(self, final: bool) -> str:
        """Decode buffer[window_start:] and return only the words not sent yet."""
        window = self.buffer[self.window_start:]
        # Re-running mlx-whisper costs the same whether or not the window grew:
        # it always processes a zero-padded 30 s window (~1-2 s here). If no new
        # audio has arrived since the last decode, the words we already hold for
        # this window are exactly what a re-decode would return, so skip it. On
        # the final flush this is the difference between answering inside
        # LearnHarness's stop grace and being reported as words recognised too
        # late; during a partial the guard never fires (the interval was met).
        if len(window) > 0 and len(self.buffer) != self.last_transcribe_samples:
            try:
                import mlx_whisper
                kwargs: dict = {"fp16": True}
                if self.language is not None:
                    kwargs["language"] = self.language
                started = time.perf_counter()
                result = mlx_whisper.transcribe(window, path_or_hf_repo=self.model_path, **kwargs)
                self.last_decode_seconds = time.perf_counter() - started
                text = result.get("text", "") if isinstance(result, dict) else ""
                text = str(text).strip()
                # Auto-detect (language=None) runs an extra detection pass on every
                # call (~1 s more here). Pin the language it found on the first
                # non-empty decode so later decodes are ~2x cheaper; the caller
                # still asked for "auto".
                if self.language is None and text and isinstance(result, dict):
                    detected = result.get("language")
                    if isinstance(detected, str) and detected:
                        self.language = detected
            except Exception as e:
                log.error(f"Whisper transcribe error: {e}")
                return ""
            self.last_transcribe_samples = len(self.buffer)
            log.info(
                "Whisper decode: window=%.2fs cost=%.2fs next_in=%.2fs"
                % (
                    len(window) / self.SAMPLE_RATE,
                    self.last_decode_seconds,
                    self._interval_samples() / self.SAMPLE_RATE,
                )
            )
            self.window_words = text.split()

        delta = self._emit(final)
        if final or self._window_full(window) or self._window_ended(window):
            self._commit()
        return delta

    def _emit(self, final: bool) -> str:
        """Return the words past the cursor, space-joined; hold the last word back."""
        words = self.committed_words + self.window_words
        # A partial holds the last word back: the model may still re-punctuate it,
        # and stopping on a word boundary keeps every reply's join clean.
        end = len(words) if final else max(0, len(words) - 1)
        end = max(end, self.sent_words)  # the cursor never goes backwards
        new = words[self.sent_words:end]
        delta = " ".join(new)
        if delta and self.sent_words:
            delta = " " + delta
        self.sent_words += len(new)
        return delta

    def _window_full(self, window: np.ndarray) -> bool:
        return len(window) >= int(self.MAX_WINDOW_SECONDS * self.SAMPLE_RATE)

    def _window_ended(self, window: np.ndarray) -> bool:
        """True when the window ends in a long-enough pause (trailing silence)."""
        pause = int(self.PAUSE_SECONDS * self.SAMPLE_RATE)
        if len(window) < pause:
            return False
        tail = window[-pause:]
        return float(np.sqrt(np.mean(np.square(tail)))) < self.SILENCE_RMS

    def _commit(self) -> None:
        """Freeze the open window's words and start a new window after them."""
        self.committed_words = self.committed_words + self.window_words
        self.window_start = len(self.buffer)
        self.window_words = []


if __name__ == "__main__":
    # Quick self-test
    import tempfile

    backend = MLXBackend()
    with tempfile.TemporaryDirectory() as tmpdir:
        config = {"model_type": "zapformer", "architectures": ["GigaAMRNNT"]}
        Path(tmpdir, "config.json").write_text(json.dumps(config))
        Path(tmpdir, "weights.safetensors").write_bytes(b"fake")
        Path(tmpdir, "tokenizer.model").write_bytes(b"fake")

        os.environ["MLX_TEST_MODE"] = "1"
        result = backend.load(tmpdir)
        print(f"Load: {result}")

        result = backend.start_session("s1", "ru")
        print(f"Start: {result}")

        import base64
        import numpy as np
        chunk = base64.b64encode(np.zeros(160, dtype=np.int16).tobytes()).decode()
        result = backend.process_audio("s1", chunk)
        print(f"Audio: {result}")

        result = backend.finish_session("s1")
        print(f"Finish: {result}")

        backend.shutdown()