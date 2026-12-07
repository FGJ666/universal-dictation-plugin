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

    def finish_session(self, session: str) -> dict:
        """Finish session and return final transcript."""
        if self.stream is None or self.current_session != session:
            return {"type": "session-error", "session": session or "", "message": "no active session"}

        try:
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

    mlx-whisper has no true streaming API: every call re-transcribes the whole
    audio accumulated so far, so a single call costs O(buffer). To keep the total
    work bounded we

      * transcribe the first time after a short window, so words appear while the
        user is still speaking (a 2-4 s dictation must show text before it ends);
      * afterwards use a cadence that grows with the buffer, so re-transcribing
        the whole buffer stays roughly linear overall instead of quadratic;
      * hand back only the characters past a monotonic cursor, so appending
        replies never repeat text the caller already has.
    """

    SAMPLE_RATE = 16000
    # First transcribe after ~1.2 s so the very first words show almost at once.
    FIRST_INTERVAL_SECONDS = 1.2
    # Steady-state cadence floor: cheap enough to run continuously.
    MIN_INTERVAL_SECONDS = 2.5
    # Cadence grows as this fraction of the buffer length, which keeps the cost
    # of re-transcribing the whole buffer per second ~constant (1 / FRACTION)
    # instead of growing without bound.
    ADAPTIVE_FRACTION = 0.25
    # Upper bound on the cadence, so a long session still refreshes the transcript
    # at least this often (staleness vs. CPU trade-off).
    MAX_INTERVAL_SECONDS = 8.0

    def __init__(self, model, language: str = "auto", model_path: str = ""):
        self.model = model
        self.language = normalize_whisper_language(language)
        self.model_path = model_path
        self.buffer = np.array([], dtype=np.float32)  # All accumulated audio
        self.full_transcript = ""  # Latest full transcription of the buffer
        self.sent_chars = 0  # Characters of full_transcript already handed out
        self.last_transcribe_samples = 0  # Samples at the last transcription

    def _interval_samples(self) -> int:
        """How much NEW audio to wait for before the next transcription."""
        if not self.full_transcript:
            seconds = self.FIRST_INTERVAL_SECONDS  # nothing shown yet: be quick
        else:
            buffer_seconds = len(self.buffer) / self.SAMPLE_RATE
            seconds = min(
                self.MAX_INTERVAL_SECONDS,
                max(self.MIN_INTERVAL_SECONDS, buffer_seconds * self.ADAPTIVE_FRACTION),
            )
        return int(seconds * self.SAMPLE_RATE)

    def transcribe_partial(self, audio: np.ndarray) -> str:
        """Accumulate audio and transcribe once enough NEW audio has arrived."""
        self.buffer = np.concatenate([self.buffer, audio])
        if len(self.buffer) - self.last_transcribe_samples >= self._interval_samples():
            return self._transcribe_buffer()
        return ""

    def flush(self) -> str:
        """Transcribe any remaining audio and return the last unsent delta."""
        if len(self.buffer) > self.last_transcribe_samples:
            return self._transcribe_buffer()
        return ""

    def _transcribe_buffer(self) -> str:
        """Transcribe the whole buffer and return only the text not sent yet."""
        try:
            import mlx_whisper
            kwargs: dict = {"fp16": True}
            if self.language is not None:
                kwargs["language"] = self.language
            # Provide previous transcript as prompt for consistent continuation
            if self.full_transcript:
                kwargs["initial_prompt"] = self.full_transcript
            result = mlx_whisper.transcribe(self.buffer, path_or_hf_repo=self.model_path, **kwargs)
            text = result.get("text", "") if isinstance(result, dict) else ""
            text = str(text).strip()
        except Exception as e:
            log.error(f"Whisper transcribe error: {e}")
            return ""

        # Emit only what is past the cursor. The cursor advances by exactly what
        # we hand out (and never goes backwards), so a re-punctuated or rewritten
        # earlier prefix is never sent twice and the final flush never repeats
        # text that already went out as a partial.
        delta = text[self.sent_chars:]
        self.sent_chars += len(delta)
        self.full_transcript = text
        self.last_transcribe_samples = len(self.buffer)
        return delta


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