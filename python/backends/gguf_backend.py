#!/usr/bin/env python3
"""
GGUF Backend for Universal Dictation Plugin.

Handles Whisper models via whisper.cpp Python bindings.
Supports test mode for deterministic testing without whisper.cpp.

JSONL protocol messages (internal, not over stdin/stdout):
  load(model_path) -> {type: 'loaded', load_ms, model_type} | {type: 'load-error', message}
  start_session(session, language) -> None | {type: 'session-error', session, message}
  process_audio(session, pcm16_base64) -> {type: 'text', session, text, processed} | {type: 'session-error', session, message}
  finish_session(session) -> {type: 'done', session, text, processed} | {type: 'session-error', session, message}
  cancel_session(session) -> {type: 'done', session, text, processed} | {type: 'session-error', session, message}
  shutdown() -> None
  get_supported_languages() -> list[str]
"""
import base64
import logging
import os
import struct
import time
import traceback
from pathlib import Path
from typing import Optional

import numpy as np

try:
    from .transcript_cleanup import clean_transcript
except ImportError:  # pragma: no cover - direct script execution
    from transcript_cleanup import clean_transcript

# Test mode: simulate model without whisper.cpp
TEST_MODE = os.environ.get("DICTATION_TEST_MODE") == "1" or os.environ.get("GGUF_TEST_MODE") == "1"

# Configure logging to stderr only
logging.basicConfig(
    level=logging.DEBUG if TEST_MODE else logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    stream=__import__("sys").stderr,
)
log = logging.getLogger(__name__)


class MockStream:
    """Mock stream for test mode - simulates streaming transcription."""

    def __init__(self):
        self.buffer = ""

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
        return result or "test transcription"


class GGUFBackend:
    """GGUF backend for Whisper models via whisper.cpp Python bindings."""

    # Whisper supports many languages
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
        self.model_path: Optional[str] = None
        self.stream = None
        self.current_session: Optional[str] = None
        self.session_language: Optional[str] = None
        self.session_processed_samples: int = 0
        self._load_start_time: Optional[float] = None

    def _find_gguf_file(self, path: str) -> Optional[str]:
        """Find .gguf or .bin file in path (file or directory)."""
        p = Path(path)
        if p.is_file() and p.suffix in (".gguf", ".bin"):
            return str(p)
        if p.is_dir():
            # Prefer .gguf files, fall back to .bin
            gguf_files = list(p.glob("*.gguf"))
            if gguf_files:
                return str(gguf_files[0])
            bin_files = list(p.glob("*.bin"))
            if bin_files:
                return str(bin_files[0])
        return None

    @staticmethod
    def _validate_gguf(gguf_file: str) -> Optional[str]:
        """Return an error message if the file is not a usable whisper.cpp GGUF.

        A valid GGUF has a `GGUF` magic and a non-zero key/value metadata count.
        Files with no metadata (n_kv == 0) load partially but segfault whisper.cpp
        on transcribe, so we reject them up front with a clear message.

        Note: .bin files (old GGML format) are not validated here; pywhispercpp
        handles them directly.
        """
        # Skip GGUF validation for .bin files (old GGML format)
        if gguf_file.endswith(".bin"):
            return None
        try:
            with open(gguf_file, "rb") as f:
                magic = f.read(4)
                if magic != b"GGUF":
                    return f"Not a GGUF file (bad magic {magic!r}): {gguf_file}"
                version = struct.unpack("<I", f.read(4))[0]
                n_tensors = struct.unpack("<Q", f.read(8))[0]
                n_kv = struct.unpack("<Q", f.read(8))[0]
            if n_kv == 0:
                return (
                    f"Invalid whisper.cpp model (no GGUF metadata, n_kv=0): {gguf_file}. "
                    "The file is incomplete or not a real whisper.cpp model. "
                    "Download a proper whisper.cpp GGUF (e.g. from ggerganov/whisper.cpp or Hugging Face)."
                )
            log.info(f"GGUF ok: version={version}, tensors={n_tensors}, kv={n_kv}")
            return None
        except Exception as e:
            return f"Could not read GGUF header: {e}"

    def get_supported_languages(self) -> list[str]:
        """Return list of supported language codes."""
        return self.WHISPER_LANGUAGES.copy()

    def load(self, model_path: str) -> dict:
        """Load GGUF model from file or directory containing .gguf file."""
        gguf_file = self._find_gguf_file(model_path)
        if not gguf_file:
            return {
                "type": "load-error",
                "message": f"No .gguf or .bin file found at {model_path}",
            }

        # If same model already loaded, reuse it
        if self.model is not None and self.model_path == gguf_file:
            log.info(f"Reusing already loaded model from {gguf_file}")
            return {"type": "loaded", "load_ms": 0, "model_type": "whisper"}

        self._load_start_time = time.perf_counter()
        self.model_path = gguf_file

        if TEST_MODE:
            # Simulate model loading (skip validation in test mode)
            self.model = object()  # sentinel
            load_ms = int((time.perf_counter() - self._load_start_time) * 1000)
            log.info(f"[TEST MODE] GGUF model loaded in {load_ms}ms")
            return {"type": "loaded", "load_ms": load_ms, "model_type": "whisper"}

        # Reject malformed GGUF up front (a bad file segfaults whisper.cpp on
        # transcribe, which would otherwise kill the worker as "Engine not running").
        validation_error = self._validate_gguf(gguf_file)
        if validation_error:
            log.error(validation_error)
            self.model = None
            return {"type": "load-error", "message": validation_error}

        try:
            from pywhispercpp.model import Model

            log.info(f"Loading GGUF model from {gguf_file}")
            # pywhispercpp accepts a direct path to a ggml/gguf model file
            self.model = Model(model=gguf_file)
            load_ms = int((time.perf_counter() - self._load_start_time) * 1000)
            log.info(f"Model loaded in {load_ms}ms")
            return {"type": "loaded", "load_ms": load_ms, "model_type": "whisper"}
        except ImportError:
            log.error("pywhispercpp not installed")
            self.model = None
            return {
                "type": "load-error",
                "message": "pywhispercpp not installed. Install via: uv tool install pywhispercpp (or pip install pywhispercpp)",
            }
        except Exception as e:
            log.error(f"Failed to load model: {e}\n{traceback.format_exc()}")
            self.model = None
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
                self.stream = MockStream()
            else:
                # whisper.cpp doesn't have native streaming like GigaAM
                # We'll use a wrapper that accumulates and processes in chunks
                self.stream = WhisperCppStream(self.model, language=language)

            self.current_session = session
            self.session_language = language
            self.session_processed_samples = 0
            log.info(f"Started session {session} with language {language}")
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
            raw_text = self.stream.transcribe_partial(audio_float)
            # Strip hallucinated non-speech markers before they reach the client;
            # a marker-only chunk becomes an empty text delta.
            text = clean_transcript(raw_text)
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

        ``emit`` is accepted for interface parity with the MLX backend, which
        may send held-back words as a ``text`` reply before ``done``; the
        whisper.cpp stream has no held-back word, so it is unused here.
        """
        if self.stream is None or self.current_session != session:
            return {"type": "session-error", "session": session or "", "message": "no active session"}

        try:
            final_text = clean_transcript(self.stream.flush())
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
            final_text = clean_transcript(self.stream.flush())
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

    def transcribe_batch(self, audio: np.ndarray, language: Optional[str] = None) -> dict:
        """Transcribe a complete float32 buffer in one synchronous call.

        ``audio`` is a float32 array in [-1.0, 1.0] at 16 kHz mono. Returns
        ``{"type": "transcribed", "text": ...}`` or
        ``{"type": "transcribe-error", "message": ...}``; the router attaches
        the request id. whisper.cpp expects a language string where "" means
        auto-detect, so ''/auto/multi normalize to "" and region codes like
        zh-TW reduce to the base language, matching the streaming path.
        """
        if self.model is None:
            return {"type": "transcribe-error", "message": "model not loaded"}

        try:
            if TEST_MODE:
                text = MockStream().flush()
            else:
                segments = self.model.transcribe(audio, language=normalize_gguf_language(language))
                text = " ".join(seg.text for seg in segments).strip()
            return {"type": "transcribed", "text": clean_transcript(text)}
        except Exception as e:
            log.error(f"Batch transcribe error: {e}\n{traceback.format_exc()}")
            return {"type": "transcribe-error", "message": str(e)}

    def shutdown(self) -> None:
        """Shutdown the backend."""
        log.info("GGUF Backend shutdown requested")
        if self.stream:
            try:
                self.stream.flush()
            except Exception:
                pass
        self.stream = None
        self.model = None
        self.model_path = None


# Language codes that mean "let the model detect the language". whisper.cpp
# expects a plain string where "" means auto-detect, so ''/auto/multi all map
# to "" and region codes like zh-TW reduce to the base language.
GGUF_AUTO_LANGUAGE_CODES = {"", "auto", "multi"}


def normalize_gguf_language(language: Optional[str]) -> str:
    """Map a plugin/host language code to one whisper.cpp accepts, or "" (auto)."""
    if not language:
        return ""
    code = language.strip().lower().replace("_", "-")
    if code in GGUF_AUTO_LANGUAGE_CODES:
        return ""
    return code.split("-", 1)[0]


class WhisperCppStream:
    """Stream wrapper for whisper.cpp to simulate streaming interface."""

    def __init__(self, model, language: str = "auto"):
        self.model = model
        # whisper.cpp expects a string; empty string means auto-detect.
        self.language = "" if language == "auto" else language
        self.buffer = np.array([], dtype=np.float32)
        self.chunk_size = 16000  # 1 second at 16kHz
        self.last_text = ""

    def transcribe_partial(self, audio: np.ndarray) -> str:
        """Accumulate audio and transcribe when enough accumulated."""
        self.buffer = np.concatenate([self.buffer, audio])

        if len(self.buffer) >= self.chunk_size:
            # Process chunk
            chunk = self.buffer[:self.chunk_size]
            self.buffer = self.buffer[self.chunk_size:]

            try:
                # whisper.cpp transcribe
                segments = self.model.transcribe(chunk, language=self.language)
                text = " ".join(seg.text for seg in segments).strip()

                # Return only new text (delta)
                if text.startswith(self.last_text):
                    new_text = text[len(self.last_text):].strip()
                else:
                    new_text = text
                self.last_text = text
                return new_text
            except Exception as e:
                log.error(f"whisper.cpp transcribe error: {e}")
                return ""

        return ""

    def flush(self) -> str:
        """Transcribe remaining buffer."""
        if len(self.buffer) > 0:
            try:
                segments = self.model.transcribe(self.buffer, language=self.language)
                text = " ".join(seg.text for seg in segments).strip()

                if text.startswith(self.last_text):
                    new_text = text[len(self.last_text):].strip()
                else:
                    new_text = text
                self.last_text = text
                return new_text
            except Exception as e:
                log.error(f"whisper.cpp flush error: {e}")
                return ""
        return ""


if __name__ == "__main__":
    # Quick self-test
    import tempfile

    backend = GGUFBackend()
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "model.gguf"
        model_path.write_bytes(b"GGUF" + b"\x00" * 100)

        os.environ["GGUF_TEST_MODE"] = "1"
        result = backend.load(str(model_path))
        print(f"Load: {result}")

        result = backend.start_session("s1", "en")
        print(f"Start: {result}")

        import base64
        import numpy as np
        chunk = base64.b64encode(np.zeros(160, dtype=np.int16).tobytes()).decode()
        result = backend.process_audio("s1", chunk)
        print(f"Audio: {result}")

        result = backend.finish_session("s1")
        print(f"Finish: {result}")

        backend.shutdown()