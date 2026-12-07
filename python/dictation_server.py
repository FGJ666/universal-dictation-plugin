#!/usr/bin/env python3
"""
Universal Dictation Server - Router with format auto-detection and multi-backend support.

Supports:
- MLX models: GigaAM (gigaam-mlx), Whisper (mlx-whisper)
- GGUF models: Whisper (pywhispercpp/whisper.cpp)

Format auto-detection:
- config.json + weights.safetensors -> MLX
  - config.json with 'zapformer' or 'gigaam' -> GigaAM MLX
  - config.json with 'whisper' -> Whisper MLX
- .gguf file -> GGUF (whisper.cpp)

JSONL protocol over stdin/stdout (same as gigaam-dictation-plugin):
  In:  {type:'load', model_path, language?, precision?, future_context_ms?}
       {type:'start', session, language}
       {type:'audio', session, pcm16_base64}
       {type:'finish', session}
       {type:'cancel', session}
       {type:'shutdown'}
  Out: {type:'loaded', load_ms, format?, model_type?}
       {type:'text', session, text, processed}
       {type:'done', session, text, processed}
       {type:'session-error', session, message}
       {type:'load-error', message}

Test mode: set DICTATION_TEST_MODE=1 to simulate all backends without dependencies.
"""
import base64
import json
import logging
import os
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Optional

import numpy as np

# Test mode: simulate all backends without MLX/whisper.cpp
TEST_MODE = os.environ.get("DICTATION_TEST_MODE") == "1"

# Configure logging to stderr only
logging.basicConfig(
    level=logging.DEBUG if TEST_MODE else logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    stream=sys.stderr,
)
log = logging.getLogger(__name__)


def detect_model_format(model_path: str) -> Optional[str]:
    """
    Auto-detect model format from path.

    Returns:
        'mlx' for MLX models (config.json + weights.safetensors)
        'gguf' for GGUF/GGML models (.gguf or .bin file)
        None for unknown
    """
    p = Path(model_path)

    if not p.exists():
        return None

    # Check for GGUF/GGML file (takes priority if both exist)
    if p.is_file() and p.suffix in (".gguf", ".bin"):
        return "gguf"
    if p.is_dir():
        gguf_files = list(p.glob("*.gguf"))
        if gguf_files:
            return "gguf"
        bin_files = list(p.glob("*.bin"))
        if bin_files:
            return "gguf"

    # Check for MLX model (config.json + any .safetensors file)
    if p.is_dir():
        config_path = p / "config.json"
        safetensors_files = list(p.glob("*.safetensors"))
        if config_path.exists() and safetensors_files:
            return "mlx"

    return None


def detect_mlx_model_type(model_path: str) -> str:
    """
    Detect MLX model sub-type from config.json.

    Returns:
        'gigaam' for GigaAM (zapformer/gigaam in config)
        'whisper' for Whisper MLX
        'unknown' for other
    """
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


class DictationServer:
    """Main server routing requests to appropriate backend."""

    def __init__(self):
        self.mlx_backend = None
        self.gguf_backend = None
        self.active_backend = None  # 'mlx' or 'gguf'
        self.shutdown_requested = False

    def _get_mlx_backend(self):
        """Lazy import and instantiate MLX backend."""
        if self.mlx_backend is None:
            from backends.mlx_backend import MLXBackend
            self.mlx_backend = MLXBackend()
        return self.mlx_backend

    def _get_gguf_backend(self):
        """Lazy import and instantiate GGUF backend."""
        if self.gguf_backend is None:
            from backends.gguf_backend import GGUFBackend
            self.gguf_backend = GGUFBackend()
        return self.gguf_backend

    def handle_load(self, msg: dict) -> dict:
        """Load model - auto-detect format and route to backend."""
        model_path = msg.get("model_path")
        if not model_path:
            return {"type": "load-error", "message": "missing model_path"}

        # Auto-detect format
        fmt = detect_model_format(model_path)
        if fmt is None:
            return {
                "type": "load-error",
                "message": f"Unable to detect model format at {model_path}. Expected MLX (config.json + any .safetensors weights file) or GGUF/GGML (.gguf or .bin file).",
            }

        log.info(f"Detected model format: {fmt}")

        # Extract load parameters
        future_context_ms = msg.get("future_context_ms", 320)
        precision = msg.get("precision", "float16")
        language = msg.get("language", "auto")  # Store for session start

        if fmt == "mlx":
            backend = self._get_mlx_backend()
            result = backend.load(model_path, future_context_ms=future_context_ms, precision=precision)
            if result.get("type") == "loaded":
                self.active_backend = "mlx"
                # Add format info to response
                result["format"] = "mlx"
                result["model_type"] = result.get("model_type") or detect_mlx_model_type(model_path)
            return result

        elif fmt == "gguf":
            backend = self._get_gguf_backend()
            result = backend.load(model_path)
            if result.get("type") == "loaded":
                self.active_backend = "gguf"
                result["format"] = "gguf"
                result["model_type"] = "whisper"
            return result

        return {"type": "load-error", "message": f"Unknown format: {fmt}"}

    def _get_active_backend(self):
        """Get the currently active backend."""
        if self.active_backend == "mlx":
            return self._get_mlx_backend()
        elif self.active_backend == "gguf":
            return self._get_gguf_backend()
        return None

    def handle_start(self, msg: dict) -> Optional[dict]:
        """Start transcription session."""
        session = msg.get("session")
        language = msg.get("language")
        if not session:
            return {"type": "session-error", "session": session or "", "message": "missing session"}
        if not language:
            return {"type": "session-error", "session": session, "message": "missing language"}

        backend = self._get_active_backend()
        if backend is None:
            return {"type": "session-error", "session": session, "message": "model not loaded"}

        return backend.start_session(session, language)

    def handle_audio(self, msg: dict) -> dict:
        """Process audio chunk."""
        session = msg.get("session")
        pcm16_base64 = msg.get("pcm16_base64")

        backend = self._get_active_backend()
        if backend is None:
            return {"type": "session-error", "session": session or "", "message": "model not loaded"}

        return backend.process_audio(session, pcm16_base64)

    def handle_finish(self, msg: dict) -> dict:
        """Finish session."""
        session = msg.get("session")

        backend = self._get_active_backend()
        if backend is None:
            return {"type": "session-error", "session": session or "", "message": "model not loaded"}

        # The MLX backend may send the words it has already recognised as a
        # `text` reply before its slower final decode completes, so a client
        # whose stop grace is about to expire can still put them into the input.
        return backend.finish_session(session, emit=self.emit_reply)

    def emit_reply(self, reply: dict) -> None:
        """Write one reply to stdout immediately (used for text sent before done)."""
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()

    def handle_cancel(self, msg: dict) -> dict:
        """Cancel session."""
        session = msg.get("session")

        backend = self._get_active_backend()
        if backend is None:
            return {"type": "session-error", "session": session or "", "message": "model not loaded"}

        return backend.cancel_session(session)

    def handle_shutdown(self) -> None:
        """Shutdown server and all backends."""
        log.info("Shutdown requested")
        self.shutdown_requested = True

        if self.mlx_backend:
            self.mlx_backend.shutdown()
        if self.gguf_backend:
            self.gguf_backend.shutdown()

        self.active_backend = None


def main():
    server = DictationServer()

    def signal_handler(signum, frame):
        log.info(f"Received signal {signum}")
        server.handle_shutdown()

    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)

    log.info("Universal Dictation Server started, waiting for JSONL on stdin")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        # Parse JSON
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as e:
            log.warning(f"Invalid JSON: {e}")
            continue

        # Strict validation: message must be a JSON object
        if not isinstance(msg, dict):
            log.warning(f"Message must be a JSON object, got {type(msg).__name__}")
            continue

        msg_type = msg.get("type")
        response = None

        try:
            if msg_type == "load":
                response = server.handle_load(msg)
            elif msg_type == "start":
                response = server.handle_start(msg)
            elif msg_type == "audio":
                response = server.handle_audio(msg)
            elif msg_type == "finish":
                response = server.handle_finish(msg)
            elif msg_type == "cancel":
                response = server.handle_cancel(msg)
            elif msg_type == "shutdown":
                server.handle_shutdown()
                break
            else:
                log.warning(f"Unknown message type: {msg_type}")
                backend = server._get_active_backend()
                if backend is None:
                    response = {"type": "load-error", "message": f"unknown message type: {msg_type}"}
                else:
                    session = msg.get("session", "")
                    response = {"type": "session-error", "session": session, "message": f"unknown message type: {msg_type}"}
        except Exception as e:
            log.error(f"Handler error for {msg_type}: {e}\n{traceback.format_exc()}")
            if msg_type == "load":
                response = {"type": "load-error", "message": str(e)}
            else:
                session = msg.get("session", "")
                response = {"type": "session-error", "session": session, "message": str(e)}

        # Send response if any (start returns None on success)
        if response is not None:
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()

        if server.shutdown_requested:
            break

    log.info("Server exiting")


if __name__ == "__main__":
    main()