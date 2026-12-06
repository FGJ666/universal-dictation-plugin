"""
Router tests for dictation_server.py - format auto-detection and backend routing.
These tests are deterministic and do not require MLX, model weights, or whisper.cpp.
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest


class TestFormatDetection:
    """Test model format auto-detection logic."""

    @pytest.fixture
    def temp_model_dir(self):
        """Create a temporary directory for mock model files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def test_detect_mlx_gigaam_by_config(self, temp_model_dir):
        """MLX GigaAM model detected by config.json with zapformer/gigaam."""
        config = {
            "model_type": "zapformer",
            "architectures": ["GigaAMRNNT"],
            "vocab_size": 128,
        }
        (temp_model_dir / "config.json").write_text(json.dumps(config))
        (temp_model_dir / "weights.safetensors").write_bytes(b"fake")
        (temp_model_dir / "tokenizer.model").write_bytes(b"fake")

        # Import and test detection
        from dictation_server import detect_model_format

        fmt = detect_model_format(str(temp_model_dir))
        assert fmt == "mlx"
        assert fmt == "mlx"

    def test_detect_mlx_whisper_by_config(self, temp_model_dir):
        """MLX Whisper model detected by Whisper config.json."""
        config = {
            "model_type": "whisper",
            "architectures": ["WhisperForConditionalGeneration"],
            "vocab_size": 51865,
        }
        (temp_model_dir / "config.json").write_text(json.dumps(config))
        (temp_model_dir / "weights.safetensors").write_bytes(b"fake")

        from dictation_server import detect_model_format

        fmt = detect_model_format(str(temp_model_dir))
        assert fmt == "mlx"

    def test_detect_gguf_by_extension(self, temp_model_dir):
        """GGUF model detected by .gguf file extension."""
        (temp_model_dir / "ggml-large-v3.gguf").write_bytes(b"fake gguf header")

        from dictation_server import detect_model_format

        fmt = detect_model_format(str(temp_model_dir))
        assert fmt == "gguf"

    def test_detect_gguf_priority_over_mlx(self, temp_model_dir):
        """If both .gguf and config.json exist, GGUF takes priority (explicit file)."""
        config = {"model_type": "whisper"}
        (temp_model_dir / "config.json").write_text(json.dumps(config))
        (temp_model_dir / "weights.safetensors").write_bytes(b"fake")
        (temp_model_dir / "model.gguf").write_bytes(b"fake gguf")

        from dictation_server import detect_model_format

        fmt = detect_model_format(str(temp_model_dir))
        assert fmt == "gguf"

    def test_detect_unknown_format(self, temp_model_dir):
        """Unknown format returns None."""
        (temp_model_dir / "random.txt").write_text("hello")

        from dictation_server import detect_model_format

        fmt = detect_model_format(str(temp_model_dir))
        assert fmt is None

    def test_detect_nonexistent_path(self):
        """Nonexistent path returns None."""
        from dictation_server import detect_model_format

        fmt = detect_model_format("/nonexistent/path")
        assert fmt is None


class TestMLXModelTypeDetection:
    """Test MLX model sub-type detection (GigaAM vs Whisper)."""

    @pytest.fixture
    def temp_model_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def test_detect_gigaam_mlx_type(self, temp_model_dir):
        """GigaAM MLX detected by zapformer/gigaam in config."""
        config = {"model_type": "zapformer", "architectures": ["GigaAMRNNT"]}
        (temp_model_dir / "config.json").write_text(json.dumps(config))
        (temp_model_dir / "weights.safetensors").write_bytes(b"fake")

        from dictation_server import detect_mlx_model_type

        model_type = detect_mlx_model_type(str(temp_model_dir))
        assert model_type == "gigaam"

    def test_detect_gigaam_mlx_type_variant(self, temp_model_dir):
        """GigaAM MLX detected by 'gigaam' in config."""
        config = {"model_type": "gigaam", "architectures": ["GigaAMRNNT"]}
        (temp_model_dir / "config.json").write_text(json.dumps(config))
        (temp_model_dir / "weights.safetensors").write_bytes(b"fake")

        from dictation_server import detect_mlx_model_type

        model_type = detect_mlx_model_type(str(temp_model_dir))
        assert model_type == "gigaam"

    def test_detect_whisper_mlx_type(self, temp_model_dir):
        """Whisper MLX detected by whisper model_type."""
        config = {"model_type": "whisper", "architectures": ["WhisperForConditionalGeneration"]}
        (temp_model_dir / "config.json").write_text(json.dumps(config))
        (temp_model_dir / "weights.safetensors").write_bytes(b"fake")

        from dictation_server import detect_mlx_model_type

        model_type = detect_mlx_model_type(str(temp_model_dir))
        assert model_type == "whisper"

    def test_detect_unknown_mlx_type(self, temp_model_dir):
        """Unknown MLX model type returns 'unknown'."""
        config = {"model_type": "bert", "architectures": ["BertModel"]}
        (temp_model_dir / "config.json").write_text(json.dumps(config))
        (temp_model_dir / "weights.safetensors").write_bytes(b"fake")

        from dictation_server import detect_mlx_model_type

        model_type = detect_mlx_model_type(str(temp_model_dir))
        assert model_type == "unknown"


class TestDictationServerProtocol:
    """Test the JSONL protocol of the dictation server (router)."""

    @pytest.fixture
    def server_process(self):
        """Start the server as a subprocess in test mode."""
        server_path = Path(__file__).parent.parent / "dictation_server.py"
        env = os.environ.copy()
        env["DICTATION_TEST_MODE"] = "1"
        proc = subprocess.Popen(
            [sys.executable, str(server_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        yield proc
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    @pytest.fixture
    def mlx_model_dir(self):
        """Create a temporary MLX model directory structure."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            config = {"model_type": "zapformer", "architectures": ["GigaAMRNNT"]}
            (tmpdir / "config.json").write_text(json.dumps(config))
            (tmpdir / "weights.safetensors").write_bytes(b"fake")
            (tmpdir / "tokenizer.model").write_bytes(b"fake")
            yield str(tmpdir)

    @pytest.fixture
    def gguf_model_file(self):
        """Create a temporary GGUF model file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_file = Path(tmpdir) / "model.gguf"
            model_file.write_bytes(b"GGUF" + b"\x00" * 100)
            yield str(model_file)

    def _send(self, proc, msg: dict):
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()

    def _recv(self, proc, timeout=2.0) -> dict:
        import select
        ready, _, _ = select.select([proc.stdout], [], [], timeout)
        if not ready:
            raise TimeoutError("No response from server within timeout")
        line = proc.stdout.readline()
        if not line:
            raise EOFError("Server closed stdout")
        return json.loads(line.strip())

    def test_load_mlx_model_returns_loaded_with_format(self, server_process, mlx_model_dir):
        """LOAD with MLX model path returns LOADED with format=mlx and model_type."""
        self._send(server_process, {"type": "load", "model_path": mlx_model_dir})
        response = self._recv(server_process)
        assert response["type"] == "loaded"
        assert "load_ms" in response
        assert response.get("format") == "mlx"
        assert response.get("model_type") in ("gigaam", "whisper")

    def test_load_gguf_model_returns_loaded_with_format(self, server_process, gguf_model_file):
        """LOAD with GGUF model path returns LOADED with format=gguf."""
        self._send(server_process, {"type": "load", "model_path": gguf_model_file})
        response = self._recv(server_process)
        assert response["type"] == "loaded"
        assert "load_ms" in response
        assert response.get("format") == "gguf"

    def test_load_unknown_format_returns_load_error(self, server_process):
        """LOAD with unknown format returns load-error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "random.txt").write_text("hello")
            self._send(server_process, {"type": "load", "model_path": tmpdir})
        response = self._recv(server_process)
        assert response["type"] == "load-error"
        assert "message" in response

    def test_load_missing_model_path_returns_load_error(self, server_process):
        """LOAD without model_path returns load-error."""
        self._send(server_process, {"type": "load"})
        response = self._recv(server_process)
        assert response["type"] == "load-error"

    def test_start_before_load_returns_session_error(self, server_process):
        """START before LOAD returns session-error."""
        self._send(server_process, {"type": "start", "session": "s1", "language": "ru"})
        response = self._recv(server_process)
        assert response["type"] == "session-error"

    def test_complete_flow_mlx(self, server_process, mlx_model_dir):
        """Complete flow with MLX backend: load -> start -> audio -> finish."""
        self._send(server_process, {"type": "load", "model_path": mlx_model_dir})
        resp = self._recv(server_process)
        assert resp["type"] == "loaded"
        assert resp.get("format") == "mlx"

        self._send(server_process, {"type": "start", "session": "s1", "language": "ru"})

        import base64
        silence = base64.b64encode(b"\x00" * 320).decode()
        self._send(server_process, {"type": "audio", "session": "s1", "pcm16_base64": silence})
        resp = self._recv(server_process)
        assert resp["type"] == "text"
        assert resp["session"] == "s1"

        self._send(server_process, {"type": "finish", "session": "s1"})
        resp = self._recv(server_process)
        assert resp["type"] == "done"
        assert resp["session"] == "s1"

    def test_complete_flow_gguf(self, server_process, gguf_model_file):
        """Complete flow with GGUF backend: load -> start -> audio -> finish."""
        self._send(server_process, {"type": "load", "model_path": gguf_model_file})
        resp = self._recv(server_process)
        assert resp["type"] == "loaded"
        assert resp.get("format") == "gguf"

        self._send(server_process, {"type": "start", "session": "s1", "language": "en"})

        import base64
        silence = base64.b64encode(b"\x00" * 320).decode()
        self._send(server_process, {"type": "audio", "session": "s1", "pcm16_base64": silence})
        resp = self._recv(server_process)
        assert resp["type"] == "text"
        assert resp["session"] == "s1"

        self._send(server_process, {"type": "finish", "session": "s1"})
        resp = self._recv(server_process)
        assert resp["type"] == "done"
        assert resp["session"] == "s1"

    def test_shutdown_message(self, server_process, mlx_model_dir):
        """SHUTDOWN terminates the server."""
        self._send(server_process, {"type": "load", "model_path": mlx_model_dir})
        self._recv(server_process)
        self._send(server_process, {"type": "shutdown"})
        try:
            server_process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pytest.fail("Server did not exit after shutdown")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])