"""
MLX backend tests for backends/mlx_backend.py - GigaAM and Whisper MLX.
These tests use mock mode (no MLX/gigaam-mlx/mlx-whisper required).
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestMLXBackend:
    """Test MLX backend with mocked model loading."""

    @pytest.fixture(autouse=True)
    def setup_test_mode(self):
        """Enable test mode for all tests."""
        os.environ["DICTATION_TEST_MODE"] = "1"
        os.environ["MLX_TEST_MODE"] = "1"
        yield
        os.environ.pop("DICTATION_TEST_MODE", None)
        os.environ.pop("MLX_TEST_MODE", None)

    def test_backend_import(self):
        """MLX backend can be imported."""
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        assert backend is not None

    def test_gigaam_model_type(self):
        """MLX backend identifies GigaAM model type."""
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "zapformer", "architectures": ["GigaAMRNNT"]}
            Path(tmpdir, "config.json").write_text(json.dumps(config))
            Path(tmpdir, "weights.safetensors").write_bytes(b"fake")
            Path(tmpdir, "tokenizer.model").write_bytes(b"fake")

            model_type = backend.detect_model_type(tmpdir)
            assert model_type == "gigaam"

    def test_whisper_model_type(self):
        """MLX backend identifies Whisper model type."""
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "whisper", "architectures": ["WhisperForConditionalGeneration"]}
            Path(tmpdir, "config.json").write_text(json.dumps(config))
            Path(tmpdir, "weights.safetensors").write_bytes(b"fake")

            model_type = backend.detect_model_type(tmpdir)
            assert model_type == "whisper"

    def test_load_gigaam_model(self):
        """Loading GigaAM model in test mode succeeds."""
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "zapformer", "architectures": ["GigaAMRNNT"]}
            Path(tmpdir, "config.json").write_text(json.dumps(config))
            Path(tmpdir, "weights.safetensors").write_bytes(b"fake")
            Path(tmpdir, "tokenizer.model").write_bytes(b"fake")

            result = backend.load(tmpdir, future_context_ms=320, precision="float16")
            assert result["type"] == "loaded"
            assert "load_ms" in result
            assert result.get("model_type") == "gigaam"

    def test_load_whisper_model(self):
        """Loading Whisper MLX model in test mode succeeds."""
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "whisper", "architectures": ["WhisperForConditionalGeneration"]}
            Path(tmpdir, "config.json").write_text(json.dumps(config))
            Path(tmpdir, "weights.safetensors").write_bytes(b"fake")

            result = backend.load(tmpdir, future_context_ms=320, precision="float16")
            assert result["type"] == "loaded"
            assert "load_ms" in result
            assert result.get("model_type") == "whisper"

    def test_load_invalid_precision(self):
        """Loading with invalid precision returns error."""
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "zapformer"}
            Path(tmpdir, "config.json").write_text(json.dumps(config))
            Path(tmpdir, "weights.safetensors").write_bytes(b"fake")

            result = backend.load(tmpdir, precision="invalid")
            assert result["type"] == "load-error"

    def test_load_invalid_future_context(self):
        """Loading with invalid future_context_ms returns error."""
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "zapformer"}
            Path(tmpdir, "config.json").write_text(json.dumps(config))
            Path(tmpdir, "weights.safetensors").write_bytes(b"fake")

            result = backend.load(tmpdir, future_context_ms=100)
            assert result["type"] == "load-error"

    def test_start_session(self):
        """Starting a session after load works."""
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "zapformer"}
            Path(tmpdir, "config.json").write_text(json.dumps(config))
            Path(tmpdir, "weights.safetensors").write_bytes(b"fake")
            Path(tmpdir, "tokenizer.model").write_bytes(b"fake")

            backend.load(tmpdir)
            result = backend.start_session("s1", "ru")
            assert result is None  # Success returns None

    def test_start_session_before_load(self):
        """Starting session before load returns error."""
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        result = backend.start_session("s1", "ru")
        assert result["type"] == "session-error"
        assert "not loaded" in result["message"].lower()

    def test_process_audio(self):
        """Processing audio returns text with processed count."""
        import base64
        import numpy as np
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "zapformer"}
            Path(tmpdir, "config.json").write_text(json.dumps(config))
            Path(tmpdir, "weights.safetensors").write_bytes(b"fake")
            Path(tmpdir, "tokenizer.model").write_bytes(b"fake")

            backend.load(tmpdir)
            backend.start_session("s1", "ru")

            # Send audio chunk (160 samples = 10ms at 16kHz)
            pcm16 = np.zeros(160, dtype=np.int16)
            pcm16_base64 = base64.b64encode(pcm16.tobytes()).decode()

            result = backend.process_audio("s1", pcm16_base64)
            assert result["type"] == "text"
            assert result["session"] == "s1"
            assert "text" in result
            assert "processed" in result
            assert isinstance(result["processed"], int)

    def test_process_audio_invalid_base64(self):
        """Invalid base64 returns session-error."""
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "zapformer"}
            Path(tmpdir, "config.json").write_text(json.dumps(config))
            Path(tmpdir, "weights.safetensors").write_bytes(b"fake")
            Path(tmpdir, "tokenizer.model").write_bytes(b"fake")

            backend.load(tmpdir)
            backend.start_session("s1", "ru")

            result = backend.process_audio("s1", "not valid base64!!!")
            assert result["type"] == "session-error"
            assert "base64" in result["message"].lower()

    def test_process_audio_odd_length(self):
        """Base64 decoding to odd byte length returns error."""
        import base64
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "zapformer"}
            Path(tmpdir, "config.json").write_text(json.dumps(config))
            Path(tmpdir, "weights.safetensors").write_bytes(b"fake")
            Path(tmpdir, "tokenizer.model").write_bytes(b"fake")

            backend.load(tmpdir)
            backend.start_session("s1", "ru")

            # 1 byte = odd length for PCM16
            odd_base64 = base64.b64encode(b"\x00").decode()
            result = backend.process_audio("s1", odd_base64)
            assert result["type"] == "session-error"
            assert "even" in result["message"].lower()

    def test_finish_session(self):
        """Finishing session returns done with final transcript."""
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "zapformer"}
            Path(tmpdir, "config.json").write_text(json.dumps(config))
            Path(tmpdir, "weights.safetensors").write_bytes(b"fake")
            Path(tmpdir, "tokenizer.model").write_bytes(b"fake")

            backend.load(tmpdir)
            backend.start_session("s1", "ru")

            result = backend.finish_session("s1")
            assert result["type"] == "done"
            assert result["session"] == "s1"
            assert "text" in result
            assert "processed" in result

    def test_cancel_session(self):
        """Cancelling session returns done with partial transcript."""
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "zapformer"}
            Path(tmpdir, "config.json").write_text(json.dumps(config))
            Path(tmpdir, "weights.safetensors").write_bytes(b"fake")
            Path(tmpdir, "tokenizer.model").write_bytes(b"fake")

            backend.load(tmpdir)
            backend.start_session("s1", "ru")

            result = backend.cancel_session("s1")
            assert result["type"] == "done"
            assert result["session"] == "s1"

    def test_one_active_session(self):
        """Only one session can be active at a time."""
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "zapformer"}
            Path(tmpdir, "config.json").write_text(json.dumps(config))
            Path(tmpdir, "weights.safetensors").write_bytes(b"fake")
            Path(tmpdir, "tokenizer.model").write_bytes(b"fake")

            backend.load(tmpdir)
            backend.start_session("s1", "ru")

            result = backend.start_session("s2", "ru")
            assert result["type"] == "session-error"
            assert "active" in result["message"].lower()

    def test_session_reuse_after_finish(self):
        """New session can start after previous finishes."""
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "zapformer"}
            Path(tmpdir, "config.json").write_text(json.dumps(config))
            Path(tmpdir, "weights.safetensors").write_bytes(b"fake")
            Path(tmpdir, "tokenizer.model").write_bytes(b"fake")

            backend.load(tmpdir)
            backend.start_session("s1", "ru")
            backend.finish_session("s1")

            result = backend.start_session("s2", "ru")
            assert result is None  # Success

    def test_cumulative_processed_count(self):
        """Processed count is cumulative across audio chunks."""
        import base64
        import numpy as np
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "zapformer"}
            Path(tmpdir, "config.json").write_text(json.dumps(config))
            Path(tmpdir, "weights.safetensors").write_bytes(b"fake")
            Path(tmpdir, "tokenizer.model").write_bytes(b"fake")

            backend.load(tmpdir)
            backend.start_session("s1", "ru")

            # First chunk: 160 samples
            chunk1 = base64.b64encode(np.zeros(160, dtype=np.int16).tobytes()).decode()
            result1 = backend.process_audio("s1", chunk1)
            assert result1["processed"] == 160

            # Second chunk: 160 samples
            chunk2 = base64.b64encode(np.zeros(160, dtype=np.int16).tobytes()).decode()
            result2 = backend.process_audio("s1", chunk2)
            assert result2["processed"] == 320  # Cumulative

            # Third chunk: 320 samples
            chunk3 = base64.b64encode(np.zeros(320, dtype=np.int16).tobytes()).decode()
            result3 = backend.process_audio("s1", chunk3)
            assert result3["processed"] == 640

            # Finish returns final cumulative
            result_done = backend.finish_session("s1")
            assert result_done["processed"] == 640

    def test_processed_resets_on_new_session(self):
        """Processed count resets for new session."""
        import base64
        import numpy as np
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "zapformer"}
            Path(tmpdir, "config.json").write_text(json.dumps(config))
            Path(tmpdir, "weights.safetensors").write_bytes(b"fake")
            Path(tmpdir, "tokenizer.model").write_bytes(b"fake")

            backend.load(tmpdir)
            backend.start_session("s1", "ru")
            chunk = base64.b64encode(np.zeros(160, dtype=np.int16).tobytes()).decode()
            backend.process_audio("s1", chunk)
            backend.finish_session("s1")

            # New session starts from 0
            backend.start_session("s2", "ru")
            result = backend.process_audio("s2", chunk)
            assert result["processed"] == 160  # Not cumulative with s1

    def test_shutdown(self):
        """Shutdown cleans up resources."""
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "zapformer"}
            Path(tmpdir, "config.json").write_text(json.dumps(config))
            Path(tmpdir, "weights.safetensors").write_bytes(b"fake")
            Path(tmpdir, "tokenizer.model").write_bytes(b"fake")

            backend.load(tmpdir)
            backend.start_session("s1", "ru")
            backend.shutdown()

            # After shutdown, model should be unloaded
            assert backend.model is None
            assert backend.tokenizer is None

    def test_supported_languages_gigaam(self):
        """GigaAM supports ru and en."""
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "zapformer"}
            Path(tmpdir, "config.json").write_text(json.dumps(config))
            Path(tmpdir, "weights.safetensors").write_bytes(b"fake")
            Path(tmpdir, "tokenizer.model").write_bytes(b"fake")

            backend.load(tmpdir)
            langs = backend.get_supported_languages()
            assert "ru" in langs
            assert "en" in langs

    def test_supported_languages_whisper(self):
        """Whisper MLX supports 21+ languages."""
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "whisper"}
            Path(tmpdir, "config.json").write_text(json.dumps(config))
            Path(tmpdir, "weights.safetensors").write_bytes(b"fake")

            backend.load(tmpdir)
            langs = backend.get_supported_languages()
            # Whisper supports many languages
            assert "en" in langs
            assert "ru" in langs
            assert "de" in langs
            assert "fr" in langs
            assert "es" in langs
            assert "it" in langs
            assert "pt" in langs
            assert "nl" in langs
            assert "pl" in langs
            assert "uk" in langs
            assert len(langs) >= 21


if __name__ == "__main__":
    pytest.main([__file__, "-v"])