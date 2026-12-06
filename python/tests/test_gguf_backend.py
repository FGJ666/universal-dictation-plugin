"""
GGUF backend tests for backends/gguf_backend.py - Whisper via pywhispercpp.
These tests use mock mode (no whisper.cpp/pywhispercpp required).
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestGGUFBackend:
    """Test GGUF backend with mocked model loading."""

    @pytest.fixture(autouse=True)
    def setup_test_mode(self):
        """Enable test mode for all tests."""
        os.environ["DICTATION_TEST_MODE"] = "1"
        os.environ["GGUF_TEST_MODE"] = "1"
        yield
        os.environ.pop("DICTATION_TEST_MODE", None)
        os.environ.pop("GGUF_TEST_MODE", None)

    def test_backend_import(self):
        """GGUF backend can be imported."""
        from backends.gguf_backend import GGUFBackend

        backend = GGUFBackend()
        assert backend is not None

    def test_load_gguf_model(self):
        """Loading GGUF model in test mode succeeds."""
        from backends.gguf_backend import GGUFBackend

        backend = GGUFBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a mock .gguf file
            model_path = Path(tmpdir) / "model.gguf"
            model_path.write_bytes(b"GGUF" + b"\x00" * 100)  # Mock GGUF header

            result = backend.load(str(model_path))
            assert result["type"] == "loaded"
            assert "load_ms" in result
            assert result.get("model_type") == "whisper"

    def test_load_missing_file(self):
        """Loading nonexistent GGUF file returns error."""
        from backends.gguf_backend import GGUFBackend

        backend = GGUFBackend()
        result = backend.load("/nonexistent/model.gguf")
        assert result["type"] == "load-error"
        assert "message" in result

    def test_load_directory_with_gguf(self):
        """Loading directory containing .gguf file works."""
        from backends.gguf_backend import GGUFBackend

        backend = GGUFBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "ggml-large-v3.gguf"
            model_path.write_bytes(b"GGUF" + b"\x00" * 100)

            result = backend.load(tmpdir)
            assert result["type"] == "loaded"

    def test_load_directory_without_gguf(self):
        """Loading directory without .gguf returns error."""
        from backends.gguf_backend import GGUFBackend

        backend = GGUFBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "config.json").write_text("{}")

            result = backend.load(tmpdir)
            assert result["type"] == "load-error"

    def test_start_session(self):
        """Starting a session after load works."""
        from backends.gguf_backend import GGUFBackend

        backend = GGUFBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.gguf"
            model_path.write_bytes(b"GGUF" + b"\x00" * 100)

            backend.load(str(model_path))
            result = backend.start_session("s1", "en")
            assert result is None  # Success returns None

    def test_start_session_before_load(self):
        """Starting session before load returns error."""
        from backends.gguf_backend import GGUFBackend

        backend = GGUFBackend()
        result = backend.start_session("s1", "en")
        assert result["type"] == "session-error"
        assert "not loaded" in result["message"].lower()

    def test_process_audio(self):
        """Processing audio returns text with processed count."""
        import base64
        import numpy as np
        from backends.gguf_backend import GGUFBackend

        backend = GGUFBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.gguf"
            model_path.write_bytes(b"GGUF" + b"\x00" * 100)

            backend.load(str(model_path))
            backend.start_session("s1", "en")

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
        from backends.gguf_backend import GGUFBackend

        backend = GGUFBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.gguf"
            model_path.write_bytes(b"GGUF" + b"\x00" * 100)

            backend.load(str(model_path))
            backend.start_session("s1", "en")

            result = backend.process_audio("s1", "not valid base64!!!")
            assert result["type"] == "session-error"
            assert "base64" in result["message"].lower()

    def test_process_audio_odd_length(self):
        """Base64 decoding to odd byte length returns error."""
        import base64
        from backends.gguf_backend import GGUFBackend

        backend = GGUFBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.gguf"
            model_path.write_bytes(b"GGUF" + b"\x00" * 100)

            backend.load(str(model_path))
            backend.start_session("s1", "en")

            odd_base64 = base64.b64encode(b"\x00").decode()
            result = backend.process_audio("s1", odd_base64)
            assert result["type"] == "session-error"
            assert "even" in result["message"].lower()

    def test_finish_session(self):
        """Finishing session returns done with final transcript."""
        from backends.gguf_backend import GGUFBackend

        backend = GGUFBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.gguf"
            model_path.write_bytes(b"GGUF" + b"\x00" * 100)

            backend.load(str(model_path))
            backend.start_session("s1", "en")

            result = backend.finish_session("s1")
            assert result["type"] == "done"
            assert result["session"] == "s1"
            assert "text" in result
            assert "processed" in result

    def test_cancel_session(self):
        """Cancelling session returns done with partial transcript."""
        from backends.gguf_backend import GGUFBackend

        backend = GGUFBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.gguf"
            model_path.write_bytes(b"GGUF" + b"\x00" * 100)

            backend.load(str(model_path))
            backend.start_session("s1", "en")

            result = backend.cancel_session("s1")
            assert result["type"] == "done"
            assert result["session"] == "s1"

    def test_one_active_session(self):
        """Only one session can be active at a time."""
        from backends.gguf_backend import GGUFBackend

        backend = GGUFBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.gguf"
            model_path.write_bytes(b"GGUF" + b"\x00" * 100)

            backend.load(str(model_path))
            backend.start_session("s1", "en")

            result = backend.start_session("s2", "en")
            assert result["type"] == "session-error"
            assert "active" in result["message"].lower()

    def test_session_reuse_after_finish(self):
        """New session can start after previous finishes."""
        from backends.gguf_backend import GGUFBackend

        backend = GGUFBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.gguf"
            model_path.write_bytes(b"GGUF" + b"\x00" * 100)

            backend.load(str(model_path))
            backend.start_session("s1", "en")
            backend.finish_session("s1")

            result = backend.start_session("s2", "en")
            assert result is None

    def test_cumulative_processed_count(self):
        """Processed count is cumulative across audio chunks."""
        import base64
        import numpy as np
        from backends.gguf_backend import GGUFBackend

        backend = GGUFBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.gguf"
            model_path.write_bytes(b"GGUF" + b"\x00" * 100)

            backend.load(str(model_path))
            backend.start_session("s1", "en")

            chunk1 = base64.b64encode(np.zeros(160, dtype=np.int16).tobytes()).decode()
            result1 = backend.process_audio("s1", chunk1)
            assert result1["processed"] == 160

            chunk2 = base64.b64encode(np.zeros(160, dtype=np.int16).tobytes()).decode()
            result2 = backend.process_audio("s1", chunk2)
            assert result2["processed"] == 320

            chunk3 = base64.b64encode(np.zeros(320, dtype=np.int16).tobytes()).decode()
            result3 = backend.process_audio("s1", chunk3)
            assert result3["processed"] == 640

            result_done = backend.finish_session("s1")
            assert result_done["processed"] == 640

    def test_processed_resets_on_new_session(self):
        """Processed count resets for new session."""
        import base64
        import numpy as np
        from backends.gguf_backend import GGUFBackend

        backend = GGUFBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.gguf"
            model_path.write_bytes(b"GGUF" + b"\x00" * 100)

            backend.load(str(model_path))
            backend.start_session("s1", "en")
            chunk = base64.b64encode(np.zeros(160, dtype=np.int16).tobytes()).decode()
            backend.process_audio("s1", chunk)
            backend.finish_session("s1")

            backend.start_session("s2", "en")
            result = backend.process_audio("s2", chunk)
            assert result["processed"] == 160

    def test_shutdown(self):
        """Shutdown cleans up resources."""
        from backends.gguf_backend import GGUFBackend

        backend = GGUFBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.gguf"
            model_path.write_bytes(b"GGUF" + b"\x00" * 100)

            backend.load(str(model_path))
            backend.start_session("s1", "en")
            backend.shutdown()

            assert backend.model is None

    def test_supported_languages(self):
        """Whisper GGUF supports 21+ languages."""
        from backends.gguf_backend import GGUFBackend

        backend = GGUFBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.gguf"
            model_path.write_bytes(b"GGUF" + b"\x00" * 100)

            backend.load(str(model_path))
            langs = backend.get_supported_languages()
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