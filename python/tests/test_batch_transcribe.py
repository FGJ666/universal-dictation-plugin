"""
Batch transcribe protocol tests for the 'transcribe' JSONL message type.

Covers the router branch in dictation_server.py and the batch methods in
backends/mlx_backend.py (GigaAM + Whisper MLX) and backends/gguf_backend.py.
No MLX, mlx-whisper, pywhispercpp or gigaam-mlx required: test mode plus
monkeypatched fakes are used, following the existing test style.
"""
import base64
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pytest

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


def _pcm_b64(samples: int, value: int = 0) -> str:
    """Base64 of `samples` Int16LE mono samples at 16 kHz."""
    return base64.b64encode(np.full(samples, value, dtype=np.int16).tobytes()).decode()


@pytest.fixture(autouse=True)
def setup_test_mode():
    """Enable test mode for all tests (backends read the flag at import)."""
    os.environ["DICTATION_TEST_MODE"] = "1"
    os.environ["MLX_TEST_MODE"] = "1"
    os.environ["GGUF_TEST_MODE"] = "1"
    yield
    os.environ.pop("DICTATION_TEST_MODE", None)
    os.environ.pop("MLX_TEST_MODE", None)
    os.environ.pop("GGUF_TEST_MODE", None)


class TestBatchRouterProtocol:
    """Router-level batch transcribe protocol over a real subprocess."""

    @pytest.fixture
    def server_process(self):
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
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            config = {"model_type": "zapformer", "architectures": ["GigaAMRNNT"]}
            (tmpdir / "config.json").write_text(json.dumps(config))
            (tmpdir / "weights.safetensors").write_bytes(b"fake")
            (tmpdir / "tokenizer.model").write_bytes(b"fake")
            yield str(tmpdir)

    @pytest.fixture
    def gguf_model_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_file = Path(tmpdir) / "model.gguf"
            model_file.write_bytes(b"GGUF" + b"\x00" * 100)
            yield str(model_file)

    def _send(self, proc, msg: dict):
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()

    def _recv(self, proc, timeout=5.0) -> dict:
        import select
        ready, _, _ = select.select([proc.stdout], [], [], timeout)
        if not ready:
            raise TimeoutError("No response from server within timeout")
        line = proc.stdout.readline()
        if not line:
            raise EOFError("Server closed stdout")
        return json.loads(line.strip())

    def test_transcribe_before_load_returns_error_with_id(self, server_process):
        """TRANSSCRIBE without a loaded model returns transcribe-error 'model not loaded'."""
        self._send(server_process, {"type": "transcribe", "id": "r1", "pcm_b64": _pcm_b64(1600), "language": "ru"})
        response = self._recv(server_process)
        assert response["type"] == "transcribe-error"
        assert response["id"] == "r1"
        assert response["message"] == "model not loaded"

    def test_transcribe_success_gigaam(self, server_process, mlx_model_dir):
        """LOAD (MLX GigaAM) then TRANSSCRIBE returns transcribed with the same id."""
        self._send(server_process, {"type": "load", "model_path": mlx_model_dir})
        loaded = self._recv(server_process)
        assert loaded["type"] == "loaded"

        self._send(server_process, {"type": "transcribe", "id": "abc-123", "pcm_b64": _pcm_b64(16000), "language": "ru"})
        response = self._recv(server_process)
        assert response["type"] == "transcribed"
        assert response["id"] == "abc-123"
        assert isinstance(response["text"], str)
        assert response["text"]  # test mode always yields some text

    def test_transcribe_success_gguf(self, server_process, gguf_model_file):
        """LOAD (GGUF) then TRANSSCRIBE returns transcribed with the same id."""
        self._send(server_process, {"type": "load", "model_path": gguf_model_file})
        loaded = self._recv(server_process)
        assert loaded["type"] == "loaded"

        self._send(server_process, {"type": "transcribe", "id": "g1", "pcm_b64": _pcm_b64(1600), "language": "en"})
        response = self._recv(server_process)
        assert response["type"] == "transcribed"
        assert response["id"] == "g1"
        assert isinstance(response["text"], str)

    def test_transcribe_auto_language_accepted(self, server_process, mlx_model_dir):
        """language ''/auto/multi are accepted (normalized to autodetect by backends)."""
        self._send(server_process, {"type": "load", "model_path": mlx_model_dir})
        self._recv(server_process)
        for lang in ("", "auto", "multi"):
            self._send(server_process, {"type": "transcribe", "id": f"l-{lang}", "pcm_b64": _pcm_b64(1600), "language": lang})
            response = self._recv(server_process)
            assert response["type"] == "transcribed", f"language {lang!r} failed: {response}"
            assert response["id"] == f"l-{lang}"

    def test_transcribe_missing_language_field_accepted(self, server_process, mlx_model_dir):
        """Omitted language defaults to autodetect."""
        self._send(server_process, {"type": "load", "model_path": mlx_model_dir})
        self._recv(server_process)
        self._send(server_process, {"type": "transcribe", "id": "nolang", "pcm_b64": _pcm_b64(1600)})
        response = self._recv(server_process)
        assert response["type"] == "transcribed"
        assert response["id"] == "nolang"

    def test_transcribe_missing_pcm_b64(self, server_process, mlx_model_dir):
        """TRANSSCRIBE without pcm_b64 returns transcribe-error."""
        self._send(server_process, {"type": "load", "model_path": mlx_model_dir})
        self._recv(server_process)
        self._send(server_process, {"type": "transcribe", "id": "m1", "language": "ru"})
        response = self._recv(server_process)
        assert response["type"] == "transcribe-error"
        assert response["id"] == "m1"
        assert "pcm_b64" in response["message"]

    def test_transcribe_invalid_base64(self, server_process, mlx_model_dir):
        """Invalid base64 returns transcribe-error, never a hang."""
        self._send(server_process, {"type": "load", "model_path": mlx_model_dir})
        self._recv(server_process)
        self._send(server_process, {"type": "transcribe", "id": "b1", "pcm_b64": "not valid base64!!!"})
        response = self._recv(server_process)
        assert response["type"] == "transcribe-error"
        assert response["id"] == "b1"
        assert "base64" in response["message"].lower()

    def test_transcribe_odd_length(self, server_process, mlx_model_dir):
        """Odd byte length (not a whole 16-bit sample) returns transcribe-error."""
        self._send(server_process, {"type": "load", "model_path": mlx_model_dir})
        self._recv(server_process)
        odd = base64.b64encode(b"\x00").decode()
        self._send(server_process, {"type": "transcribe", "id": "o1", "pcm_b64": odd})
        response = self._recv(server_process)
        assert response["type"] == "transcribe-error"
        assert response["id"] == "o1"
        assert "even" in response["message"].lower()

    def test_transcribe_too_long_rejected(self, server_process, mlx_model_dir):
        """Audio over 10 minutes (19,200,000 bytes) is rejected with transcribe-error."""
        self._send(server_process, {"type": "load", "model_path": mlx_model_dir})
        self._recv(server_process)
        # 19,200,002 bytes = 10 minutes + 1 sample
        too_long = base64.b64encode(b"\x00" * 19_200_002).decode()
        self._send(server_process, {"type": "transcribe", "id": "big1", "pcm_b64": too_long})
        response = self._recv(server_process)
        assert response["type"] == "transcribe-error"
        assert response["id"] == "big1"
        assert "too long" in response["message"].lower()

    def test_transcribe_exactly_limit_accepted(self, server_process, mlx_model_dir):
        """Exactly 19,200,000 bytes (10:00.000) is at the limit and accepted."""
        self._send(server_process, {"type": "load", "model_path": mlx_model_dir})
        self._recv(server_process)
        at_limit = base64.b64encode(b"\x00" * 19_200_000).decode()
        self._send(server_process, {"type": "transcribe", "id": "limit1", "pcm_b64": at_limit, "language": "ru"})
        response = self._recv(server_process)
        assert response["type"] == "transcribed"
        assert response["id"] == "limit1"

    def test_transcribe_ids_correlate_in_order(self, server_process, mlx_model_dir):
        """Several requests each get exactly one reply with their own id."""
        self._send(server_process, {"type": "load", "model_path": mlx_model_dir})
        self._recv(server_process)
        ids = ["id-1", "id-2", "id-3"]
        for req_id in ids:
            self._send(server_process, {"type": "transcribe", "id": req_id, "pcm_b64": _pcm_b64(1600)})
        replies = [self._recv(server_process) for _ in ids]
        assert [r["id"] for r in replies] == ids
        assert all(r["type"] == "transcribed" for r in replies)

    def test_streaming_session_still_works_after_batch(self, server_process, mlx_model_dir):
        """Batch transcribe does not disturb the streaming session machinery."""
        self._send(server_process, {"type": "load", "model_path": mlx_model_dir})
        self._recv(server_process)
        self._send(server_process, {"type": "transcribe", "id": "b", "pcm_b64": _pcm_b64(1600)})
        assert self._recv(server_process)["type"] == "transcribed"

        self._send(server_process, {"type": "start", "session": "s1", "language": "ru"})
        self._send(server_process, {"type": "audio", "session": "s1", "pcm16_base64": _pcm_b64(320)})
        resp = self._recv(server_process)
        assert resp["type"] == "text"
        assert resp["session"] == "s1"


class TestMLXBatchBackend:
    """Batch method on MLXBackend (GigaAM and Whisper MLX)."""

    def _load_gigaam(self, backend):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "zapformer", "architectures": ["GigaAMRNNT"]}
            Path(tmpdir, "config.json").write_text(json.dumps(config))
            Path(tmpdir, "weights.safetensors").write_bytes(b"fake")
            Path(tmpdir, "tokenizer.model").write_bytes(b"fake")
            result = backend.load(tmpdir)
            assert result["type"] == "loaded"

    def test_batch_before_load_returns_error(self):
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        result = backend.transcribe_batch(np.zeros(1600, dtype=np.float32), "ru")
        assert result["type"] == "transcribe-error"
        assert result["message"] == "model not loaded"

    def test_batch_gigaam_test_mode(self):
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        self._load_gigaam(backend)
        result = backend.transcribe_batch(np.zeros(16000, dtype=np.float32), "ru")
        assert result["type"] == "transcribed"
        assert isinstance(result["text"], str)
        assert result["text"]

    def test_batch_whisper_test_mode(self):
        from backends.mlx_backend import MLXBackend

        backend = MLXBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "whisper", "architectures": ["WhisperForConditionalGeneration"]}
            Path(tmpdir, "config.json").write_text(json.dumps(config))
            Path(tmpdir, "weights.safetensors").write_bytes(b"fake")
            assert backend.load(tmpdir)["type"] == "loaded"

        result = backend.transcribe_batch(np.zeros(16000, dtype=np.float32), "en")
        assert result["type"] == "transcribed"
        assert result["text"]

    def test_batch_gigaam_feeds_100ms_chunks(self, monkeypatch):
        """Non-test-mode GigaAM path feeds the stream in ~100 ms (1600-sample) chunks."""
        import backends.mlx_backend as mlx_module

        recorded = []

        class FakeStream:
            def transcribe_partial(self, audio):
                recorded.append(len(audio))
                return ""

            def flush(self):
                return "final text"

        class FakeModel:
            def create_stream(self, tokenizer, future_context_ms=320):
                return FakeStream()

        monkeypatch.setattr(mlx_module, "TEST_MODE", False)
        backend = mlx_module.MLXBackend()
        backend.model = FakeModel()
        backend.tokenizer = object()
        backend.model_type = "gigaam"
        backend.model_path = "/tmp/fake"
        backend.future_context_ms = 320

        # 5 seconds = 80000 samples -> 50 chunks of 1600
        result = backend.transcribe_batch(np.zeros(80000, dtype=np.float32), "ru")
        assert result["type"] == "transcribed"
        assert result["text"] == "final text"
        assert len(recorded) == 50
        assert all(n == 1600 for n in recorded)

    def test_batch_whisper_normalizes_language(self, monkeypatch):
        """Whisper batch normalizes ''/auto/multi to omitted language and zh-TW to zh."""
        import backends.mlx_backend as mlx_module

        calls = []

        def fake_transcribe(audio, *, path_or_hf_repo, **kwargs):
            calls.append(kwargs)
            return {"text": "hello world", "language": "en"}

        fake = types.ModuleType("mlx_whisper")
        fake.transcribe = fake_transcribe
        monkeypatch.setitem(sys.modules, "mlx_whisper", fake)
        monkeypatch.setattr(mlx_module, "TEST_MODE", False)

        backend = mlx_module.MLXBackend()
        backend.model = object()
        backend.model_type = "whisper"
        backend.model_path = "/tmp/fake"

        # auto-detect codes: language must not be forwarded
        for lang in ("", "auto", "multi"):
            calls.clear()
            result = backend.transcribe_batch(np.zeros(1600, dtype=np.float32), lang)
            assert result["type"] == "transcribed"
            assert "language" not in calls[-1]

        # region code reduces to base
        calls.clear()
        backend.transcribe_batch(np.zeros(1600, dtype=np.float32), "zh-TW")
        assert calls[-1]["language"] == "zh"

        # plain code passes through
        calls.clear()
        backend.transcribe_batch(np.zeros(1600, dtype=np.float32), "ru")
        assert calls[-1]["language"] == "ru"

    def test_batch_whisper_cleans_markers(self, monkeypatch):
        """Whisper batch output passes through transcript_cleanup."""
        import backends.mlx_backend as mlx_module

        def fake_transcribe(audio, *, path_or_hf_repo, **kwargs):
            return {"text": "[BLANK_AUDIO] real speech [silence]", "language": "en"}

        fake = types.ModuleType("mlx_whisper")
        fake.transcribe = fake_transcribe
        monkeypatch.setitem(sys.modules, "mlx_whisper", fake)
        monkeypatch.setattr(mlx_module, "TEST_MODE", False)

        backend = mlx_module.MLXBackend()
        backend.model = object()
        backend.model_type = "whisper"
        backend.model_path = "/tmp/fake"

        result = backend.transcribe_batch(np.zeros(1600, dtype=np.float32), "en")
        assert result["type"] == "transcribed"
        assert result["text"] == "real speech"

    def test_batch_backend_error_becomes_transcribe_error(self, monkeypatch):
        """An exception inside the backend surfaces as transcribe-error, not a crash."""
        import backends.mlx_backend as mlx_module

        class BoomStream:
            def transcribe_partial(self, audio):
                raise RuntimeError("boom")

            def flush(self):
                return ""

        class BoomModel:
            def create_stream(self, tokenizer, future_context_ms=320):
                return BoomStream()

        monkeypatch.setattr(mlx_module, "TEST_MODE", False)
        backend = mlx_module.MLXBackend()
        backend.model = BoomModel()
        backend.tokenizer = object()
        backend.model_type = "gigaam"

        result = backend.transcribe_batch(np.zeros(1600, dtype=np.float32), "ru")
        assert result["type"] == "transcribe-error"
        assert "boom" in result["message"]


class TestGGUFBatchBackend:
    """Batch method on GGUFBackend (whisper.cpp)."""

    def _load(self, backend):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.gguf"
            model_path.write_bytes(b"GGUF" + b"\x00" * 100)
            result = backend.load(str(model_path))
            assert result["type"] == "loaded"

    def test_batch_before_load_returns_error(self):
        from backends.gguf_backend import GGUFBackend

        backend = GGUFBackend()
        result = backend.transcribe_batch(np.zeros(1600, dtype=np.float32), "en")
        assert result["type"] == "transcribe-error"
        assert result["message"] == "model not loaded"

    def test_batch_test_mode(self):
        from backends.gguf_backend import GGUFBackend

        backend = GGUFBackend()
        self._load(backend)
        result = backend.transcribe_batch(np.zeros(16000, dtype=np.float32), "en")
        assert result["type"] == "transcribed"
        assert isinstance(result["text"], str)
        assert result["text"]

    def test_normalize_gguf_language(self):
        from backends.gguf_backend import normalize_gguf_language

        # auto-detect codes map to "" (whisper.cpp auto-detect)
        for code in (None, "", "auto", "multi", "MULTI", "  multi  "):
            assert normalize_gguf_language(code) == ""
        # plain codes pass through
        assert normalize_gguf_language("en") == "en"
        assert normalize_gguf_language("ru") == "ru"
        # region codes reduce to base
        assert normalize_gguf_language("zh-TW") == "zh"
        assert normalize_gguf_language("pt_BR") == "pt"

    def test_batch_forwards_normalized_language(self, monkeypatch):
        """Non-test-mode GGUF path forwards the normalized language string."""
        import backends.gguf_backend as gguf_module

        recorded = []

        class FakeSegment:
            def __init__(self, text):
                self.text = text

        class FakeModel:
            def transcribe(self, audio, language=""):
                recorded.append({"len": len(audio), "language": language})
                return [FakeSegment(" some text "), FakeSegment("[BLANK_AUDIO]")]

        monkeypatch.setattr(gguf_module, "TEST_MODE", False)
        backend = gguf_module.GGUFBackend()
        backend.model = FakeModel()

        result = backend.transcribe_batch(np.zeros(16000, dtype=np.float32), "zh-TW")
        assert result["type"] == "transcribed"
        assert recorded[-1]["language"] == "zh"
        assert recorded[-1]["len"] == 16000
        # markers cleaned from joined segment text
        assert result["text"] == "some text"

        # auto-detect codes become ""
        backend.transcribe_batch(np.zeros(1600, dtype=np.float32), "multi")
        assert recorded[-1]["language"] == ""

    def test_batch_backend_error_becomes_transcribe_error(self, monkeypatch):
        import backends.gguf_backend as gguf_module

        class BoomModel:
            def transcribe(self, audio, language=""):
                raise RuntimeError("gguf boom")

        monkeypatch.setattr(gguf_module, "TEST_MODE", False)
        backend = gguf_module.GGUFBackend()
        backend.model = BoomModel()

        result = backend.transcribe_batch(np.zeros(1600, dtype=np.float32), "en")
        assert result["type"] == "transcribe-error"
        assert "gguf boom" in result["message"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])