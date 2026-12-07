"""Regression tests for the Whisper MLX streaming path.

The bug: the plugin/host auto-detect language code "multi" (and region codes such
as "zh-TW") was passed verbatim to ``mlx_whisper.transcribe``. mlx-whisper only
accepts its own language table (or ``None`` for auto-detect), so it raised
``ValueError("Unsupported language: multi")``. ``WhisperStream._transcribe_buffer``
swallowed that error and returned ``""`` for every partial and for the final
flush, so a Whisper MLX model never delivered any transcript text (GigaAM ignores
the language code, which is why it was unaffected).

These tests use a fake ``mlx_whisper`` module that reproduces mlx-whisper's own
language validation, so no model weights or MLX install are required.

NOTE: ``backends.mlx_backend`` reads its test-mode flag at import time, so it is
imported lazily inside each test (after the env is set) to keep the sibling test
modules running in test mode.
"""
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

# Languages the fake mlx-whisper accepts (mirrors mlx_whisper.tokenizer.LANGUAGES).
SUPPORTED = {"en", "ru", "de", "zh", "fr", "es"}
WORDS = "the transformer attention mechanism explains queries keys and values".split()
_FAKE_CALLS: list = []


def _fake_transcribe(audio, *, path_or_hf_repo, **kwargs):
    """Stand-in for mlx_whisper.transcribe: same language validation, growing text."""
    _FAKE_CALLS.append(kwargs)
    language = kwargs.get("language")
    if language is not None and language not in SUPPORTED:
        raise ValueError(f"Unsupported language: {language}")
    words = max(1, min(len(WORDS), len(audio) // 16000))
    return {"text": " ".join(WORDS[:words])}


@pytest.fixture
def fake_mlx_whisper(monkeypatch):
    module = types.ModuleType("mlx_whisper")
    setattr(module, "transcribe", _fake_transcribe)
    tokenizer = types.ModuleType("mlx_whisper.tokenizer")
    setattr(tokenizer, "LANGUAGES", SUPPORTED)
    setattr(module, "tokenizer", tokenizer)
    _FAKE_CALLS.clear()
    monkeypatch.setitem(sys.modules, "mlx_whisper", module)
    monkeypatch.setitem(sys.modules, "mlx_whisper.tokenizer", tokenizer)
    return module


class TestNormalizeWhisperLanguage:
    @pytest.mark.parametrize("code", [None, "", "auto", "multi", "MULTI", "  multi  "])
    def test_auto_detect_codes_become_none(self, code):
        from backends.mlx_backend import normalize_whisper_language

        assert normalize_whisper_language(code) is None

    @pytest.mark.parametrize("code", ["en", "ru", "de", "zh"])
    def test_plain_codes_pass_through(self, code):
        from backends.mlx_backend import normalize_whisper_language

        assert normalize_whisper_language(code) == code

    @pytest.mark.parametrize(
        "code,expected",
        [("en-US", "en"), ("zh-TW", "zh"), ("zh-HK", "zh"), ("de-CH", "de"), ("pt_BR", "pt")],
    )
    def test_region_codes_use_base_language(self, code, expected):
        from backends.mlx_backend import normalize_whisper_language

        assert normalize_whisper_language(code) == expected


class TestWhisperStreamLanguageRegression:
    def test_multi_delivers_incremental_and_final_text(self, fake_mlx_whisper):
        from backends.mlx_backend import WhisperStream

        stream = WhisperStream(model=object(), language="multi", model_path="/tmp/none")
        # 5 s of audio triggers the first partial transcribe.
        partial = stream.transcribe_partial(np.zeros(80000, dtype=np.float32))
        assert partial == "the transformer attention mechanism explains"
        # 1 more second does not reach the 5 s interval -> no partial yet.
        assert stream.transcribe_partial(np.zeros(16000, dtype=np.float32)) == ""
        # Finishing flushes the remaining audio and returns the new delta.
        assert stream.flush() == "queries"

    def test_multi_is_not_forwarded_to_mlx_whisper(self, fake_mlx_whisper):
        from backends.mlx_backend import WhisperStream

        stream = WhisperStream(model=object(), language="multi", model_path="/tmp/none")
        stream.transcribe_partial(np.zeros(80000, dtype=np.float32))
        assert "language" not in _FAKE_CALLS[0]

    def test_explicit_language_is_forwarded_unchanged(self, fake_mlx_whisper):
        from backends.mlx_backend import WhisperStream

        stream = WhisperStream(model=object(), language="en", model_path="/tmp/none")
        stream.transcribe_partial(np.zeros(80000, dtype=np.float32))
        assert _FAKE_CALLS[0]["language"] == "en"

    def test_fake_reproduces_the_original_failure(self, fake_mlx_whisper):
        # Guard the fixture: passing "multi" straight through is what the bug did.
        with pytest.raises(ValueError, match="Unsupported language: multi"):
            fake_mlx_whisper.transcribe(
                np.zeros(10, dtype=np.float32), path_or_hf_repo="/tmp/none", language="multi"
            )


class TestBackendSessionLanguage:
    def test_whisper_session_normalizes_multi(self, monkeypatch):
        import backends.mlx_backend as mb

        monkeypatch.setattr(mb, "TEST_MODE", False)  # exercise the real Whisper branch
        backend = mb.MLXBackend()
        backend.model = object()
        backend.model_type = "whisper"
        backend.model_path = "/tmp/none"
        assert backend.start_session("s1", "multi") is None
        assert isinstance(backend.stream, mb.WhisperStream)
        assert backend.stream.language is None

    def test_gigaam_session_still_starts_with_multi(self, monkeypatch):
        import backends.mlx_backend as mb

        monkeypatch.setattr(mb, "TEST_MODE", False)

        class _FakeGigaModel:
            def create_stream(self, tokenizer, future_context_ms):
                return object()

        backend = mb.MLXBackend()
        backend.model = _FakeGigaModel()
        backend.model_type = "gigaam"
        backend.model_path = "/tmp/none"
        assert backend.start_session("s1", "multi") is None
        assert backend.stream is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
