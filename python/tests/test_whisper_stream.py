"""Regression tests for the Whisper MLX streaming path.

Two defects are covered here:

1. Language: the plugin/host auto-detect code "multi" (and region codes such as
   "zh-TW") was passed verbatim to ``mlx_whisper.transcribe``, which only accepts
   its own language table (or ``None``). It raised
   ``ValueError("Unsupported language: multi")``; ``WhisperStream`` swallowed it
   and returned ``""`` for every reply, so a Whisper MLX model never delivered any
   text (GigaAM ignores the language code, so it was unaffected).

2. Latency/delta contract: partials used to arrive only once every 5 s of new
   audio, so a 2-4 s dictation showed nothing while the user spoke, and the
   ``startswith``-else-whole-transcript delta duplicated the transcript whenever
   the model re-punctuated. Now the first partial arrives after ~1.2 s and each
   reply is only the not-yet-sent tail (a monotonic cursor).

These tests use a fake ``mlx_whisper`` module that reproduces mlx-whisper's own
language validation and a growing, re-punctuating transcript, so no model weights
or MLX install are required.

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

SAMPLE_RATE = 16000

# Languages the fake mlx-whisper accepts (mirrors mlx_whisper.tokenizer.LANGUAGES).
SUPPORTED = {"en", "ru", "de", "zh", "fr", "es"}

# A sentence whose punctuation sits on interior words, so as the reveal grows the
# transcript gains punctuation between calls (a prefix-preserving "re-punctuate").
FINAL_TEXT = "The transformer attention mechanism, explains queries, keys and values."
FINAL_WORDS = FINAL_TEXT.split(" ")
WORDS_PER_SECOND = 3.0  # ~1.2 s of audio already yields 3 words -> text while speaking

_FAKE_CALLS: list = []


def _fake_transcribe(audio, *, path_or_hf_repo, **kwargs):
    """Stand-in for mlx_whisper.transcribe: validates language, grows the reveal."""
    _FAKE_CALLS.append(kwargs)
    language = kwargs.get("language")
    if language is not None and language not in SUPPORTED:
        raise ValueError(f"Unsupported language: {language}")
    seconds = len(audio) / SAMPLE_RATE
    words = min(len(FINAL_WORDS), max(1, int(seconds * WORDS_PER_SECOND)))
    return {"text": " ".join(FINAL_WORDS[:words])}


def _install_fake_mlx_whisper(monkeypatch, transcribe=_fake_transcribe):
    module = types.ModuleType("mlx_whisper")
    setattr(module, "transcribe", transcribe)
    tokenizer = types.ModuleType("mlx_whisper.tokenizer")
    setattr(tokenizer, "LANGUAGES", SUPPORTED)
    setattr(module, "tokenizer", tokenizer)
    _FAKE_CALLS.clear()
    monkeypatch.setitem(sys.modules, "mlx_whisper", module)
    monkeypatch.setitem(sys.modules, "mlx_whisper.tokenizer", tokenizer)
    return module


@pytest.fixture
def fake_mlx_whisper(monkeypatch):
    return _install_fake_mlx_whisper(monkeypatch)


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


class TestLanguageForwarding:
    def test_multi_is_not_forwarded_to_mlx_whisper(self, fake_mlx_whisper):
        from backends.mlx_backend import WhisperStream

        stream = WhisperStream(model=object(), language="multi", model_path="/tmp/none")
        stream.transcribe_partial(np.zeros(16000 * 3, dtype=np.float32))
        assert "language" not in _FAKE_CALLS[0]

    def test_explicit_language_is_forwarded_unchanged(self, fake_mlx_whisper):
        from backends.mlx_backend import WhisperStream

        stream = WhisperStream(model=object(), language="en", model_path="/tmp/none")
        stream.transcribe_partial(np.zeros(16000 * 3, dtype=np.float32))
        assert _FAKE_CALLS[0]["language"] == "en"

    def test_fake_reproduces_the_original_failure(self, fake_mlx_whisper):
        # Guard the fixture: passing "multi" straight through is what the bug did.
        with pytest.raises(ValueError, match="Unsupported language: multi"):
            fake_mlx_whisper.transcribe(
                np.zeros(10, dtype=np.float32), path_or_hf_repo="/tmp/none", language="multi"
            )


class TestFirstPartialTiming:
    def test_first_non_empty_delta_within_1_5s(self, fake_mlx_whisper):
        from backends.mlx_backend import WhisperStream

        stream = WhisperStream(model=object(), language="multi", model_path="/tmp/none")
        samples = 0
        first_delta = None
        first_at = None
        while samples < SAMPLE_RATE * 2:
            samples += SAMPLE_RATE // 10  # 0.1 s chunks
            delta = stream.transcribe_partial(np.zeros(SAMPLE_RATE // 10, dtype=np.float32))
            if delta and first_at is None:
                first_delta, first_at = delta, samples
                break
        assert first_at is not None, "no partial text arrived while speaking"
        assert first_at <= int(1.5 * SAMPLE_RATE)
        assert first_delta == "The transformer attention"


class TestDeltaContract:
    def test_deltas_concatenate_to_final_text_without_duplication(self, fake_mlx_whisper):
        from backends.mlx_backend import WhisperStream

        stream = WhisperStream(model=object(), language="multi", model_path="/tmp/none")
        deltas = []
        for _ in range(30):  # 30 * 0.2 s = 6 s, enough to reveal the whole sentence
            delta = stream.transcribe_partial(np.zeros(SAMPLE_RATE // 5, dtype=np.float32))
            if delta:
                deltas.append(delta)
        final = stream.flush()
        if final:
            deltas.append(final)

        # Each reply is only the not-yet-sent tail, so appending them reproduces
        # the transcript exactly (a duplicated fallback would make this longer).
        assert "".join(deltas) == FINAL_TEXT
        assert len(deltas) >= 2  # the reveal happened over several partials

    def test_rewriting_earlier_text_does_not_duplicate(self, monkeypatch):
        from backends.mlx_backend import WhisperStream

        # The model re-capitalizes the first word on the second call, so the new
        # transcript no longer starts with what was already sent. The old
        # ``startswith``-else-whole-text code would have re-sent everything.
        script = [
            "the transformer attention",
            "The transformer attention mechanism",
            "The transformer attention mechanism explains queries keys and values",
        ]
        calls = {"n": 0}

        def scripted(audio, *, path_or_hf_repo, **kwargs):
            text = script[min(calls["n"], len(script) - 1)]
            calls["n"] += 1
            return {"text": text}

        _install_fake_mlx_whisper(monkeypatch, scripted)
        stream = WhisperStream(model=object(), language="en", model_path="/tmp/none")
        deltas = [stream.transcribe_partial(np.zeros(SAMPLE_RATE * 3, dtype=np.float32)) for _ in range(3)]

        assert deltas[0] == script[0]
        # Only the unsent tail, never the whole (rewritten) transcript.
        assert deltas[1] == script[1][len(script[0]):] == " mechanism"
        assert deltas[1] != script[1]
        # No characters are emitted twice; only the stale first letter differs.
        joined = "".join(deltas)
        assert len(joined) == len(script[2])
        assert joined[1:] == script[2][1:]

    def test_done_does_not_repeat_streamed_text(self, fake_mlx_whisper):
        from backends.mlx_backend import WhisperStream

        stream = WhisperStream(model=object(), language="multi", model_path="/tmp/none")
        streamed = []
        for _ in range(30):
            delta = stream.transcribe_partial(np.zeros(SAMPLE_RATE // 5, dtype=np.float32))
            if delta:
                streamed.append(delta)
        done = stream.flush()
        # Streamed partials plus the final delta equal the transcript exactly:
        # nothing already streamed is repeated in 'done'.
        assert "".join(streamed) + done == FINAL_TEXT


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
