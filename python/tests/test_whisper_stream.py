"""Regression tests for the Whisper MLX streaming path.

Defects covered here:

1. Language: the plugin/host auto-detect code "multi" (and region codes such as
   "zh-TW") was passed verbatim to ``mlx_whisper.transcribe``, which raised
   ``ValueError`` and made ``WhisperStream`` return "" for every reply.

2. Latency: partials used to arrive only once every 5 s of new audio, so a 2-4 s
   dictation showed nothing while the user spoke. The cadence is now driven by
   backpressure from the measured decode time.

3. Delta contract: the old ``startswith``-else-whole-text delta duplicated the
   transcript on re-punctuation, and a character cursor glued words at the join
   ("attendson"). ``WhisperStream`` now hands back whole words past a monotonic
   word cursor, holding the last word back until the next decode confirms it.

4. Window/commit: only the uncommitted window (buffer[window_start:]) is decoded,
   and it is committed (frozen) on a pause or when it would overflow.

These tests use a fake ``mlx_whisper`` module (no weights / MLX needed).

NOTE: ``backends.mlx_backend`` reads its test-mode flag at import time, so it is
imported lazily inside each test to keep the sibling test modules in test mode.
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

FINAL_WORDS = "The transformer attention mechanism explains queries keys and values".split()
FINAL_TEXT = " ".join(FINAL_WORDS)
WORDS_PER_SECOND = 3.0  # 1 s of audio already yields 3 words

_FAKE_CALLS: list = []


def _speech(samples):
    """Non-silent audio, so the pause detector does not commit between decodes."""
    return np.full(samples, 0.1, dtype=np.float32)


def _fake_transcribe(audio, *, path_or_hf_repo, **kwargs):
    """Stand-in for mlx_whisper.transcribe: validates language, grows the reveal."""
    _FAKE_CALLS.append(kwargs)
    language = kwargs.get("language")
    if language is not None and language not in SUPPORTED:
        raise ValueError(f"Unsupported language: {language}")
    n = min(len(FINAL_WORDS), max(1, int(len(audio) / SAMPLE_RATE * WORDS_PER_SECOND)))
    return {"text": " ".join(FINAL_WORDS[:n]), "language": "en"}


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


def _make_stream(language="multi"):
    from backends.mlx_backend import WhisperStream

    return WhisperStream(model=object(), language=language, model_path="/tmp/none")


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
        stream = _make_stream("multi")
        stream.transcribe_partial(_speech(SAMPLE_RATE))
        assert "language" not in _FAKE_CALLS[0]

    def test_explicit_language_is_forwarded_unchanged(self, fake_mlx_whisper):
        stream = _make_stream("en")
        stream.transcribe_partial(_speech(SAMPLE_RATE))
        assert _FAKE_CALLS[0]["language"] == "en"

    def test_detected_language_is_pinned_after_first_decode(self, fake_mlx_whisper):
        stream = _make_stream("multi")
        assert stream.language is None
        stream.transcribe_partial(_speech(SAMPLE_RATE))
        assert stream.language == "en"  # fake reports "en"; later calls skip detection

    def test_fake_reproduces_the_original_failure(self, fake_mlx_whisper):
        # Guard the fixture: passing "multi" straight through is what the bug did.
        with pytest.raises(ValueError, match="Unsupported language: multi"):
            fake_mlx_whisper.transcribe(
                np.zeros(10, dtype=np.float32), path_or_hf_repo="/tmp/none", language="multi"
            )


class TestBackpressure:
    def test_first_interval_before_any_measurement(self):
        from backends.mlx_backend import WhisperStream

        stream = _make_stream()
        assert stream._interval_samples() == int(WhisperStream.FIRST_INTERVAL_SECONDS * SAMPLE_RATE)

    def test_interval_follows_measured_cost(self):
        from backends.mlx_backend import WhisperStream

        stream = _make_stream()
        stream.last_decode_seconds = 2.0
        assert stream._interval_samples() == int(WhisperStream.BACKPRESSURE_FACTOR * 2.0 * SAMPLE_RATE)
        stream.last_decode_seconds = 0.5  # below the floor
        assert stream._interval_samples() == int(WhisperStream.MIN_INTERVAL_SECONDS * SAMPLE_RATE)

    def test_decode_records_its_measured_cost(self, fake_mlx_whisper):
        stream = _make_stream()
        assert stream.last_decode_seconds == 0.0
        stream.transcribe_partial(_speech(SAMPLE_RATE))
        assert stream.last_decode_seconds > 0.0


class TestFirstPartialTiming:
    def test_first_non_empty_delta_within_1_5s(self, fake_mlx_whisper):
        stream = _make_stream()
        samples = 0
        first_at = None
        while samples < SAMPLE_RATE * 2:
            samples += SAMPLE_RATE // 10  # 0.1 s chunks
            delta = stream.transcribe_partial(_speech(SAMPLE_RATE // 10))
            if delta and first_at is None:
                first_at = samples
                break
        assert first_at is not None, "no partial text arrived while speaking"
        assert first_at <= int(1.5 * SAMPLE_RATE)


class TestDeltaContract:
    def test_deltas_concatenate_to_final_text_with_space_at_join(self, fake_mlx_whisper):
        stream = _make_stream()
        deltas = []
        for _ in range(40):  # 40 * 0.2 s = 8 s, still one window (no pause commit)
            delta = stream.transcribe_partial(_speech(SAMPLE_RATE // 5))
            if delta:
                deltas.append(delta)
        tail = stream.flush()
        if tail:
            deltas.append(tail)

        assert len(deltas) >= 2
        assert "".join(deltas) == FINAL_TEXT  # exact, including spacing
        assert deltas[0][0] != " "  # first reply has no leading space
        assert all(d.startswith(" ") for d in deltas[1:])  # every later join carries one space

    def test_rewriting_earlier_text_does_not_glue(self, monkeypatch):
        # The model re-capitalizes and re-punctuates: a character cursor turned
        # "mechanism." + "explains" into "mechanism.explains".
        script = [
            "the transformer attention mechanism.",
            "The transformer attention mechanism explains queries.",
        ]
        calls = {"n": 0}

        def scripted(audio, *, path_or_hf_repo, **kwargs):
            text = script[min(calls["n"], len(script) - 1)]
            calls["n"] += 1
            return {"text": text, "language": "en"}

        _install_fake_mlx_whisper(monkeypatch, scripted)
        stream = _make_stream("en")
        first = stream.transcribe_partial(_speech(SAMPLE_RATE))
        # New audio below the decode interval: the next decode is the final
        # flush, which is where the model re-punctuates the earlier text.
        stream.transcribe_partial(_speech(SAMPLE_RATE // 2))
        rest = stream.flush()
        assert first + rest == "the transformer attention mechanism explains queries."
        assert "mechanism.explains" not in first + rest

    def test_done_does_not_repeat_streamed_text(self, fake_mlx_whisper):
        stream = _make_stream()
        streamed = []
        for _ in range(40):
            delta = stream.transcribe_partial(_speech(SAMPLE_RATE // 5))
            if delta:
                streamed.append(delta)
        done = stream.flush()
        # Streamed partials plus the final delta equal the transcript exactly:
        # nothing already streamed is repeated in 'done'.
        assert "".join(streamed) + done == FINAL_TEXT


class TestWindowCommit:
    def test_window_commits_when_it_overflows(self, fake_mlx_whisper):
        from backends.mlx_backend import WhisperStream

        stream = _make_stream()
        for _ in range(int(WhisperStream.MAX_WINDOW_SECONDS) + 5):  # > one window of speech
            stream.transcribe_partial(_speech(SAMPLE_RATE))
        assert stream.window_start > 0, "the window was never committed"
        assert stream.committed_words, "committed text is empty"
        # the open window stays bounded by MAX_WINDOW_SECONDS
        open_window = len(stream.buffer) - stream.window_start
        assert open_window <= int(WhisperStream.MAX_WINDOW_SECONDS * SAMPLE_RATE) + SAMPLE_RATE

    def test_window_commits_on_a_pause(self, fake_mlx_whisper):
        stream = _make_stream()
        # silence ends the window immediately, committing the words heard so far
        stream.transcribe_partial(np.zeros(SAMPLE_RATE, dtype=np.float32))
        assert stream.window_start == SAMPLE_RATE
        assert stream.committed_words

    def test_committed_words_are_frozen(self, fake_mlx_whisper):
        from backends.mlx_backend import WhisperStream

        stream = _make_stream()
        for _ in range(int(WhisperStream.MAX_WINDOW_SECONDS) + 5):
            stream.transcribe_partial(_speech(SAMPLE_RATE))
        frozen = list(stream.committed_words)
        assert frozen
        stream.transcribe_partial(_speech(SAMPLE_RATE))
        assert stream.committed_words[: len(frozen)] == frozen


class TestFinalFlushLatency:
    """The final flush must not burn a redundant mlx-whisper decode.

    LearnHarness stops waiting 2.6 s after it asks to stop; every mlx-whisper
    call costs ~1-2 s here (a zero-padded 30 s window), so a redundant final
    decode is what pushes the last words into the "recognised after ..." notice.
    """

    def test_flush_without_new_audio_does_not_decode(self, fake_mlx_whisper):
        from backends.mlx_backend import WhisperStream

        stream = _make_stream()
        first = stream.transcribe_partial(_speech(SAMPLE_RATE))  # one real decode
        assert len(_FAKE_CALLS) == 1
        last_transcribe = stream.last_transcribe_samples

        tail = stream.flush()  # no new audio arrived since the decode

        assert len(_FAKE_CALLS) == 1, "flush re-decoded with no new audio"
        assert stream.last_transcribe_samples == last_transcribe
        # The held-back word is released, and the transcript stays exact.
        assert tail.strip() == FINAL_WORDS[2]  # "attention", held by the partial
        assert first + tail == " ".join(FINAL_WORDS[:3])

    def test_release_returns_held_word_without_decoding(self, fake_mlx_whisper):
        stream = _make_stream()
        stream.transcribe_partial(_speech(SAMPLE_RATE))
        calls = len(_FAKE_CALLS)

        held = stream.release()

        assert len(_FAKE_CALLS) == calls, "release decoded"
        assert held.strip() == FINAL_WORDS[2]
        # The cursor has moved past the held word: the final flush adds nothing.
        assert stream.flush() == ""

    def test_flush_still_decodes_genuinely_new_audio(self, fake_mlx_whisper):
        stream = _make_stream()
        stream.transcribe_partial(_speech(SAMPLE_RATE))
        before = len(_FAKE_CALLS)
        # New audio below the decode interval: no partial decode happened...
        stream.transcribe_partial(_speech(SAMPLE_RATE // 4))
        assert len(_FAKE_CALLS) == before

        stream.flush()  # ...but the flush must still decode it

        assert len(_FAKE_CALLS) == before + 1

    def test_finish_emits_held_words_as_text_before_done(self, fake_mlx_whisper, monkeypatch):
        import base64

        import backends.mlx_backend as mb

        monkeypatch.setattr(mb, "TEST_MODE", False)  # exercise the real Whisper path
        backend = mb.MLXBackend()
        backend.model = object()
        backend.model_type = "whisper"
        backend.model_path = "/tmp/none"
        assert backend.start_session("s1", "en") is None

        audio = base64.b64encode((np.full(SAMPLE_RATE, 1000, dtype=np.int16)).tobytes()).decode()
        partial = backend.process_audio("s1", audio)
        assert partial["type"] == "text"

        replies: list = []
        result = backend.finish_session("s1", emit=replies.append)

        # The held word is sent as a text reply, before the done reply.
        assert [r["type"] for r in replies] == ["text"]
        assert replies[0]["session"] == "s1"
        assert replies[0]["text"].strip() == FINAL_WORDS[2]
        assert result["type"] == "done"
        # No word is sent twice: the partial, the early text and the done reply
        # together are exactly the words the decode found.
        assert (partial["text"] + replies[0]["text"] + result["text"]).strip() == " ".join(FINAL_WORDS[:3])

    def test_finish_without_emit_still_returns_done(self, fake_mlx_whisper, monkeypatch):
        import base64

        import backends.mlx_backend as mb

        monkeypatch.setattr(mb, "TEST_MODE", False)
        backend = mb.MLXBackend()
        backend.model = object()
        backend.model_type = "whisper"
        backend.model_path = "/tmp/none"
        backend.start_session("s1", "en")

        audio = base64.b64encode((np.full(SAMPLE_RATE, 1000, dtype=np.int16)).tobytes()).decode()
        backend.process_audio("s1", audio)

        result = backend.finish_session("s1")  # no emit callback

        assert result["type"] == "done"
        assert "text" in result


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
