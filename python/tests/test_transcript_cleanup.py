"""Tests for transcript post-processing (backends/transcript_cleanup.py).

Covers the hallucinated non-speech markers whisper.cpp emits on silence/noise
and the GGUF backend wiring that applies the cleaner to partial and final
output.
"""
import base64
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from backends.transcript_cleanup import clean_transcript


class TestCleanTranscriptMarkers:
    """Unit tests for the pure clean_transcript function."""

    @pytest.mark.parametrize(
        "raw",
        [
            "[BLANK_AUDIO]",
            "[SILENCE]",
            "[MUSIC]",
            "[NOISE]",
            "[SOUND]",
            "(silence)",
            "(music)",
            "(applause)",
            "[Applause]",
            # case / separator variants
            "[blank_audio]",
            "[ Blank  Audio ]",
            "[Silence]",
            "[silence]",
            "(MUSIC)",
            "[Music]",
            "(APPLAUSE)",
            "[no_speech]",
            "[no speech]",
            "[Inaudible]",
            "[BACKGROUND_NOISE]",
            # empty / no-content variants
            "[]",
            "()",
            "[ ]",
            "( )",
        ],
    )
    def test_marker_only_output_becomes_empty_string(self, raw):
        """A transcript that is nothing but a marker yields an empty string."""
        assert clean_transcript(raw) == ""

    def test_multiple_markers_only_become_empty_string(self):
        """Several markers with only whitespace between them yield ''."""
        assert clean_transcript("[BLANK_AUDIO]  [SILENCE]\n[MUSIC]") == ""

    def test_defect_string_is_cleaned(self):
        """The reported defect string is reduced to the real speech."""
        raw = "[BLANK_AUDIO] you[BLANK_AUDIO] [BLANK_AUDIO]Apache Air."
        assert clean_transcript(raw) == "you Apache Air."

    def test_markers_interleaved_with_speech(self):
        """Markers embedded between words are removed, speech is kept."""
        raw = "the quick [BLANK_AUDIO] brown (silence) fox [MUSIC]"
        assert clean_transcript(raw) == "the quick brown fox"

    def test_marker_glued_between_words_keeps_words_separate(self):
        """A marker with no surrounding spaces does not glue words together."""
        assert clean_transcript("hello[BLANK_AUDIO]world") == "hello world"

    def test_leading_trailing_and_repeated_whitespace_collapsed(self):
        """Surrounding and repeated whitespace is collapsed and stripped."""
        raw = "   [SILENCE]   hello     world   [BLANK_AUDIO]   "
        assert clean_transcript(raw) == "hello world"

    def test_lowercase_and_uppercase_variants_equivalent(self):
        """Marker matching is case-insensitive."""
        assert clean_transcript("[blank_audio] hi") == "hi"
        assert clean_transcript("[BLANK_AUDIO] hi") == "hi"
        assert clean_transcript("[BlAnK_AuDiO] hi") == "hi"


class TestCleanTranscriptPreservesProse:
    """Legitimate bracketed tokens must survive."""

    def test_bracketed_citation_preserved(self):
        raw = "As noted in [1], the value is [2]."
        assert clean_transcript(raw) == raw

    def test_bracketed_sic_preserved(self):
        raw = "The paper title is [sic] interesting."
        assert clean_transcript(raw) == raw

    def test_legit_brackets_around_markers_are_preserved(self):
        raw = "[BLANK_AUDIO] see [sic] now [BLANK_AUDIO]"
        assert clean_transcript(raw) == "see [sic] now"

    def test_plain_speech_unchanged(self):
        raw = "This is an ordinary sentence with no markers."
        assert clean_transcript(raw) == raw

    def test_empty_input_returns_empty(self):
        assert clean_transcript("") == ""


class _StubStream:
    """Stream stub returning fixed partial/final text."""

    def __init__(self, partial: str = "", final: str = ""):
        self._partial = partial
        self._final = final

    def transcribe_partial(self, audio) -> str:
        return self._partial

    def flush(self) -> str:
        return self._final


class TestGGUFBackendCleaning:
    """The GGUF backend applies cleaning to partial and final outputs."""

    @pytest.fixture(autouse=True)
    def setup_test_mode(self):
        os.environ["DICTATION_TEST_MODE"] = "1"
        os.environ["GGUF_TEST_MODE"] = "1"
        yield
        os.environ.pop("DICTATION_TEST_MODE", None)
        os.environ.pop("GGUF_TEST_MODE", None)

    def _backend(self):
        from backends.gguf_backend import GGUFBackend

        backend = GGUFBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.gguf"
            model_path.write_bytes(b"GGUF" + b"\x00" * 100)
            backend.load(str(model_path))
        backend.start_session("s1", "en")
        return backend

    @staticmethod
    def _set_stream(backend, stub):
        """Install a stub stream (test double for the real transcribe stream)."""
        backend.stream = stub  # type: ignore[assignment]

    @staticmethod
    def _pcm_base64(samples: int = 160) -> str:
        return base64.b64encode(np.zeros(samples, dtype=np.int16).tobytes()).decode()

    def test_marker_only_partial_returns_empty_text(self):
        backend = self._backend()
        self._set_stream(backend, _StubStream(partial="[BLANK_AUDIO]"))
        result = backend.process_audio("s1", self._pcm_base64())
        assert result["type"] == "text"
        assert result["text"] == ""

    def test_interleaved_markers_partial_cleaned(self):
        backend = self._backend()
        self._set_stream(backend, _StubStream(partial="[BLANK_AUDIO] hello [SILENCE] world"))
        result = backend.process_audio("s1", self._pcm_base64())
        assert result["text"] == "hello world"

    def test_marker_only_finish_returns_empty_text(self):
        backend = self._backend()
        self._set_stream(backend, _StubStream(final="[BLANK_AUDIO] [SILENCE]"))
        result = backend.finish_session("s1")
        assert result["type"] == "done"
        assert result["text"] == ""

    def test_final_output_cleaned(self):
        backend = self._backend()
        self._set_stream(backend, _StubStream(final="Apache Air. [BLANK_AUDIO]"))
        result = backend.finish_session("s1")
        assert result["text"] == "Apache Air."

    def test_cancel_output_cleaned(self):
        backend = self._backend()
        self._set_stream(backend, _StubStream(final="[MUSIC] real speech"))
        result = backend.cancel_session("s1")
        assert result["text"] == "real speech"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
