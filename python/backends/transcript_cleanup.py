#!/usr/bin/env python3
"""Transcript post-processing shared across dictation backends.

Whisper-family models (whisper.cpp / pywhispercpp and mlx-whisper) routinely
hallucinate non-speech sound markers on silence, noise or low-confidence
audio and emit them as ordinary text, e.g.::

    [BLANK_AUDIO] you[BLANK_AUDIO] [BLANK_AUDIO]Apache Air.

This module provides :func:`clean_transcript`, a pure function that removes
those markers so a transcript contains only real speech.

The rule (deliberately conservative):

* Only a bracketed ``[...]`` or parenthesised ``(...)`` token whose *entire*
  content (case-insensitively, after normalising ``_``/``-``/whitespace to a
  single space) matches a known non-speech marker is removed.
* Any other bracketed token is left untouched, so legitimate bracketed prose
  such as ``[sic]`` or a citation like ``[1]`` inside a normal sentence
  survives.  The vocabulary is an allow-list, never a "strip everything in
  brackets" heuristic.
* A removed marker is replaced by a single space (so words glued to a marker
  stay separated), then runs of whitespace are collapsed and the result is
  stripped.  When only markers remained the result is the empty string.

GigaAM (MLX) output is not passed through this function; only Whisper-family
text is affected.
"""
from __future__ import annotations

import re

# Recognised non-speech markers, stored normalised: lower-cased, with runs of
# whitespace / "_" / "-" collapsed to a single space.  The empty string covers
# "empty" marker variants such as "[]" or "()".
_NON_SPEECH_MARKERS: frozenset[str] = frozenset(
    {
        "",  # [] or () — a no-content marker
        "blank audio",
        "blank",
        "silence",
        "silent",
        "music",
        "noise",
        "sound",
        "sound effect",
        "applause",
        "no speech",
        "inaudible",
        "unintelligible",
        "indistinct",
        "background noise",
        "static",
        "beep",
        "laughter",
        "laughs",
        "cough",
        "coughing",
        "sigh",
        "sighs",
        "sneeze",
        "clears throat",
        "clearing throat",
        "pause",
        "crosstalk",
    }
)

# A bracketed [...] or parenthesised (...) run containing no nested brackets.
_MARKER_RE = re.compile(r"[\[\(]([^\[\]\(\)]*)[\]\)]")
_WHITESPACE_RE = re.compile(r"\s+")
_SEPARATOR_RE = re.compile(r"[\s_\-]+")


def _normalise(inner: str) -> str:
    """Normalise marker content for vocabulary lookup."""
    return _SEPARATOR_RE.sub(" ", inner).strip().lower()


def clean_transcript(text: str) -> str:
    """Remove standalone non-speech markers from a transcript.

    Args:
        text: Raw transcript text (may contain hallucinated sound markers).

    Returns:
        The transcript with recognised non-speech markers removed, leftover
        whitespace collapsed, and surrounding whitespace stripped.  Returns
        ``""`` when nothing but markers remained.
    """
    if not text:
        return ""

    def _replace(match: "re.Match[str]") -> str:
        if _normalise(match.group(1)) in _NON_SPEECH_MARKERS:
            return " "
        return match.group(0)

    cleaned = _MARKER_RE.sub(_replace, text)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()
