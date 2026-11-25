"""Shared builders. Tests never call Ollama or Whisper; ffmpeg tests skip without it."""

from __future__ import annotations

import shutil

import pytest

from trellis.segment import Segmenter
from trellis.transcribe import Segment, Word, to_blocks


def seg(start: float, end: float, text: str = "Hello there.", gap: float = 0.0) -> Segment:
    """A segment whose words span [start, end - gap]: `gap` seconds of silence at its end."""
    words = text.split()
    step = (end - gap - start) / len(words)
    ws = [Word(start + i * step, start + (i + 1) * step, f" {w}", 0.9) for i, w in enumerate(words)]
    return Segment(start, end, text, words=ws)


def segs_every(n: int, length: float = 5.0, gap: float = 0.4) -> list[Segment]:
    """`n` back-to-back segments of `length` seconds, each ending a sentence after a pause."""
    return [seg(i * length, (i + 1) * length, f"Sentence number {i}.", gap) for i in range(n)]


@pytest.fixture
def blocks():
    """12 blocks of 20s (4 segments of 5s each): 240s in all."""
    return to_blocks(segs_every(48), 20.0)


class FakeSegmenter(Segmenter):
    """A Segmenter whose LLM is a Python function: respond(prompt, schema) -> model | None."""

    def __init__(self, respond, **kwargs):
        super().__init__(**kwargs)
        self.respond = respond
        self.calls: list[tuple[str, type]] = []

    def _ask(self, prompt, schema, max_tokens=None):
        self.calls.append((prompt, schema))
        return self.respond(prompt, schema)


needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not on PATH"
)
