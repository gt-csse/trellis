"""Speech-to-text with faster-whisper, grouped into numbered blocks for the LLM."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

Segment = tuple[float, float, str]  # (start, end, text) — roughly one sentence


@dataclass
class Block:
    """A run of consecutive Whisper segments: the unit the LLM points at."""

    index: int
    start: float
    end: float
    text: str
    segments: list[Segment] = field(repr=False, default_factory=list)


def transcribe(media: Path, model_size: str = "small", language: str | None = None) -> list[Segment]:
    """Return (start, end, text) segments for the audio track of `media`."""
    from faster_whisper import WhisperModel  # heavy import; keep CLI --help fast

    model = WhisperModel(model_size, device="auto", compute_type="auto")
    segments, _info = model.transcribe(load_audio(media), language=language, vad_filter=True)
    return [(s.start, s.end, s.text.strip()) for s in segments if s.text.strip()]


def load_audio(media: Path, sr: int = 16000):
    """Decode to 16 kHz mono float32 with the ffmpeg binary.

    faster-whisper's own decoder goes through PyAV, whose API shifts between
    releases (PyAV 19 broke faster-whisper 1.2.1); the ffmpeg CLI doesn't.
    """
    import numpy as np

    pcm = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(media),
         "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
        check=True, capture_output=True,
    ).stdout  # fmt: skip
    return np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0


def to_blocks(segments: list[Segment], target_seconds: float = 20.0) -> list[Block]:
    """Merge segments into blocks of roughly `target_seconds`, split on segment edges.

    Small models are much better at naming a block number than at producing
    timestamps, so the LLM only ever sees and returns block indices.
    """
    blocks: list[Block] = []
    buf: list[Segment] = []
    for seg in segments:
        buf.append(tuple(seg))
        if buf[-1][1] - buf[0][0] >= target_seconds:
            blocks.append(_flush(len(blocks), buf))
            buf = []
    if buf:
        blocks.append(_flush(len(blocks), buf))
    return blocks


def _flush(index: int, buf: list[Segment]) -> Block:
    return Block(index, buf[0][0], buf[-1][1], " ".join(t for _, _, t in buf), buf)
