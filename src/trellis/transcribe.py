"""Speech-to-text with faster-whisper, grouped into numbered blocks for the LLM."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Word:
    start: float
    end: float
    word: str
    probability: float


@dataclass
class Segment:
    """One Whisper segment (roughly a sentence), with all of faster-whisper's metadata.

    Mirrors `faster_whisper.transcribe.Segment` so nothing from transcription is
    lost, but is our own type so the rest of the code and the JSON cache don't
    depend on faster-whisper's classes. Only start/end/text are required.
    """

    start: float
    end: float
    text: str
    id: int | None = None
    seek: int | None = None
    tokens: list[int] = field(default_factory=list, repr=False)
    avg_logprob: float | None = None
    compression_ratio: float | None = None
    no_speech_prob: float | None = None
    temperature: float | None = None
    words: list[Word] | None = field(default=None, repr=False)

    @classmethod
    def from_whisper(cls, s) -> Segment:
        d = asdict(s)  # faster-whisper's Segment/Word are dataclasses too
        d["text"] = d["text"].strip()
        return cls.from_dict(d)

    @classmethod
    def from_dict(cls, d: dict) -> Segment:
        words = d.get("words")
        return cls(**{**d, "words": [Word(**w) for w in words] if words is not None else None})

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Block:
    """A run of consecutive Whisper segments: the unit the LLM points at."""

    index: int
    start: float
    end: float
    text: str
    segments: list[Segment] = field(repr=False, default_factory=list)


def transcribe(
    media: Path,
    model_size: str = "small",
    language: str | None = None,
    progress: Callable[[float], None] | None = None,
) -> list[Segment]:
    """Return the non-empty Whisper segments for the audio track of `media`.

    `progress` is called with the share of the recording transcribed so far, 0 to 1.
    """
    from faster_whisper import WhisperModel  # heavy import; keep CLI --help fast

    model = WhisperModel(model_size, device="auto", compute_type="auto")
    # Word timings say where the pauses between sentences are (segment timestamps
    # abut, so they can't); cuts go in those pauses.
    segments, info = model.transcribe(load_audio(media), language=language, vad_filter=True, word_timestamps=True)
    out = []
    for s in segments:  # a generator: each step transcribes a little more
        if s.text.strip():
            out.append(Segment.from_whisper(s))
        if progress and info.duration > 0:
            progress(min(1.0, s.end / info.duration))
    return out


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
        buf.append(seg)
        if buf[-1].end - buf[0].start >= target_seconds:
            blocks.append(_flush(len(blocks), buf))
            buf = []
    if buf:
        blocks.append(_flush(len(blocks), buf))
    return blocks


def _flush(index: int, buf: list[Segment]) -> Block:
    return Block(index, buf[0].start, buf[-1].end, " ".join(s.text for s in buf), buf)
