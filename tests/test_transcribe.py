import sys
import types
from dataclasses import dataclass, field

import numpy as np
import pytest

from trellis import transcribe as tr
from trellis.transcribe import Segment, Word, to_blocks

from .conftest import seg, segs_every


def test_to_blocks_groups_by_duration_on_segment_edges():
    blocks = to_blocks(segs_every(10, length=7.0), 20.0)
    # 7s segments: a block closes once it spans >= 20s, i.e. after 3 segments (21s).
    assert [len(b.segments) for b in blocks] == [3, 3, 3, 1]
    assert [b.index for b in blocks] == [0, 1, 2, 3]
    assert (blocks[0].start, blocks[0].end) == (0.0, 21.0)
    assert blocks[-1].end == 70.0
    assert blocks[0].text == "Sentence number 0. Sentence number 1. Sentence number 2."


def test_to_blocks_empty_and_single():
    assert to_blocks([]) == []
    (b,) = to_blocks([seg(1.0, 2.0, "Hi.")])
    assert (b.index, b.start, b.end, b.text) == (0, 1.0, 2.0, "Hi.")


def test_segment_dict_round_trip_keeps_words():
    s = seg(0.0, 2.0, "Two words.")
    s.avg_logprob = -0.2
    back = Segment.from_dict(s.to_dict())
    assert back == s
    assert isinstance(back.words[0], Word)


def test_segment_without_words():
    s = Segment(0.0, 1.0, "x")
    assert Segment.from_dict(s.to_dict()).words is None


@dataclass
class _FwWord:
    start: float
    end: float
    word: str
    probability: float


@dataclass
class _FwSegment:  # shape of faster_whisper.transcribe.Segment
    id: int
    seek: int
    start: float
    end: float
    text: str
    tokens: list = field(default_factory=list)
    avg_logprob: float = -0.1
    compression_ratio: float = 1.2
    no_speech_prob: float = 0.01
    words: list | None = None
    temperature: float = 0.0


def test_from_whisper_strips_text_and_converts_words():
    fw = _FwSegment(3, 0, 1.0, 2.0, "  Hello.  ", words=[_FwWord(1.0, 1.5, " Hello.", 0.9)])
    s = Segment.from_whisper(fw)
    assert s.text == "Hello."
    assert s.id == 3 and s.no_speech_prob == 0.01
    assert s.words == [Word(1.0, 1.5, " Hello.", 0.9)]


def test_load_audio_converts_s16le_to_float(monkeypatch, tmp_path):
    pcm = np.array([0, 16384, -32768], np.int16).tobytes()
    seen = {}

    class Done:
        stdout = pcm

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return Done()

    monkeypatch.setattr(tr.subprocess, "run", fake_run)
    audio = tr.load_audio(tmp_path / "x.mp4")
    assert audio.dtype == np.float32
    assert audio.tolist() == [0.0, 0.5, -1.0]
    assert seen["cmd"][0] == "ffmpeg" and "16000" in seen["cmd"]


@pytest.mark.parametrize("duration, shares", [(4.0, [0.25, 0.5, 1.0]), (0.0, [])])
def test_transcribe_reports_the_share_done(monkeypatch, tmp_path, duration, shares):
    class FakeModel:
        def __init__(self, *a, **kw):
            pass

        def transcribe(self, audio, **kw):
            ends = [1.0, 2.0, 4.1]  # Whisper can run slightly past the end
            segs = [_FwSegment(i, 0, end - 1, end, "" if i == 1 else "Hi.") for i, end in enumerate(ends)]
            return iter(segs), types.SimpleNamespace(duration=duration)

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    monkeypatch.setattr(tr, "load_audio", lambda media: np.zeros(10, np.float32))
    seen = []
    assert len(tr.transcribe(tmp_path / "x.mp4", progress=seen.append)) == 2
    assert seen == shares


def test_transcribe_drops_empty_segments(monkeypatch, tmp_path):

    class FakeModel:
        def __init__(self, *a, **kw):
            pass

        def transcribe(self, audio, **kw):
            assert kw["word_timestamps"] is True and kw["vad_filter"] is True
            return iter([_FwSegment(0, 0, 0.0, 1.0, " Hi. "), _FwSegment(1, 0, 1.0, 2.0, "   ")]), None

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    monkeypatch.setattr(tr, "load_audio", lambda media: np.zeros(10, np.float32))
    out = tr.transcribe(tmp_path / "x.mp4")
    assert [s.text for s in out] == ["Hi."]
