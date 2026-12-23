import json
import logging
import os
from typing import ClassVar

import pytest

import trellis
from trellis import pipeline
from trellis.segment import Clip

from .conftest import seg, segs_every


@pytest.fixture
def media(tmp_path):
    p = tmp_path / "talk.mp4"
    p.write_bytes(b"not really a video")
    return p


@pytest.fixture
def whisper(monkeypatch):
    """Fake transcription; counts calls."""
    calls = []

    def fake(media, model, language, progress=None):
        calls.append((media, model, language))
        if progress:
            progress(0.5)
        return segs_every(3)

    monkeypatch.setattr(pipeline, "transcribe", fake)
    return calls


def test_default_out_dir():
    assert trellis.default_out_dir("/v/talk.mp4") == pipeline.Path("/v/talk_clips")


def test_load_transcript_writes_and_reuses_cache(media, whisper, tmp_path, caplog):
    cache = tmp_path / "out" / "transcript.json"
    first = trellis.load_transcript(media, cache)
    assert cache.exists() and len(whisper) == 1
    with caplog.at_level(logging.INFO, logger="trellis"):
        again = trellis.load_transcript(str(media), str(cache))
    assert again == first and len(whisper) == 1
    assert "using cached transcript (3 segments)" in caplog.text
    assert json.loads(cache.read_text())["key"]["format"] == pipeline.CACHE_FORMAT


@pytest.mark.parametrize(
    "change",
    [
        lambda m, kw: kw.update(whisper_model="medium"),
        lambda m, kw: kw.update(language="en"),
        lambda m, kw: os.utime(m, (1, 1)),
    ],
)
def test_load_transcript_cache_misses_when_key_changes(media, whisper, tmp_path, change):
    cache = tmp_path / "transcript.json"
    trellis.load_transcript(media, cache)
    kw = {}
    change(media, kw)
    trellis.load_transcript(media, cache, **kw)
    assert len(whisper) == 2


def test_load_transcript_stale_format(media, whisper, tmp_path, monkeypatch):
    cache = tmp_path / "transcript.json"
    trellis.load_transcript(media, cache)
    monkeypatch.setattr(pipeline, "CACHE_FORMAT", pipeline.CACHE_FORMAT + 1)
    trellis.load_transcript(media, cache)
    assert len(whisper) == 2


def test_load_transcript_without_cache(media, whisper, tmp_path):
    trellis.load_transcript(media)
    trellis.load_transcript(media)
    assert len(whisper) == 2
    assert list(tmp_path.iterdir()) == [media]


class RecordingSegmenter:
    """Stands in for Segmenter: records its arguments, returns fixed clips."""

    made: ClassVar[list] = []

    def __init__(self, *args):
        self.args = args
        RecordingSegmenter.made.append(self)

    def segment(self, blocks, topics, min_seconds):
        self.segment_args = (len(blocks), topics, min_seconds)
        return [Clip("A", 0.0, 5.0), Clip("B", 5.0, 15.0)]


@pytest.fixture
def segmenter(monkeypatch):
    RecordingSegmenter.made = []
    monkeypatch.setattr(pipeline, "Segmenter", RecordingSegmenter)
    return RecordingSegmenter.made


def test_find_clips_passes_options_and_snaps_to_pauses(segmenter):
    segs = [seg(0, 5, "One two.", gap=0.4), seg(5, 10, "Three."), seg(10, 15, "Four.")]
    clips = trellis.find_clips(
        segs, ["x"], llm="m", block_seconds=5, window_seconds=50, topic_method="span",
        keep_intro_outro=True, split_seconds=0, min_seconds=7,
    )  # fmt: skip
    (s,) = segmenter
    assert s.args == ("m", 10, "span", True, 0, None)
    assert s.segment_args == (3, ["x"], 7)
    assert clips[1].start == pytest.approx(4.8)  # snapped into the pause


def test_find_clips_no_speech(caplog, segmenter):
    with caplog.at_level(logging.WARNING, logger="trellis"):
        assert trellis.find_clips([]) == []
    assert "no speech found" in caplog.text and not segmenter


@pytest.fixture
def cutter(monkeypatch):
    calls = []

    def fake_cut(media, clips, out, mode, progress=None):
        calls.append((media, clips, out, mode))
        return [out / f"{i}.mp4" for i, _ in enumerate(clips, 1)]

    monkeypatch.setattr(pipeline, "cut", fake_cut)
    return calls


def test_run_writes_outputs_and_cuts(media, whisper, segmenter, cutter):
    result = trellis.run(media, cut_mode="encode", split_seconds=0)
    out = media.with_name("talk_clips")
    assert result.out_dir == out
    assert (out / "transcript.json").exists()
    assert json.loads((out / "clips.json").read_text())[0]["title"] == "A"
    assert [c.title for c in result.clips] == ["A", "B"]
    assert result.files == [out / "1.mp4", out / "2.mp4"]
    assert cutter[0][3] == "encode"
    assert segmenter[0].args[-2] == 0  # split_seconds


def test_run_reports_each_stage(media, whisper, monkeypatch, cutter):
    def find(segs, topics, progress=None, **kw):
        progress(0.25)
        return [Clip("A", 0.0, 5.0)]

    monkeypatch.setattr(pipeline, "find_clips", find)
    seen = []
    trellis.run(media, progress=lambda stage, share: seen.append((stage, share)))
    assert seen == [
        ("transcribe", 0.0), ("transcribe", 0.5), ("transcribe", 1.0),
        ("find", 0.0), ("find", 0.25), ("find", 1.0),
        ("cut", 0.0), ("cut", 1.0),
    ]  # fmt: skip


def test_run_reports_a_cached_transcript_as_done(media, whisper, segmenter):
    trellis.run(media, dry_run=True)
    seen = []
    trellis.run(media, dry_run=True, progress=lambda stage, share: seen.append((stage, share)))
    assert len(whisper) == 1
    assert {share for stage, share in seen if stage == "transcribe"} == {0.0, 1.0}
    assert "cut" not in {stage for stage, _ in seen}


def test_run_dry_run_and_custom_out_dir(media, whisper, segmenter, cutter, tmp_path):
    result = trellis.run(str(media), ["topic"], tmp_path / "elsewhere", dry_run=True)
    assert result.out_dir == tmp_path / "elsewhere"
    assert result.files == [] and not cutter
    assert (tmp_path / "elsewhere" / "clips.json").exists()


def test_run_no_clips_skips_cut(media, whisper, cutter, monkeypatch):
    monkeypatch.setattr(pipeline, "find_clips", lambda segs, topics, **kw: [])
    result = trellis.run(media)
    assert result.clips == [] and result.files == [] and not cutter
    assert json.loads((result.out_dir / "clips.json").read_text()) == []


@pytest.mark.parametrize(
    "content, warns",
    [
        ('{"key": {"format": 3, "media"', True),  # truncated write
        ("[1, 2]", True),  # wrong top-level shape
        ("MATCHING_KEY_BAD_SEGMENTS", True),  # right key, segments that don't fit Segment
        ('{"segments": []}', False),  # no key: an ordinary cache miss
    ],
)
def test_unreadable_cache_is_re_transcribed(media, whisper, tmp_path, caplog, content, warns):
    cache = tmp_path / "transcript.json"
    trellis.load_transcript(media, cache)
    if content == "MATCHING_KEY_BAD_SEGMENTS":
        content = json.dumps({"key": json.loads(cache.read_text())["key"], "segments": [{"start": 0.0, "bogus": 1}]})
    cache.write_text(content)
    with caplog.at_level(logging.WARNING, logger="trellis"):
        segs = trellis.load_transcript(media, cache)
    assert len(whisper) == 2 and len(segs) == 3
    assert json.loads(cache.read_text())["key"]["format"] == pipeline.CACHE_FORMAT  # rewritten
    assert ("ignoring unreadable transcript cache" in caplog.text) is warns


def test_cache_write_leaves_no_temp_file(media, whisper, tmp_path):
    trellis.load_transcript(media, tmp_path / "transcript.json")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["talk.mp4", "transcript.json"]


@pytest.mark.parametrize(
    "options",
    [
        {"block_seconds": 0},
        {"window_seconds": -1},
        {"split_seconds": -1},
        {"min_seconds": -0.5},
        {"topic_method": "labels"},
    ],
)
def test_find_clips_rejects_bad_options(segmenter, options):
    with pytest.raises(ValueError):
        trellis.find_clips(segs_every(3), **options)
    assert not segmenter


def test_load_clips_reads_what_run_wrote(media, whisper, segmenter, cutter):
    result = trellis.run(media, dry_run=True)
    assert trellis.load_clips(result.out_dir / "clips.json") == result.clips


def test_load_clips_ignores_other_keys_and_reads_utf8(tmp_path):
    p = tmp_path / "clips.json"
    p.write_text('[{"title": "Café", "start": 1, "end": 2, "reviewed": true}]', encoding="utf-8")
    assert trellis.load_clips(p) == [Clip("Café", 1.0, 2.0)]


@pytest.mark.parametrize(
    "content, why",
    [
        ("{", "is not a clip list"),
        ('{"chapters": []}', "is not a clip list"),
        ("3", "is not a clip list"),
        ('[{"title": "A", "start": 1}]', "is not a clip list"),
        ('[{"title": "A", "start": "x", "end": 2}]', "is not a clip list"),
        ('[{"title": "A", "start": 5, "end": 5}]', "clip 1 .'A'. can't run from 5 to 5"),
        ('[{"title": "A", "start": -1, "end": 5}]', "can't run from -1 to 5"),
        ('[{"title": "A", "start": NaN, "end": 5}]', "can't run from nan to 5"),
    ],
)
def test_load_clips_rejects_bad_lists(tmp_path, content, why):
    p = tmp_path / "clips.json"
    p.write_text(content)
    with pytest.raises(ValueError, match=why):
        trellis.load_clips(p)
