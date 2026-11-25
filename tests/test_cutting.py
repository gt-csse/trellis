import json
import subprocess
from types import SimpleNamespace

import pytest

from trellis import cutting
from trellis.cutting import cut, slug, snap_to_pauses
from trellis.segment import Clip
from trellis.transcribe import Segment, Word

from .conftest import needs_ffmpeg, seg

# -- snap_to_pauses ---------------------------------------------------------------


def test_snaps_to_middle_of_word_gap():
    segs = [seg(0, 5, "One two.", gap=0.4), seg(5, 10, "Three four.")]
    (clip,) = snap_to_pauses([Clip("t", 5.0, 10.0)], segs)
    assert clip.start == pytest.approx(4.8)  # between "two." (ends 4.6) and "Three" (5.0)
    assert clip.end == 10.0  # end of the media: no segment edge nearby


@pytest.fixture
def midsentence():
    """Whisper split "and then | more words." with no pause between the segments."""
    return [
        seg(0, 5, "First sentence.", gap=0.5),  # pause 4.5–5.0 after "sentence."
        seg(5, 10, "and then"),
        seg(10, 15, "more words.", gap=0.6),  # pause 14.4–15.0 after "words."
        seg(15, 20, "Next one."),
    ]


def test_zero_gap_edge_moves_to_nearest_sentence_end(midsentence):
    (clip,) = snap_to_pauses([Clip("t", 10.0, 20.0)], midsentence)
    assert clip.start == pytest.approx(14.7)  # 4.7s away, vs 5.25s back to 4.75


def test_zero_gap_edge_stays_without_sentence_end_in_reach(midsentence):
    (clip,) = snap_to_pauses([Clip("t", 10.0, 20.0)], midsentence, max_shift=3.0)
    assert clip.start == 10.0


def test_edges_far_from_segment_starts_stay_put(midsentence):
    (clip,) = snap_to_pauses([Clip("t", 0.0, 7.5)], midsentence)
    assert (clip.start, clip.end) == (0.0, 7.5)


def test_segments_without_words_cut_at_segment_edge():
    segs = [Segment(0, 5, "a"), Segment(5, 10, "b"), Segment(10, 15, "c")]
    clips = snap_to_pauses([Clip("t", 5.2, 9.9)], segs)
    assert (clips[0].start, clips[0].end) == (5.0, 10.0)


def test_end_edge_after_short_segment_snaps_into_the_following_pause():
    # A topic passage ends after a 0.4s "Okay." that is followed by silence. Its end
    # (100.4) is within reach of "Okay."'s own start, but it is that segment's end.
    segs = [
        seg(90, 100, "Some long sentence here.", gap=0.3),
        Segment(100.0, 100.4, "Okay.", words=[Word(100.0, 100.4, " Okay.", 0.9)]),
        seg(103, 108, "Next part."),
    ]
    (clip,) = snap_to_pauses([Clip("t", 90.0, 100.4)], segs)
    assert clip.end == pytest.approx(101.7)  # middle of 100.4–103.0, keeping "Okay."
    assert clip.start == 90.0  # start of the first segment: stays


def test_edges_at_short_first_and_last_segments_stay_put():
    segs = [seg(0.0, 0.3, "Hi."), seg(0.3, 5, "Main part.", gap=0.4), seg(5, 10, "More."), seg(10, 10.3, "Bye.")]
    (clip,) = snap_to_pauses([Clip("t", 0.0, 10.3)], segs)
    assert (clip.start, clip.end) == (0.0, 10.3)


def test_snapped_clip_is_at_least_one_second():
    segs = [seg(0, 5, "One.", gap=0.4), seg(5, 10, "Two.")]
    (clip,) = snap_to_pauses([Clip("t", 5.0, 5.1)], segs)
    assert clip.end == pytest.approx(clip.start + 1.0)


# -- slug ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "title, expected",
    [
        ("Agile vs. Waterfall: Core Concepts!", "agile-vs-waterfall-core-concepts"),
        ("!!!", "clip"),
        ("a" * 59 + " bcd", "a" * 59),  # cut at 60 chars, trailing dash removed
    ],
)
def test_slug(title, expected):
    assert slug(title) == expected


# -- cut, with ffmpeg faked -----------------------------------------------------------


@pytest.fixture
def ffmpeg(monkeypatch):
    """Record ffmpeg commands instead of running them; keyframes/video are settable."""
    state = SimpleNamespace(cmds=[], keyframes=[0.0, 10.0, 20.0], has_video=True)
    monkeypatch.setattr(cutting.subprocess, "run", lambda cmd, check: state.cmds.append(cmd))
    monkeypatch.setattr(cutting, "_keyframes", lambda media: state.keyframes)
    monkeypatch.setattr(cutting, "_has_video", lambda media: state.has_video)
    return state


def encoded(cmd):
    return "copy" not in cmd


CLIPS = [Clip("Intro", 0.0, 10.1), Clip("Near keyframe", 10.1, 15.0), Clip("Mid GOP", 15.0, 30.0)]


def test_auto_copies_only_clips_starting_at_a_keyframe(ffmpeg, tmp_path):
    paths = cut("talk.mp4", CLIPS, str(tmp_path / "out"))
    assert [p.name for p in paths] == ["01-intro.mp4", "02-near-keyframe.mp4", "03-mid-gop.mp4"]
    assert (tmp_path / "out").is_dir()
    assert [encoded(c) for c in ffmpeg.cmds] == [False, False, True]
    assert ffmpeg.cmds[2][ffmpeg.cmds[2].index("-preset") + 1] == "fast"
    first = ffmpeg.cmds[0]
    assert first[first.index("-ss") + 1] == "0.000" and first[first.index("-t") + 1] == "10.100"


def test_auto_encodes_clip_before_first_keyframe(ffmpeg, tmp_path):
    ffmpeg.keyframes = [2.0, 4.0]  # stream starts late: nothing to copy from at 0.5s
    cut("talk.mp4", [Clip("early", 0.5, 3.0), Clip("on keyframe", 4.0, 6.0)], tmp_path)
    assert [encoded(c) for c in ffmpeg.cmds] == [True, False]


def test_auto_audio_only_always_copies(ffmpeg, tmp_path):
    ffmpeg.keyframes = []
    cut("talk.m4a", CLIPS, tmp_path)
    assert not any(encoded(c) for c in ffmpeg.cmds)


def test_copy_mode(ffmpeg, tmp_path):
    ffmpeg.keyframes = None  # must not be probed
    cut("talk.mp4", CLIPS, tmp_path, mode="copy")
    assert not any(encoded(c) for c in ffmpeg.cmds)


@pytest.mark.parametrize("has_video, preset", [(True, True), (False, False)])
def test_encode_mode(ffmpeg, tmp_path, has_video, preset):
    ffmpeg.has_video = has_video
    cut("talk.mp4", CLIPS, tmp_path, mode="encode")
    assert all(encoded(c) for c in ffmpeg.cmds)
    assert all(("-preset" in c) == preset for c in ffmpeg.cmds)


@pytest.mark.parametrize("mode", ["auto", "copy", "encode"])
def test_lossless_audio_is_always_encoded(ffmpeg, tmp_path, mode):
    ffmpeg.keyframes, ffmpeg.has_video = [], False
    paths = cut("talk.FLAC", CLIPS[:1], tmp_path, mode=mode)
    assert encoded(ffmpeg.cmds[0]) and "-preset" not in ffmpeg.cmds[0]
    assert paths[0].suffix == ".FLAC"


def test_unknown_mode(tmp_path):
    with pytest.raises(ValueError, match="mode must be one of"):
        cut("talk.mp4", CLIPS, tmp_path, mode="fast")


def test_keyframes_parses_ffprobe_json(monkeypatch):
    frames = {
        "frames": [
            {"pts_time": "4.0"},
            {"pts_time": "0.000"},  # zero is a real time, not "missing"
            {"pts_time": "N/A", "best_effort_timestamp_time": "2.5"},  # AVI / MPEG-TS
            {"pts_time": "N/A", "best_effort_timestamp_time": "N/A"},  # no time at all: skipped
            {},
        ]
    }
    out = SimpleNamespace(stdout=json.dumps(frames))
    monkeypatch.setattr(cutting.subprocess, "run", lambda cmd, **kw: out)
    assert cutting._keyframes("x.mp4") == [0.0, 2.5, 4.0]
    out.stdout = ""
    assert cutting._keyframes("x.mp3") == []


@pytest.mark.parametrize("stdout, expected", [("0\n", True), ("", False)])
def test_has_video(monkeypatch, stdout, expected):
    monkeypatch.setattr(cutting.subprocess, "run", lambda cmd, **kw: SimpleNamespace(stdout=stdout))
    assert cutting._has_video("x") is expected


# -- real ffmpeg ------------------------------------------------------------------------


def _duration(path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return float(out.stdout)


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    """A 6s 30fps video with a keyframe every 2s, plus a WAV of the same audio."""
    d = tmp_path_factory.mktemp("media")
    mp4, wav = d / "v.mp4", d / "a.wav"
    common = ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=6"]
    subprocess.run(
        [*common, "-f", "lavfi", "-i", "testsrc=size=160x120:rate=30:duration=6",
         "-c:v", "libx264", "-g", "60", "-keyint_min", "60", "-sc_threshold", "0", "-shortest", str(mp4)],
        check=True,
    )  # fmt: skip
    subprocess.run([*common, str(wav)], check=True)
    return mp4, wav


@needs_ffmpeg
def test_real_keyframes_and_cut(media, tmp_path):
    mp4, wav = media
    assert cutting._keyframes(mp4) == pytest.approx([0.0, 2.0, 4.0])
    assert cutting._has_video(mp4) and not cutting._has_video(wav)
    clips = [Clip("off keyframe", 1.0, 3.0), Clip("on keyframe", 2.0, 4.0)]
    encoded_clip, copied_clip = cut(mp4, clips, tmp_path / "v")  # auto: 1.0s is mid-GOP, 2.0s a keyframe
    assert _duration(encoded_clip) == pytest.approx(2.0, abs=0.05)
    # A stream copy keeps whole AAC frames and whole video frames, so it runs a few
    # frames long; what matters is that it starts on the keyframe, not seconds early.
    assert _duration(copied_clip) == pytest.approx(2.0, abs=0.2)
    for p in cut(wav, clips, tmp_path / "a"):  # lossless: re-encoded, sample-exact
        assert _duration(p) == pytest.approx(2.0, abs=0.01), p.name
