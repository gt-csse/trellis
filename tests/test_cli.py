import logging
import re
import runpy
from types import SimpleNamespace

import pytest

from trellis import cli
from trellis.pipeline import Result
from trellis.segment import Clip


def plain(text: str) -> str:
    """Typer's output without ANSI styling (rich adds it on CI, e.g. on GitHub Actions)."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


@pytest.fixture
def media(tmp_path):
    p = tmp_path / "talk.mp4"
    p.write_bytes(b"x")
    return p


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """Fake run/cut; ffmpeg present. `fake.clips` is what run returns."""

    state = SimpleNamespace(clips=[Clip("Intro", 0.0, 65.0), Clip("Budgets", 65.0, 3725.0)], run_calls=[], cut_calls=[])

    def run(media, topics, out, **kw):
        state.run_calls.append((media, topics, out, kw))
        return Result(tmp_path / "out", state.clips)

    monkeypatch.setattr(cli, "run", run)
    monkeypatch.setattr(cli, "cut", lambda *a, **kw: state.cut_calls.append((a, kw)) or ["a", "b"])
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.delenv("MELLEA_LOGS_LEVEL", raising=False)
    monkeypatch.setenv("COLUMNS", "200")  # keep Typer's error box on one line per message
    yield state
    logging.getLogger("trellis").handlers.clear()


def test_prints_clips_then_cuts(media, fake, capsys):
    cli.main([str(media), "-t", "budget", "-t", "risk", "--cut", "copy", "--llm", "m", "--split-seconds", "0"])
    out = capsys.readouterr()
    assert out.out.splitlines() == [" 1. 0:00:00–0:01:05  Intro", " 2. 0:01:05–1:02:05  Budgets"]
    assert "wrote 2 clips" in out.err
    (_, topics, out_dir, kw) = fake.run_calls[0]
    assert topics == ["budget", "risk"] and out_dir is None
    assert kw["dry_run"] is True and kw["llm"] == "m" and kw["split_seconds"] == 0
    assert fake.cut_calls[0][1] == {"mode": "copy"}


def test_dry_run_does_not_cut(media, fake, capsys):
    cli.main([str(media), "--dry-run", "-o", "somewhere"])
    assert not fake.cut_calls
    assert str(fake.run_calls[0][2]) == "somewhere"


def test_verbose_turns_on_mellea_logs(media, fake, monkeypatch):
    import os

    mellea_log = logging.getLogger("mellea")
    monkeypatch.setattr(mellea_log, "level", logging.NOTSET)
    cli.main([str(media), "--dry-run"])
    assert mellea_log.level == logging.NOTSET
    cli.main([str(media), "--dry-run", "-v"])
    assert mellea_log.level == logging.INFO
    assert "MELLEA_LOGS_LEVEL" not in os.environ


def test_repeated_main_calls_log_each_line_once(media, fake, capsys):
    cli.main([str(media), "--dry-run"])
    cli.main([str(media), "--dry-run"])
    logging.getLogger("trellis").info("once")
    assert capsys.readouterr().err.splitlines().count("once") == 1


@pytest.mark.parametrize(
    ("arg", "why"),
    [
        ("--block-seconds=0", "must be positive, not 0"),
        ("--window-seconds=-5", "must be positive, not -5"),
        ("--min-seconds=-1", "must not be negative, not -1"),
        ("--split-seconds=x", "valid number"),
    ],
)
def test_rejects_bad_durations(media, fake, capsys, arg, why):
    with pytest.raises(SystemExit) as e:
        cli.main([str(media), arg])
    err = plain(capsys.readouterr().err)
    assert e.value.code == 2 and f"Invalid value for '{arg.split('=')[0]}'" in err and why in err
    assert not fake.run_calls


def test_valid_durations_pass_through(media, fake):
    cli.main([str(media), "--dry-run", "--split-seconds", "0", "--min-seconds", "0", "--block-seconds", "12.5"])
    kw = fake.run_calls[0][3]
    assert (kw["split_seconds"], kw["min_seconds"], kw["block_seconds"]) == (0, 0, 12.5)


def test_no_clips_exits(media, fake):
    fake.clips = []
    with pytest.raises(SystemExit, match="no matching passages found"):
        cli.main([str(media)])


def test_missing_file(fake, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["/no/such/file.mp4"])
    assert e.value.code == 2 and "does not exist" in plain(capsys.readouterr().err)


@pytest.mark.parametrize("missing", ["ffmpeg", "ffprobe"])
def test_missing_ffmpeg_or_ffprobe(media, fake, monkeypatch, capsys, missing):
    monkeypatch.setattr(cli.shutil, "which", lambda name: None if name == missing else f"/usr/bin/{name}")
    with pytest.raises(SystemExit) as e:
        cli.main([str(media)])
    assert e.value.code == 2 and f"{missing} not found on PATH" in plain(capsys.readouterr().err)
    assert not fake.run_calls  # checked before any slow work


def test_log_format(media, fake, capsys):
    cli.main([str(media), "--dry-run"])
    log = logging.getLogger("trellis")
    log.info("plain")
    log.warning("careful")
    assert capsys.readouterr().err.splitlines()[-2:] == ["plain", "warning: careful"]


def test_python_dash_m(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["trellis", "--help"])
    runpy.run_module("trellis", run_name="__main__")  # --help returns normally (exit status 0)
    assert "Usage: trellis" in plain(capsys.readouterr().out)


@pytest.mark.parametrize("arg", ["--cut=bogus", "--topic-method=other"])
def test_rejects_unknown_choices(media, fake, capsys, arg):
    with pytest.raises(SystemExit) as e:
        cli.main([str(media), arg])
    assert e.value.code == 2 and arg.split("=")[1] in plain(capsys.readouterr().err)
    assert not fake.run_calls


def test_flags_and_defaults(media, fake):
    cli.main([str(media), "--dry-run", "--keep-intro-outro", "--topic-method", "span"])
    media_arg, topics, out, kw = fake.run_calls[0]
    assert (media_arg, topics, out) == (media, None, None)
    assert kw["keep_intro_outro"] is True and kw["topic_method"] == "span"
    assert (kw["whisper_model"], kw["block_seconds"], kw["window_seconds"]) == ("small", 20.0, 600.0)
    assert (kw["split_seconds"], kw["min_seconds"], kw["language"], kw["llm"]) == (300.0, 30.0, None, None)


def test_switches_have_no_negative_form(media, fake):
    with pytest.raises(SystemExit) as e:
        cli.main([str(media), "--no-dry-run"])
    assert e.value.code == 2


@pytest.fixture
def clip_list(tmp_path):
    p = tmp_path / "reviewed" / "clips.json"
    p.parent.mkdir()
    p.write_text('[{"title": "Kept", "start": 5, "end": 65.5}]')
    return p


def test_clips_are_cut_from_a_list_without_finding_them(media, fake, capsys, clip_list):
    before = clip_list.read_bytes()
    cli.main([str(media), "--clips", str(clip_list), "--cut", "encode"])
    assert capsys.readouterr().out.splitlines() == [" 1. 0:00:05–0:01:05  Kept"]
    assert not fake.run_calls
    assert fake.cut_calls == [((media, [Clip("Kept", 5.0, 65.5)], clip_list.parent), {"mode": "encode"})]
    assert clip_list.read_bytes() == before


def test_clips_with_out_dir_and_dry_run(media, fake, clip_list, tmp_path):
    cli.main([str(media), "--clips", str(clip_list), "-o", str(tmp_path / "elsewhere")])
    assert fake.cut_calls[0][0][2] == tmp_path / "elsewhere"
    cli.main([str(media), "--clips", str(clip_list), "--dry-run"])
    assert len(fake.cut_calls) == 1


@pytest.mark.parametrize(
    ("content", "args", "why"),
    [
        ("[]", ["-t", "budget"], "can't be combined with --topic"),
        ("not json", [], "is not a clip list"),
    ],
)
def test_clips_rejects(media, fake, capsys, clip_list, content, args, why):
    clip_list.write_text(content)
    with pytest.raises(SystemExit) as e:
        cli.main([str(media), "--clips", str(clip_list), *args])
    err = " ".join(plain(capsys.readouterr().err).replace("│", " ").split())
    assert e.value.code == 2 and "Invalid value for '--clips'" in err and why in err
    assert not fake.run_calls and not fake.cut_calls


def test_empty_clip_list_exits(media, fake, clip_list):
    clip_list.write_text("[]")
    with pytest.raises(SystemExit, match="no clips in"):
        cli.main([str(media), "--clips", str(clip_list)])
