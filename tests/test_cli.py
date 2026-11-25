import logging
import runpy
from types import SimpleNamespace

import pytest

from trellis import cli
from trellis.pipeline import Result
from trellis.segment import Clip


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


def test_verbose_turns_on_mellea_logs(media, fake):
    import os

    cli.main([str(media), "--dry-run"])
    assert "MELLEA_LOGS_LEVEL" not in os.environ
    cli.main([str(media), "--dry-run", "-v"])
    assert os.environ["MELLEA_LOGS_LEVEL"] == "INFO"


def test_no_clips_exits(media, fake):
    fake.clips = []
    with pytest.raises(SystemExit, match="no matching passages found"):
        cli.main([str(media)])


def test_missing_file(fake, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["/no/such/file.mp4"])
    assert e.value.code == 2 and "no such file" in capsys.readouterr().err


def test_missing_ffmpeg(media, fake, monkeypatch, capsys):
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit):
        cli.main([str(media)])
    assert "ffmpeg not found" in capsys.readouterr().err


def test_log_format(media, fake, capsys):
    cli.main([str(media), "--dry-run"])
    log = logging.getLogger("trellis")
    log.info("plain")
    log.warning("careful")
    assert capsys.readouterr().err.splitlines()[-2:] == ["plain", "warning: careful"]


def test_python_dash_m(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["trellis", "--help"])
    with pytest.raises(SystemExit) as e:
        runpy.run_module("trellis", run_name="__main__")
    assert e.value.code == 0 and "usage: trellis" in capsys.readouterr().out
