"""Command-line interface: `trellis <media> [-t topic ...]`, built with Typer."""

from __future__ import annotations

import logging
import shutil
import sys
from pathlib import Path
from typing import Annotated, Literal

import typer

from .cutting import CUT_MODES, cut
from .pipeline import Result, load_clips, log, run
from .segment import TOPIC_METHODS

# Choices come from the library's own tuples, so the CLI can't drift from them.
CutMode = Literal[CUT_MODES]
TopicMethod = Literal[TOPIC_METHODS]


def _positive(value: float) -> float:
    if value <= 0:
        raise typer.BadParameter(f"must be positive, not {value:g}")
    return value


def _non_negative(value: float) -> float:
    if value < 0:
        raise typer.BadParameter(f"must not be negative, not {value:g}")
    return value


app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)


@app.command(help="Split a long video or audio file into topic clips based on its transcript.")
def trellis(
    media: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, show_default=False, help="input video or audio file")
    ],
    out: Annotated[
        Path | None,
        typer.Option(
            "-o",
            "--out",
            show_default=False,
            help="output dir (default: <media>_clips/, or with --clips the folder that file is in)",
        ),
    ] = None,
    topics: Annotated[
        list[str] | None,
        typer.Option(
            "-t",
            "--topic",
            metavar="TOPIC",
            show_default=False,
            help="extract passages about this topic (repeatable); omit to split the whole video by topic",
        ),
    ] = None,
    clips: Annotated[
        Path | None,
        typer.Option(
            "--clips",
            metavar="FILE",
            exists=True,
            dir_okay=False,
            show_default=False,
            help="cut the clips listed in this clips.json (e.g. a corrected one) instead of finding them;"
            " only --out, --cut and --dry-run apply",
        ),
    ] = None,
    whisper_model: Annotated[str, typer.Option(help="faster-whisper model size")] = "small",
    language: Annotated[
        str | None, typer.Option(show_default=False, help="spoken language code, e.g. en (default: auto-detect)")
    ] = None,
    llm: Annotated[
        str | None,
        typer.Option(
            show_default=False, help="model id for mellea's Ollama backend (default: mellea's default Granite)"
        ),
    ] = None,
    block_seconds: Annotated[float, typer.Option(callback=_positive, help="transcript block size")] = 20.0,
    window_seconds: Annotated[
        float,
        typer.Option(
            callback=_positive, help="transcript sent to the LLM per request; small models degrade on long inputs"
        ),
    ] = 600.0,
    topic_method: Annotated[
        TopicMethod, typer.Option(help="topic mode: label each block, or ask for start/end spans")
    ] = "label",
    keep_intro_outro: Annotated[
        bool,
        typer.Option(
            "--keep-intro-outro", help="topic mode: let agenda, recap and sign-off blocks count toward topics"
        ),
    ] = False,
    split_seconds: Annotated[
        float,
        typer.Option(
            callback=_non_negative, help="auto mode: ask whether chapters longer than this cover two topics (0 = off)"
        ),
    ] = 300.0,
    min_seconds: Annotated[float, typer.Option(callback=_non_negative, help="shortest section in auto mode")] = 30.0,
    cut_mode: Annotated[
        CutMode,
        typer.Option(
            "--cut",
            help="auto: stream-copy a clip only if a keyframe sits at its start, else re-encode;"
            " copy: always stream-copy (fast, but video clips start at the previous keyframe); encode: always re-encode",
        ),
    ] = "auto",
    dry_run: Annotated[bool, typer.Option("--dry-run", help="write the clip list but don't cut")] = False,
    verbose: Annotated[bool, typer.Option("-v", "--verbose", help="show mellea's INFO logs")] = False,
) -> None:
    if clips and topics:
        raise typer.BadParameter("can't be combined with --topic", param_hint="'--clips'")
    if verbose:  # mellea keeps a level already set on its logger
        logging.getLogger("mellea").setLevel(logging.INFO)
    _setup_logging()

    # ffmpeg decodes the audio for Whisper and cuts; ffprobe finds keyframes (--cut auto).
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            typer.echo(f"Error: {tool} not found on PATH", err=True)
            raise typer.Exit(2)

    # Cut separately so the clip list is printed before the slow part.
    if clips:
        try:
            result = Result(out or clips.parent, load_clips(clips))
        except ValueError as e:
            raise typer.BadParameter(str(e), param_hint="'--clips'") from e
    else:
        result = run(
            media, topics, out, dry_run=True,
            whisper_model=whisper_model, language=language, llm=llm,
            block_seconds=block_seconds, window_seconds=window_seconds,
            topic_method=topic_method, keep_intro_outro=keep_intro_outro,
            split_seconds=split_seconds, min_seconds=min_seconds,
        )  # fmt: skip
    if not result.clips:
        sys.exit(f"no clips in {clips}" if clips else "no matching passages found")
    for i, c in enumerate(result.clips, 1):
        print(f"{i:2d}. {_ts(c.start)}–{_ts(c.end)}  {c.title}")
    if not dry_run:
        paths = cut(media, result.clips, result.out_dir, mode=cut_mode)
        log.info(f"wrote {len(paths)} clips to {result.out_dir}/")


def main(argv: list[str] | None = None) -> None:
    """Run the CLI on `argv` (default: sys.argv[1:]).

    Returns normally on success (and after --help); raises SystemExit with a non-zero
    code on errors, so it can be called repeatedly in one process.
    """
    try:
        app(args=argv, prog_name="trellis")
    except SystemExit as e:
        if e.code not in (0, None):
            raise


class _Formatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        msg = record.getMessage()
        return f"{record.levelname.lower()}: {msg}" if record.levelno >= logging.WARNING else msg


def _setup_logging() -> None:
    """Send the trellis logger to stderr. Replaces the handler from an earlier main() call
    (so repeated calls in one process don't print every line twice)."""
    for h in [h for h in log.handlers if getattr(h, "trellis_cli", False)]:
        log.removeHandler(h)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_Formatter())
    handler.trellis_cli = True
    log.addHandler(handler)
    log.setLevel(logging.INFO)


def _ts(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}"
