"""Command-line interface: `trellis <media> [-t topic ...]`."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

from .cutting import CUT_MODES, cut
from .pipeline import log, run
from .segment import TOPIC_METHODS


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="trellis",
        description="Split a long video into topic clips based on its transcript.",
    )
    p.add_argument("media", type=Path, help="input video or audio file")
    p.add_argument("-o", "--out", type=Path, help="output dir (default: <media>_clips/)")
    p.add_argument(
        "-t", "--topic", action="append", dest="topics",
        help="extract passages about this topic (repeatable); omit to split the whole video by topic",
    )  # fmt: skip
    p.add_argument("--whisper-model", default="small", help="faster-whisper model size (default: small)")
    p.add_argument("--language", help="spoken language code, e.g. en (default: auto-detect)")
    p.add_argument("--llm", help="model id for mellea's Ollama backend (default: mellea's default Granite)")
    p.add_argument("--block-seconds", type=_positive, default=20.0, help="transcript block size (default: 20)")
    p.add_argument(
        "--window-seconds", type=_positive, default=600.0,
        help="transcript sent to the LLM per request (default: 600); small models degrade on long inputs",
    )  # fmt: skip
    p.add_argument(
        "--topic-method", choices=TOPIC_METHODS, default="label",
        help="topic mode: label each block (default) or ask for start/end spans",
    )  # fmt: skip
    p.add_argument(
        "--keep-intro-outro", action="store_true",
        help="topic mode: let agenda, recap and sign-off blocks count toward topics",
    )  # fmt: skip
    p.add_argument(
        "--split-seconds", type=_non_negative, default=300.0,
        help="auto mode: ask whether chapters longer than this cover two topics (default: 300; 0 = off)",
    )  # fmt: skip
    p.add_argument(
        "--min-seconds", type=_non_negative, default=30.0, help="shortest section in auto mode (default: 30)"
    )
    p.add_argument(
        "--cut", choices=CUT_MODES, default="auto",
        help="auto (default): stream-copy a clip only if a keyframe sits at its start, else re-encode;"
        " copy: always stream-copy (fast, but video clips start at the previous keyframe); encode: always re-encode",
    )  # fmt: skip
    p.add_argument("--dry-run", action="store_true", help="write the clip list but don't cut")
    p.add_argument("-v", "--verbose", action="store_true", help="show mellea's INFO logs")
    args = p.parse_args(argv)
    if args.verbose:  # mellea keeps a level already set on its logger
        logging.getLogger("mellea").setLevel(logging.INFO)
    _setup_logging()

    if not args.media.is_file():
        p.error(f"no such file: {args.media}")
    # ffmpeg decodes the audio for Whisper and cuts; ffprobe finds keyframes (--cut auto).
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            p.error(f"{tool} not found on PATH")

    # Cut separately so the clip list is printed before the slow part.
    result = run(
        args.media, args.topics, args.out, dry_run=True,
        whisper_model=args.whisper_model, language=args.language, llm=args.llm,
        block_seconds=args.block_seconds, window_seconds=args.window_seconds,
        topic_method=args.topic_method, keep_intro_outro=args.keep_intro_outro,
        split_seconds=args.split_seconds, min_seconds=args.min_seconds,
    )  # fmt: skip
    if not result.clips:
        sys.exit("no matching passages found")
    for i, c in enumerate(result.clips, 1):
        print(f"{i:2d}. {_ts(c.start)}–{_ts(c.end)}  {c.title}")
    if not args.dry_run:
        paths = cut(args.media, result.clips, result.out_dir, mode=args.cut)
        log.info(f"wrote {len(paths)} clips to {result.out_dir}/")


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


def _positive(text: str) -> float:
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be positive, not {text}")
    return value


def _non_negative(text: str) -> float:
    value = float(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must not be negative, not {text}")
    return value


def _ts(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}"
