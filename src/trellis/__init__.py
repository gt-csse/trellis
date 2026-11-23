"""trellis: carve long-form video into topic clips using only the transcript."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

from .cut import cut
from .segment import Segmenter
from .transcribe import to_blocks, transcribe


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
    p.add_argument("--block-seconds", type=float, default=20.0, help="transcript block size (default: 20)")
    p.add_argument("--min-seconds", type=float, default=30.0, help="shortest section in auto mode (default: 30)")
    p.add_argument("--accurate", action="store_true", help="re-encode for frame-exact cuts (slower)")
    p.add_argument("--dry-run", action="store_true", help="write the clip list but don't cut")
    p.add_argument("-v", "--verbose", action="store_true", help="show mellea's INFO logs")
    args = p.parse_args(argv)
    os.environ.setdefault("MELLEA_LOGS_LEVEL", "INFO" if args.verbose else "WARNING")

    if not args.media.is_file():
        p.error(f"no such file: {args.media}")
    if not args.dry_run and shutil.which("ffmpeg") is None:
        p.error("ffmpeg not found on PATH")

    out = args.out or args.media.with_name(f"{args.media.stem}_clips")
    out.mkdir(parents=True, exist_ok=True)

    # Transcription is the slow step, so cache the raw segments next to the clips
    # and reuse them whenever the source file and Whisper settings are unchanged.
    cache = out / "transcript.json"
    key = {
        "media": str(args.media.resolve()),
        "mtime": args.media.stat().st_mtime,
        "whisper_model": args.whisper_model,
        "language": args.language,
    }
    data = json.loads(cache.read_text()) if cache.exists() else {}
    if data.get("key") == key:
        segs = data["segments"]
        _log(f"using cached transcript ({len(segs)} segments)")
    else:
        _log(f"transcribing with faster-whisper '{args.whisper_model}'…")
        segs = transcribe(args.media, args.whisper_model, args.language)
        cache.write_text(json.dumps({"key": key, "segments": segs}, indent=1))
    if not segs:
        sys.exit("no speech found")
    blocks = to_blocks(segs, args.block_seconds)
    _log(f"{len(segs)} segments → {len(blocks)} blocks")

    _log("segmenting by topic…" if not args.topics else f"finding: {', '.join(args.topics)}…")
    clips = Segmenter(args.llm).segment(blocks, args.topics, args.min_seconds)
    if not clips:
        sys.exit("no matching passages found")

    (out / "clips.json").write_text(json.dumps([asdict(c) for c in clips], indent=2))
    for i, c in enumerate(clips, 1):
        print(f"{i:2d}. {_ts(c.start)}–{_ts(c.end)}  {c.title}")

    if not args.dry_run:
        paths = cut(args.media, clips, out, accurate=args.accurate)
        _log(f"wrote {len(paths)} clips to {out}/")


def _ts(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}"


def _log(msg: str) -> None:
    print(msg, file=sys.stderr)
