"""Transcribe an eval set's media into committed transcripts: <set>/transcripts/<item>.json.gz.

    uv run python eval/transcribe.py youtube|podcast [--whisper-model small] [--language en]
                                     [--cache-dir DIR] [--force] [--items ID ...]

This is the only eval step that needs the media files. Each transcript records which
file it came from (name, size, SHA-256) and how it was made, so run.py can reproduce
segmentation results from transcripts alone.

A trellis transcript cache that matches the media and Whisper settings is reused
instead of re-transcribing: <media>_clips/transcript.json (trellis's default spot) or
<cache-dir>/<item>/transcript.json. Existing transcripts are kept unless --force.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sets import SETS

import trellis

FORMAT = 1  # bump if the file layout below changes


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("set", choices=SETS)
    ap.add_argument("--whisper-model", default="small")
    ap.add_argument("--language")
    ap.add_argument("--cache-dir", type=Path, help="extra place to look for trellis transcript caches")
    ap.add_argument("--force", action="store_true", help="overwrite existing transcripts")
    ap.add_argument("--items", nargs="*", help="only these items")
    a = ap.parse_args()

    s = SETS[a.set]
    media = s.media()
    if not media:
        sys.exit(f"no media matching {s.pattern} in {s.media_dir()} (set ${s.media_env})")
    s.transcripts.mkdir(parents=True, exist_ok=True)
    for item, path in media.items():
        if a.items and item not in a.items:
            continue
        out = s.transcripts / f"{item}.json.gz"
        if out.exists() and not a.force:
            continue
        candidates = [path.with_name(f"{path.stem}_clips") / "transcript.json"]
        if a.cache_dir:
            candidates.insert(0, a.cache_dir / item / "transcript.json")
        cache = next((c for c in candidates if c.exists()), None)
        # load_transcript reuses the cache only if its key (media path, mtime, model,
        # language, cache format) matches; otherwise it transcribes and refreshes it.
        before = cache.read_bytes() if cache else None
        segments = trellis.load_transcript(path, cache, a.whisper_model, a.language)
        reused = cache is not None and cache.read_bytes() == before
        record = {
            "format": FORMAT,
            "set": s.name,
            "item": item,
            "media": {"file": path.name, "size": path.stat().st_size, "sha256": sha256(path)},
            "whisper": {
                "model": a.whisper_model,
                "language": a.language,  # null = auto-detect
                "word_timestamps": True,
                "vad_filter": True,
                "trellis_cache_format": trellis.CACHE_FORMAT,
                # Version of the run that made it; unknown when an older cache was reused.
                "faster_whisper": None if reused else metadata.version("faster-whisper"),
                "reused_trellis_cache": reused,
            },
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "segments": [seg.to_dict() for seg in segments],
        }
        # mtime=0: no timestamp in the gzip header, so identical content gives identical bytes.
        with open(out, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
            gz.write(json.dumps(record, separators=(",", ":")).encode())
        print(f"{item}: {len(segments)} segments{' (from cache)' if reused else ''} -> {out.relative_to(s.dir.parent)}")


if __name__ == "__main__":
    main()
