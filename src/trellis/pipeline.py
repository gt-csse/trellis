"""Library API: transcribe (with an optional cache), find topic clips, cut them."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .cutting import cut, snap_to_pauses
from .segment import TOPIC_METHODS, Clip, Segmenter
from .transcribe import Segment, to_blocks, transcribe

log = logging.getLogger("trellis")

# Bump when transcript.json's shape changes so stale caches are re-transcribed.
# 2: segments stored as Segment dicts with full faster-whisper metadata.
# 3: word timestamps on (used to place cuts in pauses).
CACHE_FORMAT = 3


@dataclass
class Result:
    out_dir: Path
    clips: list[Clip]
    files: list[Path] = field(default_factory=list)  # empty on a dry run


def default_out_dir(media: str | Path) -> Path:
    media = Path(media)
    return media.with_name(f"{media.stem}_clips")


def load_transcript(
    media: str | Path,
    cache: str | Path | None = None,
    whisper_model: str = "small",
    language: str | None = None,
) -> list[Segment]:
    """Transcribe `media`, reusing `cache` (a transcript.json path) when it matches.

    The cache is keyed on the media path and mtime, the Whisper model, the language
    and CACHE_FORMAT. With `cache=None` nothing is read or written.
    """
    media = Path(media)
    key = {
        "format": CACHE_FORMAT,
        "media": str(media.resolve()),
        "mtime": media.stat().st_mtime,
        "whisper_model": whisper_model,
        "language": language,
    }
    if cache is not None:
        cache = Path(cache)
        segs = _read_cache(cache, key)
        if segs is not None:
            log.info(f"using cached transcript ({len(segs)} segments)")
            return segs
    log.info(f"transcribing with faster-whisper '{whisper_model}'…")
    segs = transcribe(media, whisper_model, language)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        # Write then rename, so an interrupted write never leaves a truncated cache.
        tmp = cache.with_name(cache.name + ".tmp")
        tmp.write_text(json.dumps({"key": key, "segments": [s.to_dict() for s in segs]}, indent=1))
        os.replace(tmp, cache)
    return segs


def _read_cache(cache: Path, key: dict) -> list[Segment] | None:
    """The cached segments if `cache` exists, parses and matches `key`; else None."""
    try:
        data = json.loads(cache.read_text())
        if data.get("key") != key:
            return None
        return [Segment.from_dict(d) for d in data["segments"]]
    except FileNotFoundError:
        return None
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        log.warning(f"ignoring unreadable transcript cache {cache} ({e.__class__.__name__}); re-transcribing")
        return None


def find_clips(
    segments: list[Segment],
    topics: list[str] | None = None,
    *,
    llm: str | None = None,
    block_seconds: float = 20.0,
    window_seconds: float = 600.0,
    topic_method: str = "label",
    keep_intro_outro: bool = False,
    split_seconds: float = 300.0,
    min_seconds: float = 30.0,
) -> list[Clip]:
    """Split a transcript into topical chapters, or find passages about `topics`.

    Clip edges are placed in pauses between sentences. Returns [] when there is no
    speech or nothing matches. Options mirror the CLI flags; see the README.
    Raises ValueError for an unknown `topic_method` or out-of-range durations.
    """
    if block_seconds <= 0 or window_seconds <= 0:
        raise ValueError("block_seconds and window_seconds must be positive")
    if split_seconds < 0 or min_seconds < 0:
        raise ValueError("split_seconds and min_seconds must not be negative")
    if topic_method not in TOPIC_METHODS:
        raise ValueError(f"topic_method must be one of {TOPIC_METHODS}, not {topic_method!r}")
    if not segments:
        log.warning("no speech found")
        return []
    blocks = to_blocks(segments, block_seconds)
    log.info(f"{len(segments)} segments → {len(blocks)} blocks")
    log.info("segmenting by topic…" if not topics else f"finding: {', '.join(topics)}…")
    window_blocks = round(window_seconds / block_seconds)
    segmenter = Segmenter(llm, window_blocks, topic_method, keep_intro_outro, split_seconds)
    clips = segmenter.segment(blocks, topics, min_seconds)
    return snap_to_pauses(clips, segments)


def load_clips(path: str | Path) -> list[Clip]:
    """Read a clip list in the shape of clips.json: `[{"title", "start", "end"}, …]`, times in seconds.

    Other keys are ignored. Raises ValueError if the file isn't such a list.
    """
    try:
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
        clips = [Clip(str(r["title"]), float(r["start"]), float(r["end"])) for r in rows]
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f"{path} is not a clip list ({e.__class__.__name__}: {e})") from e
    for i, c in enumerate(clips, 1):
        if not 0 <= c.start < c.end < float("inf"):
            raise ValueError(f"{path}: clip {i} ({c.title!r}) can't run from {c.start:g} to {c.end:g}")
    return clips


def run(
    media: str | Path,
    topics: list[str] | None = None,
    out_dir: str | Path | None = None,
    *,
    cut_mode: str = "auto",
    dry_run: bool = False,
    whisper_model: str = "small",
    language: str | None = None,
    **find_options,
) -> Result:
    """The whole pipeline, as the CLI runs it.

    Writes transcript.json (cache), clips.json and, unless `dry_run`, one media file
    per clip to `out_dir` (default `<media>_clips/` next to the input).
    `find_options` are passed to `find_clips`.
    """
    media = Path(media)
    out = Path(out_dir) if out_dir else default_out_dir(media)
    out.mkdir(parents=True, exist_ok=True)
    segs = load_transcript(media, out / "transcript.json", whisper_model, language)
    clips = find_clips(segs, topics, **find_options)
    (out / "clips.json").write_text(json.dumps([asdict(c) for c in clips], indent=2))
    files = cut(media, clips, out, mode=cut_mode) if clips and not dry_run else []
    return Result(out, clips, files)
