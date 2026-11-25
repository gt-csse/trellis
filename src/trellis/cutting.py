"""Place cut points in speech pauses (from word timings) and cut clips with ffmpeg."""

from __future__ import annotations

import json
import re
import subprocess
from bisect import bisect_right
from itertools import pairwise
from pathlib import Path

from .segment import Clip
from .transcribe import Segment

# Cut modes: "copy" streams (fast, lossless, but a video clip starts at the keyframe
# before the cut, often seconds early); "encode" re-encodes (frame-exact, ~20x real
# time for 720p); "auto" copies a clip only when a keyframe is close enough to its
# start that the copy wouldn't open on the previous sentence, else re-encodes it.
CUT_MODES = ("auto", "copy", "encode")
# In auto mode, how far before the cut point a keyframe may be and still be copied.
# Cut points sit in the middle of a pause, so this stays within the pause.
COPY_SLACK = 0.25
# Containers whose audio is lossless: always re-encoded. Re-encoding them is cheap and
# exact, and stream-copying FLAC keeps the source's header (wrong clip duration).
LOSSLESS = {".wav", ".flac", ".aiff", ".aif"}


def snap_to_pauses(
    clips: list[Clip], segments: list[Segment], reach: float = 0.5, max_shift: float = 6.0
) -> list[Clip]:
    """Move every clip edge into the pause between two sentences, using word timings.

    Clip edges come from Whisper segment edges, but those abut (no gap between
    sentences). The gap between the last word of one segment and the first word of
    the next is the actual pause; cut in its middle. Whisper sometimes ends a segment
    mid-sentence with no pause at all; then cut in the nearest pause after a word
    ending in . ? or ! within `max_shift` seconds instead. Edges with no segment edge
    within `reach` seconds (the start and end of the media) stay put.
    """
    starts = [s.start for s in segments]
    words = [w for s in segments for w in s.words or []]
    # Midpoints of pauses that follow the end of a sentence.
    sentence_ends = [
        (a.end + b.start) / 2 for a, b in pairwise(words) if b.start > a.end and a.word.strip()[-1:] in ".?!"
    ]

    def snap(t: float) -> float:
        k = bisect_right(starts, t)
        k = min((i for i in (k - 1, k) if 0 < i < len(segments)), key=lambda i: abs(starts[i] - t), default=None)
        if k is None or abs(starts[k] - t) > reach:
            return t
        prev, nxt = segments[k - 1], segments[k]
        gap_start = prev.words[-1].end if prev.words else prev.end
        gap_end = nxt.words[0].start if nxt.words else nxt.start
        if gap_end > gap_start:
            return (gap_start + gap_end) / 2
        nearest = min(sentence_ends, key=lambda p: abs(p - gap_end), default=None)
        return nearest if nearest is not None and abs(nearest - gap_end) <= max_shift else gap_end

    out = []
    for c in clips:
        start = snap(c.start)
        out.append(Clip(c.title, start, max(snap(c.end), start + 1.0)))
    return out


def slug(text: str, max_len: int = 60) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:max_len].rstrip("-") or "clip"


def cut(media: str | Path, clips: list[Clip], out_dir: str | Path, mode: str = "auto") -> list[Path]:
    """Write one file per clip (`01-<title>.<ext>`, …) and return their paths. See CUT_MODES."""
    if mode not in CUT_MODES:
        raise ValueError(f"mode must be one of {CUT_MODES}, not {mode!r}")
    media, out_dir = Path(media), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keyframes = _keyframes(media) if mode == "auto" else []
    has_video = bool(keyframes) or (mode != "auto" and _has_video(media))
    lossless = media.suffix.lower() in LOSSLESS
    paths = []
    for i, c in enumerate(clips, 1):
        dest = out_dir / f"{i:02d}-{slug(c.title)}{media.suffix}"
        if mode == "copy" and not lossless:
            encode = False
        elif mode == "encode" or lossless:
            encode = True
        else:  # auto: audio-only copies cut cleanly; video needs a keyframe at the cut
            k = keyframes[bisect_right(keyframes, c.start + 1e-3) - 1] if keyframes else c.start
            encode = has_video and c.start - k > COPY_SLACK
        # When encoding, let ffmpeg pick the container's default codecs (works for
        # .mp3/.flac/.wav outputs too); -preset only applies to the video encoder.
        codec = (["-preset", "fast"] if has_video else []) if encode else ["-c", "copy"]
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{c.start:.3f}", "-i", str(media), "-t", f"{c.end - c.start:.3f}",
            *codec, "-avoid_negative_ts", "make_zero", str(dest),
        ]  # fmt: skip
        subprocess.run(cmd, check=True)
        paths.append(dest)
    return paths


def _keyframes(media: Path) -> list[float]:
    """Keyframe times of the first video stream ([] for audio-only files and cover art)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "V:0", "-skip_frame", "nokey",
         "-show_entries", "frame=pts_time", "-of", "json", str(media)],
        capture_output=True, text=True, check=False,  # a failed probe means no keyframes
    ).stdout  # fmt: skip
    frames = json.loads(out or "{}").get("frames", [])
    return sorted(float(f["pts_time"]) for f in frames if "pts_time" in f)


def _has_video(media: Path) -> bool:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "V:0", "-show_entries", "stream=index", "-of", "csv=p=0", str(media)],
        capture_output=True, text=True, check=False,  # a failed probe means no video
    ).stdout  # fmt: skip
    return bool(out.strip())
