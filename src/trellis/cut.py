"""Cut clips out of the source file with ffmpeg."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from .segment import Clip


def slug(text: str, max_len: int = 60) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:max_len].rstrip("-") or "clip"


def cut(
    media: Path, clips: list[Clip], out_dir: Path, accurate: bool = False, pad: float = 0.5
) -> list[Path]:
    """Write one file per clip.

    By default streams are copied (fast, lossless) so cuts snap to the nearest
    keyframe. `accurate=True` re-encodes for frame-exact boundaries.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, c in enumerate(clips, 1):
        start = max(0.0, c.start - pad)
        dest = out_dir / f"{i:02d}-{slug(c.title)}{media.suffix}"
        codec = ["-c:v", "libx264", "-preset", "fast", "-c:a", "aac"] if accurate else ["-c", "copy"]
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{start:.3f}", "-i", str(media), "-t", f"{c.end + pad - start:.3f}",
            *codec, "-avoid_negative_ts", "make_zero", str(dest),
        ]  # fmt: skip
        subprocess.run(cmd, check=True)
        paths.append(dest)
    return paths
