"""The evaluation sets: where their media lives and how an item is named.

Only transcribe.py needs the media; everything else works from committed files under
eval/<set>/ (transcripts, references, runs).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class EvalSet:
    name: str
    media_env: str  # env var overriding the media directory
    default_media_dir: Path
    pattern: str  # media file glob
    item_regex: str  # first group of a match on the file name = item id
    reference_dir: str  # under eval/<set>/

    @property
    def dir(self) -> Path:
        return EVAL_DIR / self.name

    @property
    def transcripts(self) -> Path:
        return self.dir / "transcripts"

    @property
    def references(self) -> Path:
        return self.dir / self.reference_dir

    @property
    def runs(self) -> Path:
        return self.dir / "runs"

    def media_dir(self) -> Path:
        return Path(os.environ.get(self.media_env, self.default_media_dir)).expanduser()

    def item_of(self, media: Path) -> str | None:
        m = re.search(self.item_regex, media.name)
        return m.group(1) if m else None

    def media(self) -> dict[str, Path]:
        """item id -> media file, for every media file found."""
        found = {}
        for path in sorted(self.media_dir().glob(self.pattern)):
            item = self.item_of(path)
            if item:
                found[item] = path
        return found


SETS = {
    s.name: s
    for s in [
        EvalSet(
            name="youtube",
            media_env="YOUTUBE_DIR",
            default_media_dir=Path("~/Movies/Google Project Management Certificate"),
            pattern="*.mp4",
            item_regex=r"\[([A-Za-z0-9_-]{11})\]\.mp4$",
            reference_dir="info",
        ),
        EvalSet(
            name="podcast",
            media_env="PODCAST_DIR",
            default_media_dir=Path("~/Audio/Podcasting 2.0"),
            pattern="*.mp3",
            item_regex=r"Episode (\d+)",
            reference_dir="chapters",
        ),
        # Educational podcasts with Podcasting 2.0 chapters (see discovery/README.md).
        # Files are "<YYYY-MM-DD> - <title>.mp3"; the date is the item id.
        *(
            EvalSet(
                name=name,
                media_env=env,
                default_media_dir=Path("~/Audio") / folder,
                pattern="*.mp3",
                item_regex=r"^(\d{4}-\d{2}-\d{2}) - ",
                reference_dir="chapters",
            )
            for name, env, folder in [
                ("talking-real-money", "TALKING_REAL_MONEY_DIR", "Talking Real Money"),
                ("intelligence-age", "INTELLIGENCE_AGE_DIR", "The Intelligence Age"),
            ]
        ),
    ]
}
