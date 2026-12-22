"""trellis: carve long-form video into topic clips using only the transcript.

As a library::

    import trellis

    result = trellis.run("talk.mp4")                      # whole pipeline, like the CLI
    result = trellis.run("talk.mp4", ["pricing"], dry_run=True)

    # or step by step
    segments = trellis.load_transcript("talk.mp4", cache="talk_clips/transcript.json")
    clips = trellis.find_clips(segments, llm="granite4.1:8b")
    trellis.cut("talk.mp4", clips, "talk_clips")

Progress goes to the "trellis" logger; nothing is printed unless you configure it.
"""

from .cli import main
from .cutting import CUT_MODES, cut
from .pipeline import CACHE_FORMAT, Result, default_out_dir, find_clips, load_clips, load_transcript, run
from .segment import Clip
from .transcribe import Segment, Word

__all__ = [
    "CACHE_FORMAT",
    "CUT_MODES",
    "Clip",
    "Result",
    "Segment",
    "Word",
    "cut",
    "default_out_dir",
    "find_clips",
    "load_clips",
    "load_transcript",
    "main",
    "run",
]
