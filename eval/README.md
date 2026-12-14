# Chapter evaluation

Everything needed to reproduce trellis's chapter benchmarks, except the raw media:
reference chapters, Whisper transcripts, runner, scorer and saved runs. Finding
chapters needs only the transcript, so **any run can be reproduced, and any other
Ollama model tried, without the media or a Whisper run.**

| Set | Media (not in the repo) | Reference chapters | Size |
|---|---|---|---|
| `youtube/` | 49 Google Project Management Certificate videos (lectures, ~18 h) | YouTube chapters (`yt-dlp` metadata) | 45 videos with chapters (25 hand-written, 20 auto-generated), 275 boundaries |
| `podcast/` | Podcasting 2.0 episodes 269–278 (90–105 min conversations) | the show's `podcast:chapters` files | 10 episodes, 311 boundaries |
| `talking-real-money/` | Talking Real Money, 10 episodes from Nov 2026 (personal finance, ~30 min) | `podcast:chapters` (Buzzsprout; possibly auto-generated) | 10 episodes, 85 boundaries |
| `intelligence-age/` | The Intelligence Age, 10 episodes Sep–Dec 2026 (AI interviews, ~42 min) | `podcast:chapters` (Buzzsprout; possibly auto-generated) | 10 episodes, 147 boundaries |

## Layout

```
eval/
  sets.py               set definitions: media location, item naming
  transcribe.py         media -> <set>/transcripts/  (the only step that needs media)
  run.py                transcripts -> <set>/runs/<run>/  (auto mode, via trellis.find_clips)
  score.py              runs vs reference chapters
  youtube/
    fetch_metadata.sh   ids.txt -> info/<video id>.json (reference chapters)
    transcripts/        <video id>.json.gz
    runs/<run>/         run.json + <video id>/{clips.json,log}
  podcast/
    fetch_chapters.sh   feed -> items.json, chapters/<episode>.json (reference chapters)
    feed_items.py
    transcripts/        <episode>.json.gz
    runs/<run>/
  talking-real-money/   chapters/<date>.json, transcripts/<date>.json.gz, runs/<run>/
  intelligence-age/     same layout; items are named by publication date
  discovery/            how these two podcasts were found, and download.py for their media
```

## Reproduce or experiment

```bash
# Score a saved run
python3 eval/score.py eval/youtube/runs/2026-11-30-granite4.2-3b eval/youtube/info

# Re-run segmentation from the committed transcripts (needs Ollama with the model pulled)
uv run python eval/run.py youtube my-run                      # default model (granite4.2:3b)
uv run python eval/run.py podcast qwen-9b --llm qwen3.5:9b    # any Ollama tag
uv run python eval/run.py youtube split180 --split-seconds 180
python3 eval/score.py eval/youtube/runs/my-run eval/youtube/info

# Look at one item: reference and predicted chapters interleaved, misses marked ✗
python3 eval/score.py eval/podcast/runs/my-run eval/podcast/chapters --align 269
```

`run.py` takes trellis's auto-mode options (`--llm`, `--block-seconds`,
`--window-seconds`, `--split-seconds`, `--min-seconds`), skips items already done so
an interrupted run resumes, and refuses to reuse a run name with different options.
Each run writes `run.json`, which records the options, the LLM and its **Ollama
digest** (a tag like `granite4.2:3b` can be re-pushed; the digest pins the weights),
the git commit and whether `src/`, `pyproject.toml` or `uv.lock` had uncommitted
changes, package versions, the platform, and each item's chapter count, time and any
error. `score.py` prints that header above the scores.

Ollama is not fully deterministic even at temperature 0: chapter titles can change
between runs and, less often, a boundary. Compare changes by more than a point or two
of F1, or repeat a run under another name.

## Scoring

A boundary is any chapter start but the first (0:00, or the first word spoken, isn't
a decision). Predicted and reference boundaries are matched one to one, closest first,
within ±15, ±30 and ±60 s. Recall = matched / reference, precision = matched /
predicted. **±30 s is the headline**: hand-made chapter marks are often 10–20 s off the
spoken transition. `score.py` also prints the median offset of matches and the median
and p90 chapter lengths, predicted vs reference. `--only hand|auto` (YouTube) scores
only videos with hand-written or auto-generated chapters.

## Transcripts

Each `<item>.json.gz` holds trellis's `Segment` dicts (text, times, word timings and
faster-whisper's metadata) plus provenance: the media file's name, size and SHA-256,
the Whisper model and settings, and trellis's transcript cache format. To make them
again, put the media where `sets.py` expects it (or set the `*_DIR` variable named there, e.g. `YOUTUBE_DIR`):

```bash
uv run python eval/transcribe.py youtube            # skips items that have a transcript
uv run python eval/transcribe.py podcast --force    # redo all
```

A matching trellis transcript cache (`<media>_clips/transcript.json`, or
`--cache-dir DIR/<item>/transcript.json`) is reused instead of re-transcribing. A new
transcript changes results (the coarse pass is sensitive to small transcript changes),
so treat re-transcribing as starting a new baseline. Transcribing everything takes
roughly 2 h for the videos, 2 h for `podcast` and about 40 min each for
`talking-real-money` and `intelligence-age` on an Apple Silicon CPU.

## Reference chapters

```bash
eval/youtube/fetch_metadata.sh      # skips videos already fetched; delete info/ to refresh
eval/podcast/fetch_chapters.sh      # EPISODES="279 280" to fetch others
```

`talking-real-money` and `intelligence-age` have no fetch script: their chapter files
were downloaded with the media (`discovery/download.py`, which fetches the episodes
whose dates match `chapters/`) and copied in as `chapters/<date>.json`.

All are snapshots: YouTube chapters and podcast chapter files can be edited later, so
refresh them only deliberately. `podcast/items.json` has each episode's enclosure size;
a local MP3 of the same byte size is the file the chapters were timed against.

## Saved runs

| Run | ±30 s recall / precision / F1 | Notes |
|---|---|---|
| `youtube/runs/2026-11-25-words` | 50% / 48% / 49% | recovered from the 2026-11-25 CLI batch; no timings |
| `youtube/runs/2026-11-30-granite4.2-3b` | 49% / 47% / 48% | first run from the committed transcripts; default options |
| `podcast/runs/2026-11-30-granite4.2-3b` | 32% / 40% / 35% | default options; ~15 min for 10 episodes |
| `talking-real-money/runs/2026-11-30-granite4.2-3b` | 53% / 48% / 51% | default options |
| `intelligence-age/runs/2026-11-30-granite4.2-3b` | 30% / 39% / 34% | default options |
| `youtube/runs/2026-12-14-granite4.2-8b` | 63% / 37% / 46% | `--llm granite4.2:8b`; 469 chapters vs 288 for 3B; ~39 min |
| `podcast/runs/2026-12-14-granite4.2-8b` | 42% / 38% / 40% | `--llm granite4.2:8b`; ~29 min |
| `talking-real-money/runs/2026-12-14-granite4.2-8b` | 64% / 41% / 50% | `--llm granite4.2:8b`; ~10 min |
| `intelligence-age/runs/2026-12-14-granite4.2-8b` | 48% / 39% / 43% | `--llm granite4.2:8b`; ~12 min |
