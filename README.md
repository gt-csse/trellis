# trellis

Carve long-form video (or audio) into topic clips using only the transcript. Nothing
is reframed, and clips are re-encoded only when a stream copy would start in the wrong place.

```
video ──ffmpeg──▶ 16 kHz audio ──faster-whisper──▶ sentences ──▶ ~20 s numbered blocks
      ──mellea/Granite: which block starts each topic?──▶ coarse sections
      ──mellea/Granite: which sentence is the real boundary?──▶ exact times
      ──word timings: cut in the pause between sentences──▶ cut points
      ──ffmpeg──▶ one file per clip + clips.json
```

## Requirements

- `ffmpeg` and `ffprobe` on `PATH` (they normally come together; the CLI checks for both)
- [Ollama](https://ollama.com) running locally. On first use mellea pulls its default
  model (currently `granite4.2:3b`) automatically.

## Usage

```bash
# Split the whole video into topical sections
uv run trellis talk.mp4

# Only pull out passages about specific topics (repeat -t)
uv run trellis talk.mp4 -t "pricing" -t "hiring plans"

# Just list the clips (writes clips.json, no cutting)
uv run trellis talk.mp4 --dry-run

# Cut from a clip list you already have, such as a corrected one
uv run trellis talk.mp4 --clips "talk reviewed/clips.json"
```

Output goes to `<name>_clips/` next to the input (override with `-o`):
`01-<title>.mp4`, `02-…`, `clips.json`, and `transcript.json`. The transcript is
cached, so later runs with different topics or models skip transcription.

With `--clips`, nothing is transcribed and no model is used: the listed clips are cut as
they are, into the folder the list is in (override with `-o`). The list itself is not
changed. Don't use `-o` on its own to point at a folder holding a corrected list: without
`--clips`, trellis finds the clips again and overwrites that folder's `clips.json`.

Audio files (podcasts, lectures: `.mp3`, `.m4a`, `.wav`, `.flac`, …) work the same way
and give clips in the same format. Each clip is tagged with its own title and track
number (`3/18`); other tags such as artist, album and cover art carry over from the
source, and the source's chapter marks are dropped. A 92-minute podcast takes about 11
minutes on an Apple Silicon CPU, most of it transcription.

Useful options:

| Flag | Default | Notes |
|---|---|---|
| `--clips` | | Cut the clips in this `clips.json` instead of finding them; only `--out`, `--cut` and `--dry-run` apply |
| `--llm` | mellea default (`granite4.2:3b`) | Any Ollama tag, e.g. `granite4.2:8b`. Larger models are not yet benchmarked; see `eval/` |
| `--whisper-model` | `small` | `medium` / `large-v3` for better accuracy, `base.en` for speed |
| `--language` | auto-detect | e.g. `en`; skips detection |
| `--block-seconds` | `20` | Granularity of the first pass |
| `--window-seconds` | `600` | How much transcript goes to the LLM per request; small models degrade on long inputs |
| `--topic-method` | `label` | Topic mode: `label` classifies every block; `span` asks for start/end ranges (lower recall) |
| `--keep-intro-outro` | off | Topic mode: let agenda, recap and sign-off blocks count toward topics (filtering is only reliable with an 8B+ model) |
| `--split-seconds` | `300` | In auto mode, chapters longer than this are checked for a second topic and split if found (`0` turns it off) |
| `--min-seconds` | `30` | In auto mode, shorter sections are merged into a neighbour |
| `--cut` | `auto` | `auto` stream-copies a video clip when a keyframe sits at its start and re-encodes it otherwise; audio clips are always copied, except lossless `.wav`/`.flac`/`.aiff`, which are re-encoded; `copy` is fastest but video clips start at the previous keyframe (often seconds early); `encode` always re-encodes |

## As a library

```python
import trellis

# The whole pipeline, as the CLI runs it (same defaults, same output dir)
result = trellis.run("talk.mp4", ["pricing"], cut_mode="auto", llm="granite4.2:8b")
result.clips  # [Clip(title, start, end), …]
result.files  # cut clip paths ([] with dry_run=True)

# Or step by step
segments = trellis.load_transcript("talk.mp4", cache="talk_clips/transcript.json")
clips = trellis.find_clips(segments)  # auto mode; pass topics for topic mode
trellis.cut("talk.mp4", clips, "talk_clips", mode="encode")

# Or cut from an existing list
trellis.cut("talk.mp4", trellis.load_clips("talk reviewed/clips.json"), "talk reviewed")
```

`find_clips` takes the same options as the CLI flags, as keyword arguments
(`block_seconds`, `split_seconds`, `topic_method`, …). Progress goes to the
`trellis` logger, so nothing is printed unless you configure logging.

To show a progress bar, pass `run` a function; it is called with the stage
(`"transcribe"`, `"find"` or `"cut"`) and the share of that stage done, 0 to 1:

```python
trellis.run("talk.mp4", progress=lambda stage, share: print(f"{stage} {share:.0%}"))
```

`load_transcript`, `find_clips` and `cut` take `progress` too, called with the share alone.

## Evaluation

`eval/` benchmarks chapter finding against human or publisher chapter marks: 49
YouTube lectures and three podcast sets, with reference chapters, Whisper transcripts,
a runner, a scorer and saved runs, everything except the media itself. Chapters come
from the transcript alone, so any run can be repeated, or another Ollama model tried,
without the media:

```bash
uv run python eval/run.py youtube my-run --llm granite4.2:8b
python3 eval/score.py eval/youtube/runs/my-run eval/youtube/info
```

Current baselines (granite4.2:3b, ±30 s boundary F1): YouTube lectures 48%, podcasts
34–51%. See [`eval/README.md`](eval/README.md).

## Tests

```bash
uv build                                        # sdist and wheel in dist/
uv run pytest                                   # tests + terminal coverage report
uv run pytest --cov-report=html                 # also writes htmlcov/index.html
uv run pytest --cov-report=xml                  # coverage.xml, for CI
uv run ruff check . && uv run ruff format .     # lint and format
```

The tests need neither Ollama nor Whisper: the LLM, transcription and (mostly) ffmpeg
are faked. One test cuts a small generated video with the real ffmpeg and is skipped
if it isn't installed.

CI (`.github/workflows/ci.yml`) runs on every pull request and on pushes to `main`:

| Job | Gates a merge? | What it does |
|---|---|---|
| `ruff` | yes | `ruff check` and `ruff format --check` |
| `pytest` | yes | the test suite, with ffmpeg installed |
| `build` | yes | `uv build` (sdist, then the wheel from the sdist), installs the wheel in a clean environment and runs `trellis --help`, `python -m trellis` and `import trellis`; the built files are attached to the run as the `dist` artifact |
| `coverage (informational)` | no | tests with coverage; the HTML and XML reports are attached to the run as the `coverage-report` artifact (kept 14 days), and a summary table goes on the run page. Nothing is uploaded to a coverage service. |

To make `ruff`, `pytest` and `build` block merges, mark them as required status checks in the
branch protection rules for `main`; leave the coverage job unrequired.

## Releases

Every merge to `main` makes a release once CI passes on it
(`.github/workflows/release.yml`). Versions are CalVer, `YYYY.M.N`: N counts releases
in that month, from 0 (`2026.11.0`, `2026.11.1`, …, then `2026.12.0`). The workflow tags
the merge commit `v<version>` and creates a GitHub Release with the wheel and sdist
attached and notes generated from the merged PRs. Nothing is published to PyPI.

The version exists only in the tag: it is written into `pyproject.toml` inside the
workflow for the build and never committed, so the `version` in `pyproject.toml` on
`main` is a placeholder and local builds carry it.

## Notes

- The transcript is sent in ~10-minute windows; a 3B model given a whole long
  transcript at once either times out or loops. A 3B model still sometimes merges two
  neighbouring topics in auto mode. Rerunning rarely helps: the LLM runs at temperature
  0, so chapter boundaries usually come out the same, though Ollama isn't fully
  deterministic and titles can vary slightly between runs. Try a larger `--llm` instead.
- Audio is decoded with the `ffmpeg` binary instead of faster-whisper's PyAV path,
  because PyAV 19 breaks faster-whisper 1.2.1.
