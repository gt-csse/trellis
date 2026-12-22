# trellis

Carves long-form video (or audio) into topic-specific clips using **only the transcript**.
It deliberately does no visual analysis or reframing. Clips are re-encoded only when a stream
copy would start at the wrong place (see `--cut`).

## Commands

```bash
uv run trellis <media>                     # auto mode: split whole video by topic
uv run trellis <media> -t "topic" -t ...   # topic mode: extract passages about given topics
uv run trellis <media> --clips clips.json   # cut an existing (e.g. corrected) list; no Whisper or LLM
uv run trellis <media> --dry-run -v        # list clips only, show mellea logs
uv build                                   # sdist + wheel in dist/ (uv_build backend)
uv run pytest                              # unit tests + coverage (add --cov-report=html)
uv run ruff check . && uv run ruff format .  # lint + format (line length 120)
```

Needs `ffmpeg` and `ffprobe` on PATH (the CLI checks for both) and a local Ollama server. Python 3.14, managed with `uv`.

## Layout

- `src/trellis/__init__.py`: public library API (re-exports only; see `__all__`)
- `src/trellis/pipeline.py`: library entry points: `load_transcript` (with cache),
  `find_clips` (segmentation + pause snapping), `load_clips` (read a clips.json), `run`
  (whole pipeline). No printing or
  `sys.exit`; progress goes to the `trellis` logger.
- `src/trellis/cli.py`: Typer app with one command; `main(argv)` runs it (also
  `python -m trellis`), returning normally on success and `--help`, raising
  `SystemExit` (code 2 for usage errors) otherwise. Sets up logging, prints the clip
  list, then cuts
- `src/trellis/transcribe.py`: ffmpeg audio decode → faster-whisper → `Segment`s → `Block`s.
  `Segment` (and `Word`) are our own dataclasses mirroring faster-whisper's, keeping all
  of its metadata (`avg_logprob`, `no_speech_prob`, `tokens`, …) without leaking its types.
- `src/trellis/segment.py`: `Segmenter`, the two-pass LLM topic segmentation via mellea
- `src/trellis/cutting.py`: pause snapping and ffmpeg clip extraction (`cut`)
- `tests/`: pytest suite. The LLM is faked by `FakeSegmenter` (conftest), which
  overrides `Segmenter._ask` with a function of (prompt, schema); `_ask` itself is
  tested against a fake `mellea.start_session`. Whisper and ffmpeg are monkeypatched,
  except one test that cuts a generated clip with the real ffmpeg (skipped without it).
- `eval/`: chapter benchmarks, everything but the media: reference chapters, Whisper
  transcripts (`.json.gz`), `run.py` (segmentation from transcripts, any `--llm`),
  `score.py`, and saved runs with a `run.json` manifest (options, Ollama digest, git
  commit). Sets: `youtube` (49 lectures), `podcast` (Podcasting 2.0 chat show),
  `talking-real-money`, `intelligence-age`. See `eval/README.md`. Not packaged.

Output goes to `<media>_clips/`: numbered clip files, `clips.json`, and `transcript.json`
(cache keyed on `CACHE_FORMAT` + media path + mtime + whisper model + language). Bump
`CACHE_FORMAT` in `pipeline.py` whenever the cached segment shape changes.

## Design decisions and why

- **Small owned codebase over a clipping package.** ClipsAI is effectively unmaintained
  and pins a fragile WhisperX/pyannote/torch stack; FunClip drags in FunASR/ModelScope.
  The goal is to depend only on well-maintained pieces and own a small, readable codebase (about 1,000 lines in `src/trellis/` as of 2026-12).
- **mellea + its default Granite model (`granite4.2:3b` via Ollama)**, not a vendor
  LLM SDK. Picked by the user to stay vendor-neutral and local. Mellea auto-pulls the
  model. Swap models with `--llm <ollama tag>`.
- **The LLM sees numbered blocks, never timestamps.** Segments are grouped into ~20s
  blocks; the model returns block indices. Small models are far more reliable naming an
  index than producing times.
- **Topic mode labels blocks instead of extracting spans (`--topic-method label`, the
  default).** Per window, the JSON schema has one required key per block (`block_37`…)
  whose value is an enum of the topics + "none"; runs of a label become passages, with
  1-block gaps bridged. Compared with asking for start/end spans (`--topic-method span`):
  finds "investing" on the test video (span misses it); on the 49-min video "budget"
  comes out as one clip 0:00–21:50 matching where budgeting is discussed (span: 0–15:35
  plus a fragment), and it drops span's false positive on a passing "ethical trade"
  mention. Costs: ~24s vs ~9s on that video (more output tokens); bridging pulled a
  procurement recap (blocks 134–136) into "budget"; ethics starts ~40s late because the
  intro line sits two blocks before the first labeled block and refinement then looked
  only one block back (since 2026-11-25 it looks back `LOOKBACK_BLOCKS` = 2; not
  re-measured).
- **Intro/outro filtering (topic mode) is in, but ineffective on granite4.2:3b.** "intro"
  and "outro" are offered as extra block labels with broad definitions (outro includes
  recaps, "next up" previews and calls to action, not just sign-offs); `--keep-intro-outro`
  turns this off. Measured on the 49-min video, whose recap is blocks 132–138 and has a
  lesson intro at block 118:
  - 3B, combined with topic labels: only block 138 (subscribe pitch) labeled outro;
    clips unchanged.
  - 3B, separate intro/content/outro pass: same, everything else "content".
  - granite4.1:8b, combined: still labels part of the recap "budget".
  - **granite4.1:8b, separate pass: exactly right** (intro 118, outro 132–138),
    ~12s per 10-min window.
  Conclusion: recap detection needs its own pass and a ≥8B model. **Decision
  (2026-11-23): stay on the 3B model only**; the 8B role pass is not wired in. Revisit
  if recap clips become a problem (it would also fix late topic starts by marking
  lesson intros).
- **Goal: chapters a learner can watch, with granite4.2:3b as the default.** Larger
  models stay a `--llm` option for experimenting. Decided 2026-11-24.
- **Evaluation against YouTube chapters.** 45 of the 49 Google PM certificate videos have
  YouTube chapters (fetched as metadata with `yt-dlp --skip-download`; 20 of them look
  auto-generated because the description has no timestamps). The score is the share of
  chapter starts matched within ±30s. YouTube's own timestamps are often 10–20s off the
  spoken transition, so ±15s is too strict. The data, transcripts, runner and scorer are
  in `eval/`; a change to chapter finding should be scored there before and after.
- **Split check for long chapters (auto mode, `--split-seconds`, default 300).** The
  coarse pass's main error is merging neighbouring topics. For each chapter over the
  threshold, the model first answers "one topic or two?" and gives a title for each.
  If two, it labels every block with one of the two titles, and code fits the single
  best change point. The split is rejected if more than 25% of labels disagree with that
  point or a half would be under `--min-seconds`. Halves are checked recursively, up to
  depth 3.
  - Asking for the split block directly doesn't work: the 3B model names the chapter's
    last block (its "next up…" teaser).
  - Results over all 45 videos at ±30s:

    | | recall | precision |
    |---|---|---|
    | baseline | 47% | 48% |
    | 300s | 51% | 47% |
    | 180s | 51% | 46% |

    At 300s, 16 of the 29 new boundaries match YouTube, and the longest chapters are now
    no longer than YouTube's (p90 6.2 min vs 6.6). 180s adds boundaries without adding
    recall.
  - Costs 2 extra calls per long chapter. On the 49-minute budget video the LLM time goes
    from ~17s to ~59s; the full 49-video batch takes ~16 min with cached transcripts.
  - Fine distinctions remain merged, e.g. "budget components" vs "creating a budget".
- **Two passes.** Pass 1 picks the block where each topic starts/ends.
  Pass 2 shows only the sentences in the two blocks around each boundary and asks for the
  exact sentence. Without pass 2, a sentence from one topic bled into the next clip,
  because block edges rarely line up with topic changes.
- **Repair LLM output instead of trusting it.** In auto mode only start blocks are used;
  each section runs to the next start, which guarantees no gaps or overlaps. Sections
  under `--min-seconds` fold into a neighbour. In topic mode, titles must match a
  requested topic (case-insensitive), ranges are clamped, and overlaps are merged.
- **Structured output via pydantic `format=` with `strategy=None`.** There are no
  requirements to validate, so mellea's rejection sampling only added a progress bar.
- **The coarse pass runs in ~10-minute windows (`--window-seconds`, default 600).** On a
  49-min video (~12K-token transcript) a single call hit mellea's 300s Ollama request
  timeout (`httpx.ReadTimeout`). Measured cause: with thinking on, granite4.2:3b reasoned
  past the timeout; with thinking off it looped, emitting the same section forever.
  Windows answer in 2–5s each. In auto mode, a section "starting" at a window's first
  block is dropped as a windowing artifact (a real topic change exactly there is lost).
- **Thinking is off (`ModelOption.THINKING: False`).** granite4.2 is a thinking model and
  Ollama enables thinking by default. Thinking *does* improve recall on short inputs
  (on the test video it finds "investing", which thinking-off misses), but even on
  10-minute windows 3 of 5 calls spent 8K tokens reasoning without answering (~6 min
  total). Off is fast and always answers; the cost is lower recall in topic mode.
- **Output is capped**: `maxItems: 12` sections per window in the JSON schema (stops
  repetition loops) and `MAX_ANSWER_TOKENS` 1024 (passed as `ModelOption.MAX_NEW_TOKENS`). An unparseable window is skipped with a
  warning rather than failing the run.
- **Ollama context window is set explicitly** (`ModelOption.CONTEXT_WINDOW`, sized
  from prompt length, max 128K). Ollama's default is small and would silently truncate
  long transcripts.
- **Audio is decoded with the ffmpeg CLI, not faster-whisper's PyAV path.** PyAV 19
  removed `metadata_errors`, which crashes faster-whisper 1.2.1. Decoding with ffmpeg to
  16 kHz mono float32 sidesteps the whole PyAV version churn.
- **Cuts go in the pause between sentences, found from Whisper word timings**
  (`word_timestamps=True`, `snap_to_pauses` in `cutting.py`). Whisper segment timestamps
  abut, so there's no gap between sentences to cut in; the gap between one segment's
  last word and the next segment's first word is the pause, and we cut at its middle.
  About 28% of chapter edges fall where Whisper split a sentence with no pause; those
  move to the nearest pause after a word ending in `.?!`, up to 6s away
  (`max_shift`). With that, 293 of 294 chapter cuts on the 49 videos sit in a pause.
  An energy-based detector on the decoded audio was tried first and worked (median
  cut level went from -5 dB to -30 dB below speech level), but it was dropped as more
  code than the word timings, which Whisper already provides. Turning word timings on
  required re-transcribing (cache format 3); that's acceptable, since re-transcribing
  during development is expected.
- **`--cut auto` (default) chooses stream copy or re-encode per clip.**
  - Keyframes in the test videos are ~3.5s apart, up to 10s, and `-c copy` starts at
    the keyframe before the cut, so a copied clip can open on several seconds of the
    previous topic (8.8s extra on the test video).
  - `auto` copies a clip only if a keyframe is within 0.25s before its start; otherwise
    it re-encodes. libx264 `-preset fast` runs at ~17x real time on 720p, so a whole
    49-minute video takes ~3 minutes.
  - Audio-only files are always copied (their frames are ~25ms), except lossless
    `.wav`/`.flac`/`.aiff`, which are always re-encoded (cheap and exact; a copied FLAC
    keeps the source's header and reports the wrong duration).
  - When re-encoding, ffmpeg picks the container's default codecs, with `-preset fast`
    only when there's a video stream, so `.mp3`/`.flac` outputs work.
  - Audio files' cover art is an attached-picture video stream: `V:0` in ffprobe skips
    it (so it doesn't count as video), and re-encoding passes `-c:v copy` so it isn't
    dropped.
  - Every clip gets `-metadata title=<clip title>` and `track=<i>/<n>` and
    `-map_chapters -1`. Without them each clip kept the source's title (all clips of a
    podcast looked identical in a player) and a copy of all its chapter marks.
  - `--cut copy` and `--cut encode` force one method. They replace `--accurate`.

## Status / history

- 2026-11-23: initial implementation (commit `dfcb148`, branch `feat/topic-clipper`).
  Verified end to end on a 2-minute synthetic 3-topic video (macOS `say` + ffmpeg
  testsrc): auto and topic modes both produced correct sections and boundaries, and an
  absent topic correctly returned nothing.
- 2026-11-23: `Segment` changed from a `(start, end, text)` tuple to a dataclass that keeps
  all faster-whisper segment metadata, so later steps (e.g. confidence filtering) can use
  it. Cache format bumped to 2; old caches re-transcribe automatically.
- 2026-11-23: fixed timeout on a 49-min real video (Google PM certificate "How to Create
  a Project Budget"): windowed coarse pass, thinking off, capped output, and merging of
  same-topic clips that overlap after refinement. That video now runs in ~18s with a
  cached transcript; auto mode gives a sensible 7-chapter split.
- 2026-11-23: topic mode switched to per-block labeling (prototype, compared against
  span extraction on both videos; see design decisions). Span method kept behind
  `--topic-method span`.
- 2026-11-23: added intro/outro labels to topic mode (`--keep-intro-outro` to disable).
  Works only marginally on the 3B model; see design decisions for the 8B comparison.

- 2026-11-23: crash test, auto mode `--dry-run` on all 49 videos (18.3 h): no failures,
  no skipped windows.
- 2026-11-25: added the split check for long auto-mode chapters (see design decisions).
- 2026-11-25: chapter and passage starts may now move back up to 2 blocks
  (`LOOKBACK_BLOCKS`; auto mode never crosses the previous chapter's first block). Cuts
  go in pauses found from word timings (cache format 3), and `--cut auto|copy|encode`
  replaces `--accurate`, which also fixes the audio-only cutting bug. All 15 cut
  combinations (test video plus mp3/m4a/wav/flac × 3 modes) produce clips of the
  planned length.
  - The re-transcribed test video now gives 2 chapters instead of 3, on both old and
    new code. Word timestamps change Whisper's segments slightly, and the 3B coarse
    pass merges two topics on the new block edges. That shows how sensitive the coarse
    pass is to small changes in its input.
  - All 49 videos re-transcribed (format 3) and re-run in auto mode: no failures.
    At ±30s, recall 50%, precision 48%, F1 49% (288 boundaries), versus 51/47/49
    for the split check on format-2 transcripts. Lookback plus new transcripts is a
    wash on boundary accuracy (±15s dropped 35→32% recall).
  - Pause check on the 294 chapter cuts: 211 (72%) sit in a real word gap (median
    0.8s wide, median 0.4s from the nearest word; 190 follow `.?!`). The other 83
    sit on a Whisper segment edge with no pause at all: Whisper split mid-sentence
    ("classic structure | follows a…"), so the clip opens mid-sentence. For those,
    the nearest pause after `.?!` is a median 2.4s away (55 within 3s, 80 within 6s).
  - Fixed: zero-gap edges now move to the nearest pause after `.?!` within 6s.
    Re-snapping all 49 clip lists: 293 of 294 cuts in a pause (272 after `.?!`);
    82 moved, median 2.5s (35 earlier, 47 later); the one left has no sentence end
    within 6s. A full auto-mode cut of the 52-min Agile video took 150s, and every
    clip has its planned length.
  - Planned next: overlapping windows, then validate-and-repair or voting if the numbers still call
    for them.

- 2026-11-25: split into a library (`trellis.run`, `load_transcript`, `find_clips`,
  `cut`) and a thin CLI. mellea's INFO logs are now off by default for library callers
  too (`MELLEA_LOGS_LEVEL` defaults to WARNING; `-v` turns them on).

- 2026-11-25: pytest suite (89 tests, <1s) with pytest-cov; 100% line and branch
  coverage. Tests check behaviour, not LLM quality: chapter accuracy is still measured
  by the YouTube-chapter evaluation.

- 2026-11-25: renamed `cut.py` to `cutting.py`, so the module no longer shares a name
  with the re-exported `trellis.cut` function.

- 2026-11-25: review fixes. Keyframe times fall back to `best_effort_timestamp_time`
  when ffprobe reports `pts_time` "N/A"; a clip before the first keyframe is encoded;
  clip edges snap to the boundary whose segment start *or end* is closest (a topic
  passage ending on a short "Okay." kept it); the CLI checks for ffprobe and rejects
  non-positive durations; an unreadable transcript cache is re-transcribed and the
  cache is written atomically; unknown `topic_method` raises; repeated `main()` calls
  don't duplicate log lines. mellea is quieted by setting the "mellea" logger to
  WARNING before mellea is first imported, instead of writing `MELLEA_LOGS_LEVEL` into
  `os.environ` (`-v` sets that logger to INFO). Re-snapping the 49 videos' chapters
  gives the same result as before (293 of 294 cuts in a pause).

- 2026-11-25: GitHub Actions CI (`.github/workflows/ci.yml`): `ruff` and `pytest` jobs
  gate merges; `coverage (informational)` has `continue-on-error: true` and only
  attaches its HTML/XML reports to the run as an artifact (by request: coverage must
  never block a merge, and reports must not go to a coverage service). The lint job
  installs only the dev group. Action versions: checkout v7, setup-uv v10.4.0 (it has no moving `v10` tag),
  upload-artifact v7.

- 2026-11-25: `build` CI job: `uv build --no-sources` (the wheel is built from the
  sdist, so a file missing from the sdist fails), then the wheel is installed in an
  isolated env and `trellis --help`, `python -m trellis` and `import trellis` are run;
  `dist/` is attached as an artifact. Building showed `pydantic` was imported directly
  but only arrived through mellea; it is now a declared dependency.

- 2026-11-25: CalVer releases (`.github/workflows/release.yml`). Trigger: `workflow_run`
  after CI completes on `main` with success for a push (a merge), so a release only
  follows green CI; `concurrency: release` stops two merges taking the same number.
  `.github/scripts/next-version.sh` prints `YYYY.M.N` (PEP 440, no zero padding; N =
  1 + the highest `v<year>.<month>.N` tag, numeric). The version goes into
  `pyproject.toml` only inside the runner (`uv version --frozen`, no relock) and is
  never committed: `uv_build` needs a static version, and committing back would mean
  bot commits on a protected `main`. A commit that already has a `v*` tag is skipped
  (re-runs don't make a second release). `gh release create --generate-notes` makes
  the tag and release with `dist/*`. Nothing goes to PyPI. Because `workflow_run` only
  uses workflow files from the default branch, this can't run from a PR; the first
  release happens on the merge that adds it.

- 2026-11-30: audio support checked on podcasts (Podcasting 2.0 episodes: 90–105 min,
  96 kbps MP3, PNG cover art, ID3 tags, no chapters). Added per-clip title/track tags,
  cover art kept on re-encode, chapters dropped (see the `--cut` decision). Episode 269
  (92 min): 11 min total on CPU (transcription ~10), 1022 segments → 231 blocks → 18
  chapters, median 2.7 min; stream-copying all 18 clips takes ~2s, each within 0.04s of
  plan.
  - Scored against the shows' own `podcast:chapters` files at ±30s (videos: 48% F1):
    Podcasting 2.0 (free-form chat, 10 episodes) 35%; Talking Real Money (personal
    finance, 10) 51%; The Intelligence Age (AI interviews, 10) 34%. The user judged
    the Podcasting 2.0 chat show not representative of course material. A fourth show
    (Skin Anarchy) was dropped: its chapter marks sit in a speech pause no more often
    than random times, and spot checks put them mid-sentence.
  - On Podcasting 2.0, 25 chapters over 7 min hold 89 of 212 missed breaks. The split
    check split 9 of 59 long chapters: 24 times the model answered "one topic", 22
    times it named two topics but gave every block the same label, and 4 splits were
    rejected because only the last block (the "next up…" teaser) got the second label.
    An earlier run blamed a reverse labeling (second title first) for episode 269's
    24-min chapter; in this run the model simply said "one topic". The prompts say
    "video lesson" and "teach", which may not fit conversations (untested).
- 2026-12-01: `eval/` added (PR #5, release v2026.12.1): reference chapters, gzipped
  Whisper transcripts, runner, scorer and the 2026-11-30 granite4.2:3b baselines for
  four sets. ±30s F1: youtube 48%, podcast 35%, talking-real-money 51%,
  intelligence-age 34%. `eval/discovery/` records how the educational podcasts were
  found in the Podcast Index catalog.
- 2026-12-14: CLI moved from argparse to Typer, by request. Same flags and defaults;
  `--cut` and `--topic-method` choices come from `CUT_MODES` / `TOPIC_METHODS` as
  `Literal` types; switches are single flags (no `--no-…` forms). Differences: Typer's
  help and error format, and `main()` returns instead of exiting 0 after `--help`.
  Adds typer (plus rich, shellingham) as dependencies.

## Known limitations / next steps

- **Topic-mode recall**: per-block labeling (now default) fixed the misses seen with span
  extraction. Remaining ideas, untested:
  1. mellea IVR: `simple_validate` checks for well-formed window answers plus
     `RepairTemplateStrategy` to retry once with the failure reason. Note that plain
     `RejectionSamplingStrategy` retries are useless at temperature 0 (same output).
     IVR helps structural failures; it can't detect a missed topic without a good
     validator.
  2. A larger `--llm` (e.g. `granite4.2:8b`).
- `granite4.2:3b` occasionally merges two adjacent topics. On the test video this
  depends on the transcript, not on load or luck: the format-2 transcript always gave 3
  chapters, and the format-3 one (word timestamps) always gives 2, with both old and
  new code. The split check doesn't catch it there, because the merged chapter (78s)
  is under `--split-seconds`.
- Clips from earlier runs stay in the output dir; a run with different topics adds files
  next to them rather than replacing them.
- faster-whisper runs on CPU on Apple Silicon (`device="auto"`); CTranslate2 suggests an
  experimental MPS backend that may be ~2x faster.
