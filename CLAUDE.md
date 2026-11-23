# trellis

Carves long-form video (or audio) into topic-specific clips using **only the transcript**.
It deliberately does no visual analysis, reframing or re-encoding (unless `--accurate`).

## Commands

```bash
uv run trellis <media>                     # auto mode: split whole video by topic
uv run trellis <media> -t "topic" -t ...   # topic mode: extract passages about given topics
uv run trellis <media> --dry-run -v        # list clips only, show mellea logs
```

Needs `ffmpeg` on PATH and a local Ollama server. Python 3.14, managed with `uv`.

## Layout

- `src/trellis/__init__.py`: CLI (`main`), transcript cache, output listing
- `src/trellis/transcribe.py`: ffmpeg audio decode → faster-whisper → `Segment`s → `Block`s
- `src/trellis/segment.py`: `Segmenter`, the two-pass LLM topic segmentation via mellea
- `src/trellis/cut.py`: ffmpeg clip extraction

Output goes to `<media>_clips/`: numbered clip files, `clips.json`, and `transcript.json`
(cache keyed on media path + mtime + whisper model + language).

## Design decisions and why

- **Small owned codebase over a clipping package.** ClipsAI is effectively unmaintained
  and pins a fragile WhisperX/pyannote/torch stack; FunClip drags in FunASR/ModelScope.
  The goal is to depend only on well-maintained pieces and own ~300 readable lines.
- **mellea + its default Granite model (`granite4.2:3b` via Ollama)**, not a vendor
  LLM SDK. Picked by the user to stay vendor-neutral and local. Mellea auto-pulls the
  model. Swap models with `--llm <ollama tag>`.
- **The LLM sees numbered blocks, never timestamps.** Segments are grouped into ~20s
  blocks; the model returns block indices. Small models are far more reliable naming an
  index than producing times.
- **Two passes.** Pass 1 (whole transcript) picks the block where each topic starts/ends.
  Pass 2 shows only the sentences in the two blocks around each boundary and asks for the
  exact sentence. Without pass 2, a sentence from one topic bled into the next clip,
  because block edges rarely line up with topic changes.
- **Repair LLM output instead of trusting it.** In auto mode only start blocks are used;
  each section runs to the next start, which guarantees no gaps or overlaps. Sections
  under `--min-seconds` fold into a neighbour. In topic mode, titles must match a
  requested topic (case-insensitive), ranges are clamped, and overlaps are merged.
- **Structured output via pydantic `format=` with `strategy=None`.** There are no
  requirements to validate, so mellea's rejection sampling only added a progress bar.
- **Ollama context window is set explicitly** (`ModelOption.CONTEXT_WINDOW`, sized
  from prompt length, max 128K). Ollama's default is small and would silently truncate
  long transcripts.
- **Audio is decoded with the ffmpeg CLI, not faster-whisper's PyAV path.** PyAV 19
  removed `metadata_errors`, which crashes faster-whisper 1.2.1. Decoding with ffmpeg to
  16 kHz mono float32 sidesteps the whole PyAV version churn.
- **Cuts use `-c copy` by default** (fast, lossless, snaps to keyframes) with a 0.5s pad.
  `--accurate` re-encodes with libx264/aac for frame-exact boundaries.

## Status / history

- 2026-11-23: initial implementation (commit `dfcb148`, branch `feat/topic-clipper`).
  Verified end to end on a 2-minute synthetic 3-topic video (macOS `say` + ffmpeg
  testsrc): auto and topic modes both produced correct sections and boundaries, and an
  absent topic correctly returned nothing.

## Known limitations / next steps

- Not yet tested on a real long-form video. Pass 1 sends the whole transcript in one
  request; quality from a 3B model on hours of text is unproven.
- `granite4.2:3b` occasionally merges two adjacent topics (seen 1 in ~5 auto runs);
  a rerun or `--llm granite4.2:8b` is the current mitigation.
- No tests yet. The cleanup functions (`_clean_auto`, `_clean_topic`, `to_blocks`) are
  pure and are the obvious first unit-test targets.
- faster-whisper runs on CPU on Apple Silicon (`device="auto"`); CTranslate2 suggests an
  experimental MPS backend that may be ~2x faster.
