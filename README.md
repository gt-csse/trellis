# trellis

Carve long-form video (or audio) into topic clips using only the transcript. Nothing
is reframed or re-encoded unless you ask for it.

```
video ──ffmpeg──▶ 16 kHz audio ──faster-whisper──▶ sentences ──▶ ~20 s numbered blocks
      ──mellea/Granite: which block starts each topic?──▶ coarse sections
      ──mellea/Granite: which sentence is the real boundary?──▶ exact times
      ──ffmpeg -c copy──▶ one file per clip + clips.json
```

## Requirements

- `ffmpeg` on `PATH`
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
```

Output goes to `<name>_clips/` next to the input (override with `-o`):
`01-<title>.mp4`, `02-…`, `clips.json`, and `transcript.json`. The transcript is
cached, so later runs with different topics or models skip transcription.

Useful options:

| Flag | Default | Notes |
|---|---|---|
| `--llm` | mellea default (`granite4.2:3b`) | Any Ollama tag, e.g. `granite4.2:8b`, which is more reliable on long videos |
| `--whisper-model` | `small` | `medium` / `large-v3` for better accuracy, `base.en` for speed |
| `--language` | auto-detect | e.g. `en`; skips detection |
| `--block-seconds` | `20` | Granularity of the first pass |
| `--min-seconds` | `30` | In auto mode, shorter sections are merged into a neighbour |
| `--accurate` | off | Re-encode for frame-exact cuts; the default stream copy snaps to keyframes |

## Notes

- The coarse pass sends the whole transcript in one request, with the Ollama context
  window sized to fit (up to 128K tokens, roughly 4–5 hours of speech). A 3B model
  sometimes merges two neighbouring topics. If that happens, rerun or try a larger
  `--llm`.
- Audio is decoded with the `ffmpeg` binary instead of faster-whisper's PyAV path,
  because PyAV 19 breaks faster-whisper 1.2.1.
