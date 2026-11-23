"""Topic segmentation over a block-numbered transcript, via mellea.

Two passes:
1. Coarse: the whole transcript as numbered ~20s blocks; the model names the
   block where each topic starts (and, in topic mode, ends).
2. Refine: for each boundary, the model sees only the sentences in the two
   blocks around it and picks the exact sentence where the topic changes.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, Field

from .transcribe import Block, Segment


class _Section(BaseModel):
    title: str = Field(description="Short descriptive title for this section")
    start_block: int = Field(description="Block number where the section starts")
    end_block: int = Field(description="Block number where the section ends (inclusive)")


class _Sections(BaseModel):
    sections: list[_Section]


class _Line(BaseModel):
    line: int = Field(description="The chosen line number")


@dataclass
class Clip:
    title: str
    start: float
    end: float


AUTO_PROMPT = """\
Below is a transcript of a long video, split into numbered blocks.
Divide the WHOLE transcript into sections, one per distinct topic, in order.
Start a new section only where the subject of discussion clearly changes.
Each section needs a short, specific title and the block numbers where it starts and ends.
The first section starts at block 0 and the last ends at block {last}.

Transcript:
{transcript}"""

TOPIC_PROMPT = """\
Below is a transcript of a long video, split into numbered blocks.
Find every passage that is substantially about one of these topics:
{topics}

For each passage give the topic it matches (use the topic text exactly as written above)
and the block numbers where the passage starts and ends. A topic may have several passages
or none. Do not include passages that only mention a topic in passing.

Transcript:
{transcript}"""

FIRST_LINE_PROMPT = """\
These numbered transcript lines contain the point where the speaker starts talking about:
"{topic}"
Which line number is the FIRST line about that topic? Include any line that introduces
or announces the topic (for example "Next, let's talk about ...").

{lines}"""

LAST_LINE_PROMPT = """\
These numbered transcript lines contain the point where the speaker stops talking about:
"{topic}"
Which line number is the LAST line about that topic?

{lines}"""


class Segmenter:
    def __init__(self, model_id: str | None = None):
        self.model_id = model_id
        self._session = None
        self._ctx = 0

    def segment(
        self, blocks: list[Block], topics: list[str] | None = None, min_seconds: float = 30.0
    ) -> list[Clip]:
        """Ask the LLM for sections, repair its answer, then sharpen the boundaries."""
        if not blocks:
            return []
        transcript = render(blocks)
        if topics:
            bullet_list = "\n".join(f"- {t}" for t in topics)
            prompt = TOPIC_PROMPT.format(topics=bullet_list, transcript=transcript)
            raw = self._ask(prompt, _Sections).sections
            return self._refine_topics(_clean_topic(raw, blocks, topics), blocks)
        prompt = AUTO_PROMPT.format(last=blocks[-1].index, transcript=transcript)
        raw = self._ask(prompt, _Sections).sections
        return self._refine_auto(_clean_auto(raw, blocks, min_seconds), blocks)

    # -- pass 2 ---------------------------------------------------------------

    def _refine_auto(self, spans: list[tuple[str, int, int]], blocks: list[Block]) -> list[Clip]:
        starts = [blocks[0].start] + [
            self._first_line(title, blocks[a - 1].segments + blocks[a].segments, blocks[a].start)
            for title, a, _ in spans[1:]
        ]
        ends = starts[1:] + [blocks[-1].end]
        return [Clip(title, s, e) for (title, _, _), s, e in zip(spans, starts, ends)]

    def _refine_topics(self, spans: list[tuple[str, int, int]], blocks: list[Block]) -> list[Clip]:
        clips = []
        for title, a, b in spans:
            near_a = (blocks[a - 1].segments if a > 0 else []) + blocks[a].segments
            near_b = blocks[b].segments + (blocks[b + 1].segments if b + 1 < len(blocks) else [])
            start = self._first_line(title, near_a, blocks[a].start)
            end = self._last_line(title, near_b, blocks[b].end)
            clips.append(Clip(title, start, max(end, start + 1.0)))
        return clips

    def _first_line(self, topic: str, segs: list[Segment], fallback: float) -> float:
        i = self._pick(FIRST_LINE_PROMPT, topic, segs)
        return segs[i][0] if i is not None else fallback

    def _last_line(self, topic: str, segs: list[Segment], fallback: float) -> float:
        i = self._pick(LAST_LINE_PROMPT, topic, segs)
        return segs[i][1] if i is not None else fallback

    def _pick(self, template: str, topic: str, segs: list[Segment]) -> int | None:
        if len(segs) < 2:
            return None
        lines = "\n".join(f"[{i}] {t}" for i, (_, _, t) in enumerate(segs))
        i = self._ask(template.format(topic=topic, lines=lines), _Line).line
        return i if 0 <= i < len(segs) else None

    # -- LLM ------------------------------------------------------------------

    def _ask[T: BaseModel](self, prompt: str, schema: type[T]) -> T:
        from mellea import start_session
        from mellea.backends.model_options import ModelOption
        from mellea.stdlib.context import SimpleContext

        # Ollama's default context is small; size it to the prompt (~3 chars/token,
        # conservatively) plus room for the answer, so long transcripts aren't
        # silently truncated. Reuse the session unless a bigger window is needed.
        need = min(131072, max(8192, len(prompt) // 3 + 4096))
        if self._session is None or need > self._ctx:
            kwargs = {"model_id": self.model_id} if self.model_id else {}
            self._session = start_session(
                ctx=SimpleContext(),
                model_options={ModelOption.CONTEXT_WINDOW: need, ModelOption.TEMPERATURE: 0.0},
                **kwargs,
            )
            self._ctx = need
        # No requirements to validate against, so skip rejection sampling (and its
        # progress bar); the pydantic schema already constrains the output.
        result = self._session.instruct(prompt, format=schema, strategy=None)
        return schema.model_validate_json(str(result))


def render(blocks: list[Block]) -> str:
    return "\n".join(f"[{b.index}] ({_mmss(b.start)}) {b.text}" for b in blocks)


def _clean_auto(
    raw: list[_Section], blocks: list[Block], min_seconds: float
) -> list[tuple[str, int, int]]:
    """Trust only the start blocks: each section runs until the next one starts.

    This guarantees full coverage with no gaps or overlaps, whatever end
    blocks the model reported. Returns (title, start_block, end_block).
    """
    last = blocks[-1].index
    starts: dict[int, str] = {}
    for s in raw:
        if 0 <= s.start_block <= last:
            starts.setdefault(s.start_block, s.title.strip())
    if 0 not in starts:
        starts[0] = starts.pop(min(starts)) if starts else "Full video"

    ordered = sorted(starts.items())
    spans: list[tuple[str, int, int]] = []
    for i, (a, title) in enumerate(ordered):
        b = ordered[i + 1][0] - 1 if i + 1 < len(ordered) else last
        if spans and blocks[b].end - blocks[a].start < min_seconds:
            spans[-1] = (spans[-1][0], spans[-1][1], b)  # too short: fold into previous
        else:
            spans.append((title, a, b))
    if len(spans) > 1 and blocks[spans[0][2]].end - blocks[0].start < min_seconds:
        first = spans.pop(0)  # short intro: fold into the first real section
        spans[0] = (spans[0][0], first[1], spans[0][2])
    return spans


def _clean_topic(
    raw: list[_Section], blocks: list[Block], topics: list[str]
) -> list[tuple[str, int, int]]:
    """Keep passages that name a requested topic; merge overlapping ones per topic."""
    last = blocks[-1].index
    by_lower = {t.lower(): t for t in topics}
    ranges: dict[str, list[list[int]]] = {}
    for s in raw:
        topic = by_lower.get(s.title.strip().lower())
        a, b = sorted((s.start_block, s.end_block))
        if topic is None or b < 0 or a > last:
            continue
        ranges.setdefault(topic, []).append([max(a, 0), min(b, last)])

    spans: list[tuple[str, int, int]] = []
    for topic, rs in ranges.items():
        rs.sort()
        merged = [rs[0]]
        for a, b in rs[1:]:
            if a <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        spans += [(topic, a, b) for a, b in merged]
    return sorted(spans, key=lambda s: s[1])


def _mmss(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"
