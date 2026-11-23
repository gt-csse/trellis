"""Topic segmentation over a block-numbered transcript, via mellea.

Two passes:
1. Coarse: the transcript as numbered ~20s blocks, sent in ~10-minute windows.
   Auto mode: the model names the block where each topic starts.
   Topic mode (default "label" method): the model labels every block with one of
   the requested topics or "none"; runs of a label become passages. The older
   "span" method (model returns start/end blocks) is kept for comparison.
2. Refine: for each boundary, the model sees only the sentences in the two
   blocks around it and picks the exact sentence where the topic changes.

Windowing matters: given a whole 50-minute transcript (~12K tokens) in one call,
granite4.2:3b either reasons past the request timeout (thinking on) or loops,
emitting the same section forever (thinking off). 10-minute windows answer in
a few seconds each.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from pydantic import BaseModel, Field, ValidationError

from .transcribe import Block, Segment

# Hard cap on sections per window. Enforced in the JSON schema (maxItems), so a
# model that starts repeating itself is cut off instead of running until timeout.
MAX_SECTIONS_PER_WINDOW = 12
# Backstop on answer length; a full 12-section answer is ~400 tokens.
MAX_ANSWER_TOKENS = 1024


class _Section(BaseModel):
    title: str = Field(description="Short descriptive title for this section")
    start_block: int = Field(description="Block number where the section starts")
    end_block: int = Field(description="Block number where the section ends (inclusive)")


class _Sections(BaseModel):
    sections: list[_Section] = Field(max_length=MAX_SECTIONS_PER_WINDOW)


class _Line(BaseModel):
    line: int = Field(description="The chosen line number")


@dataclass
class Clip:
    title: str
    start: float
    end: float


AUTO_PROMPT = """\
Below is part of a transcript of a long video, split into numbered blocks.
Divide ALL of it into sections, one per distinct topic, in order.
Start a new section only where the subject of discussion clearly changes.
Each section needs a short, specific title and the block numbers where it starts and ends.
The first section starts at block {first} and the last ends at block {last}.

Transcript:
{transcript}"""

TOPIC_PROMPT = """\
Below is part of a transcript of a long video, split into numbered blocks.
Find every passage that is substantially about one of these topics:
{topics}

For each passage give the topic it matches (use the topic text exactly as written above)
and the block numbers where the passage starts and ends. A topic may have several passages
or none. Do not include passages that only mention a topic in passing.

Transcript:
{transcript}"""

NONE = "none"
INTRO = "intro"
OUTRO = "outro"

LABEL_PROMPT = """\
Below is part of a transcript of a long video, split into numbered blocks.
Topics:
{topics}

For EVERY block, choose the topic that block is mainly about, using the topic text exactly
as written above. Judge by meaning, not exact words: a block can be about a topic without
naming it.{framing}
Answer "none" if the block is not mainly about any of the topics.

Transcript:
{transcript}"""

# Intro/outro blocks mention topics without teaching them (e.g. "today we'll cover
# budgets…", "we learned all about budgets…"), which produced short, redundant clips.
# A small model goes by these definitions more than by the label names, so "outro"
# is defined broadly enough to cover recaps, not just sign-offs.
FRAMING = """
Some blocks frame the content rather than teach it. Label those instead of a topic, even
if they mention one:
- "intro": greetings, introducing the speaker or course, and agenda or overview lines
  that preview what will be covered ("today we'll look at budgets and ethics").
- "outro": summaries or recaps of what was already covered ("we learned that a budget
  is..."), sign-offs, "next up..." previews, and calls to action (subscribe, links,
  certificates). This includes the wrap-up at the end of each lesson, not only the end
  of the video."""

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
    def __init__(
        self,
        model_id: str | None = None,
        window_blocks: int = 30,
        topic_method: str = "label",
        keep_intro_outro: bool = False,
    ):
        self.model_id = model_id
        self.window_blocks = max(1, window_blocks)
        self.topic_method = topic_method  # "label" (per-block) or "span" (start/end ranges)
        self.keep_intro_outro = keep_intro_outro
        self.block_labels: dict[int, str] = {}  # last labeling run, for inspection
        self._session = None
        self._ctx = 0

    def segment(
        self, blocks: list[Block], topics: list[str] | None = None, min_seconds: float = 30.0
    ) -> list[Clip]:
        """Ask the LLM for sections window by window, repair, then sharpen boundaries."""
        if not blocks:
            return []
        if topics and self.topic_method == "label":
            return self._refine_topics(self._label_topics(blocks, topics), blocks)
        raw: list[_Section] = []
        for lo in range(0, len(blocks), self.window_blocks):
            window = blocks[lo : lo + self.window_blocks]
            first, last = window[0].index, window[-1].index
            if topics:
                bullet_list = "\n".join(f"- {t}" for t in topics)
                prompt = TOPIC_PROMPT.format(topics=bullet_list, transcript=render(window))
            else:
                prompt = AUTO_PROMPT.format(first=first, last=last, transcript=render(window))
            answer = self._ask(prompt, _Sections)
            if answer is None:
                _warn(f"skipping blocks {first}–{last}: model returned unusable output")
                continue
            sections = [s for s in answer.sections if first <= s.start_block <= last]
            if not topics and lo > 0:
                # Every window's first section "starts" at the window edge; that's an
                # artifact of windowing, not a topic change. The section that was
                # running at the end of the previous window simply continues.
                sections = [s for s in sections if s.start_block != first]
            raw += sections
        if topics:
            return self._refine_topics(_clean_topic(raw, blocks, topics), blocks)
        return self._refine_auto(_clean_auto(raw, blocks, min_seconds), blocks)

    def _label_topics(
        self, blocks: list[Block], topics: list[str], max_gap: int = 1
    ) -> list[tuple[str, int, int]]:
        """Topic mode via per-block classification instead of span extraction.

        For each window the schema has one required key per block (`block_37`, …)
        whose value must be one of the topics or "none". The grammar forces the
        model to answer every block, in order, from a closed set: no ranges to get
        backwards, no way to loop. Runs of the same label become passages; gaps of
        up to `max_gap` unlabeled blocks inside a run are bridged.

        Unless `keep_intro_outro` is set, "intro" and "outro" are offered as extra
        labels so framing blocks (agendas, recaps, sign-offs) don't count toward
        any topic.
        """
        from typing import Literal

        from pydantic import create_model

        lowered = {t.lower() for t in topics}
        framing = not self.keep_intro_outro and not lowered & {INTRO, OUTRO}
        extra = [INTRO, OUTRO] if framing else []
        choices = Literal[*topics, *extra, NONE]
        bullet_list = "\n".join(f"- {t}" for t in topics)
        labels: dict[int, str] = {}
        for lo in range(0, len(blocks), self.window_blocks):
            window = blocks[lo : lo + self.window_blocks]
            schema = create_model(
                "BlockLabels", **{f"block_{b.index}": (choices, ...) for b in window}
            )
            prompt = LABEL_PROMPT.format(
                topics=bullet_list,
                framing=FRAMING if framing else "",
                transcript=render(window),
            )
            answer = self._ask(prompt, schema, max_tokens=64 + 16 * len(window))
            if answer is None:
                _warn(f"skipping blocks {window[0].index}–{window[-1].index}: unusable output")
                continue
            for b in window:
                labels[b.index] = getattr(answer, f"block_{b.index}")
        self.block_labels = labels

        # Only topic labels form passages; "none", "intro" and "outro" are dropped.
        spans: list[tuple[str, int, int]] = []
        for topic in topics:
            idx = sorted(i for i, t in labels.items() if t == topic)
            for i in idx:
                if spans and spans[-1][0] == topic and i - spans[-1][2] <= max_gap + 1:
                    spans[-1] = (topic, spans[-1][1], i)
                else:
                    spans.append((topic, i, i))
        return sorted(spans, key=lambda s: s[1])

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
        # Refinement can push a passage's edge past a neighbouring passage of the
        # same topic (it looks one block either side), so merge any that now touch.
        merged: list[Clip] = []
        for c in sorted(clips, key=lambda c: (c.title, c.start)):
            if merged and merged[-1].title == c.title and c.start <= merged[-1].end:
                merged[-1].end = max(merged[-1].end, c.end)
            else:
                merged.append(c)
        return sorted(merged, key=lambda c: c.start)

    def _first_line(self, topic: str, segs: list[Segment], fallback: float) -> float:
        i = self._pick(FIRST_LINE_PROMPT, topic, segs)
        return segs[i].start if i is not None else fallback

    def _last_line(self, topic: str, segs: list[Segment], fallback: float) -> float:
        i = self._pick(LAST_LINE_PROMPT, topic, segs)
        return segs[i].end if i is not None else fallback

    def _pick(self, template: str, topic: str, segs: list[Segment]) -> int | None:
        if len(segs) < 2:
            return None
        lines = "\n".join(f"[{i}] {s.text}" for i, s in enumerate(segs))
        answer = self._ask(template.format(topic=topic, lines=lines), _Line)
        if answer is None:
            return None
        return answer.line if 0 <= answer.line < len(segs) else None

    # -- LLM ------------------------------------------------------------------

    def _ask[T: BaseModel](
        self, prompt: str, schema: type[T], max_tokens: int | None = None
    ) -> T | None:
        """One structured call. Returns None if the answer doesn't parse."""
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
                model_options={
                    ModelOption.CONTEXT_WINDOW: need,
                    ModelOption.TEMPERATURE: 0.0,
                    # granite4.2 is a thinking model and Ollama leaves thinking on
                    # by default; on long inputs it reasons past mellea's 300s
                    # request timeout. These are lookup tasks: answer directly.
                    ModelOption.THINKING: False,
                    ModelOption.MAX_NEW_TOKENS: MAX_ANSWER_TOKENS,
                },
                **kwargs,
            )
            self._ctx = need
        # No requirements to validate against, so skip rejection sampling (and its
        # progress bar); the pydantic schema already constrains the output.
        per_call = {ModelOption.MAX_NEW_TOKENS: max(max_tokens, MAX_ANSWER_TOKENS)} if max_tokens else None
        result = self._session.instruct(prompt, format=schema, strategy=None, model_options=per_call)
        try:
            return schema.model_validate_json(str(result))
        except ValidationError:
            return None  # e.g. JSON cut off by MAX_ANSWER_TOKENS


def _warn(msg: str) -> None:
    print(f"warning: {msg}", file=sys.stderr)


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
