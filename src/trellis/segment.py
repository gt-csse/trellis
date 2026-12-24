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

import logging
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

from pydantic import BaseModel, Field, ValidationError

from .transcribe import Block, Segment

# Hard cap on sections per window. Enforced in the JSON schema (maxItems), so a
# model that starts repeating itself is cut off instead of running until timeout.
MAX_SECTIONS_PER_WINDOW = 12
# Backstop on answer length; a full 12-section answer is ~400 tokens.
MAX_ANSWER_TOKENS = 1024
# The stretch of the progress bar each part of segmenting fills. Rough: how many calls
# the later parts need isn't known until the first is done.
PASS1, SPLITS, PASS2 = (0.0, 0.4), (0.4, 0.7), (0.7, 1.0)


class _Section(BaseModel):
    title: str = Field(description="Short descriptive title for this section")
    start_block: int = Field(description="Block number where the section starts")
    end_block: int = Field(description="Block number where the section ends (inclusive)")


class _Sections(BaseModel):
    sections: list[_Section] = Field(max_length=MAX_SECTIONS_PER_WINDOW)


class _Line(BaseModel):
    line: int = Field(description="The chosen line number")


class _Split(BaseModel):
    # Field order is generation order: the model commits to yes/no before naming topics.
    two_topics: bool = Field(description="True only if the chapter clearly moves on to a second main topic")
    first_title: str = Field(description="Short title for the first topic (or the whole chapter)")
    second_title: str = Field(description="Short title for the second topic (empty if two_topics is false)")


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

# Topic-mode methods: "label" classifies every block, "span" asks for start/end ranges.
TOPIC_METHODS = ("label", "span")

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

SPLIT_PROMPT = """\
Below is one chapter of a video lesson, split into numbered blocks. It was titled:
"{title}"
Does this chapter teach ONE main topic, or does it clearly move on to a SECOND, different
main topic partway through? Examples, sub-points and details of the same topic count as one
topic. Give a short, specific title for each topic (or for the one topic).

Transcript:
{transcript}"""

SPLIT_LABEL_PROMPT = """\
Below is one chapter of a video lesson, split into numbered blocks. It covers two topics:
- "{first}"
- "{second}"
For EVERY block, choose which of the two topics that block is mainly about. A closing line
that previews what comes next still belongs to the topic being discussed.

Transcript:
{transcript}"""

# Without this, granite4.2:3b often reasons about these two questions even with thinking
# off, until MAX_ANSWER_TOKENS cuts it off with no answer: slow, and the edge isn't refined.
ANSWER_LINE = 'Answer in JSON, like {"line": 3}.'

FIRST_LINE_PROMPT = """\
These numbered transcript lines contain the point where the speaker starts talking about:
"{topic}"
Which line number is the FIRST line about that topic? Include any line that introduces
or announces the topic (for example "Next, let's talk about ...").

{lines}

{answer}"""

LAST_LINE_PROMPT = """\
These numbered transcript lines contain the point where the speaker stops talking about:
"{topic}"
Which line number is the LAST line about that topic?

{lines}

{answer}"""


class Segmenter:
    def __init__(
        self,
        model_id: str | None = None,
        window_blocks: int = 30,
        topic_method: str = "label",
        keep_intro_outro: bool = False,
        split_seconds: float = 300.0,
        progress: Callable[[float], None] | None = None,
    ):
        if topic_method not in TOPIC_METHODS:
            raise ValueError(f"topic_method must be one of {TOPIC_METHODS}, not {topic_method!r}")
        self.model_id = model_id
        self.window_blocks = max(1, window_blocks)
        self.split_seconds = split_seconds  # auto mode: check chapters longer than this; 0 = off
        self.topic_method = topic_method  # "label" (per-block) or "span" (start/end ranges)
        self.keep_intro_outro = keep_intro_outro
        self.block_labels: dict[int, str] = {}  # last labeling run, for inspection
        self._progress = progress
        self._session = None
        self._ctx = 0

    def segment(self, blocks: list[Block], topics: list[str] | None = None, min_seconds: float = 30.0) -> list[Clip]:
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
            self._report(PASS1, lo + len(window), len(blocks))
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
        spans = _clean_auto(raw, blocks, min_seconds)
        if self.split_seconds > 0:
            parts = []
            for i, s in enumerate(spans, 1):
                parts += self._split_long(s, blocks, min_seconds)
                self._report(SPLITS, i, len(spans))
            spans = parts
        return self._refine_auto(spans, blocks)

    def _split_long(
        self, span: tuple[str, int, int], blocks: list[Block], min_seconds: float, depth: int = 3
    ) -> list[tuple[str, int, int]]:
        """Ask whether a long chapter is really two topics; split and recurse if so.

        The coarse pass's main failure on granite4.2:3b is merging neighbouring
        topics into one long chapter. A narrow one-or-two question about a single
        chapter is much easier for a small model than segmenting a whole window.
        """
        title, a, b = span
        if depth == 0 or b <= a or blocks[b].end - blocks[a].start <= self.split_seconds:
            return [span]
        chapter = blocks[a : b + 1]
        transcript = render(chapter)
        answer = self._ask(SPLIT_PROMPT.format(title=title, transcript=transcript), _Split)
        if answer is None or not answer.two_topics:
            return [span]
        t1, t2 = answer.first_title.strip(), answer.second_title.strip()
        if not t1 or not t2 or t1.lower() == t2.lower():
            return [span]
        # Asked for the split block directly, the 3B model names the chapter's last
        # block (its "next up…" teaser). Labeling every block with one of the two
        # topics, then fitting a single change point, is far more robust to that.
        from typing import Literal

        from pydantic import create_model

        schema = create_model("SplitLabels", **{f"block_{blk.index}": (Literal[t1, t2], ...) for blk in chapter})
        prompt = SPLIT_LABEL_PROMPT.format(first=t1, second=t2, transcript=transcript)
        labels = self._ask(prompt, schema, max_tokens=64 + 24 * len(chapter))
        if labels is None:
            return [span]
        is_second = [getattr(labels, f"block_{blk.index}") == t2 for blk in chapter]
        k, errors = _change_point(is_second)
        k += a
        # Reject noisy labelings and halves too short to stand as chapters.
        if (
            not a < k <= b  # all blocks got the same label: no split
            or errors > 0.25 * len(chapter)
            or blocks[k - 1].end - blocks[a].start < min_seconds
            or blocks[b].end - blocks[k].start < min_seconds
        ):
            return [span]
        return self._split_long((t1, a, k - 1), blocks, min_seconds, depth - 1) + self._split_long(
            (t2, k, b), blocks, min_seconds, depth - 1
        )

    def _label_topics(self, blocks: list[Block], topics: list[str], max_gap: int = 1) -> list[tuple[str, int, int]]:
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
            schema = create_model("BlockLabels", **{f"block_{b.index}": (choices, ...) for b in window})
            prompt = LABEL_PROMPT.format(
                topics=bullet_list,
                framing=FRAMING if framing else "",
                transcript=render(window),
            )
            answer = self._ask(prompt, schema, max_tokens=64 + 16 * len(window))
            self._report(PASS1, lo + len(window), len(blocks))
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
        starts = [blocks[0].start]
        for i, ((_, prev_a, _), (title, a, _)) in enumerate(pairwise(spans), 1):
            # Never look back into the previous chapter's first block.
            starts.append(self._first_line(title, _lead_in(blocks, a, prev_a + 1), blocks[a].start))
            self._report(PASS2, i, len(spans) - 1)
        ends = starts[1:] + [blocks[-1].end]
        return [Clip(title, s, e) for (title, _, _), s, e in zip(spans, starts, ends)]

    def _refine_topics(self, spans: list[tuple[str, int, int]], blocks: list[Block]) -> list[Clip]:
        clips = []
        for i, (title, a, b) in enumerate(spans, 1):
            near_a = _lead_in(blocks, a, 0)
            near_b = blocks[b].segments + (blocks[b + 1].segments if b + 1 < len(blocks) else [])
            start = self._first_line(title, near_a, blocks[a].start)
            end = self._last_line(title, near_b, blocks[b].end)
            clips.append(Clip(title, start, max(end, start + 1.0)))
            self._report(PASS2, i, len(spans))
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
        answer = self._ask(template.format(topic=topic, lines=lines, answer=ANSWER_LINE), _Line)
        if answer is None:
            return None
        return answer.line if 0 <= answer.line < len(segs) else None

    def _report(self, part: tuple[float, float], done: int, total: int) -> None:
        if self._progress:
            lo, hi = part
            self._progress(lo + (hi - lo) * done / total)

    # -- LLM ------------------------------------------------------------------

    def _ask[T: BaseModel](self, prompt: str, schema: type[T], max_tokens: int | None = None) -> T | None:
        """One structured call. Returns None if the answer doesn't parse."""
        _quiet_mellea()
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


def _quiet_mellea() -> None:
    """Lower mellea's default log level from INFO (a banner per session) to WARNING.

    Only before mellea is first imported, and only if nobody chose a level: mellea
    keeps a level already set on the "mellea" logger, and reads MELLEA_LOGS_LEVEL
    otherwise. Once mellea is imported, its logger is the host application's to manage.
    """
    logger = logging.getLogger("mellea")
    if "mellea" not in sys.modules and logger.level == logging.NOTSET and not os.environ.get("MELLEA_LOGS_LEVEL"):
        logger.setLevel(logging.WARNING)


def _warn(msg: str) -> None:
    logging.getLogger("trellis").warning(msg)


def render(blocks: list[Block]) -> str:
    return "\n".join(f"[{b.index}] ({_mmss(b.start)}) {b.text}" for b in blocks)


def _clean_auto(raw: list[_Section], blocks: list[Block], min_seconds: float) -> list[tuple[str, int, int]]:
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


# How many blocks before a coarse start the refinement may move it back. One block
# (~20s) often missed the line announcing a topic ("Now let's look at…").
LOOKBACK_BLOCKS = 2


def _lead_in(blocks: list[Block], a: int, floor: int) -> list[Segment]:
    """Segments of block `a` and up to LOOKBACK_BLOCKS before it, not before `floor`."""
    lo = max(floor, a - LOOKBACK_BLOCKS)
    return [s for blk in blocks[lo : a + 1] for s in blk.segments]


def _change_point(is_second: list[bool]) -> tuple[int, int]:
    """Best single split k (first k items "first", rest "second") and its mismatch count."""
    best = (0, sum(not x for x in is_second))  # k=0: everything "second"
    errors = best[1]
    for k, x in enumerate(is_second, 1):
        errors += 1 if x else -1  # item k-1 moves from the "second" side to the "first" side
        if errors < best[1]:
            best = (k, errors)
    return best


def _clean_topic(raw: list[_Section], blocks: list[Block], topics: list[str]) -> list[tuple[str, int, int]]:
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
