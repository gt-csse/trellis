import logging

import pytest

from trellis import segment as sg
from trellis.segment import (
    FRAMING,
    Clip,
    _change_point,
    _clean_auto,
    _clean_topic,
    _lead_in,
    _Line,
    _mmss,
    _Section,
    _Sections,
    _Split,
    render,
)

from .conftest import FakeSegmenter

# The `blocks` fixture: 12 blocks of 20s each (block i spans [20i, 20i + 20)), 4 segments each.


def sec(title, a, b=None):
    return _Section(title=title, start_block=a, end_block=a if b is None else b)


# -- pure helpers -------------------------------------------------------------


class TestCleanAuto:
    def test_sections_run_to_the_next_start(self, blocks):
        raw = [sec("A", 0, 1), sec("B", 4, 99), sec("C", 8, 2)]  # end blocks are ignored
        assert _clean_auto(raw, blocks, 30) == [("A", 0, 3), ("B", 4, 7), ("C", 8, 11)]

    def test_first_section_is_moved_to_block_zero(self, blocks):
        assert _clean_auto([sec("A", 3), sec("B", 6)], blocks, 30) == [("A", 0, 5), ("B", 6, 11)]

    def test_nothing_usable_gives_one_full_section(self, blocks):
        assert _clean_auto([], blocks, 30) == [("Full video", 0, 11)]
        assert _clean_auto([sec("X", 50), sec("Y", -1)], blocks, 30) == [("Full video", 0, 11)]

    def test_duplicate_start_keeps_first_title_and_strips(self, blocks):
        assert _clean_auto([sec("  A  ", 0), sec("A2", 0)], blocks, 30) == [("A", 0, 11)]

    def test_short_section_folds_into_previous(self, blocks):
        # B would be one 20s block, under min_seconds=30.
        raw = [sec("A", 0), sec("B", 4), sec("C", 5)]
        assert _clean_auto(raw, blocks, 30) == [("A", 0, 4), ("C", 5, 11)]

    def test_short_intro_folds_into_first_real_section(self, blocks):
        assert _clean_auto([sec("Hi", 0), sec("B", 1)], blocks, 30) == [("B", 0, 11)]


@pytest.mark.parametrize(
    "labels, expected",
    [
        ([False, False, True, True], (2, 0)),
        ([False] * 4, (4, 0)),  # all first: split after the end (rejected by the caller)
        ([True] * 4, (0, 0)),
        ([False, True, False, True], (1, 1)),
        ([False, False, True, False, True, True], (2, 1)),
        ([], (0, 0)),
    ],
)
def test_change_point(labels, expected):
    assert _change_point(labels) == expected


def test_lead_in_looks_back_two_blocks_but_not_past_floor(blocks):
    assert _lead_in(blocks, 5, 0) == blocks[3].segments + blocks[4].segments + blocks[5].segments
    assert _lead_in(blocks, 5, 4) == blocks[4].segments + blocks[5].segments
    assert _lead_in(blocks, 0, 0) == blocks[0].segments


def test_clean_topic_matches_clamps_and_merges(blocks):
    raw = [
        sec("budget", 2, 4),
        sec("BUDGET ", 5, 6),  # adjacent to the previous one: merged
        sec("Risk", 9, 7),  # reversed range
        sec("other", 0, 1),  # not a requested topic
        sec("risk", -3, -1),  # entirely before the video
        sec("risk", 10, 50),  # clamped to the last block, then merged with 7–9
    ]
    assert _clean_topic(raw, blocks, ["Budget", "Risk"]) == [("Budget", 2, 6), ("Risk", 7, 11)]


def test_clean_topic_keeps_separate_passages(blocks):
    raw = [sec("Budget", 0, 1), sec("Budget", 5, 6)]
    assert _clean_topic(raw, blocks, ["Budget"]) == [("Budget", 0, 1), ("Budget", 5, 6)]


def test_mmss_and_render(blocks):
    assert _mmss(65.9) == "01:05"
    assert _mmss(3725) == "1:02:05"
    first_line = render(blocks[:2]).splitlines()[0]
    assert first_line.startswith("[0] (00:00) Sentence number 0.")
    assert render(blocks[:2]).splitlines()[1].startswith("[1] (00:20)")


# -- Segmenter with a scripted LLM -----------------------------------------------


def no_refine(prompt, schema):
    return None  # refinement falls back to the coarse block edge


def test_segment_empty():
    assert FakeSegmenter(no_refine).segment([]) == []


def test_auto_mode_windows_and_drops_window_edge_starts(blocks):
    def respond(prompt, schema):
        if schema is _Sections:
            if "starts at block 0" in prompt:
                return _Sections(sections=[sec("Intro talk", 0), sec("Middle", 3)])
            # Second window: its first section always "starts" at block 6 (an artifact).
            return _Sections(sections=[sec("Artifact", 6), sec("End", 9), sec("Outside", 2)])
        return None

    s = FakeSegmenter(respond, window_blocks=6, split_seconds=0)
    clips = s.segment(blocks)
    assert clips == [Clip("Intro talk", 0.0, 60.0), Clip("Middle", 60.0, 180.0), Clip("End", 180.0, 240.0)]
    assert sum(schema is _Sections for _, schema in s.calls) == 2


def test_auto_mode_skips_unusable_window(blocks, caplog):
    def respond(prompt, schema):
        if schema is _Sections and "starts at block 0" in prompt:
            return _Sections(sections=[sec("A", 0), sec("B", 3)])
        return None

    with caplog.at_level(logging.WARNING, logger="trellis"):
        clips = FakeSegmenter(respond, window_blocks=6, split_seconds=0).segment(blocks)
    assert [(c.title, c.start, c.end) for c in clips] == [("A", 0.0, 60.0), ("B", 60.0, 240.0)]
    assert "skipping blocks 6–11" in caplog.text


def test_refinement_moves_start_to_chosen_line(blocks):
    def respond(prompt, schema):
        if schema is _Sections:
            return _Sections(sections=[sec("A", 0), sec("B", 3)])
        if schema is _Line:
            # Lead-in for B is blocks 1–3 (lookback 2); line 2 is block 1's third segment.
            assert "starts talking about" in prompt and '"B"' in prompt
            return _Line(line=2)
        return None

    clips = FakeSegmenter(respond, split_seconds=0).segment(blocks)
    assert clips == [Clip("A", 0.0, 30.0), Clip("B", 30.0, 240.0)]


@pytest.mark.parametrize("line", [-1, 99])
def test_refinement_ignores_out_of_range_line(blocks, line):
    def respond(prompt, schema):
        if schema is _Sections:
            return _Sections(sections=[sec("A", 0), sec("B", 3)])
        return _Line(line=line) if schema is _Line else None

    clips = FakeSegmenter(respond, split_seconds=0).segment(blocks)
    assert clips[1].start == 60.0


def test_pick_needs_two_lines(blocks):
    s = FakeSegmenter(lambda p, sch: pytest.fail("should not ask"))
    assert s._pick(sg.FIRST_LINE_PROMPT, "x", blocks[0].segments[:1]) is None


# -- split check ---------------------------------------------------------------------


def splitter(split_at=5, labels=None, split=None):
    """One chapter "All" over the whole video; the split question says yes only for it."""

    def respond(prompt, schema):
        if schema is _Sections:
            return _Sections(sections=[sec("All", 0)])
        if schema is _Split:
            if split is not None:
                return split
            yes = '"All"' in prompt
            return _Split(two_topics=yes, first_title="A", second_title="B" if yes else "")
        if schema.__name__ == "SplitLabels":
            names = list(schema.model_fields)
            chosen = labels or ["A" if i < split_at else "B" for i in range(len(names))]
            return schema(**dict(zip(names, chosen)))
        return None

    return respond


def test_split_long_chapter_in_two(blocks):
    s = FakeSegmenter(splitter(), split_seconds=100)
    assert s.segment(blocks) == [Clip("A", 0.0, 100.0), Clip("B", 100.0, 240.0)]
    # The 140s half "B" is still over 100s, so it is checked again (and kept).
    assert sum(schema is _Split for _, schema in s.calls) == 2


@pytest.mark.parametrize(
    "respond",
    [
        splitter(labels=["A", "B"] * 6),  # noisy: 5 of 12 labels disagree with the best split
        splitter(split_at=12),  # every block labeled "A"
        splitter(split_at=1),  # first half would be 20s < min_seconds
        splitter(split=_Split(two_topics=True, first_title="Same", second_title="same")),
        splitter(split=_Split(two_topics=True, first_title="A", second_title="  ")),
        splitter(split=_Split(two_topics=False, first_title="All", second_title="")),
    ],
)
def test_split_rejected(blocks, respond):
    assert FakeSegmenter(respond, split_seconds=100).segment(blocks) == [Clip("All", 0.0, 240.0)]


def test_split_skipped_for_short_chapters(blocks):
    s = FakeSegmenter(splitter(), split_seconds=300)
    assert s.segment(blocks) == [Clip("All", 0.0, 240.0)]
    assert not any(schema is _Split for _, schema in s.calls)


def test_split_unusable_answers_keep_chapter(blocks):
    def respond(prompt, schema):
        if schema is _Sections:
            return _Sections(sections=[sec("All", 0)])
        if schema is _Split:
            return _Split(two_topics=True, first_title="A", second_title="B")
        return None  # labels unusable

    assert FakeSegmenter(respond, split_seconds=100).segment(blocks) == [Clip("All", 0.0, 240.0)]


# -- topic mode ----------------------------------------------------------------------

LABELS = ["intro", "Budget", "Budget", "Budget", "none", "Budget", "none", "none", "Budget", "none", "none", "outro"]


def labeler(labels):
    def respond(prompt, schema):
        if schema.__name__ == "BlockLabels":
            names = list(schema.model_fields)
            return schema(**{n: labels[int(n.split("_")[1])] for n in names})
        return None

    return respond


def test_topic_label_mode_bridges_one_block_gaps(blocks):
    s = FakeSegmenter(labeler(LABELS), window_blocks=6)
    clips = s.segment(blocks, ["Budget"])
    assert clips == [Clip("Budget", 20.0, 120.0), Clip("Budget", 160.0, 180.0)]
    assert s.block_labels[0] == "intro" and len(s.block_labels) == 12
    assert all(FRAMING in prompt for prompt, schema in s.calls if schema.__name__ == "BlockLabels")


def test_topic_label_mode_keep_intro_outro_offers_no_framing_labels(blocks):
    s = FakeSegmenter(labeler([lb if lb not in ("intro", "outro") else "none" for lb in LABELS]), keep_intro_outro=True)
    s.segment(blocks, ["Budget"])
    prompt, schema = s.calls[0]
    assert FRAMING not in prompt
    with pytest.raises(ValueError):
        schema(**{n: "intro" for n in schema.model_fields})


def test_topic_label_mode_skips_unusable_window(blocks, caplog):
    def respond(prompt, schema):
        return None if "[6]" in prompt else labeler(LABELS)(prompt, schema)

    with caplog.at_level(logging.WARNING, logger="trellis"):
        clips = FakeSegmenter(respond, window_blocks=6).segment(blocks, ["Budget"])
    assert clips == [Clip("Budget", 20.0, 120.0)]
    assert "skipping blocks 6–11" in caplog.text


def test_topic_span_mode(blocks):
    def respond(prompt, schema):
        if schema is _Sections:
            assert "- Budget" in prompt
            return _Sections(sections=[sec("budget", 2, 3), sec("unrelated", 5, 6)])
        return None

    clips = FakeSegmenter(respond, topic_method="span").segment(blocks, ["Budget"])
    assert clips == [Clip("Budget", 40.0, 80.0)]


def test_topic_passages_that_meet_after_refinement_merge(blocks):
    def respond(prompt, schema):
        if schema is _Line:
            n = prompt.count("\n[")
            return _Line(line=0 if "FIRST line" in prompt else n - 1)
        return None

    s = FakeSegmenter(respond)
    # Passage 1 (blocks 1–2) refines to end at block 3's end (80s); passage 2 (blocks 4–5)
    # refines to start at block 2 (40s). They overlap, so they merge.
    clips = s._refine_topics([("Budget", 1, 2), ("Budget", 4, 5)], blocks)
    assert clips == [Clip("Budget", 0.0, 140.0)]


def test_topic_clip_is_at_least_one_second(blocks):
    def respond(prompt, schema):
        if schema is _Line:
            return _Line(line=3 if "FIRST line" in prompt else 0)  # end before start
        return None

    (clip,) = FakeSegmenter(respond)._refine_topics([("Budget", 0, 0)], blocks)
    assert clip.end == clip.start + 1.0


# -- the real _ask, with mellea's session faked ---------------------------------------


class FakeSession:
    def __init__(self, replies, **kwargs):
        self.kwargs = kwargs
        self.replies = replies
        self.calls = []

    def instruct(self, prompt, format, strategy, model_options):
        self.calls.append(model_options)
        assert strategy is None
        return self.replies.pop(0)


@pytest.fixture
def sessions(monkeypatch):
    import mellea

    made = []
    replies = []

    def start_session(**kwargs):
        made.append(FakeSession(replies, **kwargs))
        return made[-1]

    monkeypatch.setattr(mellea, "start_session", start_session)
    return made, replies


def test_ask_parses_json_and_reuses_session(sessions):
    from mellea.backends.model_options import ModelOption

    made, replies = sessions
    replies += ['{"line": 3}', "not json", '{"line": 1}']
    s = sg.Segmenter("granite4.1:8b")
    assert s._ask("short", _Line) == _Line(line=3)
    assert s._ask("short", _Line, max_tokens=5000) is None
    assert len(made) == 1
    opts = made[0].kwargs["model_options"]
    assert made[0].kwargs["model_id"] == "granite4.1:8b"
    assert opts[ModelOption.TEMPERATURE] == 0.0 and opts[ModelOption.THINKING] is False
    assert opts[ModelOption.CONTEXT_WINDOW] == 8192
    assert made[0].calls == [None, {ModelOption.MAX_NEW_TOKENS: 5000}]
    # A prompt that needs a bigger context window opens a new session.
    assert s._ask("x" * 60000, _Line) == _Line(line=1)
    assert len(made) == 2
    assert made[1].kwargs["model_options"][ModelOption.CONTEXT_WINDOW] == 60000 // 3 + 4096
    assert "model_id" in made[1].kwargs


def test_ask_default_model_passes_no_model_id(sessions):
    made, replies = sessions
    replies.append('{"line": 0}')
    sg.Segmenter()._ask("p", _Line)
    assert "model_id" not in made[0].kwargs


def test_unknown_topic_method():
    with pytest.raises(ValueError, match="topic_method must be one of"):
        sg.Segmenter(topic_method="labels")


# -- mellea's log level ------------------------------------------------------------------


@pytest.fixture
def mellea_log(monkeypatch):
    """A fresh "mellea" logger level, mellea not yet imported, MELLEA_LOGS_LEVEL unset."""
    import sys

    logger = logging.getLogger("mellea")
    monkeypatch.setattr(logger, "level", logging.NOTSET)
    monkeypatch.delitem(sys.modules, "mellea", raising=False)
    monkeypatch.delenv("MELLEA_LOGS_LEVEL", raising=False)
    return logger


def test_quiet_mellea_defaults_to_warning_without_touching_env(mellea_log):
    import os

    sg._quiet_mellea()
    assert mellea_log.level == logging.WARNING
    assert "MELLEA_LOGS_LEVEL" not in os.environ


def test_quiet_mellea_respects_env(mellea_log, monkeypatch):
    monkeypatch.setenv("MELLEA_LOGS_LEVEL", "DEBUG")
    sg._quiet_mellea()
    assert mellea_log.level == logging.NOTSET  # mellea will read the env var itself


def test_quiet_mellea_respects_a_chosen_level(mellea_log):
    mellea_log.setLevel(logging.INFO)
    sg._quiet_mellea()
    assert mellea_log.level == logging.INFO


def test_quiet_mellea_leaves_an_imported_mellea_alone(mellea_log, monkeypatch):
    import sys
    import types

    monkeypatch.setitem(sys.modules, "mellea", types.ModuleType("mellea"))
    sg._quiet_mellea()
    assert mellea_log.level == logging.NOTSET


@pytest.mark.parametrize("topics", [None, ["Pricing"]])
def test_reports_progress_that_only_grows_to_one(blocks, topics):
    def respond(prompt, schema):
        if schema is sg._Sections:
            return sg._Sections(sections=[sec("A", 0), sec("B", 6)])
        if schema.__name__ == "BlockLabels":
            return schema(**{k: "Pricing" if k == "block_2" else "none" for k in schema.model_fields})
        return None

    seen = []
    s = FakeSegmenter(respond, window_blocks=12, split_seconds=60, progress=seen.append)
    assert s.segment(blocks, topics)
    assert seen == sorted(seen)
    assert 0 < seen[0] < 1 and seen[-1] == 1.0


@pytest.mark.parametrize("ask", ["_first_line", "_last_line"])
def test_edge_questions_say_how_to_answer(blocks, ask):
    s = FakeSegmenter(lambda prompt, schema: sg._Line(line=1))
    getattr(s, ask)("Pricing", blocks[0].segments, 0.0)
    ((prompt, _),) = s.calls
    assert prompt.endswith('Answer in JSON, like {"line": 3}.')
