"""Score trellis chapter starts against reference chapters (YouTube or Podcasting 2.0).

    python3 eval/score.py <runs_dir> <reference_dir> [--only hand|auto] [--align NAME]

  runs_dir/<name>/clips.json   trellis output: [{"title", "start", "end"}, ...]
  reference_dir/<name>.json    either YouTube metadata from yt-dlp
                                 {"duration", "description", "chapters": [{"start_time", "title"}]}
                               or a Podcasting 2.0 chapters file
                                 {"chapters": [{"startTime", "title", "toc"?}]}

A boundary is any chapter start but the first: where the first chapter starts (0:00,
or the first word spoken) isn't a decision.
Predicted and reference boundaries are matched one to one, closest pairs first,
within each tolerance. Recall = matched / reference boundaries, precision = matched /
predicted boundaries. ±30s is the headline number: hand-made chapter marks are often
10-20s off the spoken transition.

--only hand|auto  YouTube only: score just videos whose chapters are hand-written
                  (timestamps in the description) or auto-generated (none).
--align NAME      print one item's reference and predicted chapters interleaved,
                  marking boundaries not matched within ±30s with ✗.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics as st
from pathlib import Path

TOLERANCES = (15, 30, 60)


def load_reference(path: Path) -> dict:
    """{"starts": [...], "titles": [...], "duration": float | None, "kind": "hand" | "auto" | "podcast"}."""
    data = json.loads(path.read_text())
    chapters = data.get("chapters") or []
    if chapters and "startTime" in chapters[0]:  # Podcasting 2.0
        chapters = [c for c in chapters if c.get("toc", True) is not False]
        rows = [(float(c["startTime"]), c.get("title", "")) for c in chapters]
        kind = "podcast"
    else:  # YouTube (yt-dlp)
        rows = [(float(c["start_time"]), c.get("title", "")) for c in chapters]
        kind = "hand" if re.search(r"\b\d{1,2}:\d{2}\b", data.get("description") or "") else "auto"
    rows.sort()
    return {
        "starts": [t for t, _ in rows],
        "titles": [n for _, n in rows],
        "duration": data.get("duration"),
        "kind": kind,
    }


def load_prediction(path: Path) -> list[dict]:
    return json.loads(path.read_text())


def boundaries(starts: list[float]) -> list[float]:
    return sorted(starts)[1:]


def match(pred: list[float], ref: list[float], tol: float) -> list[tuple[float, float]]:
    pairs = sorted((abs(p - r), i, j) for i, p in enumerate(pred) for j, r in enumerate(ref) if abs(p - r) <= tol)
    used_p: set[int] = set()
    used_r: set[int] = set()
    out = []
    for _, i, j in pairs:
        if i not in used_p and j not in used_r:
            used_p.add(i)
            used_r.add(j)
            out.append((pred[i], ref[j]))
    return out


def lengths(starts: list[float], end: float) -> list[float]:
    return [b - a for a, b in zip(starts, [*starts[1:], end])]


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def score(runs: Path, refs: Path, only: str | None) -> None:
    names = sorted(p.name for p in runs.iterdir() if (p / "clips.json").exists())
    manifest = runs / "run.json"
    if manifest.exists():
        m = json.loads(manifest.read_text())
        llm, git = m.get("llm", {}), m.get("git", {})
        opts = ", ".join(f"{k}={v}" for k, v in m.get("options", {}).items() if k != "llm")
        digest = (llm.get("digest") or "")[:12]
        dirty = " (dirty)" if git.get("dirty") else ""
        print(f"run {m.get('run')}: llm {llm.get('name')} {digest}; commit {str(git.get('commit'))[:7]}{dirty}; {opts}")
    totals = {t: [0, 0, 0] for t in TOLERANCES}  # matched, predicted, reference
    pred_lens: list[float] = []
    ref_lens: list[float] = []
    offsets: list[float] = []
    skipped = []
    print(f"{'name':<14}{'pred':>5}{'ref':>5}  " + "  ".join(f"R@{t:<3} P@{t:<3}" for t in TOLERANCES))
    for name in names:
        ref_path = refs / f"{name}.json"
        if not ref_path.exists():
            skipped.append(f"{name} (no reference)")
            continue
        ref = load_reference(ref_path)
        if not ref["starts"]:
            skipped.append(f"{name} (no chapters)")
            continue
        if only and ref["kind"] != only:
            continue
        clips = load_prediction(runs / name / "clips.json")
        p = boundaries([c["start"] for c in clips])
        r = boundaries(ref["starts"])
        end = ref["duration"] or clips[-1]["end"]
        pred_lens += lengths([c["start"] for c in clips], clips[-1]["end"])
        ref_lens += lengths(ref["starts"], end)
        offsets += [a - b for a, b in match(p, r, 60)]
        cells = []
        for t in TOLERANCES:
            m = len(match(p, r, t))
            totals[t][0] += m
            totals[t][1] += len(p)
            totals[t][2] += len(r)
            cells.append(f"{m / len(r) if r else 0:5.0%} {m / len(p) if p else 0:5.0%}")
        print(f"{name:<14}{len(p):>5}{len(r):>5}  " + "  ".join(cells))
    print()
    for t in TOLERANCES:
        m, np_, nr = totals[t]
        rec = m / nr if nr else 0
        prec = m / np_ if np_ else 0
        f1 = 2 * rec * prec / (rec + prec) if m else 0
        print(
            f"±{t}s: recall {rec:.0%}  precision {prec:.0%}  F1 {f1:.0%}  ({m} matched, {np_} predicted, {nr} reference)"
        )
    if offsets:
        print(
            f"±60s matches, pred - ref: median {st.median(offsets):+.0f}s, median |offset| {st.median(map(abs, offsets)):.0f}s"
        )
    if pred_lens and ref_lens:
        print(
            f"chapter length (min): predicted median {st.median(pred_lens) / 60:.1f} p90 {pct(pred_lens, 0.9) / 60:.1f}"
            f" | reference median {st.median(ref_lens) / 60:.1f} p90 {pct(ref_lens, 0.9) / 60:.1f}"
        )
    if skipped:
        print("skipped:", ", ".join(skipped))


def align(runs: Path, refs: Path, name: str) -> None:
    ref = load_reference(refs / f"{name}.json")
    clips = load_prediction(runs / name / "clips.json")
    matched = match(boundaries([c["start"] for c in clips]), boundaries(ref["starts"]), 30)
    mp = {p for p, _ in matched}
    mr = {r for _, r in matched}
    first_p, first_r = min(c["start"] for c in clips), ref["starts"][0]
    rows = [(c["start"], "PRED", c["title"], c["start"] == first_p or c["start"] in mp) for c in clips]
    rows += [(t, "REF ", n, t == first_r or t in mr) for t, n in zip(ref["starts"], ref["titles"])]
    for t, kind, title, ok in sorted(rows, key=lambda r: (r[0], r[1])):
        print(f"{int(t) // 60:4d}:{int(t) % 60:02d}  {kind} {'  ' if ok else '✗ '}{title[:90]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", type=Path)
    ap.add_argument("refs", type=Path)
    ap.add_argument("--only", choices=["hand", "auto"])
    ap.add_argument("--align", metavar="NAME")
    a = ap.parse_args()
    if a.align:
        align(a.runs, a.refs, a.align)
    else:
        score(a.runs, a.refs, a.only)


if __name__ == "__main__":
    main()
