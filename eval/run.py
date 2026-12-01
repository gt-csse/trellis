"""Run trellis's chapter finding over an eval set's committed transcripts (no media needed).

    uv run python eval/run.py youtube|podcast <run-name> [--llm granite4.1:8b] [options]
                              [--items ID ...] [--force]

Writes <set>/runs/<run-name>/<item>/{clips.json,log} and run.json, a manifest with
everything needed to reproduce or compare the run: options, the LLM and its Ollama
digest, git commit (and whether the working tree had local changes), package
versions, platform, and per-item timings and errors. Items that already have a
clips.json are skipped unless --force, so an interrupted run can be resumed.

Options are trellis.find_clips's (the CLI's flags): --llm, --block-seconds,
--window-seconds, --split-seconds, --min-seconds. Auto mode only.
"""

from __future__ import annotations

import argparse
import gzip
import inspect
import json
import logging
import os
import platform
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sets import EVAL_DIR, SETS

import trellis

REPO = EVAL_DIR.parent


def load_segments(path: Path) -> list[trellis.Segment]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [trellis.Segment.from_dict(d) for d in json.load(f)["segments"]]


def default_llm() -> str:
    """mellea's default Ollama model (what trellis uses without --llm)."""
    import mellea

    model_id = inspect.signature(mellea.start_session).parameters["model_id"].default
    return getattr(model_id, "ollama_name", None) or str(model_id)


def ollama_model(name: str) -> dict:
    """The installed model's digest and details from the local Ollama server, if reachable."""
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    host = host if host.startswith("http") else f"http://{host}"
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=5) as r:
            models = json.load(r)["models"]
        with urllib.request.urlopen(f"{host}/api/version", timeout=5) as r:
            version = json.load(r).get("version")
    except OSError as e:
        return {"error": f"ollama not reachable at {host}: {e}"}
    full = name if ":" in name else f"{name}:latest"
    m = next((m for m in models if m["name"] == full), None)
    if m is None:
        return {"ollama_version": version, "error": f"{full} not installed"}
    return {"ollama_version": version, "digest": m["digest"], "details": m.get("details", {})}


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=False).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("set", choices=SETS)
    ap.add_argument("run_name")
    ap.add_argument("--llm", help="Ollama model tag (default: mellea's default, granite4.2:3b)")
    ap.add_argument("--block-seconds", type=float, default=20.0)
    ap.add_argument("--window-seconds", type=float, default=600.0)
    ap.add_argument("--split-seconds", type=float, default=300.0)
    ap.add_argument("--min-seconds", type=float, default=30.0)
    ap.add_argument("--items", nargs="*", help="only these items")
    ap.add_argument("--force", action="store_true", help="redo items that already have a clips.json")
    ap.add_argument("-v", "--verbose", action="store_true", help="show mellea's INFO logs")
    a = ap.parse_args()
    # default_llm() imports mellea, which would otherwise set its logger to INFO first.
    logging.getLogger("mellea").setLevel(logging.INFO if a.verbose else logging.WARNING)

    s = SETS[a.set]
    transcripts = sorted(s.transcripts.glob("*.json.gz"))
    if not transcripts:
        sys.exit(f"no transcripts in {s.transcripts}; run eval/transcribe.py {s.name} first")
    out = s.runs / a.run_name
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "run.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"items": {}}

    options = {
        "llm": a.llm,
        "block_seconds": a.block_seconds,
        "window_seconds": a.window_seconds,
        "split_seconds": a.split_seconds,
        "min_seconds": a.min_seconds,
    }
    if manifest.get("options", options) != options:
        sys.exit(f"{out} was run with different options {manifest['options']}; pick another run name")
    llm = a.llm or default_llm()
    dirty = git("status", "--porcelain", "--", "src", "pyproject.toml", "uv.lock")
    manifest.update(
        set=s.name,
        run=a.run_name,
        options=options,
        llm={"name": llm, **ollama_model(llm)},
        git={"commit": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"), "dirty": bool(dirty)},
        versions={p: metadata.version(p) for p in ("trellis", "mellea", "pydantic")},
        python=platform.python_version(),
        platform=platform.platform(),
    )
    if dirty:
        print("warning: src/, pyproject.toml or uv.lock has uncommitted changes; recorded as dirty", file=sys.stderr)

    log = logging.getLogger("trellis")
    log.setLevel(logging.INFO)
    for path in transcripts:
        item = path.name.removesuffix(".json.gz")
        if a.items and item not in a.items:
            continue
        dest = out / item
        if (dest / "clips.json").exists() and not a.force:
            continue
        dest.mkdir(exist_ok=True)
        handler = logging.FileHandler(dest / "log", mode="w")
        log.addHandler(handler)
        start = time.monotonic()
        entry: dict = {"started": datetime.now(UTC).isoformat(timespec="seconds")}
        try:
            clips = trellis.find_clips(load_segments(path), **options)
            (dest / "clips.json").write_text(json.dumps([asdict(c) for c in clips], indent=2))
            entry["chapters"] = len(clips)
        except Exception as e:  # keep going; the manifest records the failure
            entry["error"] = f"{type(e).__name__}: {e}"
            log.exception("failed")
        finally:
            log.removeHandler(handler)
            handler.close()
        entry["seconds"] = round(time.monotonic() - start, 1)
        manifest["items"][item] = entry
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"{item}: {entry.get('chapters', entry.get('error'))} ({entry['seconds']}s)")
    manifest["finished"] = datetime.now(UTC).isoformat(timespec="seconds")
    manifest_path.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
