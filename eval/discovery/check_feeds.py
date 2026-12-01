"""Count podcast:chapters in each candidate feed's 10 newest episodes.

python3 -I check_feeds.py candidates.tsv checked.json
"""

import concurrent.futures as cf
import csv
import json
import sys
import urllib.request
import xml.etree.ElementTree as ET

UA = {"User-Agent": "ChapterEval/1.0 (offline chapter evaluation script)"}
PC = "{https://podcastindex.org/namespace/1.0}"


def get(url: str, limit: int = 8_000_000) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20) as r:
        return r.read(limit)


def check(row: list[str]) -> dict:
    fid, url, title, host, pop, _duration = row
    out = {"id": fid, "title": title, "host": host, "pop": pop, "url": url}
    try:
        items = ET.fromstring(get(url)).find("channel").findall("item")[:10]
        tagged = [i for i in items if i.find(PC + "chapters") is not None]
        out.update(items=len(items), with_chapters=len(tagged))
        if tagged:
            data = json.loads(get(tagged[0].find(PC + "chapters").get("url"), 2_000_000))
            chapters = [c for c in data.get("chapters", []) if c.get("toc", True) is not False]
            out.update(
                sample_chapters=len(chapters),
                sample_titles=[c.get("title", "") for c in chapters[:5]],
                sample_episode=tagged[0].findtext("title"),
            )
    except Exception as e:  # noqa: BLE001 - any broken feed is recorded and skipped
        out["error"] = f"{type(e).__name__}: {e}"[:120]
    return out


def main() -> None:
    with open(sys.argv[1], newline="") as f:
        rows = list(csv.reader(f, delimiter="\t"))
    with cf.ThreadPoolExecutor(8) as ex:
        results = list(ex.map(check, rows))
    with open(sys.argv[2], "w") as f:
        json.dump(results, f, indent=1)
    ok = [r for r in results if "items" in r]
    print(len(results), "feeds,", len(ok), "fetched,", sum(r["with_chapters"] > 0 for r in ok), "with chapters")


if __name__ == "__main__":
    main()
