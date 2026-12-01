"""Episode length and chapter stats for shows in checked.json, to pick eval sets.

python3 -I shortlist.py "<title>" ...
"""

import json
import statistics as st
import sys
import urllib.request
import xml.etree.ElementTree as ET

UA = {"User-Agent": "ChapterEval/1.0 (offline chapter evaluation script)"}
PC = "{https://podcastindex.org/namespace/1.0}"
IT = "{http://www.itunes.com/dtds/podcast-1.0.dtd}"


def get(url: str, limit: int = 30_000_000) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
        return r.read(limit)


def seconds(duration: str) -> int:
    """itunes:duration, as seconds or [[h:]m:]s."""
    return sum(int(float(p)) * 60**k for k, p in enumerate(reversed(duration.split(":"))))


def main() -> None:
    with open("checked.json") as f:
        feeds = json.load(f)
    for feed in feeds:
        if not any(name in feed["title"] for name in sys.argv[1:]):
            continue
        episodes = []
        for item in ET.fromstring(get(feed["url"])).find("channel").findall("item")[:10]:
            tag = item.find(PC + "chapters")
            n = None
            if tag is not None:
                data = json.loads(get(tag.get("url")))
                n = len([c for c in data.get("chapters", []) if c.get("toc", True) is not False])
            enclosure = item.find("enclosure")
            episodes.append(
                {
                    "title": item.findtext("title"),
                    "mins": seconds(item.findtext(IT + "duration") or "0") / 60,
                    "chapters": n,
                    "mb": int(enclosure.get("length") or 0) / 1e6,
                }
            )
        good = [e for e in episodes if e["chapters"]]
        print(f"\n{feed['title']}  ({len(good)}/{len(episodes)} with chapters)")
        if good:
            print(
                f"  length median {st.median(e['mins'] for e in episodes):.0f} min,"
                f" chapters median {st.median(e['chapters'] for e in good)},"
                f" median chapter {st.median(e['mins'] / e['chapters'] for e in good):.1f} min,"
                f" total {sum(e['mb'] for e in episodes):.0f} MB"
            )
        for e in episodes[:3]:
            print(f"   - {e['title'][:70]} | {e['mins']:.0f} min | {e['chapters']} ch")


if __name__ == "__main__":
    main()
