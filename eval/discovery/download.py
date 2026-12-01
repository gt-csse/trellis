"""Download the episodes of the educational podcast eval sets, with their chapter files.

    python3 -I download.py

Fetches each show's feed and saves the episodes whose publication date matches a
reference file in eval/<set>/chapters/ (the dates the eval was built from) to
~/Audio/<show>/<date> - <title>.mp3, with <same name>.chapters.json beside each.
Files already present are kept.
"""

import re
import urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path

UA = {"User-Agent": "ChapterEval/1.0 (offline chapter evaluation script)"}
PC = "{https://podcastindex.org/namespace/1.0}"
EVAL_DIR = Path(__file__).resolve().parent.parent

# eval set -> (show folder under ~/Audio, feed URL from checked.json)
SHOWS = {
    "talking-real-money": ("Talking Real Money", "https://rss.buzzsprout.com/2607021.rss"),
    "intelligence-age": ("The Intelligence Age", "https://rss.buzzsprout.com/1796418.rss"),
}


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read()


def main() -> None:
    for name, (folder, feed) in SHOWS.items():
        dates = {p.stem for p in (EVAL_DIR / name / "chapters").glob("*.json")}
        out = Path.home() / "Audio" / folder
        out.mkdir(parents=True, exist_ok=True)
        for item in ET.fromstring(get(feed)).find("channel").findall("item"):
            date = str(parsedate_to_datetime(item.findtext("pubDate")).date())
            if date not in dates:
                continue
            title = re.sub(r'[\\/:*?"<>|]', "-", item.findtext("title")).strip()[:120]
            mp3 = out / f"{date} - {title}.mp3"
            if not mp3.exists():
                tmp = mp3.with_suffix(".part")
                tmp.write_bytes(get(item.find("enclosure").get("url")))
                tmp.rename(mp3)
            tag = item.find(PC + "chapters")
            chapters = mp3.with_suffix(".chapters.json")
            if tag is not None and not chapters.exists():
                chapters.write_bytes(get(tag.get("url")))
            print(folder, "|", mp3.name, f"{mp3.stat().st_size / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
