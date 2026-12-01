"""Extract episodes from the Podcasting 2.0 feed: title, chapters URL, enclosure size, duration.

    python3 -I feed_items.py feed.xml items.json 269 270 ...

The enclosure size lets you check a local MP3 is the same file the chapters were
timed against (compare byte sizes).
"""

import json
import re
import sys
import xml.etree.ElementTree as ET

NS = {
    "podcast": "https://github.com/Podcastindex-org/podcast-namespace/blob/main/docs/1.0.md",
    "itunes": "http://www.itunes.com/dtds/podcast-1.0.dtd",
}

feed, out_path, *wanted = sys.argv[1:]
items = {}
for item in ET.parse(feed).getroot().iter("item"):
    enc = item.find("enclosure")
    m = re.search(r"PC20-(\d+)", enc.get("url", "") if enc is not None else "")
    if not m or (wanted and m.group(1) not in wanted):
        continue
    ch = item.find("podcast:chapters", NS)
    items[m.group(1)] = {
        "title": item.findtext("title"),
        "chapters": ch.get("url") if ch is not None else None,
        "length": int(enc.get("length") or 0),
        "duration": item.findtext("itunes:duration", namespaces=NS),
        "enclosure": enc.get("url"),
    }
with open(out_path, "w") as f:
    json.dump(items, f, indent=1)
for k in sorted(items):
    print(k, items[k]["duration"], items[k]["length"], items[k]["title"])
