#!/usr/bin/env bash
# Fetch the Podcasting 2.0 feed and the chapters file of each episode in EPISODES
# (default 269-278) into feed.xml, items.json and chapters/<episode>.json.
# The server rejects generic User-Agents, so this sends a neutral, descriptive one.
set -euo pipefail
cd "$(dirname "$0")"
read -ra episodes <<< "${EPISODES:-$(seq -s " " 269 278)}"
UA="ChapterEval/1.0 (offline chapter evaluation script)"
curl -sSL --fail --max-time 60 -A "$UA" -o feed.xml https://feeds.podcastindex.org/pc20.xml
python3 -I feed_items.py feed.xml items.json "${episodes[@]}"
mkdir -p chapters
for ep in "${episodes[@]}"; do
  url=$(python3 -I -c 'import json,sys; print(json.load(open("items.json"))[sys.argv[1]]["chapters"])' "$ep")
  # The feed wraps the file in a redirect proxy; fetch the file it points to.
  curl -sSL --fail --max-time 30 -A "$UA" -o "chapters/$ep.json" "${url##*/chapters/}"
done
echo "$(find chapters -name '*.json' | wc -l | tr -d ' ') chapter files"
