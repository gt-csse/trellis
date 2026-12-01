#!/usr/bin/env bash
# Fetch YouTube metadata (no video) for every id in ids.txt into info/<id>.json:
# id, title, duration, chapters [{start_time, end_time, title}], description.
# The description tells hand-written chapters (timestamps in it) from YouTube's
# auto-generated ones (none). Usage: ./fetch_metadata.sh   (run from anywhere)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p info
while read -r id; do
  [[ -z "$id" || -s "info/$id.json" ]] && continue
  yt-dlp --quiet --no-warnings --skip-download \
    --print-to-file '%(.{id,title,duration,chapters,description})j' "info/$id.json" \
    "https://www.youtube.com/watch?v=$id" || echo "failed: $id" >&2
done < ids.txt
echo "$(find info -name '*.json' | wc -l | tr -d ' ') of $(grep -c . ids.txt) fetched"
