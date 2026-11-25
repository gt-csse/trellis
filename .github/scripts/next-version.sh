#!/usr/bin/env bash
# Print the next CalVer release version, YYYY.M.N (PEP 440: no zero-padding).
# N counts releases within the month, from the existing local v* tags (fetch them
# first). The month comes from $RELEASE_DATE (YYYY-MM-DD) if set, else today in UTC.
set -euo pipefail

if [[ -n "${RELEASE_DATE:-}" ]]; then
  year=${RELEASE_DATE:0:4}
  month=$((10#${RELEASE_DATE:5:2}))
else
  year=$(date -u +%Y)
  month=$((10#$(date -u +%m)))
fi
prefix="$year.$month"

# Highest N among tags v<prefix>.N (N all digits). "v2026.1.*" doesn't match
# "v2026.11.0": the glob needs a "." right after the month.
last=-1
while read -r tag; do
  n=${tag#"v$prefix."}
  if [[ "$n" =~ ^[0-9]+$ ]] && ((10#$n > last)); then
    last=$((10#$n))
  fi
done < <(git tag --list "v$prefix.*")

echo "$prefix.$((last + 1))"
