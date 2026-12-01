# Finding podcasts with chapter markers

How the educational podcast sets (Talking Real Money, The Intelligence Age) were found,
2026-11-30. Run the scripts from this folder. A third show found this way, Skin Anarchy,
was dropped after scoring: only 26% of its chapter marks sit in a speech pause (random
times: 22%), and spot checks put them mid-sentence, so it can't serve as a reference.

1. Download the Podcast Index catalog (not kept here: 1.85 GB compressed, 5.2 GB as
   SQLite, refreshed weekly). The site refuses generic User-Agents:

   ```bash
   curl -L -A "ChapterEval/1.0 (offline chapter evaluation script)" \
     -o feeds.db.tgz https://public.podcastindex.org/podcastindex_feeds.db.tgz && tar xzf feeds.db.tgz
   ```

2. Pick candidates: live English feeds tagged Education, with an episode in the last 60
   days, at least 10 episodes and a newest episode of at least 15 minutes, not a
   duplicate. 26,863 feeds matched; the 400 most popular are in `candidates.tsv`.
   Note that `duplicateOf` is `''`, not NULL, for non-duplicates.

   ```sql
   SELECT id,url,title,host,popularityScore,newestEnclosureDuration FROM podcasts
   WHERE dead=0 AND lastHttpStatus=200 AND language LIKE 'en%'
     AND 'education' IN (lower(category1),lower(category2),lower(category3),lower(category4),lower(category5),
                         lower(category6),lower(category7),lower(category8),lower(category9),lower(category10))
     AND newestItemPubdate > strftime('%s','now','-60 days') AND episodeCount>=10
     AND newestEnclosureDuration>=900 AND coalesce(duplicateOf,'')=''
   ORDER BY popularityScore DESC, episodeCount DESC LIMIT 400
   ```

   Run with `sqlite3 -separator $'\t' podcastindex_feeds.db "<query>" > candidates.tsv`.

3. `python3 -I check_feeds.py candidates.tsv checked.json` fetches each feed and counts
   `podcast:chapters` among its 10 newest episodes. Result: 292 fetched, 16 with
   chapters. 108 failed to parse, probably because feeds over 8 MB were cut off by the
   read limit; raise it in `get()` to recover them.

4. `python3 -I shortlist.py "<title>" ...` prints episode length, chapter count and
   median chapter length for shows in `checked.json`. Picked the three whose chapters
   run 2.4–3.8 min (closest to lecture chapters). Rejected for chapters around a minute
   long: The Recalibration, The Product Podcast, Tax Relief with Logan Allec. All
   picked shows are on Buzzsprout, so their chapters may be auto-generated (a guess
   from the titles).

5. `python3 -I download.py` saves the episodes of the two kept sets to
   `~/Audio/<show>/<date> - <title>.mp3`, with `<same name>.chapters.json` beside each.
   It picks episodes by publication date from the reference files in
   `eval/<set>/chapters/`, so it fetches the same episodes later, as long as the feed
   still lists them. Copy each `.chapters.json` to `eval/<set>/chapters/<date>.json`
   only when starting a new set; the committed ones are the snapshot that was scored.
