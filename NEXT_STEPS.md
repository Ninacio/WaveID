# Next steps

Where WaveID stands and what to do next. Last updated 24 December 2026.
Paths are relative to `waveid_platform/` unless they start with `datasets/`.

## How matching works now

1. `services/ranking.py` ranks tracks by their embeddings.
2. `services/alignment.py` compares the top five with the clip's real audio
   (`check_against_audio`). How well the clip fits decides the winner, the start time and
   the confidence label. A fit of 0.55 or more is "high" and 0.45 or more is "medium".

The API and the evaluation scripts share this code.

## Results on Pex's open benchmark

Version 1, small sets, 100 altered pieces per level, nothing tuned on them.

| Level | Right song, fingerprints only | In the top five | With audio check |
| --- | ---: | ---: | ---: |
| Easy | 69% | 77% | 76% |
| Medium | 60% | 69% | 68% |
| Hard | 36% | 47% | 46% |

- "High" confidence was right for 177 of 178 pieces.
- **107 of the 110 misses never reached the top five**, so the audio check never saw them.
  Given the right song, it was confident and in the right place on 75 of those 107. That
  suggests a ceiling of about 98% / 92% / 75% for a perfect shortlist.
- Noise is the main cause: 85% right without added noise, 42% with it.
- Scanning along the whole query (`matches_scan_high.csv`) found 85% / 77% / 54% of the
  songs and named no wrong ones.
- The toolkit's F-score weights precision nine times as much as recall. Check which
  formula a paper used before comparing scores with it.

## 1. Shortlist fix (started, no app code written yet)

**Goal:** get the right song into the set the audio check compares, even in noise,
without making queries slow.

**Plan:** add a second way to nominate songs, and check its best few together with the
embeddings' top five.

- Find the loudest peaks in a log-frequency spectrogram, pair each with a few that follow,
  and store (first pitch, pitch difference, time gap) with the song and time.
- Try the query at a range of speeds and pitches by changing the pairs' numbers instead of
  processing the audio again. Cover at least what the audio check covers: speed 0.80-1.25,
  pitch +/-6 semitones.
- Score a song by how many pairs agree on one place in it.
- Simpler option to compare against: a longer embedding shortlist. Measure how it scales,
  because each extra audio comparison costs time.

**Develop on** `datasets/shortlist_dev`, not on Pex's sets. It holds 599 songs and 598
altered clips, with none of the benchmark's songs. Rebuild it in about a minute with
`python -m scripts.shortlist_devset`. Measure how often the right song is in the
shortlist, by kind of change, for the embeddings alone, the new method alone, and both.

**To put it in the app:**

- New service next to `ranking.py`, saved with the index in `data/index/`.
- Update it on ingest, delete and reset, and build it from `data/reference/` for tracks
  that were added before it existed.
- Feed it into `check_against_audio`. `scripts/run_evaluation.py`,
  `scripts/query_smoke_test.py` and `scripts/pexeso_benchmark.py` must use it too.
  `scripts/isolated_index.py` must redirect its files, or evaluations would write to the
  app's real index.

**Done when:**

- [ ] The benchmark improves on all three levels, and "high" is still almost never wrong.
- [ ] Clips of songs that are not in the catalogue still get "low".
- [ ] `scripts/cross_genre_eval.py --tracks-per-genre 5 --max-query-segments 0` is no worse
      than 90.1% with the audio check.
- [ ] Query time is measured (0.3-0.7 s on a five-song catalogue today).
- [ ] The final score comes from the benchmark's version 2 sets, which are not downloaded
      yet and should not be used for tuning.

## 2. Retrain with more noise

`scripts/create_contrastive_data.py` only adds noise at 15 dB. Pex's hard set goes down to
0 dB. Use a range of levels and kinds (white, pink, pulsating, crowds and streets), then
compare with the current model before replacing it. Confidence settings need checking again
after any model change.

## 3. Find every song in a mix

The app names one song per clip. `scripts/pexeso_benchmark.py` already has a working
version that scans short windows and joins them (`_join`). Move it into the backend and
show a list of songs with times on the results page.

## 4. Later

- Speed changes beyond 0.80-1.25 (2 of 8 such pieces found).
- Catalogues of thousands of songs: every fingerprint is compared today.
- Songs longer than 10 minutes are rejected (`MAX_DURATION_SECONDS`).

## Running the benchmark

```bash
cd waveid_platform
python -m scripts.pexeso_benchmark --data "../datasets/pexafb/hard_small/pexafb_hard_small" --output-dir "../datasets/pexafb/results/hard"
```

About 10 minutes per level. Results so far are in `datasets/pexafb/results/`: `pieces.csv`
has one row per altered piece. The `datasets/` folder is not in git, so a fresh copy of
this repository has to download the data again (see `waveid_platform/README.md`).

## Take care

- Back up or checksum `data/index/` before testing. Scripts without a temporary index add
  tracks to the app's real catalogue.
- Use at most six worker processes: running more has used up the memory.
