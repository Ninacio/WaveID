# Next steps

Where WaveID stands and what to do next. Last updated 24 December 2026.
Paths are relative to `waveid_platform/` unless they start with `datasets/`.

## How matching works now

1. `services/ranking.py` ranks tracks by their embeddings.
2. `services/landmarks.py` nominates three more by the spectral peaks they share with the
   clip. It is saved in `data/index/landmarks.npz`, and builds what is missing from
   `data/reference/` on the next query.
3. `services/alignment.py` compares the top five and the nominees with the clip's real
   audio (`check_against_audio`). How well the clip fits decides the winner, the start
   time and the confidence label. A fit of 0.55 or more is "high" and 0.45 or more is
   "medium".

The API and the evaluation scripts share this code.

## Results on Pex's open benchmark

Version 1, small sets, 100 altered pieces per level. Nothing was tuned on them.

| Level | Right song compared with the audio | Right song named | Before the peaks | Found by scanning |
| --- | ---: | ---: | ---: | ---: |
| Easy | 100% (was 77%) | 99% | 76% | 99% (was 85%) |
| Medium | 100% (was 69%) | 96% | 68% | 96% (was 77%) |
| Hard | 94% (was 47%) | 79% | 46% | 81% (was 54%) |

- "High" confidence was right for 251 of 252 pieces.
- Scanning along the whole query (`matches_scan_high.csv`) named no wrong songs.
- On hard, most of the remaining misses now happen in the audio check, not the shortlist.
- The toolkit's F-score weights precision nine times as much as recall. Check which
  formula a paper used before comparing scores with it.

## 1. Shortlist fix (done, final score still to take)

On `datasets/shortlist_dev` (599 songs, 598 altered clips) the right song was named for
97% of clips, up from 62%. With each clip's own song removed, no clip got more than
"low". Rebuild the set with `python -m scripts.shortlist_devset`.

- Cross-genre check: 100% (850 of 850) with the audio check, up from 90.1%.
- Query time on a five-song catalogue: 0.25-0.40 s, against 0.16-0.21 s without the
  peaks. On 599 songs the peak search took about 0.14 s on a 28-thread machine (0.9 s
  on one thread).

Left to do:

- [ ] Take the final score from the benchmark's version 2 sets, which are not downloaded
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
- Catalogues of thousands of songs: every fingerprint is compared today, and
  `landmarks.npz` is rewritten whole on each upload (14 MB for 599 short songs).
- Songs longer than 10 minutes are rejected (`MAX_DURATION_SECONDS`).

## Running the benchmark

```bash
cd waveid_platform
python -m scripts.pexeso_benchmark --data "../datasets/pexafb/hard_small/pexafb_hard_small" --output-dir "../datasets/pexafb/results/hard"
```

About 10 minutes per level. Results so far are in `datasets/pexafb/results/`: `pieces.csv`
has one row per altered piece. The `_peaks` folders
are the current results. The `datasets/` folder is not in git, so a fresh copy of
this repository has to download the data again (see `waveid_platform/README.md`).

## Take care

- Back up or checksum `data/index/` before testing. Scripts without a temporary index add
  tracks to the app's real catalogue.
- Use at most six worker processes: running more has used up the memory.
