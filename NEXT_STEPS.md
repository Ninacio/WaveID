# Next steps

Where WaveID stands and what to do next. Last updated 25 December 2026.
Paths are relative to `waveid_platform/` unless they start with `datasets/`.

## How matching works now

1. `services/ranking.py` ranks tracks by their embeddings.
2. `services/landmarks.py` nominates three more by the spectral peaks they share with the
   clip. It is saved in `data/index/landmarks.npz`, and builds what is missing from
   `data/reference/` on the next query.
3. `services/alignment.py` compares the top five and the nominees with the clip's real
   audio (`check_against_audio`). How well the clip fits decides the winner, the start
   time and the confidence label. A fit of 0.55 or more is "high" and 0.45 or more is
   "medium". A lower fit is also "medium" if it reaches 0.3, is twice every other track's
   and at least four others were compared, which rescues noisy clips. Clips of one or two
   seconds need a higher fit, more so against longer tracks (see `SHORT_FIT` in
   `config.py`); longer clips are judged by the figures above.

The API and the evaluation scripts share this code.

## Final score: benchmark version 2

Version 2 small sets, scored once on 25 December 2026 with nothing tuned on them. These
figures are from before the rule for low fits that stand out.

| Level | Pieces | Right song compared with the audio | Right song named | Found by scanning |
| --- | ---: | ---: | ---: | ---: |
| Easy | 102 | 100% | 97% | 96% |
| Medium | 102 | 100% | 96% | 96% |
| Hard | 100 | 100% | 87% | 87% |

- "High" confidence was right for all 264 pieces that got it.
- Scanning with the "high" cut-off named no wrong songs.
- 12 of the 13 hard misses had added noise. Every right song was compared, so these are
  misses of the audio check.
- The embeddings' top five alone held the right song for 63%, 64% and 46%. The code from
  before the peaks was not run on these sets.

## Results on Pex's version 1 sets

Version 1, small sets, 100 altered pieces per level. Nothing was tuned on them.

| Level | Right song compared with the audio | Right song named | Before the peaks | Found by scanning |
| --- | ---: | ---: | ---: | ---: |
| Easy | 100% (was 77%) | 100% | 76% | 99% (was 85%) |
| Medium | 100% (was 69%) | 97% | 68% | 96% (was 77%) |
| Hard | 94% (was 47%) | 85% | 46% | 81% (was 54%) |

- "High" confidence was right for 251 of 252 pieces.
- Scanning along the whole query (`matches_scan_high.csv`) named no wrong songs.
- On hard, most of the remaining misses now happen in the audio check, not the shortlist.
- The toolkit's F-score weights precision nine times as much as recall. Check which
  formula a paper used before comparing scores with it.

## 1. Shortlist fix (done)

On `datasets/shortlist_dev` (599 songs, 598 altered clips) the right song was named for
97% of clips, up from 62%. With each clip's own song removed, no clip got more than
"low". Rebuild the set with `python -m scripts.shortlist_devset`.

- Cross-genre check: 100% (850 of 850) with the audio check, up from 90.1%.
- Query time on a five-song catalogue: 0.25-0.40 s, against 0.16-0.21 s without the
  peaks. On 599 songs the peak search took about 0.14 s on a 28-thread machine (0.9 s
  on one thread).

## 2. Retrain with more noise

The audio check no longer drops a noisy clip for fitting under 0.45 when its track
stands out. On `datasets/shortlist_dev` that took the share named right from 97.3% to
99.2%, with no wrong "high" or "medium" and no missing song accepted. Comparing only the
peaks of each band widened the gap between right and wrong songs a little, but would
move every threshold, so it was not used. The shortlist and the audio check now do well
in noise, so measure what retraining would add before doing it.

`scripts/create_contrastive_data.py` only adds noise at 15 dB. Pex's hard set goes down to
0 dB. Use a range of levels and kinds (white, pink, pulsating, crowds and streets), then
compare with the current model before replacing it. Confidence settings need checking again
after any model change.

## 3. Find every song in a mix (done)

`services/mix.py` identifies 6 s windows every 2 s and joins them into sections.
`POST /query/mix` returns them, and the results page lists them for clips of 20 s or more, under a timeline of
the clip that plays from wherever it is pressed. The tracklist can be saved as text, CSV or a
cue sheet.
`scripts/pexeso_benchmark.py` scans the same way. Its "scan" figures above are from before
the two changes below and have not been rerun.

- While a window still fits its predecessor's track at "high", only that spot is checked
  and the search is skipped.
- Where sections of different songs overlap, they are now cut where the audio changes over.

`python -m scripts.mix_devset` builds mixes with known answers and `python -m
scripts.mix_eval` scores them. FMA could not be downloaded when this was done, so these are
from 600 generated songs (`scripts/synthetic_songs.py`), ten mixes a set, 4 cores:

| Added noise | Songs found (before, after) | Wrong sections | Time per minute |
| --- | --- | --- | --- |
| none | 64/64, 64/64 | 0, 0 | 14.3 s, 4.7 s |
| level with the music (0 dB) | 64/64, 64/64 | 0, 0 | 17.6 s, 6.5 s |
| 9 dB above the music | 56/64, 56/64 | 0, 0 | 16.2 s, 11.9 s |

- On real music (`datasets/shortlist_dev`, ten mixes of 24 minutes a set, 583 songs in the
  catalogue), comparing today's code with following and trimming switched off against the
  app as it is:

| Added noise | Songs found (before, after) | Wrong sections | Time per minute |
| --- | --- | --- | --- |
| none | 64/64, 64/64 | 0, 0 | 9.8 s, 3.7 s |
| level with the music (0 dB) | 61/64, 61/64 | 0, 0 | 10.4 s, 7.0 s |
| 9 dB above the music | 47/64, 47/64 | 0, 0 | 9.7 s, 11.3 s |

- Heavy noise is the weak spot, with or without the speed-up. The slower time there is from
  one timing run.
- A crossfade now belongs to one song up to its middle and to the other after it.

## 4. Later

- Speed changes beyond 0.80-1.25 (2 of 8 such pieces found).
- Short clips against long tracks still match falsely about 1-2% of the time (1 to 3 s
  against five and ten-minute tracks). A higher `SHORT_FIT` lowers that for 1 and 2 s and
  loses more right answers, mostly on 1 s clips. The cut-offs were fitted on free game
  music and checked on FMA small: repeat with `python -m scripts.fit_by_length` and
  `python -m scripts.false_matches`.
- Catalogues of thousands of songs. With 10,000 generated 30 s tracks on 4 cores
  (`python -m scripts.scale_benchmark`), an upload takes 2.4 s and a query 1.4 s:
  - 1 s of the query ranks every track's fingerprints, one track at a time.
  - The upload rewrites `catalogue.json` twice (94 MB), then the embeddings (310 MB
    with their ids) and `landmarks.npz` (240 MB), all whole.
  - The first query after a restart takes 8 s, mostly reading the index and sorting
    the peak table.

## First test on real sets

Two real recordings of 45 and 60 minutes, against 10 tracks, first took 14 and 18 minutes to
scan, as most of their windows match nothing and each is searched in full. The hour now
takes 2.8 minutes through the server, using about 4 cores, with the same songs at the same
times. In 370 single comparisons and three stretches of the recordings, every placement and
fit was the same as before. What made the difference:

- Tracks are cut into blocks of a fixed length, so the clip's transforms are shared by all
  tracks, and each track's are kept between windows (256 MB at most).
- Sums over the bands are matrix products, in steps large enough for threads to run side by
  side. All tracks of a window are compared at once, and three windows where none is followed.
- `KMP_BLOCKTIME=0` stops PyTorch's idle threads from holding several cores.

Worker processes were tried and ran out of memory, as each loads its own libraries.

### Songs playing under others

A song under a louder one may never reach the cut-offs. Fits of 0.22 or more now count if
they line up (same speed and pitch, next place in the track) for 16 s. While a strong song is followed, every second window is still searched, which
costs some of the speed-up. `mix_devset --layered 0.4 --left-out 0.4` builds the test:

| Layered mixes | Songs found without, with | Wrong |
| --- | --- | --- |
| 16 mixes, before the 16 s minimum was set | 95, 113 of 128 | 0 |
| 6 fresh mixes, with it | 34, 42 of 48 | 0 |

The minimum was set on 40 minutes of a real set with 300 absent songs added, where runs of
12-14 s named absent songs. With it, 24 minutes of another real recording with 290 others
gave none.

These songs used to be "low" however long they lined up. A remix keeps the singing and
swaps the beat, so they are now judged by the range of the voice (250-3000 Hz): a median
fit of 0.35 over 24 s is "high", 0.28 is "medium", and less is not listed. The cut-offs come from the best places
for 599 absent songs in 16 s pieces of a real set and of GTZAN music (about 18,000 pairs):
the whole sound fitted by up to 0.35, the range of the voice by at most 0.26. On 6 fresh
mixes with only the part above 250 Hz of the second song
(`--layered 0.6 --left-out 0.4 --over-from-hz 250`), 51 of 56 songs were found, 41 sections
were "high" and 10 "medium", and none was wrong. A real remix that lines up for 146 s went
from "low" to "high". Checks saved in the browser keep the label they were given.

A song under another beat can drop below 0.22 for a while, or fit a repeat of itself better,
so one playing was listed in pieces. Two sections of a track on one line through it (same
pitch, speeds within 0.03) are now joined by `bridge` when the voice is there between them:
followed along the line, its median must reach 0.28, with no two windows in a row below 0.2.
In a real set where one song came out as four pieces, the voice fitted by 0.24-0.52 all the
way through and by 0.15 or less before and after, and the song is now one section. With 16 or
30 s of another song put in the middle, it stays two.

### Songs held in a loop

A DJ often keeps a few seconds of one song going under another by starting them over. Each jump
back breaks the straight line the scan looks for, so such a song was only listed for as long as
it ran straight. `repeats` now follows every song that was found, in 6 s windows and in the range
of the voice, for as long as its places are whole phrases (2 to 16 s) apart. It needs 8 windows.

- In a real set, two such mixes were cut short or shown as one song after the other. Both now
  show as songs that overlap. In a second set, four pieces of one song became one section. The
  places in the new stretches moved on with the clip where they were checked.
- It only extends songs that were found already. Allowed to start from faint matches, it would
  have named wrong songs: in 6,567 tries of absent songs over a real set, 3 kept it up for 8
  windows, because a clip that loops makes anything else seem to repeat too.
- Six layered practice mixes gave no wrong section, and a third real set came out the same.
- The page compares such a song over its longest stretch without a jump.

### Whose beat, whose vocals

When two sure songs play together for 12 s or more, `services/layers.py` compares up to five
10 s windows of the clip with both originals. The bass (60-170 Hz) tells whose beat it is, and
the held, wavering middle of the stereo image tells whose singing. `/query/mix` sends this as
`layers`, with None for whatever isn't clear. It was scored on 180 mashups of known make-up, 36
of each kind, from songs of the catalogue:

| Mashup | Beat named | Vocals named | Wrong song |
| --- | --- | --- | --- |
| Beat over beat, or both songs whole (three kinds) | 0 of 108, as it should be | 0 | 0 |
| Vocals over another song's beat | 36 of 36 | 15 of 36 | 0 |
| Vocals over another whole song | 36 of 36 | 7 of 36 | 0 |
| A whole song without its bass, over another | 35 of 36 | 5 of 36 | 0 |

The vocals were taken out of finished songs, so the mashups are rougher than real ones. In a
real set with one such overlap, both were named right in every stretch tried, also with the bass
cut below 300 Hz to imitate a phone. In the last kind both songs may sing, and only one is named.

Still open:

- In the first recording one absent song was named "medium" from a single 6 s window, by the
  rule for low fits that stand out. In a mix, that rule could ask for neighbours that agree.

## Long reference tracks

Tracks may be up to 60 minutes and 150 MB (`MAX_REFERENCE_SECONDS`,
`MAX_REFERENCE_UPLOAD_MB`). Clips may now be as long and as large, so that a
whole set can be checked: an hour-long mix of development songs took 22 s for `/query`
and 124 s for `/query/mix`, and found all 110 songs in the catalogue. `/query` still holds
up other requests for up to 9 s at that length. The points below were measured on generated
audio with a 4-core machine, not on real recordings. Still to do:

- **Short clips are matched wrongly more often.** A long track has more places to fit by
  chance, and the 0.45 cut-off was tuned on short songs. Of 30 generated clips that were
  not in an hour-long track, all 30 of 2 s and 8 of 5 s still reached 0.45, against 11
  and 0 for a three-minute track. The generated audio all sounds alike, so real music
  should do much better. Measure it on real long recordings before changing a threshold.
- Speed: a clip takes several seconds to compare with an hour-long track, and about half
  a minute the first time after a restart if it is a large MP3. A mix scan compares every
  window, so it took about 4 minutes per minute of audio with one such track. That was
  before the scan began following tracks. One minute taken from an hour-long track now takes 4 s,
  against 92 s with following off; windows that are not in it still cost as much.
- Adding one takes up to a minute and about 2 GB of memory. The server keeps answering
  meanwhile, and long uploads are prepared one at a time. Queries still run on the event
  loop, so a slow one holds up other requests.
- Spectral-peak pairs found in over 100 places are ignored, so long tracks may weaken the
  peaks' nominations for every track. Not measured.

## Running the benchmark

```bash
cd waveid_platform
python -m scripts.pexeso_benchmark --data "../datasets/pexafb/hard_small/pexafb_hard_small" --output-dir "../datasets/pexafb/results/hard"
```

About 10 minutes per level. Results so far are in `datasets/pexafb/results/`: `pieces.csv`
has one row per altered piece. The `_peaks` folders
(version 1, before the rule for low fits), `_standout` folders (version 1, current) and
`v2_*` folders (version 2) hold the latest results. Version 2 is now used
up as an unseen test: don't tune on it either. The `datasets/` folder is not in git, so a fresh copy of
this repository has to download the data again (see `waveid_platform/README.md`).

## Take care

- Back up or checksum `data/index/` before testing. Scripts without a temporary index add
  tracks to the app's real catalogue.
- Clips sent to `/query` are no longer kept. `data/query/` still holds the ones that earlier
  versions saved; clearing the catalogue deletes them too.
- Use at most six worker processes: running more has used up the memory.
