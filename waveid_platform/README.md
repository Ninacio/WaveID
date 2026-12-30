# WaveID Platform Prototype

This repository contains a minimal prototype for the WaveID platform,
an audio identification system designed to recognise heavily
transformed music clips in short‑form media. It accompanies the
deliverable D1 and implements a scaffold ready for extension in
Deliverable 2.

## Structure

- `waveid_backend/` – FastAPI backend application with endpoints for
  ingesting reference tracks and querying short audio clips. It uses
  stub implementations for embedding extraction and vector search,
  which can be replaced with real models and FAISS indices in later
  iterations.
- `requirements.txt` – Python dependencies.

## Running the Backend

Create a virtual environment and install the requirements:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Start the server using Uvicorn:

```bash
uvicorn waveid_backend.main:app --reload
```

---

## Demo Workflow

End-to-end flow for demonstrating WaveID: ingest reference tracks, run the backend, and query with a short clip.

### 1. Prepare the environment

```bash
cd waveid_platform
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Ingest reference tracks (choose one)

**Option A – Via API (interactive demo):** Start the server, then upload tracks with `curl` or Postman (see API Reference below).

**Option B – Via CLI (recommended for many tracks):**

```bash
python -m scripts.ingest_dataset --dataset "../datasets/GTZAN/genres_original" --limit 5
```

This ingests up to 5 tracks per genre into the catalogue. Run this *before* starting the backend so the index is populated; the backend loads the persisted catalogue on startup.

### 3. Build the frontend and start the backend

```bash
cd waveid_frontend
npm install
npm run build
cd ..
python -m waveid_backend
```

- **Web UI:** `http://localhost:8000` – the React frontend (needs the build above)
- **API docs:** `http://localhost:8000/docs`
- **On your phone:** the `https://` address it prints when it starts, such as `https://192.168.1.10:8443`, on the same Wi-Fi

The phone warns you the first time, because WaveID makes the certificate for that address itself. On an iPhone choose **Show Details**, then **visit this website**; on Android choose **Advanced**, then **Proceed**. Only do that for the address WaveID printed. If the page doesn't open at all, let Python through the computer's firewall. The certificate and its key are kept in `data/certificate/`, which Git ignores: don't share the key.

While working on the backend, `uvicorn waveid_backend.main:app --reload --host 0.0.0.0 --port 8000` restarts it after every change, but has no secure address. Run one or the other, not both: each keeps the catalogue in memory.

### 4. Query with a clip

Upload a short audio clip (WAV, MP3, M4A, or AU) that matches one of the ingested tracks (or a transformed variant):

```bash
curl -X POST "http://localhost:8000/query" \
  -H "accept: application/json" \
  -F "file=@path/to/query_clip.wav"
```

The response lists top-k matched tracks with similarity scores.

In the web UI you can also press **Listen** to record what is playing near you. Browsers only allow the microphone on `localhost` or over HTTPS, so on a phone use the `https://` address from step 3. For **One song** it checks as it listens and stops once it is sure, or after a minute. A clear song takes about 10 seconds; a remix can take the whole minute. For a **DJ set** it goes on until you press **Find songs**, for up to 10 minutes. Record at least 45 seconds, as a song may play over another beat.

### 5. Verify the catalogue

```bash
curl "http://localhost:8000/catalogue"
```

Catalogues saved by earlier versions may hold tracks whose fingerprints were mixed up or
lost when another track was deleted. The backend looks for them when it starts and lists
any it finds in its log. To repair them, delete all the listed tracks and add them again.
Deleting removes the stored audio too, so first copy it from `data/reference/` if you have
no other copy.

### 6. Score a DJ set

Open `http://localhost:8000/sets` (also linked from Identify), drop recordings of sets whose real tracklist you know, and paste each tracklist. The page lists the songs WaveID found, missed and named wrongly, for each set and for all of them.

- One song on each line, as `0:00 Artist - Title`. Times are optional; with them, a right name at the wrong time doesn't count. `ID - ID` lines are left out of the score.
- Results of another recognition service can be pasted as its JSON reply, a CSV file or a list. "Gaps filled" is how many of the songs it missed were found by WaveID.
- Names are matched by title and artist, whatever the capitals, accents or guest artists. Each match can be changed by hand.
- Sets, results and scores stay in the browser. "Save scores" writes a CSV file.

---

## Tests

```bash
python -m unittest
```

The tests use temporary catalogues, never the app's own one.

---

## Settings and Keys

Copy the example file, fill it in, and restart the server:

```bash
cd waveid_platform
cp .env.example .env   # Windows: copy .env.example .env
```

The server and the scripts read `waveid_platform/.env` wherever they are started from. A real environment variable wins over the same name in the file. Git ignores `.env`: never commit it.

**Protecting the server:** with `WAVEID_API_KEY` set, delete, reset and metadata edits need that key. Uploading reference tracks needs it too if `WAVEID_REQUIRE_API_KEY=true`. Queries, identification and the catalogue list stay open. The whole catalogue can only be cleared on the computer the server runs on, with the app opened at `localhost`, key or no key; requests from other devices, through a tunnel or from another website are refused. Enter the same key on the Settings page of the web UI.

**Global identification of uploads** needs two things:

1. A free AcoustID application key from <https://acoustid.org/new-application>, as `WAVEID_ACOUSTID_API_KEY`.
2. Chromaprint's `fpcalc` program. On Windows, set `FPCALC` to the full path of the copy in `tools/Chromaprint/`, with forward slashes. On macOS run `brew install chromaprint`, on Debian or Ubuntu `apt install libchromaprint-tools`.

Check the setup:

```bash
curl "http://localhost:8000/identify/status"
```

`acoustid_configured` and `fpcalc_available` should both be `true`.

---

## API Reference

Base URL: `http://localhost:8000` (default). All endpoints return JSON unless noted.

### `GET /health`

Health check. Use to verify the server is running.

**Example:**

```bash
curl "http://localhost:8000/health"
```

**Response:**

```json
{"status": "ok", "key_needed": false, "secure_port": null}
```

`key_needed` is true if editing and deleting songs takes the API key.

---

### `POST /ingest-track`

Ingest a reference track. Upload an audio file (WAV, MP3, M4A such as a voice memo, or AU). The file is segmented, embedded, and added to the catalogue. Max file size: 150 MB; max duration: 60 minutes. An hour of MP3 fits at up to 320 kbit/s; an hour of CD-quality WAV does not, so convert it first.

Adding an hour-long track took about half a minute and up to 2.5 GB of memory on a 4-core machine, and the server answers nothing else meanwhile. Each query that compares a clip with such a track takes several seconds, and the list of songs in a mix takes far longer. To change the limits, see `.env.example`.

The title, artist and ISRC come from the ID3 tags of an MP3, or the title and artist from a file name such as `Artist - Title.mp3`. Send `title`, `artist` or `isrc` with the file to use those instead. For songs added before this was read, stop the server and run `python -m scripts.fill_song_details --write`: it fills in only what is empty, after copying `catalogue.json`.

**Example:**

```bash
curl -X POST "http://localhost:8000/ingest-track" \
  -H "accept: application/json" \
  -F "file=@path/to/reference_track.wav"
```

**Response:**

```json
{
  "message": "Ingested reference_track.wav",
  "track_id": "abc123-def456-...",
  "num_segments": 12,
  "duration_seconds": 30.0
}
```

---

### `POST /query`

Identify an unknown audio clip. Max file size: 150 MB; max duration: 60 minutes (the same for `/query/mix`), so a whole DJ set fits as MP3. The clip is not kept. Upload a short clip; the server returns top-k matches ranked by how well the clip follows each track in time order, blended with a small nearest-neighbour score.

**Example:**

```bash
curl -X POST "http://localhost:8000/query" \
  -H "accept: application/json" \
  -F "file=@path/to/query_clip.wav"
```

**Response:**

```json
{
  "query_embedding": [0.1, -0.2, ...],
  "confidence_gap": 0.41,
  "confidence_label": "high",
  "matches": [
    {
      "track_id": "abc123-def456-...",
      "filename": "reference_track.wav",
      "score": 0.95,
      "similarity": 0.89,
      "coverage": 0.75,
      "hits": 3
    }
  ]
}
```

- `score`: Relative confidence over returned candidates (higher = stronger separation from alternatives, not a calibrated probability).
- `similarity`: Mean cosine similarity along the best time-ordered run of segments in that track.
- `coverage`: Fraction of query segments that line up in time with this track.
- `hits`: Number of query segments that line up in time with this track.
- `confidence_gap`: Difference between top-1 and top-2 confidence.
- `confidence_label`: `high`, `medium`, or `low`, based on how well the clip fits the matched track's own audio. Clips of one or two seconds need a better fit, more so against long tracks. If they cannot be compared, it falls back to how far the track leads every other track and how many segments line up in time.

---

### `POST /identify`

Look up a whole track in AcoustID and MusicBrainz, instead of your own catalogue. See [Settings and Keys](#settings-and-keys) first.

```bash
curl -X POST "http://localhost:8000/identify" -F "file=@path/to/full_track.mp3"
```

AcoustID compares the first two minutes and the total length, so send the full track. It is not made for short clips or altered audio; use `POST /query` for those.

Or send a link to a public SoundCloud track, which needs no keys:

```bash
curl -X POST "http://localhost:8000/identify" -F "soundcloud_url=https://soundcloud.com/artist/track"
```

A link is matched by its title and uploader, because SoundCloud's API terms do not allow fingerprinting its audio. A track with an unusual title may not be found, and a match does not prove the audio is the same.

The response has `identified`, a `message` to show, and up to five `candidates` with title, artist, release, ISRC and links. If a key or `fpcalc` is missing, `identified` is `false` and `message` says what to fix.

---

### `GET /catalogue`

List all ingested tracks.

**Example:**

```bash
curl "http://localhost:8000/catalogue"
```

**Response:**

```json
[
  {
    "track_id": "abc123-def456-...",
    "filename": "blues.00000.wav",
    "num_segments": 15,
    "duration": 30.0,
    "title": "",
    "artist": "",
    "isrc": "",
    "tags": []
  }
]
```

---

### `GET /catalogue/{track_id}`

Get metadata and segment list for a specific track.

**Example:**

```bash
curl "http://localhost:8000/catalogue/abc123-def456-..."
```

**Response:**

```json
{
  "track_id": "abc123-def456-...",
  "filename": "blues.00000.wav",
  "num_segments": 15,
  "duration": 30.0,
  "segments": [
    {
      "segment_id": "seg_001",
      "start_time": 0.0,
      "end_time": 2.0,
      "embedding_id": "emb_xyz"
    }
  ]
}
```

---

### `GET /catalogue/{track_id}/audio`

The track's stored audio file. With `start` and `duration` (seconds), only that stretch, as WAV:

```bash
curl -o part.wav "http://localhost:8000/catalogue/abc123-def456-.../audio?start=3500&duration=10"
```

---

### Postman / Swagger

- **Swagger UI:** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`

Use the "Try it out" buttons to upload files and test endpoints interactively.

---

## Dataset Ingestion (Offline)

Reference catalogues should be ingested offline instead of uploading
thousands of tracks through the API. This is faster, more reliable,
and mirrors production systems where ingestion is a batch process and
the API handles only short query clips.

Use the CLI script:

```bash
python -m scripts.ingest_dataset
```

By default it looks for datasets under `datasets/gtzan/genres_original`
relative to the repo root. You can override the location and set limits:

```bash
python -m scripts.ingest_dataset --dataset "datasets/GTZAN/genres_original" --limit 10
```

## Query Smoke Test

Run a quick end-to-end check without the API:

```bash
python -m scripts.query_smoke_test --reference "path/to/ref.wav" --query "path/to/query.wav"
```

For quicker checks on larger catalogues, limit query windows:

```bash
python -m scripts.query_smoke_test --reference "path/to/ref.wav" --query "path/to/query.wav" --max-query-segments 5
```

## Tests

```bash
pip install pytest httpx
python -m pytest tests
```

The rules of the set checker have their own tests (Node 22.18 or later):

```bash
cd waveid_frontend
npm test
```

The tests replace AcoustID, MusicBrainz and SoundCloud with stand-ins, so they need no keys or network. The two that fingerprint audio are skipped if `fpcalc` is missing. The API tests upload and query generated audio on a temporary catalogue, and the run fails if anything under `data/` changes.

GitHub runs these tests, and the frontend's lint and build, on every push and pull request (`.github/workflows/checks.yml`).

## Large Catalogues

Time uploads and queries on catalogues of generated tracks, without touching the app's own one:

```bash
python -m scripts.scale_benchmark --cache /path/outside/the/repo --sizes 1000 10000
```

The first run makes the tracks, which takes several minutes and about 10 GB in the cache folder.

## Transformation Generator (Evaluation Prep)

Generate transformed variants (pitch, tempo, noise, crop) from one clip:

```bash
python -m scripts.evaluate_transformations --input "path/to/audio.wav" --output-dir "data/query/eval"
```

Quick sanity run on a short excerpt:

```bash
python -m scripts.evaluate_transformations --input "path/to/audio.wav" --output-dir "data/query/eval" --max-seconds 5
```

**From preloaded catalogue:** Generate transforms for all ingested reference tracks in one go:

```bash
python -m scripts.generate_transforms_from_catalogue
```

Options: `--limit 5` (process only 5 tracks), `--max-seconds 5` (shorter clips), `--dry-run` (show plan without running).

## Evaluation Runner (CSV Report)

Run transformed clips through query matching and save a CSV summary:

```bash
python -m scripts.run_evaluation --reference "path/to/ref.wav" --queries-dir "data/query/eval/blues00000_short" --output-csv "data/index/eval_results.csv" --fresh-index
```

Each clip is scored twice, so one run gives both accuracies:

| Columns | Meaning |
| --- | --- |
| `hit_top1`, `hit_topk`, `rank` | Fingerprint ranking alone |
| `checked_top1`, `checked_topk`, `checked_rank`, `checked_filename` | After the shortlist (the top five, plus up to three tracks that share the most spectral peaks with the clip) is compared with the clip's audio, as the app does |
| `audio_fit`, `confidence_label`, `matched_start` | How well the clip fits the top track, the label the app would show, and where the clip starts in that track (seconds) |

`--max-query-segments` limits how much of each clip both steps use. Use `0` for the whole clip, which is what the app does.

`--fresh-index` uses a temporary catalogue that is deleted afterwards. Without it, the reference is added to the app's own catalogue. `cross_genre_eval` and `severity_sweep` always use a temporary one.

Summarise the results (overall and by transform):

```bash
python -m scripts.summarise_evaluation --input-csv "data/index/eval_results.csv" --output-csv "data/index/eval_summary.csv" --severity-output-csv "data/index/eval_summary_severity.csv" --report-md "data/index/eval_report.md"
```

Run all three steps in one command:

```bash
python -m scripts.run_eval_pipeline --reference "path/to/ref.wav" --max-seconds 5 --max-query-segments 1 --top-k 3 --fresh-index
```

Run a multi-reference sweep:

```bash
python -m scripts.run_evaluation_sweep --references-dir "path/to/genre_folder" --limit-references 3 --max-seconds 5 --max-query-segments 1 --limit-queries 3 --top-k 3 --fresh-index
```

## Wrong Matches by Clip and Track Length

The cut-offs for very short clips come from two scripts. The first measures how well clips fit single tracks of 30 s to 10 minutes, the second counts wrong and right matches over whole catalogues. Both take any folder of MP3s and join songs to make long tracks:

```bash
python -m scripts.fit_by_length --music "../datasets/fma/fma_small" --output fits.csv
python -m scripts.fit_by_length --report fits.csv
python -m scripts.false_matches --music "../datasets/fma/fma_small" --output queries.jsonl
python -m scripts.false_matches --report queries.jsonl
```

FMA small's songs are only 30 s long, so give the second script `--inside 550` with it. `--report` with `--flat` shows what the same queries got with one cut-off for every length. Both runs take a few hours. `python -m scripts.false_matches --devset "../datasets/shortlist_dev" --output dev.jsonl` asks the development set's clips instead.

## Pex Open Benchmark

Compare WaveID with other systems on [Pex's open benchmark](https://github.com/Pexeso/audio-fingerprinting-benchmark-toolkit). Download one of its data files (the small ones are about 700 MB), unzip it under `datasets/`, then:

```bash
python -m scripts.pexeso_benchmark --data "../datasets/pexafb/pexafb_hard_small" --output-dir "../datasets/pexafb/results/hard"
```

This takes about 10 minutes. It prints how often the right song is found, and writes `matches_*.csv` files for the toolkit's own `evaluate_matches.py`. The app's catalogue is not used or changed.

## Mix Scanning

`POST /query/mix` lists every catalogue song heard in a long clip. Two that play at once for
12 seconds or more are also listed in `layers`, with the `track_id` of the one that gives the
`beat` and the one whose `voice` is heard over it. Either is `null` if it isn't clear.

The app also shows how much of the clip each song covers, and how much is identified in all.
Songs that overlap each count in full, and songs with low confidence don't count as identified.
It measures time in the clip. It says nothing about who owns a song or how royalties are split.

To develop it, build
mixes with known answers from the development songs (`python -m scripts.shortlist_devset`),
then score the scan:

```bash
python -m scripts.mix_devset
python -m scripts.mix_eval
```

`mix_devset` joins excerpts into mixes, some changed in speed, with crossfades or cuts
between them, and keeps a fifth of the songs out of the catalogue. `--noise-db` adds white
noise, `--layered` plays a second song over some excerpts, and `--over-from-hz 250` takes the
beat and bass out of those, as when one song's vocals are played over another's beat.
`mix_eval` uses a temporary catalogue and prints the songs found, wrong sections
for each confidence label, overlaps and the time per minute of audio.

Without FMA, `python -m scripts.synthetic_songs` generates simple stand-in songs. Pass
`--songs "../datasets/synthetic_dev"` to both commands. Use their figures to compare
versions of the code, not as accuracy on real music.

## Dissertation Documentation Notes (Short)

Use these notes directly in Chapter 5 to keep reporting consistent and concise:

- **Scoring interpretation:** Treat `score` as relative confidence across retrieved candidates, not an absolute per-track probability.
- **Fixed protocol:** Report dataset split, transform set, catalogue size, and fixed query settings (`segment`, `hop`, `top_k`).
- **Core metrics:** Include Top-1 and Top-k (Top-3 or Top-5), plus confidence gap summary. Say whether each figure is with or without the audio check.
- **Error analysis:** Add 3-5 representative ambiguous/failure cases (e.g., same-genre swap under pitch shift) with brief cause notes.
- **Limitations:** State that ranking is sensitive to catalogue composition and transformed clips can align with timbrally similar tracks.
- **Reproducibility:** Include exact commands and key config values (`MODEL_VERSION`, `QUERY_EMBEDDING_TOP_K`, transform options).

## Reproducibility Checklist (Public Repo)

For results to be comparable with dissertation tables, keep these conditions fixed:

- Run evaluation from scripts (`run_evaluation.py`, `run_eval_pipeline.py`, `run_evaluation_sweep.py`) with `--fresh-index`.
- Keep the same model and key settings each run (`MODEL_VERSION`, segment/hop, `QUERY_EMBEDDING_TOP_K`, `top-k`).
- Keep transform setup the same (same preset list, same severity levels, same clip limits).
- Write down your tool versions (Python, `ffmpeg`, and `fpcalc` if using Chromaprint).
- Treat UI confidence as demo-facing only; dissertation numbers should come from batch script outputs.

## Dataset Layout

Place raw datasets under a top-level `datasets/` folder. Layout:

```
datasets/
  gtzan/
    genres_original/
      blues/
      classical/
      ...
  fma/
    small/
    medium/
```

In the future the `services` subpackage should be extended to
implement real audio preprocessing, embedding models and FAISS
indices. The data model, storage and evaluation harness described in D1 can be layered on top of this scaffold.
