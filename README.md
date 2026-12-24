# WaveID
A logbook for WaveID
# WaveID - Final Year Project Logbook & Repository

Welcome to the GitHub repository for **WaveID**, my final-year project:  
*A robust audio-identification system for short-form and transformed media content.*

This repository serves as the central hub for:
- Planning  
- Research notes  
- Implementation code  
- Experiments  
- Supervisor meetings  
- Weekly activity logbook  

---

## 📁 Repository Structure

| Folder | Purpose |
|--------|---------|
| `01-Planning/` | Roadmaps, Gantt charts, milestones |
| `02-Research/` | Papers, annotated notes |
| `03-Design/` | Architecture, design documentation |
| `04-Implementation/` | Code, models, notebooks |
| `05-Testing/` | Test plans, evaluation results |
| `06-Meetings/` | Supervisor meeting summaries |
| `/docs` | Final deliverables, dissertation PDFs |

---

## 📘 Logbook

All weekly activity logs are kept here:

👉 **[LOGBOOK.md](LOGBOOK.md)**

Each entry includes tasks completed, issues encountered, next steps, and supervisor notes.

---

## 🧰 Demo & API

**Demo workflow and API reference:** See [waveid_platform/README.md](waveid_platform/README.md) for:
- Step-by-step demo (ingest → start backend → query)
- **Web UI** at `http://localhost:8000` – upload clips, view matches
- Full API reference with `curl` examples
- Swagger UI at `http://localhost:8000/docs`

**Quick utilities:**

- `waveid_platform/scripts/compare_audio.py` - compare two audio files by SHA‑256 + basic stats  
  ```bash
  cd waveid_platform && python -m scripts.compare_audio --file-a "path/to/a.wav" --file-b "path/to/b.wav"
  ```

- `waveid_platform/scripts/run_eval_pipeline.py` - one-command evaluation demo  
  ```bash
  cd waveid_platform && python -m scripts.run_eval_pipeline --reference "path/to/blues.00000.wav" --max-seconds 5 --max-query-segments 1 --top-k 3
  ```

---

## 🎯 Accuracy

How often the right song comes first, on 50 GTZAN songs (the first five of each genre). The first 5 seconds of each song are altered in 16 ways and also tested unaltered, giving 850 clips.

| Change to the clip | Clips | Before the ranking changes | Fingerprints only | With audio check |
| --- | ---: | ---: | ---: | ---: |
| None | 50 | 86.0% | 98.0% | 98.0% |
| Cropped | 100 | 88.0% | 92.0% | 97.0% |
| MP3 compression | 100 | 81.0% | 98.0% | 98.0% |
| Added noise | 100 | 77.0% | 97.0% | 98.0% |
| Speed | 100 | 46.0% | 87.0% | 95.0% |
| Pitch | 200 | 22.5% | 68.0% | 88.0% |
| Phone or laptop speaker | 100 | 23.0% | 62.0% | 77.0% |
| Speaker and noise | 100 | 27.0% | 59.0% | 76.0% |
| **All clips** | **850** | **50.6%** | **80.0%** | **90.1%** |

- "Before the ranking changes" is commit `1a468d7`. The other two columns come from one run of the current code. All three use the same clips and the same model.
- All 766 clips labelled "high" confidence were matched to the right song. The other 84 were wrong, and all were labelled "low".
- Every song tested is in the catalogue, and the catalogue is small, so expect lower figures on a larger one.

One row per clip: [cross_genre_audio_check.csv](waveid_platform/data/index/cross_genre_audio_check.csv). To repeat the run:

```bash
cd waveid_platform && python -m scripts.cross_genre_eval --gtzan-root "../datasets/GTZAN/genres_original" --tracks-per-genre 5 --max-query-segments 0 --output-csv "data/index/cross_genre_audio_check.csv"
```

---

## 🧠 Project Summary

WaveID aims to detect copyrighted audio in short-form content even when it has been  
**pitch-shifted, time-stretched, cropped, layered or mixed**.  
The system uses:
- deep audio embeddings  
- contrastive learning  
- FAISS similarity search  
- transformation robustness testing  
