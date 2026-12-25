"""
Run WaveID on Pex's open audio fingerprinting benchmark.

Get a data file from https://github.com/Pexeso/audio-fingerprinting-benchmark-toolkit,
unzip it, then:
    python -m scripts.pexeso_benchmark --data "../datasets/pexafb/pexafb_hard_small" --output-dir "data/index/pexafb_hard_small"

Each query joins several altered songs, so WaveID is measured three ways:
    app      the whole query at once, as the app does (it can only name one song)
    scan     short windows along the query, joined into matched sections
    pieces   each song's section cut out using the answers, which tests matching alone

``app`` and ``scan`` write a matches CSV for the toolkit's evaluate_matches.py.
Matching and confidence thresholds are the app's own; nothing is tuned here.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from waveid_backend.config import (
    AUDIO_CHECK_TOP_K,
    CONFIDENT_FIT,
    HOP_SECONDS,
    MIN_TRACK_SCORE,
    PEAK_NOMINEES,
    PLACED_FIT,
    SAMPLE_RATE,
    SEGMENT_SECONDS,
)
from waveid_backend.services import alignment, landmarks
from waveid_backend.services.audio_io import load_audio_from_bytes
from waveid_backend.services.embedding import extract_embedding
from waveid_backend.services.ranking import rank_tracks
from waveid_backend.services.segmentation import segment_audio

WINDOW_SECONDS = 6.0
WINDOW_HOP_SECONDS = 2.0
JOIN_TOLERANCE_SECONDS = 1.5  # neighbouring windows must agree on the place this closely

_references: dict[str, np.ndarray] = {}


def _load(path: Path) -> np.ndarray:
    waveform, _ = load_audio_from_bytes(path.read_bytes(), path.name, SAMPLE_RATE)
    return waveform


def _embed(waveform: np.ndarray) -> tuple[np.ndarray, list[tuple[float, float]]]:
    segments = segment_audio(waveform, SAMPLE_RATE, SEGMENT_SECONDS, HOP_SECONDS)
    if not segments:
        whole = [extract_embedding(waveform, SAMPLE_RATE)]
        return np.array(whole), [(0.0, len(waveform) / SAMPLE_RATE)]
    vectors = [extract_embedding(s.samples, SAMPLE_RATE) for s in segments]
    return np.array(vectors), [(s.start_time, s.end_time) for s in segments]


def _setup(prepared: Path | None) -> None:
    """Prepare a worker. The audio check uses the benchmark's own songs, prepared once
    and shared, so the app's catalogue is never opened. A missing song is an error."""
    import torch

    torch.set_num_threads(1)
    if prepared is None:
        return
    with np.load(prepared / "embeddings.npz") as stored:
        _references.update({key: stored[key] for key in stored.files})
    with np.load(prepared / "landmarks.npz") as stored:
        landmarks.use({key: stored[key] for key in stored.files})
    songs = {key: prepared / f"{key}.npy" for key in _references}
    alignment.reference_audio_path = songs.__getitem__
    alignment._track_features = lru_cache(None)(
        lambda path, modified, sr: np.load(path, mmap_mode="r")
    )


def _prepare_reference(job: tuple[Path, Path]) -> tuple[str, np.ndarray, float, np.ndarray]:
    path, prepared = job
    # No length limit: some songs are longer than the 10 minutes the app accepts.
    waveform = _load(path)
    np.save(prepared / f"{path.stem}.npy", alignment.features(waveform, SAMPLE_RATE))
    seconds = len(waveform) / SAMPLE_RATE
    return path.stem, _embed(waveform)[0], seconds, landmarks.fingerprint(waveform, SAMPLE_RATE)


def _identify(waveform: np.ndarray) -> dict:
    """What the app would answer for this audio."""
    vectors, times = _embed(waveform)
    ranked = [t for t in rank_tracks(vectors, _references) if t.similarity >= MIN_TRACK_SCORE]
    ids = [t.track_id for t in ranked[:AUDIO_CHECK_TOP_K]]
    top_five = ids
    nominated = landmarks.best(waveform, SAMPLE_RATE, PEAK_NOMINEES)
    ids = alignment.candidates(ids, nominated)
    if not ids:
        return {"ranked": [], "shortlist": [], "id": None, "fit": 0.0}
    winner, found = alignment.locate_best(ids, waveform, SAMPLE_RATE, times)
    result = {"ranked": top_five, "shortlist": ids, "id": ids[winner], "fit": found.score if found else 0.0}
    if found:
        result |= {"placed": found.placed, "start": found.start, "rate": found.rate, "semitones": found.semitones}
    return result


def _run_query(job: tuple[Path, list[dict[str, str]]]) -> dict:
    path, pieces = job
    waveform = _load(path)
    total = len(waveform) / SAMPLE_RATE

    def cut(begin: float, end: float) -> np.ndarray:
        return waveform[int(begin * SAMPLE_RATE) : int(end * SAMPLE_RATE)]

    began = time.perf_counter()
    app = _identify(waveform)
    app_seconds = time.perf_counter() - began
    windows = []
    last = max(0.0, total - WINDOW_SECONDS)
    for begin in [*np.arange(0, last, WINDOW_HOP_SECONDS), last]:
        end = min(begin + WINDOW_SECONDS, total)
        windows.append((float(begin), float(end), _identify(cut(begin, end))))
    answers = [
        (piece, _identify(cut(int(piece["query_begin"]), int(piece["query_end"]))))
        for piece in pieces
    ]
    return {
        "id": path.stem,
        "seconds": total,
        "app": app,
        "app_seconds": app_seconds,
        "windows": windows,
        "pieces": answers,
    }


def _section(query: str, begin: float, end: float, answer: dict) -> dict:
    return {
        "query_id": query,
        "reference_id": answer["id"],
        "query_begin": begin,
        "query_end": end,
        "reference_begin": answer["start"],
        "reference_end": answer["start"] + (end - begin) * answer["rate"],
    }


def _join(query: str, windows: list, least_fit: float) -> list[dict]:
    """Turn windows that fit into sections, joining those that continue each other."""
    sections: list[dict] = []
    for begin, end, answer in windows:
        # Below "high", a standout counts too, as it does in the app.
        standout = least_fit < CONFIDENT_FIT and answer.get("placed", False)
        if answer["fit"] < least_fit and not standout:
            continue
        new = _section(query, begin, end, answer)
        for old in reversed(sections):
            if old["reference_id"] != new["reference_id"] or begin > old["query_end"]:
                continue
            # Where the earlier section would be in the track by now.
            speed = (old["reference_end"] - old["reference_begin"]) / (
                old["query_end"] - old["query_begin"]
            )
            expected = old["reference_begin"] + (begin - old["query_begin"]) * speed
            if abs(expected - new["reference_begin"]) <= JOIN_TOLERANCE_SECONDS:
                old["query_end"] = end
                old["reference_end"] = new["reference_end"]
                break
        else:
            sections.append(new)
    return sections


def _write_matches(path: Path, sections: list[dict], lengths: dict[str, float]) -> None:
    fields = [
        "reference_id", "query_id",
        "reference_begin", "reference_end", "query_begin", "query_end",
    ]  # fmt: skip
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for section in sections:
            row = dict(section)
            for side, limit in (("reference", lengths[row["reference_id"]]), ("query", math.inf)):
                begin = max(0, round(row[f"{side}_begin"]))
                end = min(round(row[f"{side}_end"]), math.ceil(min(limit, 1e9)))
                row[f"{side}_begin"], row[f"{side}_end"] = begin, max(begin + 1, end)
            writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run WaveID on Pex's open benchmark.")
    parser.add_argument("--data", required=True, type=Path, help="Unzipped benchmark folder.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) // 4)))
    parser.add_argument("--limit-queries", type=int, default=None)
    args = parser.parse_args()

    references = sorted(p for p in (args.data / "references").rglob("*") if p.is_file())
    # Longest first, so the workers finish together.
    queries = sorted(
        (p for p in (args.data / "queries").rglob("*") if p.is_file()),
        key=lambda p: -p.stat().st_size,
    )
    if not references or not queries:
        print(f"No references or queries found in: {args.data}")
        return 1
    with (args.data / "annotations.csv").open(encoding="utf-8", newline="") as handle:
        pieces = defaultdict(list)
        for row in csv.DictReader(handle):
            pieces[row["query_id"]].append(row)
    queries = queries[: args.limit_queries]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    began = time.perf_counter()
    missing = {row["reference_id"] for rows in pieces.values() for row in rows} - {p.stem for p in references}
    if missing:
        print(f"Reference audio not found for: {sorted(missing)}")
        return 1
    with tempfile.TemporaryDirectory(prefix="waveid_pexeso_") as folder:
        prepared = Path(folder)
        with ProcessPoolExecutor(args.workers, initializer=_setup, initargs=(None,)) as pool:
            songs = list(pool.map(_prepare_reference, [(p, prepared) for p in references]))
        lengths = {key: seconds for key, _, seconds, _ in songs}
        np.savez(prepared / "embeddings.npz", **{key: vectors for key, vectors, _, _ in songs})
        np.savez(prepared / "landmarks.npz", **{key: pairs for key, _, _, pairs in songs})
        print(f"{len(references)} songs ready in {time.perf_counter() - began:.0f} s", flush=True)

        jobs = [(q, pieces[q.stem]) for q in queries]
        with ProcessPoolExecutor(args.workers, initializer=_setup, initargs=(prepared,)) as pool:
            results = list(pool.map(_run_query, jobs))
    print(f"{len(queries)} queries done after {time.perf_counter() - began:.0f} s")

    app = [
        _section(r["id"], 0.0, r["seconds"], r["app"])
        for r in results
        if r["app"].get("placed")
    ]
    _write_matches(args.output_dir / "matches_app.csv", app, lengths)
    for name, least_fit in (("high", CONFIDENT_FIT), ("medium", PLACED_FIT)):
        sections = [s for r in results for s in _join(r["id"], r["windows"], least_fit)]
        _write_matches(args.output_dir / f"matches_scan_{name}.csv", sections, lengths)

    rows = []
    for result in results:
        for piece, answer in result["pieces"]:
            right = piece["reference_id"]
            rows.append(
                {
                    **piece,
                    "ranked_first": int(answer["ranked"][:1] == [right]),
                    "in_top_five": int(right in answer["ranked"]),
                    "in_shortlist": int(right in answer["shortlist"]),
                    "checked_first": int(answer["id"] == right),
                    "answer": answer["id"],
                    "audio_fit": round(answer["fit"], 4),
                    "found_start": round(answer.get("start", -1), 2),
                    "found_rate": answer.get("rate", ""),
                    "found_semitones": answer.get("semitones", ""),
                }
            )
    with (args.output_dir / "pieces.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    n = len(rows)
    for key, text in (
        ("ranked_first", "Right song first, fingerprints only"),
        ("in_top_five", "Right song in the top five"),
        ("in_shortlist", "Right song compared with the audio"),
        ("checked_first", "Right song first, with audio check"),
    ):
        hits = sum(row[key] for row in rows)
        print(f"{text}: {hits}/{n} ({hits / n:.1%})")
    sure = [row for row in rows if row["audio_fit"] >= CONFIDENT_FIT]
    print(f"High confidence: {len(sure)}/{n}, of which right: {sum(r['checked_first'] for r in sure)}")
    print(f"Average time for a whole query: {np.mean([r['app_seconds'] for r in results]):.1f} s")
    print(f"Saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
