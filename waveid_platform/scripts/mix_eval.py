"""
Score the mix scan on the mixes of ``scripts.mix_devset``.

Usage:
    python -m scripts.mix_eval --songs "../datasets/shortlist_dev" --mixes "../datasets/mixes_dev"

The songs are put in a temporary catalogue, so the app's own one is not touched, and
each mix is scanned as ``POST /query/mix`` does it.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts.isolated_index import isolated_index
from waveid_backend.config import MODEL_VERSION, SAMPLE_RATE, SEGMENT_SECONDS
from waveid_backend.services import catalogue, landmarks, mix, search

# A section is right if its track plays at this place for at least this much of it.
_LEAST_OVERLAP = 1.0


def load_catalogue(songs: Path, numbers: list[int]) -> dict[str, int]:
    """Fill the (temporary) catalogue and return the song number of each track."""
    catalogue.REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    save_catalogue, save_search = catalogue._save_state, search._save_state
    catalogue._save_state = search._save_state = lambda: None  # once per song is too slow
    tracks, fingerprints = {}, {}
    try:
        for number in numbers:
            with np.load(songs / f"{number}.npz") as stored:
                waveform = stored["w"].astype(np.float32) / 32767
                vectors = stored["e"]
            track = catalogue.add_track(f"{number}.wav", len(waveform) / SAMPLE_RATE, SAMPLE_RATE, MODEL_VERSION)
            ids = search.add_reference_embeddings(vectors.tolist())
            catalogue.add_segments(
                track,
                [{"start_time": i, "end_time": i + SEGMENT_SECONDS, "embedding_id": e} for i, e in enumerate(ids)],
            )
            sf.write(catalogue.REFERENCE_DIR / f"{track}.wav", waveform, SAMPLE_RATE)
            fingerprints[track] = landmarks.fingerprint(waveform, SAMPLE_RATE)
            tracks[track] = number
    finally:
        catalogue._save_state, search._save_state = save_catalogue, save_search
    landmarks.use(fingerprints)
    return tracks


def _overlap(a: dict, b: dict) -> float:
    return min(a["query_end"], b["query_end"]) - max(a["query_begin"], b["query_begin"])


def score(sections: list[dict], answers: list[dict]) -> dict:
    """Compare one mix's sections (each with its ``song``) with what is really in it."""
    wrong, errors, found = [], [], 0
    for section in sections:
        if not any(a["song"] == section["song"] and _overlap(a, section) >= _LEAST_OVERLAP for a in answers):
            wrong.append(section)
    for answer in answers:
        if not answer["in_catalogue"]:
            continue
        hits = [s for s in sections if s["song"] == answer["song"] and _overlap(a=answer, b=s) >= _LEAST_OVERLAP]
        if hits:
            found += 1
            # Where the track was said to be at the excerpt's start, against the truth.
            first = min(hits, key=lambda s: s["query_begin"])
            at = max(first["query_begin"], answer["query_begin"])
            said = first["reference_begin"] + (at - first["query_begin"]) * first["rate"]
            true = answer["reference_begin"] + (at - answer["query_begin"]) * answer["rate"]
            errors.append(abs(said - true))
    shared = sum(
        max(0.0, _overlap(a, b))
        for i, a in enumerate(sections)
        for b in sections[i + 1 :]
        if a["song"] != b["song"]
    )
    # Time a right section is listed although its song is not playing.
    spill = sum(
        (s["query_end"] - s["query_begin"])
        - max((_overlap(a, s) for a in answers if a["song"] == s["song"]), default=0.0)
        for s in sections
        if s not in wrong
    )
    # Time a catalogue song plays alone without being listed. Crossfades are left out,
    # as sections that don't overlap can only name one of the two songs there.
    missed = 0.0
    for i, answer in enumerate(answers):
        if not answer["in_catalogue"]:
            continue
        reached = answers[i - 1]["query_end"] if i else answer["query_begin"]
        reached = max(reached, answer["query_begin"])
        end = answer["query_end"]
        if i + 1 < len(answers):
            end = min(end, answers[i + 1]["query_begin"])
        for section in sorted((s for s in sections if s["song"] == answer["song"]), key=lambda s: s["query_begin"]):
            missed += max(0.0, min(section["query_begin"], end) - reached)
            reached = max(reached, section["query_end"])
        missed += max(0.0, end - reached)
    return {
        "missed_seconds": missed,
        "known": sum(a["in_catalogue"] for a in answers),
        "found": found,
        "sections": len(sections),
        "wrong": len(wrong),
        "shared_seconds": shared,
        "spill_seconds": spill,
        "start_errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Score the mix scan.")
    parser.add_argument("--songs", type=Path, default=Path("../datasets/shortlist_dev"))
    parser.add_argument("--mixes", type=Path, default=Path("../datasets/mixes_dev"))
    parser.add_argument("--no-weak", action="store_true", help="Leave out sections made of weak fits.")
    parser.add_argument("--save", type=Path, help="Also write every mix's sections to this JSON file.")
    args = parser.parse_args()

    answers = defaultdict(list)
    with (args.mixes / "answers.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            answers[int(row["mix"])].append({k: float(v) for k, v in row.items()})
    numbers = [int(n) for n in (args.mixes / "catalogue.txt").read_text(encoding="utf-8").split()]

    totals: dict = defaultdict(int)
    errors, saved, spent, heard = [], {}, 0.0, 0.0
    with isolated_index():
        tracks = load_catalogue(args.songs, numbers)
        # Load the model and compile the peak search before timing.
        warm, _ = sf.read(args.mixes / "mix0.wav", dtype="float32", frames=10 * SAMPLE_RATE)
        list(mix.scan(warm, SAMPLE_RATE))
        for number in sorted(answers):
            waveform, sr = sf.read(args.mixes / f"mix{number}.wav", dtype="float32")
            began = time.perf_counter()
            hits = None if args.no_weak else []
            sections = mix.sections(list(mix.scan(waveform, sr, hits=hits)), waveform, sr, hits)
            spent += time.perf_counter() - began
            heard += len(waveform) / sr
            sections = [{**s, "song": tracks[s["reference_id"]]} for s in sections]
            for s in sections:
                right = any(a["song"] == s["song"] and _overlap(a, s) >= _LEAST_OVERLAP for a in answers[number])
                totals[s["confidence"]] += 1
                totals[s["confidence"] + "_wrong"] += not right
            totals["weak"] += sum(s["weak"] for s in sections)
            totals["weak_wrong"] += sum(
                s["weak"]
                and not any(a["song"] == s["song"] and _overlap(a, s) >= _LEAST_OVERLAP for a in answers[number])
                for s in sections
            )
            saved[number] = sections
            result = score(sections, answers[number])
            errors += result.pop("start_errors")
            for key, value in result.items():
                totals[key] += value

    print(f"Catalogue: {len(numbers)} songs. {len(answers)} mixes, {heard / 60:.1f} minutes.")
    print(f"Catalogue songs found: {totals['found']}/{totals['known']}")
    print(f"Wrong sections: {totals['wrong']} of {totals['sections']}")
    print(f"Sections made of weak fits: {totals['weak']}, of which wrong: {totals['weak_wrong']}")
    for label in ("high", "medium", "low"):
        print(f"Confidence {label}: {totals[label]} sections, of which wrong: {totals[label + '_wrong']}")
    print(f"Time shared by sections of different songs: {totals['shared_seconds']:.1f} s")
    print(f"Time right songs are listed while not playing: {totals['spill_seconds']:.1f} s")
    print(f"Time catalogue songs play alone without being listed: {totals['missed_seconds']:.1f} s")
    print(f"Median error of the place in the song: {np.median(errors) if errors else float('nan'):.2f} s")
    print(f"Time per minute of audio: {spent / heard * 60:.2f} s")
    if args.save:
        args.save.write_text(json.dumps(saved, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
