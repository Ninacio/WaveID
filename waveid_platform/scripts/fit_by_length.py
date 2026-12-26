"""
Measure how well clips fit a track that does not hold them, and one that does, by the
length of each. The fit cut-offs in services/alignment.py come from these figures.

Long tracks are made by joining songs end to end. Wrong clips come from songs that are
not part of the track; right clips are cut from it and altered like the development set.

Usage:
    python -m scripts.fit_by_length --music "../datasets/gamemusic/mp3" --half 0 --output fits0.csv
    python -m scripts.fit_by_length --report fits0.csv

``--half`` keeps to one of two halves of the songs, so that a cut-off chosen on one can be
checked on the other.
"""

from __future__ import annotations

import argparse
import csv
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import butter, sosfilt

from scripts.shortlist_devset import KINDS, NOISE_DB, RATES, SEMITONES, _noise
from waveid_backend.config import SAMPLE_RATE
from waveid_backend.services import alignment

CLIP_SECONDS = [1, 2, 3, 4, 6, 10, 16, 30]
# Track length in seconds: how many tracks of it to build.
TRACKS = {30: 200, 60: 150, 150: 100, 300: 100, 600: 50}
WRONG, RIGHT = 20, 5  # clips of each length per track


def _load(path: Path) -> np.ndarray:
    song = librosa.load(path, sr=SAMPLE_RATE, mono=True)[0]
    return song / max(float(np.abs(song).max()), 1e-6)


def _cut(song: np.ndarray, seconds: float, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    size = min(round(seconds * SAMPLE_RATE), len(song))  # int() can ask for nothing
    for _ in range(20):
        begin = int(rng.integers(0, len(song) - size + 1))
        piece = song[begin : begin + size]
        if np.sqrt((piece**2).mean()) > 0.01:  # not a silent stretch
            break
    return piece, begin / SAMPLE_RATE


def _altered(song: np.ndarray, kind: str, seconds: float, rng: np.random.Generator):
    """A clip of ``seconds`` cut from ``song``, altered, with where it began and its speed."""
    rate = float(rng.choice(RATES)) if kind in ("speed", "both", "speed_n5") else 1.0
    clip, begin = _cut(song, seconds * rate, rng)
    if rate != 1:
        clip = librosa.effects.time_stretch(clip, rate=rate)
    if kind in ("pitch", "both"):
        clip = librosa.effects.pitch_shift(clip, sr=SAMPLE_RATE, n_steps=float(rng.choice(SEMITONES)))
    if kind in ("high", "low"):
        sos = butter(4, rng.uniform(400, 1500), kind, fs=SAMPLE_RATE, output="sos")
        clip = sosfilt(sos, clip)
    if kind in NOISE_DB:
        noise = _noise(str(rng.choice(["white", "pink", "pulsating"])), len(clip), rng)
        wanted = (clip**2).mean() / 10 ** (NOISE_DB[kind] / 10)
        clip = clip + noise * np.sqrt(wanted / (noise**2).mean())
    return clip.astype(np.float32), begin, rate


def _track(job: tuple[int, int, list[Path]]) -> list[list]:
    number, length, songs = job
    rng = np.random.default_rng([number, length])
    order = [songs[i] for i in rng.permutation(len(songs))]
    parts, total, used = [], 0, 0
    while total < length * SAMPLE_RATE:
        song = _load(order[used])
        used += 1
        if length <= 60:  # short tracks are an excerpt of one song, if it is long enough
            song, _ = _cut(song, length - total / SAMPLE_RATE, rng)
        parts.append(song)
        total += len(song)
    track = np.concatenate(parts)[: length * SAMPLE_RATE]
    features = alignment.features(track, SAMPLE_RATE)
    others = [_load(path) for path in order[used : used + WRONG]]

    rows = []
    for seconds in CLIP_SECONDS:
        clips = [("wrong", *_cut(song, seconds, rng)) for song in others]
        if seconds <= length:
            for i in range(RIGHT):
                kind = KINDS[(number * RIGHT + i) % len(KINDS)]
                clip, begin, rate = _altered(track, kind, seconds, rng)
                clips.append((kind, clip, begin, rate))
        for kind, clip, begin, *rate in clips:
            found = alignment.align(alignment.features(clip, SAMPLE_RATE), features, SAMPLE_RATE)
            if found is None:
                continue
            placed = ""
            if kind != "wrong":
                starts = [found.start, *found.repeats]
                placed = int(any(abs(start - begin) <= 1 for start in starts))
            rows.append([number, length, seconds, kind, round(found.score, 4), placed])
    return rows


def measure(music: Path, half: int, output: Path, workers: int) -> None:
    songs = sorted(music.rglob("*.mp3"))
    random.Random(5).shuffle(songs)
    songs = songs[half::2]
    jobs = [(n, length, songs) for length, count in TRACKS.items() for n in range(count)]
    with ProcessPoolExecutor(workers) as pool, open(output, "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["track", "track_seconds", "clip_seconds", "kind", "fit", "placed"])
        for done, rows in enumerate(pool.map(_track, jobs), 1):
            writer.writerows(rows)
            out.flush()
            if done % 50 == 0:
                print(f"{done}/{len(jobs)} tracks", flush=True)


def report(paths: list[Path]) -> None:
    fits: dict[tuple[int, int, bool], list[float]] = {}
    for path in paths:
        with open(path, newline="") as source:
            for row in csv.DictReader(source):
                key = (int(row["clip_seconds"]), int(row["track_seconds"]), row["kind"] == "wrong")
                fits.setdefault(key, []).append(float(row["fit"]))
    print("clip  track  wrong: n  median    99%  99.9%  >=0.45  >=0.55 | right: >=0.45")
    for clip, track, wrong in sorted(fits):
        if not wrong:
            continue
        values = np.array(fits[clip, track, True])
        right = np.array(fits.get((clip, track, False), []))
        print(
            f"{clip:4} {track:6} {len(values):9} {np.median(values):7.3f} "
            f"{np.quantile(values, 0.99):6.3f} {np.quantile(values, 0.999):6.3f} "
            f"{(values >= 0.45).mean():7.2%} {(values >= 0.55).mean():7.2%} | "
            + (f"{(right >= 0.45).mean():13.1%}" if len(right) else "")
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure audio fit by clip and track length.")
    parser.add_argument("--music", type=Path, default=Path("../datasets/fma/fma_small"))
    parser.add_argument("--half", type=int, choices=[0, 1], default=0)
    parser.add_argument("--output", type=Path, default=Path("fit_by_length.csv"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report", type=Path, nargs="+", help="Summarise these CSV files.")
    args = parser.parse_args()
    if args.report:
        report(args.report)
    else:
        measure(args.music, args.half, args.output, min(args.workers, 6))


if __name__ == "__main__":
    main()
