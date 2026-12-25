"""
Count wrong matches for clips of songs that are not in the catalogue, and right ones for
clips that are, over catalogues of short and long tracks. Long tracks are joined songs.

Every query goes through the app's own steps up to the audio check, and the fit of each
track it would compare is saved, so that the rules can be replayed without the audio.

Usage:
    python -m scripts.false_matches --music "../datasets/gamemusic/mp3" --output queries.jsonl
    python -m scripts.false_matches --report queries.jsonl

With ``--devset`` the queries are the clips of a set built by scripts/shortlist_devset.py,
each asked once with its song in the catalogue and once without.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import pexeso_benchmark as bench
from scripts.fit_by_length import _altered, _cut, _load
from scripts.shortlist_devset import KINDS
from waveid_backend.config import AUDIO_CHECK_TOP_K, MIN_TRACK_SCORE, PEAK_NOMINEES, SAMPLE_RATE
from waveid_backend.services import alignment, landmarks
from waveid_backend.services.confidence import confidence_label
from waveid_backend.services.ranking import rank_tracks

# Catalogue: (seconds, number of tracks) of each kind of track in it.
CATALOGUES = {
    "30s": [(30, 100)],
    "5min": [(300, 40)],
    "10min": [(600, 25)],
    "mixed": [(30, 40), (300, 5)],
}
CLIP_SECONDS = [1, 2, 3, 4, 6, 10, 16]
ABSENT, PRESENT = 600, 200  # queries of each clip length per catalogue

_seconds: dict[str, int] = {}


def _build(prepared: Path, songs: list[Path], kinds: list[tuple[int, int]]) -> dict[str, int]:
    """Join songs into the catalogue's tracks and prepare them as the benchmark does."""
    rng = np.random.default_rng(3)
    lengths, embeddings, peaks, used = {}, {}, {}, 0
    for length, count in kinds:
        for _ in range(count):
            parts, total = [], 0
            while total < length * SAMPLE_RATE:
                song = _load(songs[used % len(songs)])
                used += 1
                if length <= 60:
                    song, _start = _cut(song, length - total / SAMPLE_RATE, rng)
                parts.append(song)
                total += len(song)
            track = np.concatenate(parts)[: length * SAMPLE_RATE]
            name = f"t{len(lengths)}"
            np.save(prepared / f"{name}.npy", alignment.features(track, SAMPLE_RATE))
            np.save(prepared / f"{name}_audio.npy", track.astype(np.float32))
            embeddings[name] = bench._embed(track)[0]
            peaks[name] = landmarks.fingerprint(track, SAMPLE_RATE)
            lengths[name] = length
    np.savez(prepared / "embeddings.npz", **embeddings)
    np.savez(prepared / "landmarks.npz", **peaks)
    return lengths


def _setup(prepared: Path, lengths: dict[str, int]) -> None:
    bench._setup(prepared)
    _seconds.update(lengths)


def _query(job: tuple) -> dict:
    catalogue, seconds, number, source, prepared = job
    rng = np.random.default_rng([number, seconds, int(source is None)])
    if source is None:  # a song in the catalogue: cut from one of its tracks
        names = sorted(_seconds)
        target = names[int(rng.integers(len(names)))]
        audio = np.load(prepared / f"{target}_audio.npy")
        kind = KINDS[number % len(KINDS)]
        clip, begin, _rate = _altered(audio, kind, seconds, rng)
    else:
        target, kind, begin = None, "absent", None
        clip, _start = _cut(_load(source), seconds, rng)
    clip = clip / max(float(np.abs(clip).max()), 1e-6)

    compared = _compare(clip, target, begin, sorted(bench._references))
    return {"catalogue": catalogue, "clip_seconds": seconds, "kind": kind, "compared": compared}


def _compare(clip: np.ndarray, target: str | None, begin: float | None, names: list[str]) -> list[dict]:
    """The fit of every track the app would compare the clip with, out of ``names``."""
    vectors, times = bench._embed(clip)
    references = {name: bench._references[name] for name in names}
    ranked = [t for t in rank_tracks(vectors, references) if t.similarity >= MIN_TRACK_SCORE]
    ids = [t.track_id for t in ranked[:AUDIO_CHECK_TOP_K]]
    nominated = landmarks.best(clip, SAMPLE_RATE, PEAK_NOMINEES, names)
    compared = []
    for name in alignment.candidates(ids, nominated):
        found = alignment.locate(name, clip, SAMPLE_RATE, times)
        if found is None:
            continue
        placed = begin is not None and any(abs(s - begin) <= 1 for s in [found.start, *found.repeats])
        compared.append(
            {"right": name == target, "start_right": bool(placed), "fit": round(found.score, 4),
             "track_seconds": _seconds[name], "clip_heard": round(_heard(clip), 2)}
        )  # fmt: skip
    return compared


def _dev_query(path: Path) -> list[dict]:
    with np.load(path) as stored:
        clip, song, begin = stored["x"], f"s{int(stored['ref'])}", float(stored["b"])
    seconds = round(len(clip) / SAMPLE_RATE)
    rows = []
    for kind, target in (("present", song), ("absent", None)):
        names = [name for name in sorted(bench._references) if target or name != song]
        compared = _compare(clip, target, begin if target else None, names)
        rows.append({"catalogue": "devset", "clip_seconds": seconds, "kind": kind, "compared": compared})
    return rows


def measure_devset(devset: Path, output: Path, workers: int) -> None:
    with tempfile.TemporaryDirectory() as folder, open(output, "w") as out:
        prepared = Path(folder)
        lengths, embeddings, peaks = {}, {}, {}
        for path in sorted(devset.glob("[0-9]*.npz")):
            with np.load(path) as stored:
                audio, vectors = stored["w"].astype(np.float32) / 32767, stored["e"]
            name = f"s{path.stem}"
            np.save(prepared / f"{name}.npy", alignment.features(audio, SAMPLE_RATE))
            embeddings[name], peaks[name] = vectors, landmarks.fingerprint(audio, SAMPLE_RATE)
            lengths[name] = len(audio) / SAMPLE_RATE
        np.savez(prepared / "embeddings.npz", **embeddings)
        np.savez(prepared / "landmarks.npz", **peaks)
        with ProcessPoolExecutor(workers, initializer=_setup, initargs=(prepared, lengths)) as pool:
            for rows in pool.map(_dev_query, sorted(devset.glob("q*.npz")), chunksize=4):
                out.writelines(json.dumps(row) + "\n" for row in rows)


def _heard(clip: np.ndarray) -> float:
    """Seconds of the clip that are not silence."""
    spectra = alignment.features(clip, SAMPLE_RATE)
    return float(spectra.any(axis=0).sum()) * alignment._HOP / SAMPLE_RATE


def measure(music: Path, output: Path, workers: int, absent: int, present: int, held: int) -> None:
    songs = sorted(music.rglob("*.mp3"))
    random.Random(5).shuffle(songs)
    songs = songs[1::2]  # the half the cut-offs were not fitted on
    inside, outside = songs[:held], songs[held:]
    needed = max(sum(n * (length // 30 + 1) for length, n in kinds) for kinds in CATALOGUES.values())
    if held < needed:
        print(f"Songs under {needed * 30 // held} s on average would be used twice: raise --inside.")
    with open(output, "w") as out:
        for catalogue, kinds in CATALOGUES.items():
            with tempfile.TemporaryDirectory() as folder:
                prepared = Path(folder)
                lengths = _build(prepared, inside, kinds)
                jobs = [
                    (catalogue, seconds, n, outside[n % len(outside)], prepared)
                    for seconds in CLIP_SECONDS
                    for n in range(absent)
                ] + [
                    (catalogue, seconds, n, None, prepared)
                    for seconds in CLIP_SECONDS
                    for n in range(present)
                ]
                with ProcessPoolExecutor(workers, initializer=_setup, initargs=(prepared, lengths)) as pool:
                    for row in pool.map(_query, jobs, chunksize=4):
                        out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"{catalogue} done", flush=True)


def _replay(compared: list[dict], flat: bool) -> tuple[bool, str, dict | None]:
    """What the app's rules answer, given these fits: placed, label and the track.
    ``flat`` holds every clip to PLACED_FIT and CONFIDENT_FIT, whatever its length."""
    found = {
        str(i): alignment.Alignment(
            0.0, 1.0, 0, row["fit"], track_seconds=row["track_seconds"],
            clip_seconds=math.inf if flat else row["clip_heard"],
        )  # fmt: skip
        for i, row in enumerate(compared)
    }
    locate = alignment.locate
    alignment.locate = lambda track_id, *_: found[track_id]
    try:
        position, best = alignment.locate_best(list(found), None, SAMPLE_RATE, [])
    finally:
        alignment.locate = locate
    if best is None:
        return False, "low", None
    label = confidence_label(0.0, None, 0, 1, fit=best.score, standout=best.standout, **best.cutoffs)
    return label != "low", label, compared[position]


def report(path: Path, flat: bool = False) -> None:
    totals: dict[tuple[str, int], np.ndarray] = {}
    with open(path) as source:
        for line in source:
            row = json.loads(line)
            placed, label, chosen = _replay(row["compared"], flat)
            total = totals.setdefault((row["catalogue"], row["clip_seconds"]), np.zeros(8, int))
            if row["kind"] == "absent":
                total[:3] += [1, placed, label == "high"]
            else:
                right = placed and chosen["right"]
                total[3:] += [1, right, right and chosen["start_right"], placed and not chosen["right"],
                              right and label == "high"]  # fmt: skip
    print("catalogue clip | absent: n  medium+  high | present: n  right  right place  wrong  right high")
    for (catalogue, clip), t in sorted(totals.items()):
        a, p = max(t[0], 1), max(t[3], 1)
        print(
            f"{catalogue:9} {clip:4} | {t[0]:9} {t[1] / a:8.2%} {t[2] / a:5.2%} | "
            f"{t[3]:10} {t[4] / p:6.1%} {t[5] / p:12.1%} {t[6] / p:6.1%} {t[7] / p:11.1%}"
        )
    for name in sorted({c for c, _ in totals}):
        t = sum(v for (c, _), v in totals.items() if c == name)
        print(f"{name}: absent medium+ {t[1]}/{t[0]}, high {t[2]}/{t[0]}; present right {t[4]}/{t[3]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Count wrong and right matches by clip length.")
    parser.add_argument("--music", type=Path, default=Path("../datasets/fma/fma_small"))
    parser.add_argument("--devset", type=Path, help="Ask the clips of a shortlist development set.")
    parser.add_argument("--output", type=Path, default=Path("false_matches.jsonl"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--absent", type=int, default=ABSENT)
    parser.add_argument("--present", type=int, default=PRESENT)
    parser.add_argument("--inside", type=int, default=100,
                        help="Songs the catalogues are built from. Use 550 for 30 s songs.")  # fmt: skip
    parser.add_argument("--report", type=Path, help="Replay the rules over a saved file.")
    parser.add_argument("--flat", action="store_true", help="Report with the same cut-offs for all.")
    args = parser.parse_args()
    if args.report:
        report(args.report, args.flat)
    elif args.devset:
        measure_devset(args.devset, args.output, min(args.workers, 6))
    else:
        measure(args.music, args.output, min(args.workers, 6), args.absent, args.present, args.inside)


if __name__ == "__main__":
    main()
