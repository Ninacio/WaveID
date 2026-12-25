"""
Build mixes with known answers, for developing the mix scan.

Takes the songs of ``scripts.shortlist_devset`` (or ``scripts.synthetic_songs``) and
strings excerpts of them together. Some songs are changed in speed, some transitions
are crossfades and the rest cuts, and some excerpts come from songs that are kept out
of the catalogue, which the scan must not name.

Usage:
    python -m scripts.mix_devset --songs "../datasets/shortlist_dev" --output-dir "../datasets/mixes_dev"

Writes ``mix<n>.wav``, ``answers.csv`` (one row per excerpt: where it is in the mix and
in its song) and ``catalogue.txt`` (the numbers of the songs to ingest).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from waveid_backend.config import SAMPLE_RATE

_LEFT_OUT_SHARE = 0.2  # of the excerpts
_CROSSFADE_SHARE = 0.5  # of the transitions
_ALTERED_SHARE = 0.2  # of the excerpts, played faster or slower
_RATES = [0.92, 0.95, 1.05, 1.08]
FIELDS = ["mix", "song", "in_catalogue", "query_begin", "query_end", "reference_begin", "rate"]


def build_mix(
    songs: list[tuple[int, bool]], folder: Path, rng: np.random.Generator
) -> tuple[np.ndarray, list[dict]]:
    """Join an excerpt of each ``(number, in_catalogue)`` song. During a crossfade both
    songs count as playing."""
    mix = np.zeros(0, np.float32)
    answers = []
    for number, known in songs:
        with np.load(folder / f"{number}.npz") as stored:
            song = stored["w"].astype(np.float32) / 32767
        rate = float(rng.choice(_RATES)) if rng.random() < _ALTERED_SHARE else 1.0
        length = min(rng.uniform(14, 26), len(song) / SAMPLE_RATE / rate - 0.5)
        begin = rng.uniform(0, len(song) / SAMPLE_RATE - length * rate - 0.25)
        clip = song[int(begin * SAMPLE_RATE) : int((begin + length * rate) * SAMPLE_RATE)]
        if rate != 1:  # as a DJ changes tempo, keeping the pitch
            clip = librosa.effects.time_stretch(clip, rate=rate)
        clip = clip * (0.2 / (np.sqrt(np.mean(clip**2)) + 1e-9))

        fade = 0
        if len(mix) and rng.random() < _CROSSFADE_SHARE:
            fade = int(rng.uniform(2, 6) * SAMPLE_RATE)
            ramp = np.linspace(0, np.pi / 2, fade, dtype=np.float32)
            mix[-fade:] *= np.cos(ramp)
            clip = clip.copy()
            clip[:fade] *= np.sin(ramp)
        at = len(mix) - fade
        mix = np.concatenate([mix, np.zeros(len(clip) - fade, np.float32)])
        mix[at:] += clip
        answers.append(
            {
                "song": number,
                "in_catalogue": int(known),
                "query_begin": round(at / SAMPLE_RATE, 3),
                "query_end": round(len(mix) / SAMPLE_RATE, 3),
                "reference_begin": round(float(begin), 3),
                "rate": rate,
            }
        )
    return (mix / max(1.0, np.abs(mix).max())).astype(np.float32), answers


def main() -> int:
    parser = argparse.ArgumentParser(description="Build mixes with known answers.")
    parser.add_argument("--songs", type=Path, default=Path("../datasets/shortlist_dev"))
    parser.add_argument("--output-dir", type=Path, default=Path("../datasets/mixes_dev"))
    parser.add_argument("--mixes", type=int, default=10)
    parser.add_argument("--excerpts", type=int, default=8, help="Songs in each mix.")
    parser.add_argument("--noise-db", type=float, help="Add white noise this far below the music.")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    numbers = sorted(int(p.stem) for p in args.songs.glob("*.npz") if p.stem.isdigit())
    wanted = args.mixes * args.excerpts
    if len(numbers) < wanted:
        print(f"Need at least {wanted} songs in {args.songs}, found {len(numbers)}.")
        return 1
    rng = np.random.default_rng(args.seed)
    chosen = rng.permutation(numbers)[:wanted].tolist()
    left_out = set(chosen[: round(wanted * _LEFT_OUT_SHARE)])
    rng.shuffle(chosen)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(args.mixes):
        songs = [(n, n not in left_out) for n in chosen[i * args.excerpts : (i + 1) * args.excerpts]]
        mix, answers = build_mix(songs, args.songs, rng)
        if args.noise_db is not None:
            level = np.sqrt(np.mean(mix**2)) / 10 ** (args.noise_db / 20)
            mix = mix + (level * rng.standard_normal(len(mix))).astype(np.float32)
            mix /= max(1.0, np.abs(mix).max())
        sf.write(args.output_dir / f"mix{i}.wav", mix, SAMPLE_RATE)
        rows += [{"mix": i, **answer} for answer in answers]
    with (args.output_dir / "answers.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    catalogue = [n for n in numbers if n not in left_out]
    (args.output_dir / "catalogue.txt").write_text("\n".join(map(str, catalogue)), encoding="utf-8")
    print(f"{args.mixes} mixes and a catalogue of {len(catalogue)} songs saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
