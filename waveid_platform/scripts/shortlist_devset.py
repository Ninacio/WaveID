"""
Build altered clips for developing the shortlist, using FMA songs that are not in Pex's
benchmark, so that the benchmark stays a fair test.

Usage:
    python -m scripts.shortlist_devset --fma "../datasets/fma/fma_small" --output-dir "../datasets/shortlist_dev"

Writes one ``<n>.npz`` per song (``w`` 16 kHz audio as int16, ``e`` segment embeddings,
``name``) and ``q<n>_<j>.npz`` per clip (``x`` audio, ``e`` embeddings, ``ref`` song
number, ``k`` kind of change, ``b`` start in seconds, ``rate`` speed, ``st`` semitones).
"""

from __future__ import annotations

import argparse
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import butter, sosfilt

from waveid_backend.config import HOP_SECONDS, SAMPLE_RATE, SEGMENT_SECONDS
from waveid_backend.services.embedding import extract_embedding
from waveid_backend.services.segmentation import segment_audio

KINDS = ["clean", "n10", "n5", "n0", "speed", "pitch", "both", "speed_n5", "high", "low"]
NOISE_DB = {"n10": 10, "n5": 5, "n0": 0, "speed_n5": 5}
RATES = [0.8, 0.85, 0.9, 0.94, 1.06, 1.1, 1.18, 1.25]
SEMITONES = [-5, -3, -2, -1, 1, 2, 3.5, 5]


def _embed(waveform: np.ndarray) -> np.ndarray:
    segments = segment_audio(waveform, SAMPLE_RATE, SEGMENT_SECONDS, HOP_SECONDS)
    samples = [s.samples for s in segments] or [waveform]
    return np.array([extract_embedding(s, SAMPLE_RATE) for s in samples], np.float32)


def _noise(kind: str, size: int, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(size=size)
    if kind == "pink":
        spectrum = np.fft.rfft(noise)
        noise = np.fft.irfft(spectrum / np.sqrt(np.arange(len(spectrum)) + 1), size)
    elif kind == "pulsating":
        beat = 2 * np.pi * rng.uniform(0.5, 2) * np.arange(size) / SAMPLE_RATE
        noise = noise * (np.sin(beat) > 0)
    return noise


def _clip(song: np.ndarray, kind: str, rng: np.random.Generator) -> dict:
    length = rng.uniform(6, 16)
    begin = rng.uniform(0, len(song) / SAMPLE_RATE - length - 0.1)
    clip = song[int(begin * SAMPLE_RATE) : int((begin + length) * SAMPLE_RATE)]
    rate, semitones = 1.0, 0.0
    if kind in ("speed", "both", "speed_n5"):
        rate = float(rng.choice(RATES))
        clip = librosa.effects.time_stretch(clip, rate=rate)
    if kind in ("pitch", "both"):
        semitones = float(rng.choice(SEMITONES))
        clip = librosa.effects.pitch_shift(clip, sr=SAMPLE_RATE, n_steps=semitones)
    if kind in ("high", "low"):
        cutoff = rng.uniform(400, 1500)
        clip = sosfilt(butter(4, cutoff, kind, fs=SAMPLE_RATE, output="sos"), clip)
    if kind in NOISE_DB:
        noise = _noise(str(rng.choice(["white", "pink", "pulsating"])), len(clip), rng)
        wanted = (clip**2).mean() / 10 ** (NOISE_DB[kind] / 10)
        clip = clip + noise * np.sqrt(wanted / (noise**2).mean())
    clip = (clip / np.abs(clip).max()).astype(np.float32)
    return {"k": kind, "b": begin, "rate": rate, "st": semitones, "x": clip, "e": _embed(clip)}


def _build(job: tuple[int, Path, Path]) -> int | None:
    import torch

    torch.set_num_threads(1)
    number, path, output = job
    try:
        song = librosa.load(path, sr=SAMPLE_RATE, mono=True)[0]
    except Exception:  # a few FMA files are damaged
        return None
    if len(song) < 25 * SAMPLE_RATE or np.abs(song).max() < 1e-3:
        return None
    song /= np.abs(song).max()
    rng = np.random.default_rng(number)
    clips = []
    if number % 2 == 0:  # the other half are only there to be confused with
        clips = [_clip(song, KINDS[(number // 2 + step) % 10], rng) for step in (0, 5)]
    np.savez(output / f"{number}.npz", w=(song * 32767).astype(np.int16), e=_embed(song), name=path.stem)
    for j, clip in enumerate(clips):
        np.savez(output / f"q{number}_{j}.npz", ref=number, **clip)
    return len(clips)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build clips for developing the shortlist.")
    parser.add_argument("--fma", type=Path, default=Path("../datasets/fma/fma_small"))
    parser.add_argument("--benchmark", type=Path, default=Path("../datasets/pexafb"),
                        help="Songs found here are left out.")  # fmt: skip
    parser.add_argument("--output-dir", type=Path, default=Path("../datasets/shortlist_dev"))
    parser.add_argument("--songs", type=int, default=600)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    held_out = {p.stem for p in args.benchmark.rglob("references/*/*.mp3")}
    if not held_out:
        print(f"No benchmark songs found in {args.benchmark}: some may end up in this set.")
    songs = [p for p in sorted(args.fma.rglob("*.mp3")) if p.stem not in held_out]
    if not songs:
        print(f"No MP3 files found in: {args.fma}")
        return 1
    random.Random(11).shuffle(songs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(i, path, args.output_dir) for i, path in enumerate(songs[: args.songs])]
    with ProcessPoolExecutor(args.workers) as pool:
        built = [n for n in pool.map(_build, jobs, chunksize=8) if n is not None]
    print(f"{len(built)} songs and {sum(built)} clips saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
