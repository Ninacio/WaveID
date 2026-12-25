"""
Generate stand-in songs for when FMA can't be downloaded.

The songs are written in the ``<n>.npz`` format of ``scripts.shortlist_devset``, so
``scripts.mix_devset`` can use either. They are far simpler than real music: use
figures from them to compare one version of the code with another, not as accuracy.

Usage:
    python -m scripts.synthetic_songs --output-dir "../datasets/synthetic_dev"
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from scripts.shortlist_devset import _embed
from waveid_backend.config import SAMPLE_RATE

_SECONDS = 30
_SCALES = ([0, 2, 4, 5, 7, 9, 11], [0, 2, 3, 5, 7, 8, 10], [0, 2, 3, 5, 7, 9, 10])


def _tone(pitch: float, seconds: float, partials: np.ndarray, decay: float) -> np.ndarray:
    """A note with the given harmonics, a quick attack and an exponential decay."""
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    hz = 440 * 2 ** ((pitch - 69) / 12)
    wave = sum(
        level * np.sin(2 * np.pi * hz * k * t)
        for k, level in enumerate(partials, 1)
        if hz * k < SAMPLE_RATE / 2
    )
    return wave * np.exp(-decay * t) * np.minimum(t / 0.01, 1)


def _drum(kind: str, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(int(0.2 * SAMPLE_RATE)) / SAMPLE_RATE
    if kind == "kick":
        return np.sin(2 * np.pi * (50 * t + 4 * (1 - np.exp(-30 * t)))) * np.exp(-18 * t)
    band = (1000, 4000) if kind == "snare" else 5000
    sos = butter(2, band, "band" if kind == "snare" else "high", fs=SAMPLE_RATE, output="sos")
    return sosfilt(sos, rng.normal(size=len(t))) * np.exp(-(25 if kind == "snare" else 60) * t)


def song(number: int) -> np.ndarray:
    """A 30 s piece with its own key, tempo, sounds, chords, melody and drums."""
    rng = np.random.default_rng([7, number])
    out = np.zeros(int((_SECONDS + 3) * SAMPLE_RATE))
    beat = 60 / rng.uniform(75, 165)
    scale = _SCALES[rng.integers(len(_SCALES))]
    root = 48 + rng.integers(12) + rng.uniform(-0.3, 0.3)

    def note(degree: int) -> float:
        return root + 12 * (degree // 7) + scale[degree % 7]

    def add(wave: np.ndarray, at: float, level: float) -> None:
        first = int(at * SAMPLE_RATE)
        part = wave[: max(0, len(out) - first)]
        out[first : first + len(part)] += level * part

    timbres = [rng.uniform(0, 1, 8) / np.arange(1, 9) ** rng.uniform(0.3, 1.5) for _ in range(3)]
    drums = {kind: _drum(kind, rng) for kind in ("kick", "snare", "hat")}
    patterns = {kind: rng.random(16) < share for kind, share in (("kick", 0.3), ("snare", 0.2), ("hat", 0.55))}
    levels = rng.uniform(0.15, 1.0, 4)  # chords, bass, melody, drums
    chords = rng.integers(0, 7, rng.integers(4, 9))
    at, bar = 0.0, 0
    while at < _SECONDS:
        if bar and bar % 8 == 0:  # a new section, so the song is not one loop
            chords = rng.integers(0, 7, len(chords))
        degree = int(chords[bar % len(chords)])
        for third in (0, 2, 4):
            add(_tone(note(degree + third + 7), 4 * beat, timbres[0], 0.8), at, levels[0] / 3)
        for step in range(8):
            if rng.random() < 0.6:
                add(_tone(note(degree - 7), beat / 2, timbres[1], 4), at + step * beat / 2, levels[1])
            if rng.random() < 0.65:
                length = beat / 2 * rng.integers(1, 4)
                pitch = note(int(rng.integers(12, 24)))
                add(_tone(pitch, length, timbres[2], 3), at + step * beat / 2, levels[2])
        for kind, pattern in patterns.items():
            for step in np.flatnonzero(pattern):
                add(drums[kind], at + step * beat / 4, levels[3])
        at += 4 * beat
        bar += 1
    out = out[: _SECONDS * SAMPLE_RATE]
    out += rng.normal(scale=0.003 * np.abs(out).max(), size=len(out))
    return (out / np.abs(out).max()).astype(np.float32)


def _build(job: tuple[int, Path]) -> None:
    import torch

    torch.set_num_threads(1)
    number, output = job
    waveform = song(number)
    np.savez(
        output / f"{number}.npz",
        w=(waveform * 32767).astype(np.int16),
        e=_embed(waveform),
        name=f"synthetic{number}",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate stand-in songs.")
    parser.add_argument("--output-dir", type=Path, default=Path("../datasets/synthetic_dev"))
    parser.add_argument("--songs", type=int, default=600)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(_build, [(i, args.output_dir) for i in range(args.songs)], chunksize=8))
    print(f"{args.songs} songs saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
