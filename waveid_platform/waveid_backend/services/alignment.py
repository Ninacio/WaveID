"""
Find exactly where a clip sits in a track.

The embeddings pick the right song but are trained to ignore detail, so they mix
up similar-sounding sections. Here the clip's spectrogram is slid along the
track's, at every plausible speed and pitch, to find the one spot that fits best.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.ndimage import uniform_filter1d
from scipy.signal import stft

from ..config import MAX_DURATION_SECONDS
from .audio_io import load_audio_from_bytes
from .catalogue import reference_audio_path

logger = logging.getLogger(__name__)

_FRAME = 2048
_HOP = 512
_LOW_HZ, _HIGH_HZ = 110.0, 6000.0
_MAX_SHIFT = 6  # semitones either way
_RATES = np.round(np.arange(0.80, 1.2501, 0.02), 3)  # clip speed relative to the track
_FINE_STEPS = np.arange(-0.015, 0.0151, 0.005)
_PLAIN_BONUS = 0.01  # settles near-ties in favour of unaltered audio
_REPEAT_SCORE = 0.9  # a section this close to the matched one is a repeat of it
_LONGEST_SECONDS = 30.0  # longer clips are placed by their middle
_MIN_SECONDS = 1.0


@dataclass
class Alignment:
    start: float  # track time where the clip begins; negative if it begins earlier
    rate: float  # track seconds per clip second (above 1 = the clip was sped up)
    semitones: int  # pitch change of the clip
    score: float  # correlation, at most 1
    repeats: list[float] = field(default_factory=list)  # other starts of the same audio
    moments: list[float] = field(default_factory=list)  # fit of each clip segment


def features(waveform: np.ndarray, sr: int) -> np.ndarray:
    """Loudness per semitone band and frame, with the slow-moving level removed."""
    freqs, _, spectrum = stft(
        waveform, sr, nperseg=_FRAME, noverlap=_FRAME - _HOP, padded=True
    )
    power = np.abs(spectrum) ** 2
    count = int(12 * np.log2(min(_HIGH_HZ, sr * 0.45) / _LOW_HZ))
    centres = _LOW_HZ * 2 ** (np.arange(count) / 12)
    # Triangular bands, at least two FFT bins wide so that low ones are never empty.
    width = np.maximum(centres * (2 ** (1 / 12) - 1), 1.5 * sr / _FRAME)
    bank = np.maximum(0, 1 - np.abs(freqs[None] - centres[:, None]) / width[:, None])
    bands = np.log(bank @ power + 1e-3 * power.sum(axis=0).mean() / len(freqs) + 1e-12)
    bands -= uniform_filter1d(bands, size=max(3, int(2 * sr / _HOP)), axis=1)
    return bands.astype(np.float32)


def _stretch(clip: np.ndarray, rate: float) -> np.ndarray:
    """Resample clip frames onto the track's clock."""
    if rate == 1:
        return clip
    length = max(2, int(round(clip.shape[1] * rate)))
    at = np.minimum(np.arange(length) / rate, clip.shape[1] - 1)
    low = at.astype(int)
    high = np.minimum(low + 1, clip.shape[1] - 1)
    part = (at - low).astype(np.float32)
    return clip[:, low] * (1 - part) + clip[:, high] * part


def _search(clip, track, rates, shifts, edge):
    """Correlation for every (rate, shift, lag)."""
    bands, frames = track.shape
    longest = int(np.ceil(clip.shape[1] * max(rates))) + 1
    size = next_fast_len(frames + 2 * edge + longest, real=True)
    padded = np.pad(track, ((0, 0), (edge, edge)))
    track_f = rfft(padded, size, axis=1)
    energy = np.concatenate([np.zeros((bands, 1)), np.cumsum(padded**2, axis=1, dtype=float)], axis=1)
    for rate in rates:
        moved = _stretch(clip, rate)
        n = moved.shape[1]
        lags = padded.shape[1] - n + 1
        if lags < 1:
            continue
        clip_f = np.conj(rfft(moved, size, axis=1))
        clip_energy = (moved**2).sum(axis=1)
        window = energy[:, n:] - energy[:, :-n]
        for shift in shifts:
            # Clip band b came from track band b - shift.
            c = slice(max(shift, 0), bands + min(shift, 0))
            t = slice(max(-shift, 0), bands + min(-shift, 0))
            cross = irfft((track_f[t] * clip_f[c]).sum(axis=0), size)[:lags]
            norm = np.sqrt(window[t].sum(axis=0) * clip_energy[c].sum()) + 1e-6
            yield float(rate), int(shift), cross / norm


def _halve(bands: np.ndarray) -> np.ndarray:
    even = bands[:, : bands.shape[1] // 2 * 2]
    return (even[:, ::2] + even[:, 1::2]) / 2


def _candidates(clip, track, rates, shifts, edge):
    """(score with bonus, rate, shift, correlation per lag), best first."""
    found = []
    for rate, shift, scores in _search(clip, track, rates, shifts, edge):
        bonus = _PLAIN_BONUS * ((abs(rate - 1) < 1e-6) + (shift == 0))
        found.append((float(scores.max()) + bonus, rate, shift, scores))
    return sorted(found, key=lambda item: item[0], reverse=True)


def _repeats(track: np.ndarray, first: int, length: int, fps: float) -> list[int]:
    """Other frames where the track plays the same audio as at ``first``."""
    begin, end = max(first, 0), min(first + length, track.shape[1])
    if end - begin < _MIN_SECONDS * fps:
        return []
    ((_, _, scores),) = _search(track[:, begin:end], track, [1.0], [0], 0)
    scores = scores.copy()
    gap = int(max(1.0 * fps, (end - begin) / 4))
    starts = []
    scores[max(0, begin - gap) : begin + gap] = -1
    while len(starts) < 20 and scores.max() >= _REPEAT_SCORE:
        at = int(scores.argmax())
        starts.append(at + first - begin)
        scores[max(0, at - gap) : at + gap] = -1
    return sorted(starts)


def align(clip: np.ndarray, track: np.ndarray, sr: int) -> Alignment | None:
    """Best placement of clip features in track features."""
    fps = sr / _HOP
    if min(clip.shape[1], track.shape[1]) < _MIN_SECONDS * fps:
        return None
    # Place a long clip by its middle, then work back to where it begins.
    total = clip.shape[1]
    longest = int(_LONGEST_SECONDS * fps)
    skipped = max(0, (total - longest) // 2)
    clip = clip[:, skipped : skipped + longest]
    # Let the clip hang over either end of the track.
    edge = max(int(fps), int(clip.shape[1] * _RATES[-1]) - track.shape[1] + int(fps))

    shifts = range(-_MAX_SHIFT, _MAX_SHIFT + 1)
    coarse = _candidates(_halve(clip), _halve(track), _RATES, shifts, edge // 2 + 1)
    fine = []
    for _, rate, shift, _ in coarse[:3]:
        rates = {round(rate + step, 3) for step in _FINE_STEPS}
        fine += _candidates(clip, track, sorted(rates), [shift], edge)
    if not fine:
        return None
    _, rate, shift, scores = max(fine, key=lambda item: item[0])
    lag = int(scores.argmax())
    first = lag - edge
    repeats = _repeats(track, first, int(clip.shape[1] * rate), fps)
    lead_in = skipped * rate
    return Alignment(
        start=(first - lead_in) / fps,
        rate=rate,
        semitones=shift,
        score=float(scores[lag]),
        repeats=[(at - lead_in) / fps for at in repeats],
    )


@lru_cache(maxsize=32)
def _track_features(path: Path, modified: int, sr: int) -> np.ndarray:
    waveform, _ = load_audio_from_bytes(
        path.read_bytes(), path.name, sr, max_duration_seconds=MAX_DURATION_SECONDS
    )
    return features(waveform, sr)


def _moment_fits(
    clip: np.ndarray,
    track: np.ndarray,
    found: Alignment,
    times: list[tuple[float, float]],
    sr: int,
) -> list[float]:
    """How well each stretch of the clip fits the track at the place already found."""
    fps = sr / _HOP
    bands = len(track)
    shift = found.semitones
    moved = _stretch(clip, found.rate)[max(shift, 0) : bands + min(shift, 0)]
    track = track[max(-shift, 0) : bands + min(-shift, 0)]
    middle = clip.shape[1] / fps / 2
    fits = []
    for begin, end in times:
        a, b = (int(round(t * found.rate * fps)) for t in (begin, end))
        part = moved[:, a:b]
        at = int(round((found.start + begin * found.rate) * fps))
        # The speed is only known to about 0.25%, which adds up over a long clip.
        slack = 2 + int(0.0025 * abs(begin - middle) * fps)
        best = 0.0
        for first in range(at - slack, at + slack + 1):
            other = track[:, max(first, 0) : first + part.shape[1]]
            if first < 0 or other.shape != part.shape:
                continue
            norm = np.sqrt((part**2).sum() * (other**2).sum()) + 1e-6
            best = max(best, float((part * other).sum() / norm))
        fits.append(best)
    return fits


def locate(
    track_id: str, waveform: np.ndarray, sr: int, times: list[tuple[float, float]]
) -> Alignment | None:
    """Compare a clip, split at ``times``, with a stored track's audio. None if that
    can't be done; check ``score`` to see whether the clip really fits."""
    path = reference_audio_path(track_id)
    if path is None:
        return None
    try:
        track = _track_features(path, path.stat().st_mtime_ns, sr)
        clip = features(waveform, sr)
        found = align(clip, track, sr)
        if found:
            found.moments = _moment_fits(clip, track, found, times, sr)
        return found
    except Exception:  # the match itself still stands without a time
        logger.exception("Could not align the clip with track %s", track_id)
        return None
