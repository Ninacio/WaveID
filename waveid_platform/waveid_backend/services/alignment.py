"""
Find exactly where a clip sits in a track.

The embeddings pick the right song but are trained to ignore detail, so they mix
up similar-sounding sections. Here the clip's spectrogram is slid along the
track's, at every plausible speed and pitch, to find the one spot that fits best.
"""

from __future__ import annotations

import heapq
import logging
import math
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numba
import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.ndimage import uniform_filter1d

from ..config import (
    AUDIO_CHECK_TOP_K,
    CONFIDENT_FIT,
    PLACED_FIT,
    SHORT_FIT,
    SHORT_FIT_CLIP_DROP,
    SHORT_FIT_MARGIN,
    SHORT_FIT_TRACK_RISE,
    STANDOUT_FIT,
    STANDOUT_OTHERS,
    STANDOUT_RATIO,
)
from .audio_io import load_audio_from_bytes
from .catalogue import reference_audio_path
from .spectrum import stft_blocks

logger = logging.getLogger(__name__)

_FRAME = 2048
_HOP = 512
_LOW_HZ, _HIGH_HZ = 110.0, 6000.0
_MAX_SHIFT = 6  # semitones either way
_RATES = np.round(np.arange(0.80, 1.2501, 0.02), 3)  # clip speed relative to the track
_FINE_STEPS = np.arange(-0.015, 0.0151, 0.005)
_PLAIN_BONUS = 0.01  # settles near-ties in favour of unaltered audio
_REPEAT_SCORE = 0.9  # a section this close to the matched one is a repeat of it
_SILENCE = 1e-4  # frame energy, relative to the average, that counts as silence
_QUIET_SHARE = 0.1  # least energy a spot is judged by, relative to the track average
_LONGEST_SECONDS = 30.0  # longer clips are placed by their middle
_MIN_SECONDS = 1.0
_CACHED_SIZE = 8192  # longest transform worth keeping between tracks, about 4 minutes
_TRACK_CACHE_BYTES = 256 * 1024 * 1024  # of tracks' transforms, kept between clips
_FOLLOW_SECONDS = 0.5  # how far from the expected place ``follow`` looks
_VOICE_HZ = 250.0, 3000.0  # where singing is, and little of the drums and bass
_FOLLOW_STEPS = np.arange(-0.01, 0.0101, 0.005)  # and how far from the expected speed


def fit_needed(clip_seconds: float, track_seconds: float) -> float:
    """The fit that places a clip. A very short clip has so little in it that some spot
    in an unrelated track can match it well, all the more so the longer the track is.
    ``clip_seconds`` is the part of the clip that is not silence."""
    longer = math.log(max(track_seconds, 30) / 30)
    short = SHORT_FIT - SHORT_FIT_CLIP_DROP * math.log(max(clip_seconds, 1)) + SHORT_FIT_TRACK_RISE * longer
    return max(PLACED_FIT, short)


@dataclass
class Alignment:
    start: float  # track time where the clip begins; negative if it begins earlier
    rate: float  # track seconds per clip second (above 1 = the clip was sped up)
    semitones: int  # pitch change of the clip
    score: float  # correlation, at most 1
    repeats: list[float] = field(default_factory=list)  # other starts of the same audio
    moments: list[float] = field(default_factory=list)  # fit of each clip segment
    standout: bool = False  # far closer than every other track that was compared
    clip_seconds: float = math.inf  # of the clip that was compared, not counting silence
    track_seconds: float = 0.0

    @property
    def placed_fit(self) -> float:
        """The fit this comparison needs for the clip to be placed."""
        return fit_needed(self.clip_seconds, self.track_seconds)

    @property
    def confident_fit(self) -> float:
        """The fit it needs to be sure of the match."""
        return max(CONFIDENT_FIT, self.placed_fit + SHORT_FIT_MARGIN)

    @property
    def cutoffs(self) -> dict[str, float]:
        """Both, as ``confidence_label`` takes them."""
        return {"placed_fit": self.placed_fit, "confident_fit": self.confident_fit}

    @property
    def placed(self) -> bool:
        """Whether the fit is good enough to say where the clip comes from."""
        return self.score >= self.placed_fit or self.standout


def features(waveform: np.ndarray, sr: int) -> np.ndarray:
    """The character of the sound: level per semitone band and frame, relative to its
    surroundings and to the frame as a whole. Silent frames are zero, so that pauses
    and cuts don't count as evidence."""
    count = int(12 * np.log2(min(_HIGH_HZ, sr * 0.45) / _LOW_HZ))
    centres = _LOW_HZ * 2 ** (np.arange(count) / 12)
    # Triangular bands, at least two FFT bins wide so that low ones are never empty.
    width = np.maximum(centres * (2 ** (1 / 12) - 1), 1.5 * sr / _FRAME)
    energies, totals = [], []
    for freqs, spectrum in stft_blocks(waveform, sr, _FRAME, _HOP):
        power = np.abs(spectrum) ** 2
        bank = np.maximum(0, 1 - np.abs(freqs[None] - centres[:, None]) / width[:, None])
        energies.append(bank @ power)
        totals.append(power.sum(axis=0))
    energy, total = np.hstack(energies), np.concatenate(totals)
    heard = (energy.mean(axis=0) > _SILENCE * energy.mean()).astype(float)
    bands = np.log(energy + 1e-3 * total.mean() / len(freqs) + 1e-12)

    def local_sum(values: np.ndarray) -> np.ndarray:
        size = max(3, int(2 * sr / _HOP))
        return uniform_filter1d(values, size, axis=-1, mode="constant")

    bands -= local_sum(bands * heard) / np.maximum(local_sum(heard), 1e-6)
    bands -= bands.mean(axis=0)
    return (bands * heard).astype(np.float32)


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


@numba.njit(cache=True, nogil=True)
def _cross_spectra(track_f, clip_f, shifts):
    """Spectrum of the correlation at each pitch shift, summed over bands."""
    bands, size = track_f.shape
    out = np.zeros((len(shifts), size), np.complex64)
    for row in range(len(shifts)):
        shift = shifts[row]
        # Clip band b came from track band b - shift.
        for b in range(max(shift, 0), bands + min(shift, 0)):
            for f in range(size):
                out[row, f] += track_f[b - shift, f] * clip_f[b, f]
    return out


@numba.njit(cache=True, nogil=True)
def _normalise(cross, energy, n, first_band, last_band, floor, clip_energy):
    """Turn the correlation at each shift and lag into a score. ``energy`` holds the
    track's running total along each band."""
    bands = energy.shape[0]
    scores = np.empty(cross.shape)
    total = np.zeros(bands + 1)  # over the lowest bands, under the clip at one lag
    for lag in range(cross.shape[1]):
        for b in range(bands):
            total[b + 1] = total[b] + (energy[b, lag + n] - energy[b, lag])
        for row in range(cross.shape[0]):
            under = max(total[last_band[row]] - total[first_band[row]], floor[row])
            scores[row, lag] = cross[row, lag] / (np.sqrt(under * clip_energy[row]) + 1e-6)
    return scores


def _ready_clip(clip, rate, size, cache):
    """Length, transform and running energy per band of a clip at one speed."""
    key = (rate, size, clip.shape[1])
    ready = cache.get(key) if cache is not None else None
    if ready is None:
        moved = _stretch(clip, rate)
        squares = np.concatenate([[0], np.cumsum((moved**2).sum(axis=1))])
        ready = moved.shape[1], np.conj(rfft(moved, size, axis=1)), squares
        if cache is not None:
            cache[key] = ready
    return ready


def _ready_clips(clip, rates: tuple, size, cache):
    """``_ready_clip`` at several speeds, stacked."""
    key = (rates, size, clip.shape[1])
    ready = cache.get(key) if cache is not None else None
    if ready is None:
        lengths, spectra, up_to = zip(*(_ready_clip(clip, rate, size, cache) for rate in rates))
        spectra = np.ascontiguousarray(np.stack(spectra).transpose(2, 0, 1))
        ready = np.array(lengths), spectra, np.stack(up_to)
        if cache is not None:
            cache[key] = ready
    return ready


def _search(clip, track, rates, shifts, edge, usual=None, cache=None):
    """Correlation for every (rate, shift, lag). ``usual`` is the whole track when
    ``track`` is only a part of it. ``cache`` keeps the clip's transforms, to be
    shared between the tracks it is compared with. ``_Blocks`` is quicker for whole
    tracks."""
    bands, frames = track.shape
    longest = int(np.ceil(clip.shape[1] * max(rates))) + 1
    size = next_fast_len(frames + 2 * edge + longest, real=True)
    padded = np.pad(track, ((0, 0), (edge, edge)))
    track_f = rfft(padded, size, axis=1)
    energy = np.concatenate([np.zeros((bands, 1)), np.cumsum(padded**2, axis=1, dtype=float)], axis=1)
    if usual is None:
        per_band, frames_in_all = energy[:, -1], frames
    else:
        per_band = np.einsum("bf,bf->b", usual, usual, dtype=float)
        frames_in_all = usual.shape[1]
    shifts = np.array(shifts, np.int64)
    first_band = np.maximum(-shifts, 0)  # of the track's bands that a shift compares
    last_band = bands + np.minimum(-shifts, 0)
    usual_up_to = np.concatenate([[0], np.cumsum(per_band)])
    # A long track's transforms would add up to gigabytes, so they are not kept.
    if size > _CACHED_SIZE:
        cache = None
    for rate in rates:
        n, clip_f, clip_up_to = _ready_clip(clip, float(rate), size, cache)
        lags = padded.shape[1] - n + 1
        if lags < 1:
            continue
        cross = irfft(_cross_spectra(track_f, clip_f, shifts), size, axis=1)[:, :lags]
        # Next to silence or past the track's ends there is almost nothing to divide
        # by, which would turn rounding errors into huge scores.
        floor = _QUIET_SHARE * (usual_up_to[last_band] - usual_up_to[first_band]) * n / frames_in_all
        clip_energy = clip_up_to[bands + np.minimum(shifts, 0)] - clip_up_to[np.maximum(shifts, 0)]
        scores = _normalise(cross, energy, n, first_band, last_band, floor, clip_energy)
        for shift, row in zip(shifts, scores):
            yield float(rate), int(shift), row


@numba.njit(cache=True, nogil=True, fastmath=True)
def _block_scores(cross, step, span, low, high, lengths, floor, clip_energy):
    """The best score at each speed, its lag, and the last speed's score at every lag,
    from the correlation of each block (which begin ``step`` lags apart). ``low`` and
    ``high`` are the track's running energy up to the first and the last band used."""
    best = np.full(len(cross), -np.inf, np.float32)
    places = np.zeros(len(cross), np.int64)
    scores = np.empty(span + 1, np.float32)
    for speed in range(len(cross)):
        n = lengths[speed]
        lags = span - n + 1
        least, of_clip = floor * n, clip_energy[speed]
        for k in range(-(-lags // step)):
            begin = k * step
            for i in range(min(step, lags - begin)):
                lag = begin + i
                under = (high[lag + n] - high[lag]) - (low[lag + n] - low[lag])
                scores[lag] = cross[speed, k, i] / (np.sqrt(max(under, least) * of_clip) + 1e-6)
        for lag in range(lags):
            if scores[lag] > best[speed]:
                best[speed], places[speed] = scores[lag], lag
    return best, places, scores


_ready_tracks: OrderedDict = OrderedDict()  # least recently used first
_ready_lock = threading.Lock()
# Half the cores at most, so that the app and the computer stay responsive.
_workers = ThreadPoolExecutor(min(8, max(2, (os.cpu_count() or 2) // 2)), "align")


def _ready_track(track: np.ndarray, edge: int, longest: int, size: int, halved: bool):
    """The transforms of a track's blocks (frequency, band, block) and its running
    energy over bands and frames. Kept for the next
    clip while there is room, as the same tracks come up again and again in a mix."""
    key = (id(track), edge, longest, size, halved)
    with _ready_lock:
        kept = _ready_tracks.get(key)
        if kept is not None:
            _ready_tracks.move_to_end(key)
            return kept[1:]
    padded = np.pad(_halve(track) if halved else track, ((0, 0), (edge, edge)))
    energy = np.zeros((len(padded) + 1, padded.shape[1] + 1))
    np.cumsum(np.cumsum(padded**2, axis=1, dtype=float), axis=0, out=energy[1:, 1:])
    step = size - longest + 1
    blocks = [rfft(padded[:, at : at + size], size, axis=1) for at in range(0, padded.shape[1], step)]
    ready = np.ascontiguousarray(np.stack(blocks, axis=2).transpose(1, 0, 2)), energy
    with _ready_lock:
        # Holding the track itself keeps its id from being given to another.
        _ready_tracks[key] = (track, *ready)
        while sum(f.nbytes + e.nbytes for _, f, e in _ready_tracks.values()) > _TRACK_CACHE_BYTES:
            _ready_tracks.popitem(last=False)
    return ready


class _Blocks:
    """A track cut into overlapping blocks, to slide clips of up to ``longest`` frames
    along. The blocks are as long for every track, so that all can share the clip's
    transforms. With ``halved`` the track is taken at half its frame rate."""

    def __init__(self, track: np.ndarray, edge: int, longest: int, halved: bool = False) -> None:
        self.size = 4 * 2 ** (longest - 1).bit_length()
        self.step = self.size - longest + 1
        self.bands = len(track)
        self.frames = track.shape[1] // 2 if halved else track.shape[1]
        self.edge = edge
        self.spectra, self.energy = _ready_track(track, edge, longest, self.size, halved)

    def scores(self, clip, rates, shifts, cache=None):
        """The speeds that fit in the track, then per pitch shift: the shift and what
        ``_block_scores`` returns."""
        rates = tuple(float(rate) for rate in rates)
        lengths, clips_f, clip_up_to = _ready_clips(clip, rates, self.size, cache)
        span = self.frames + 2 * self.edge
        fits = lengths <= span
        if not fits.all():
            rates = tuple(rate for rate, ok in zip(rates, fits) if ok)
            lengths, clips_f, clip_up_to = lengths[fits], clips_f[:, fits], clip_up_to[fits]
        if not rates:
            return
        count = -(-(span - int(lengths.min()) + 1) // self.step)
        for shift in shifts:
            # Clip band b came from track band b - shift. Bands lie next to what they are
            # multiplied by, so summing over them is a matrix product. All speeds go in
            # one step, as tracks compared in threads only run side by side inside these,
            # but one shift at a time, to stay within the processor's cache.
            begin, end = max(shift, 0), self.bands + min(shift, 0)
            low, high = self.energy[begin - shift], self.energy[end - shift]
            cross = clips_f[:, :, begin:end] @ self.spectra[:, begin - shift : end - shift, :count]
            cross = irfft(cross.transpose(1, 2, 0), self.size, axis=2)
            floor = _QUIET_SHARE * (high[-1] - low[-1]) / self.frames
            clip_energy = clip_up_to[:, end] - clip_up_to[:, begin]
            yield rates, shift, *_block_scores(
                cross, self.step, span, low, high, lengths, floor, clip_energy
            )

    def best(self, clip, rates, shifts, keep, cache=None):
        """(score with bonus, rate, shift, score, lag) of the ``keep`` best pairs of
        speed and pitch, best first."""
        found = [
            (score + _bonus(rate, shift), rate, shift, score, lag)
            for speeds, shift, best, places, _ in self.scores(clip, rates, shifts, cache)
            for rate, score, lag in zip(speeds, best.tolist(), places.tolist())
        ]
        # In order of speed, which settles ties.
        return heapq.nlargest(keep, sorted(found, key=lambda f: f[1:3]), key=lambda f: f[0])


def _halve(bands: np.ndarray) -> np.ndarray:
    even = bands[:, : bands.shape[1] // 2 * 2]
    return (even[:, ::2] + even[:, 1::2]) / 2


def _bonus(rate: float, shift: int) -> float:
    return _PLAIN_BONUS * ((abs(rate - 1) < 1e-6) + (shift == 0))


def _repeats(track: np.ndarray, blocks: _Blocks, first: int, length: int, fps: float) -> list[int]:
    """Other frames where the track plays the same audio as at ``first``."""
    begin, end = max(first, 0), min(first + length, track.shape[1])
    if end - begin < _MIN_SECONDS * fps:
        return []
    ((*_, scores),) = blocks.scores(track[:, begin:end], [1.0], [0])
    inside = track.shape[1] - (end - begin) + 1  # places that don't hang over either end
    scores = scores[blocks.edge : blocks.edge + inside]
    gap = int(max(1.0 * fps, (end - begin) / 4))
    starts = []
    scores[max(0, begin - gap) : begin + gap] = -1
    while len(starts) < 20 and scores.max() >= _REPEAT_SCORE:
        at = int(scores.argmax())
        starts.append(at + first - begin)
        scores[max(0, at - gap) : at + gap] = -1
    return sorted(starts)


def align(
    clip: np.ndarray, track: np.ndarray, sr: int, cache: dict | None = None
) -> Alignment | None:
    """Best placement of clip features in track features. See ``_search`` for ``cache``."""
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
    small = _halve(clip)
    fastest = _RATES[-1] + _FINE_STEPS[-1]
    halves = _Blocks(track, edge // 2 + 1, int(small.shape[1] * fastest) + 2, halved=True)
    whole = _Blocks(track, edge, int(clip.shape[1] * fastest) + 2)
    coarse = halves.best(small, _RATES, shifts, 3, cache)
    fine = []
    for _, rate, shift, _, _ in coarse:
        rates = {round(rate + step, 3) for step in _FINE_STEPS}
        fine += whole.best(clip, sorted(rates), [shift], 1, cache)
    if not fine:
        return None
    _, rate, shift, score, lag = max(fine, key=lambda item: item[0])
    first = lag - edge
    repeats = _repeats(track, whole, first, int(clip.shape[1] * rate), fps)
    lead_in = skipped * rate
    return Alignment(
        start=(first - lead_in) / fps,
        rate=rate,
        semitones=shift,
        score=score,
        repeats=[(at - lead_in) / fps for at in repeats],
        clip_seconds=float(clip.any(axis=0).sum()) / fps,
        track_seconds=track.shape[1] / fps,
    )


@lru_cache(maxsize=32)
def _track_features(path: Path, modified: int, sr: int) -> np.ndarray:
    # No length limit here: it was applied when the track was added.
    waveform, _ = load_audio_from_bytes(path.read_bytes(), path.name, sr)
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
    track_id: str,
    waveform: np.ndarray,
    sr: int,
    times: list[tuple[float, float]],
    cache: dict | None = None,
) -> Alignment | None:
    """Compare a clip, split at ``times``, with a stored track's audio. None if that
    can't be done; check ``score`` to see whether the clip really fits. Calls for the
    same clip can share a ``cache``."""
    cache = {} if cache is None else cache
    path = reference_audio_path(track_id)
    if path is None:
        return None
    try:
        track = _track_features(path, path.stat().st_mtime_ns, sr)
        if "clip" not in cache:
            cache["clip"] = features(waveform, sr)
        clip = cache["clip"]
        found = align(clip, track, sr, cache)
        if found:
            found.moments = _moment_fits(clip, track, found, times, sr)
        return found
    except Exception:  # the match itself still stands without a time
        logger.exception("Could not align the clip with track %s", track_id)
        return None


def locate_best(
    track_ids: Sequence[str],
    waveform: np.ndarray,
    sr: int,
    times: list[tuple[float, float]],
    heard: list | None = None,
) -> tuple[int, Alignment | None]:
    """Compare a clip with the best-ranked tracks and return the position of the one it
    really comes from. The first is kept unless another fits and it does not, or stands
    out from all the rest. Each track is held to the cut-offs for its own length.
    Give ``heard`` a list to have every track compared, and ``(id, how it fitted)``
    added to it."""
    if not track_ids:
        return 0, None
    cache: dict = {}
    if heard is None:
        first = locate(track_ids[0], waveform, sr, times, cache)
    else:
        cache["clip"] = features(waveform, sr)
        first, *others = _workers.map(
            lambda tid: locate(tid, waveform, sr, times, cache), track_ids
        )
    sure = bool(first and first.score >= first.confident_fit)
    if len(track_ids) == 1 or (sure and heard is None):
        if heard is not None and first:
            heard.append((track_ids[0], first))
        return 0, first
    if heard is None:
        others = _workers.map(lambda tid: locate(tid, waveform, sr, times, cache), track_ids[1:])
    found = [first, *others]
    if heard is not None:
        heard.extend((tid, one) for tid, one in zip(track_ids, found) if one)
    if sure:
        return 0, first
    fits = [f.score if f else 0.0 for f in found]
    for position, one in enumerate(found):
        if one and one.score >= one.confident_fit:
            return position, one
    placed = [i for i, one in enumerate(found) if one and one.placed]
    if placed:
        best = max(placed, key=fits.__getitem__)
        return best, found[best]
    best = int(np.argmax(fits))
    others = [f.score for i, f in enumerate(found) if f and i != best]
    if (
        len(others) >= STANDOUT_OTHERS
        # A short clip's chance fits are higher, so it must stand out from higher up.
        and fits[best] >= STANDOUT_FIT + found[best].placed_fit - PLACED_FIT
        and fits[best] >= STANDOUT_RATIO * max(others)
    ):
        found[best].standout = True
        return best, found[best]
    return 0, first


def follow(
    track_id: str, waveform: np.ndarray, sr: int, start: float, rate: float, semitones: int
) -> Alignment | None:
    """How well a clip fits a track close to one place, speed and pitch. Far cheaper
    than ``locate``, for audio that is expected to carry on from what was just heard."""
    path = reference_audio_path(track_id)
    if path is None:
        return None
    fps = sr / _HOP
    try:
        track = _track_features(path, path.stat().st_mtime_ns, sr)
        clip = features(waveform, sr)
        if min(clip.shape[1], track.shape[1]) < _MIN_SECONDS * fps:
            return None
        rates = [round(rate + step, 3) for step in _FOLLOW_STEPS]
        reach = int(_FOLLOW_SECONDS * fps)
        first = int(round(start * fps)) - reach
        length = 2 * reach + int(np.ceil(clip.shape[1] * rates[-1])) + 1
        # The stretch of the track to look in, silent where it runs past either end.
        part = np.zeros((len(track), length), np.float32)
        inside = slice(max(first, 0), max(min(first + length, track.shape[1]), 0))
        if inside.stop <= inside.start:
            return None
        part[:, inside.start - first : inside.stop - first] = track[:, inside]
        best = None
        for speed, shift, scores in _search(clip, part, rates, [semitones], 0, usual=track):
            scores = scores[: 2 * reach + 1]
            at = int(scores.argmax())
            value = float(scores[at]) + _bonus(speed, shift)
            if best is None or value > best[0]:
                best = value, float(scores[at]), at, speed
        _, score, at, speed = best
        return Alignment(
            start=(first + at) / fps,
            rate=speed,
            semitones=semitones,
            score=score,
            clip_seconds=float(clip.any(axis=0).sum()) / fps,
            track_seconds=track.shape[1] / fps,
        )
    except Exception:  # the full search can still try
        logger.exception("Could not follow track %s", track_id)
        return None


def fit_over_time(
    track_id: str, waveform: np.ndarray, sr: int, start: float, rate: float, semitones: int
) -> np.ndarray | None:
    """How well each frame of a clip fits a track, for a clip that begins at ``start``
    in it. Frame ``i`` is ``i * FRAME_SECONDS`` into the clip."""
    path = reference_audio_path(track_id)
    if path is None:
        return None
    try:
        track = _track_features(path, path.stat().st_mtime_ns, sr)
        clip = features(waveform, sr)
        bands = len(track)
        at = np.round(start * sr / _HOP + np.arange(clip.shape[1]) * rate).astype(int)
        inside = (at >= 0) & (at < track.shape[1])
        there = np.zeros_like(clip)
        there[:, inside] = track[:, at[inside]]
        clip = clip[max(semitones, 0) : bands + min(semitones, 0)]
        there = there[max(-semitones, 0) : bands + min(-semitones, 0)]
        norm = np.sqrt((clip**2).sum(axis=0) * (there**2).sum(axis=0)) + 1e-6
        return (clip * there).sum(axis=0) / norm
    except Exception:
        logger.exception("Could not compare the clip with track %s", track_id)
        return None


def _voice_bands(bands: int, semitones: int) -> tuple[int, int]:
    """The first and last of a track's bands that hold the voice. Clip band b came from
    track band b - semitones."""
    first, last = (int(np.ceil(12 * np.log2(hz / _LOW_HZ))) for hz in _VOICE_HZ)
    return max(first, -semitones), min(last, bands, bands - semitones)


def find_voice(
    track_id: str, waveform: np.ndarray, sr: int, rate: float, semitones: int
) -> tuple[float, float] | None:
    """Where in the whole track a clip fits best at one speed and pitch, and how well,
    counting only the range of the voice. None if it can't be compared."""
    path = reference_audio_path(track_id)
    if path is None:
        return None
    fps = sr / _HOP
    try:
        track = _track_features(path, path.stat().st_mtime_ns, sr)
        clip = features(waveform, sr)
        if min(clip.shape[1], track.shape[1]) < _MIN_SECONDS * fps:
            return None
        first, last = _voice_bands(len(track), semitones)
        clip = clip[first + semitones : last + semitones]
        edge = int(fps)
        for _, _, scores in _search(clip, track[first:last], [rate], [0], edge):
            at = int(scores.argmax())
            return (at - edge) / fps, float(scores[at])
    except Exception:
        logger.exception("Could not look for the clip in track %s", track_id)
    return None


def voice_fit(
    track_id: str, waveform: np.ndarray, sr: int, start: float, rate: float, semitones: int
) -> float:
    """How well a clip fits a track at one place, counting only the range of the voice.
    Songs with the same drum pattern can fit each other by the whole sound, but not by
    this; a remix that keeps the singing over another beat still does. 0 if it can't
    be compared."""
    path = reference_audio_path(track_id)
    if path is None:
        return 0.0
    try:
        track = _track_features(path, path.stat().st_mtime_ns, sr)
        clip = _stretch(features(waveform, sr), rate)
        at = int(round(start * sr / _HOP))
        begin, end = max(0, -at), min(clip.shape[1], track.shape[1] - at)
        # Less than half inside the track is too little to judge by.
        if end - begin < clip.shape[1] / 2:
            return 0.0
        first, last = _voice_bands(len(track), semitones)
        there = track[first:last, at + begin : at + end]
        clip = clip[first + semitones : last + semitones, begin:end]
        return float((clip * there).sum() / (np.sqrt((clip**2).sum() * (there**2).sum()) + 1e-6))
    except Exception:
        logger.exception("Could not compare the clip with track %s", track_id)
        return 0.0


def candidates(ranked: Sequence[str], nominated: Sequence[str]) -> list[str]:
    """Which tracks to compare with the audio, in order of preference: the embeddings'
    first, the peaks' nominees, then the rest of the embeddings' best."""
    order = [*ranked[:1], *nominated, *ranked[1:AUDIO_CHECK_TOP_K]]
    return list(dict.fromkeys(order))


def check_against_audio(
    rows: list[dict[str, object]],
    waveform: np.ndarray,
    sr: int,
    times: list[tuple[float, float]],
    nominated: Sequence[str] = (),
    heard: list | None = None,
) -> tuple[list[dict[str, object]], Alignment | None]:
    """Settle the embedding ranking with the audio: move the track that really fits to
    the front of ``rows`` (from ``match_catalogue``) and return how the clip fits it.
    ``nominated`` tracks (from ``landmarks``) are compared as well. See ``locate_best``
    for ``heard``."""
    ids = [str(row["track_id"]) for row in rows]
    shortlist = candidates(ids, nominated)
    winner, found = locate_best(shortlist, waveform, sr, times, heard)
    winner = ids.index(shortlist[winner]) if shortlist else 0
    if winner == 0:
        return rows, found
    # Keep the scores in line with the new order.
    chosen = {**rows[winner], "score": float(rows[0]["score"]) + 0.01}
    return [chosen, *rows[:winner], *rows[winner + 1 :]], found
