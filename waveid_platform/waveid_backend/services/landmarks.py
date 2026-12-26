"""
Nominate tracks for the audio check by their spectral peaks.

The embeddings are easily thrown off by noise and filtering. The loudest peaks of a
spectrogram mostly survive both, so each is paired with a few that follow, and a
track is scored by how many of the clip's pairs agree on one place in it. A change
of speed or pitch only changes a pair's numbers in a known way, so the clip is tried
at a range of both without processing its audio again.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

import numba
import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter

from ..config import INDEX_DIR, SAMPLE_RATE
from .audio_io import load_audio_from_bytes
from .catalogue import list_tracks, reference_audio_path
from .spectrum import stft_blocks

logger = logging.getLogger(__name__)

_FRAME = 2048
_HOP = 512
_LOW_HZ, _HIGH_HZ = 100.0, 4000.0
_BINS_PER_OCTAVE = 36
_PEAK_REACH = 5  # a peak is the loudest point this many bins and frames around
_PEAKS_PER_SECOND = 20
_PAIRS_PER_PEAK = 5
_MIN_GAP, _MAX_GAP = 2, 64  # frames between the two peaks of a pair
_MAX_INTERVAL = 48  # bins between them
# Cell sizes for the first pitch, the interval and the gap.
_PITCH_CELL, _INTERVAL_CELL, _GAP_CELL = 1, 1, 3
_PLACE_CELL = 4  # frames
_COMMON = 100  # pairs found in more places than this say nothing
_LONGEST_SECONDS = 30.0  # longer clips are judged by their middle, as the audio check does
_RATES = np.round(np.geomspace(0.80, 1.25, 9), 3)  # clip speed relative to the track
_SHIFTS = np.arange(-6.0, 6.01, 1.0)  # semitones

_PATH = INDEX_DIR / "landmarks.npz"
# Stored pairs are rebuilt from the reference audio when any of these change.
_SETTINGS = np.array(
    [_FRAME, _HOP, _LOW_HZ, _HIGH_HZ, _BINS_PER_OCTAVE, _PEAK_REACH, _PEAKS_PER_SECOND,
     _PAIRS_PER_PEAK, _MIN_GAP, _MAX_GAP, _MAX_INTERVAL, _PITCH_CELL, _INTERVAL_CELL,
     _GAP_CELL]  # fmt: skip
)

_tracks: dict[str, np.ndarray] = {}  # track id -> (2, pairs): key and frame
_table: tuple | None = None  # all tracks' pairs, sorted by key
_loaded = False


def _peaks(waveform: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Pitch (in bins) and frame of the clearest spectral peaks, in time order."""
    count = int(_BINS_PER_OCTAVE * np.log2(_HIGH_HZ / _LOW_HZ))
    at = _LOW_HZ * 2 ** (np.arange(count) / _BINS_PER_OCTAVE) / (sr / _FRAME)
    low = at.astype(int)
    part = (at - low)[:, None]
    levels = []
    for _, spectrum in stft_blocks(waveform, sr, _FRAME, _HOP):
        magnitude = np.abs(spectrum)
        levels.append(np.log(magnitude[low] * (1 - part) + magnitude[low + 1] * part + 1e-6))
    level = np.hstack(levels)
    level -= uniform_filter(level, (_BINS_PER_OCTAVE + 1, 63))
    reach = 2 * _PEAK_REACH + 1
    bins, frames = np.nonzero((level == maximum_filter(level, reach)) & (level > 0.3))

    # Keep the strongest in each second, so that quiet passages are covered too.
    strongest = np.argsort(-level[bins, frames], kind="stable")
    second = frames[strongest] // int(sr / _HOP)
    order = np.argsort(second, kind="stable")
    place = np.arange(len(order)) - np.searchsorted(second[order], second[order])
    keep = strongest[order[place < _PEAKS_PER_SECOND]]
    keep = keep[np.argsort(frames[keep], kind="stable")]
    bins, frames = bins[keep], frames[keep]

    # Place each peak between bins, from the levels either side.
    left, mid, right = (level[np.clip(bins + step, 0, count - 1), frames] for step in (-1, 0, 1))
    curve = left - 2 * mid + right
    nudge = np.divide(0.5 * (left - right), curve, out=np.zeros(len(bins)), where=curve < -1e-6)
    return bins + np.clip(nudge, -0.5, 0.5), frames.astype(float)


def _pairs(waveform: np.ndarray, sr: int) -> tuple[np.ndarray, ...]:
    """First pitch, interval, gap and frame of each pair of nearby peaks."""
    pitch, frame = _peaks(waveform, sr)
    used = np.zeros(len(frame), int)
    found = [np.empty((4, 0))]
    for step in range(1, min(120, len(frame))):
        gap = frame[step:] - frame[:-step]
        interval = pitch[step:] - pitch[:-step]
        ok = (gap >= _MIN_GAP) & (gap <= _MAX_GAP) & (np.abs(interval) <= _MAX_INTERVAL)
        first = np.flatnonzero(ok & (used[: len(gap)] < _PAIRS_PER_PEAK))
        used[first] += 1
        found.append(np.stack([pitch[first], interval[first], gap[first], frame[first]]))
    return tuple(np.ascontiguousarray(row) for row in np.hstack(found))


def fingerprint(waveform: np.ndarray, sr: int) -> np.ndarray:
    """What is stored for a track: the key and frame of each of its pairs."""
    pitch, interval, gap, frame = _pairs(waveform, sr)
    first = np.floor(pitch / _PITCH_CELL).astype(np.int64) + 20
    second = np.floor(interval / _INTERVAL_CELL).astype(np.int64) + 64
    third = np.floor(gap / _GAP_CELL).astype(np.int64)
    key = (first * 256 + second) * 256 + third
    return np.stack([key, frame.astype(np.int64)]).astype(np.int32)


@numba.njit(cache=True, nogil=True)
def _vote(rate, pitch, interval, gap, frame, start, times, owners, base, pad, best):
    """Raise ``best`` to each track's largest weight of pairs agreeing on one place,
    at one speed and every pitch. ``base`` marks where each track's places begin."""
    weights = np.zeros(base[-1])
    touched = np.zeros(base[-1], np.int64)
    keys = len(start) - 1
    for shift in _SHIFTS:
        count = 0
        bend = shift * _BINS_PER_OCTAVE / 12
        for i in range(len(frame)):
            # Look in the two nearest cells along each of the three numbers.
            x = (pitch[i] - bend) / _PITCH_CELL - 0.5
            y = interval[i] / _INTERVAL_CELL - 0.5
            z = gap[i] * rate / _GAP_CELL - 0.5
            for a in range(int(np.floor(x)), int(np.floor(x)) + 2):
                for b in range(int(np.floor(y)), int(np.floor(y)) + 2):
                    for c in range(int(np.floor(z)), int(np.floor(z)) + 2):
                        key = ((a + 20) * 256 + (b + 64)) * 256 + c
                        if key < 0 or key >= keys:
                            continue
                        low, high = start[key], start[key + 1]
                        if high == low or high - low > _COMMON:
                            continue
                        near = (1 - abs(x - a) / 2) * (1 - abs(y - b) / 2) * (1 - abs(z - c) / 2)
                        weight = near / np.sqrt(high - low)
                        for j in range(low, high):
                            track = owners[j]
                            offset = int(np.floor((times[j] - frame[i] * rate) / _PLACE_CELL))
                            cell = base[track] + offset + pad
                            if cell < base[track] or cell >= base[track + 1]:
                                continue
                            if weights[cell] == 0:
                                touched[count] = cell
                                count += 1
                            weights[cell] += weight
        for n in range(count):
            cell = touched[n]
            track = np.searchsorted(base, cell, side="right") - 1
            side = 0.0
            if cell + 1 < base[track + 1]:
                side = weights[cell + 1]
            if cell > base[track]:
                side = max(side, weights[cell - 1])
            best[track] = max(best[track], weights[cell] + side)
        for n in range(count):
            weights[touched[n]] = 0


def _load_state() -> None:
    global _tracks, _table, _loaded
    if _loaded:
        return
    _loaded, _tracks, _table = True, {}, None
    if not _PATH.exists():
        return
    with np.load(_PATH) as stored:
        if np.array_equal(stored["settings"], _SETTINGS):
            _tracks = {name: stored[name] for name in stored.files if name != "settings"}


def _save_state() -> None:
    _PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(_PATH, settings=_SETTINGS, **_tracks)


def reset_state(persist: bool = False) -> None:
    """Forget all tracks."""
    global _tracks, _table, _loaded
    _tracks, _table, _loaded = {}, None, True
    if persist:
        _save_state()


def use(tracks: dict[str, np.ndarray]) -> None:
    """Search these fingerprints, kept in memory only, instead of the stored ones."""
    global _tracks, _table, _loaded
    _tracks, _table, _loaded = dict(tracks), None, True


def add_track(track_id: str, waveform: np.ndarray, sr: int) -> None:
    add_fingerprint(track_id, fingerprint(waveform, sr))


def add_fingerprint(track_id: str, pairs: np.ndarray) -> None:
    """``add_track`` for a fingerprint that has already been made."""
    global _table
    _load_state()
    new = track_id not in _tracks
    _tracks[track_id] = pairs
    # Sorting every pair again takes seconds on a large catalogue.
    _table = _extend_table(_table, track_id) if _table and new else None
    _save_state()


def remove_track(track_id: str) -> None:
    global _table
    _load_state()
    if _tracks.pop(track_id, None) is not None:
        _table = None
        _save_state()


def _add_missing(track_ids: Sequence[str]) -> None:
    """Fingerprint stored audio of tracks that were added without it."""
    global _table
    added = False
    for track_id in track_ids:
        path = None if track_id in _tracks else reference_audio_path(track_id)
        if path is None:
            continue
        try:
            waveform, sr = load_audio_from_bytes(path.read_bytes(), path.name, SAMPLE_RATE)
            _tracks[track_id] = fingerprint(waveform, sr)
            added = True
        except Exception:  # the embeddings can still find it
            logger.exception("Could not fingerprint track %s", track_id)
    if added:
        _table = None
        _save_state()


def _build_table() -> tuple:
    ids = list(_tracks)
    keys, frames = np.hstack([_tracks[i] for i in ids])
    owners = np.repeat(np.arange(len(ids)), [_tracks[i].shape[1] for i in ids])
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    start = np.searchsorted(keys, np.arange(keys.max(initial=0) + 2))
    lengths = np.array([int(_tracks[i][1].max(initial=0)) + 1 for i in ids])
    return ids, start, frames[order], owners[order], lengths


def _extend_table(table: tuple, track_id: str) -> tuple:
    """The table ``_build_table`` would give once ``track_id`` is added at the end."""
    ids, start, times, owners, lengths = table
    keys, frames = _tracks[track_id]
    order = np.argsort(keys, kind="stable")
    keys, frames = keys[order], frames[order]
    # Each pair goes after the stored ones with the same key.
    at = start[np.minimum(keys + 1, len(start) - 1)]
    size = max(len(start), int(keys.max(initial=0)) + 2)
    moved = np.pad(start, (0, size - len(start)), mode="edge")
    moved[1:] += np.cumsum(np.bincount(keys, minlength=size)[: size - 1])
    return (
        [*ids, track_id],
        moved,
        np.insert(times, at, frames),
        np.insert(owners, at, len(ids)),
        np.append(lengths, int(frames.max(initial=0)) + 1),
    )


def scores(waveform: np.ndarray, sr: int) -> dict[str, float]:
    """How strongly each stored track's peaks agree with the clip's; 0 if not at all."""
    global _table
    _load_state()
    if not _tracks:
        return {}
    _table = _table or _build_table()
    ids, start, times, owners, lengths = _table
    longest = int(_LONGEST_SECONDS * sr)
    skipped = max(0, (len(waveform) - longest) // 2)
    waveform = waveform[skipped : skipped + longest]
    pitch, interval, gap, frame = _pairs(waveform, sr)
    # Room for a clip that begins before the track does.
    pad = int(len(waveform) / _HOP * _RATES[-1] / _PLACE_CELL) + 2
    base = np.concatenate([[0], np.cumsum(lengths // _PLACE_CELL + pad + 2)]).astype(np.int64)

    def at_rate(rate: float) -> np.ndarray:
        best = np.zeros(len(ids))
        _vote(rate, pitch, interval, gap, frame, start, times, owners, base, pad, best)
        return best

    with ThreadPoolExecutor(min(len(_RATES), os.cpu_count() or 1)) as pool:
        best = np.max(list(pool.map(at_rate, _RATES)), axis=0)
    return dict(zip(ids, best.tolist()))


def best(waveform: np.ndarray, sr: int, count: int, among: Sequence[str] | None = None) -> list[str]:
    """The ``count`` searched tracks most likely to hold the clip, best first."""
    wanted = None if among is None else set(among)
    found = [
        (score, i)
        for i, score in scores(waveform, sr).items()
        if score > 0 and (wanted is None or i in wanted)
    ]
    return [i for _, i in sorted(found, key=lambda item: -item[0])[:count]]


def nominate(waveform: np.ndarray, sr: int, count: int) -> list[str]:
    """``best`` among the catalogue's tracks."""
    ids = [str(track["track_id"]) for track in list_tracks()]
    _load_state()
    _add_missing(ids)
    return best(waveform, sr, count, ids)
