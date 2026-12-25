"""
Find every song in a clip that holds several, such as a DJ mix.

Short windows along the clip are identified one at a time. Neighbouring windows that
name the same track and continue the same place in it are joined into a section.
While a window still fits where the one before left off, the search is skipped. Where
sections of different songs overlap, the cut is made where the audio changes over.
"""

from __future__ import annotations

from typing import Callable, Iterable, Iterator

import numpy as np

from ..config import (
    AUDIO_CHECK_TOP_K,
    CONFIDENT_FIT,
    HOP_SECONDS,
    PEAK_NOMINEES,
    PLACED_FIT,
    SAMPLE_RATE,
    SEGMENT_SECONDS,
)
from . import landmarks
from .alignment import check_against_audio, fit_over_time, follow
from .embedding import extract_embedding
from .ranking import match_catalogue
from .segmentation import segment_audio

WINDOW_SECONDS = 6.0
WINDOW_HOP_SECONDS = 2.0
JOIN_TOLERANCE_SECONDS = 1.5  # neighbouring windows must agree on the place this closely
_CONTEXT_SECONDS = 1.0  # audio either side of an overlap that is read with it


def windows(total: float) -> list[tuple[float, float]]:
    """Where to listen: overlapping windows that together cover the whole clip."""
    last = max(0.0, total - WINDOW_SECONDS)
    starts = [*np.arange(0, last, WINDOW_HOP_SECONDS), last]
    return [(float(begin), float(min(begin + WINDOW_SECONDS, total))) for begin in starts]


def identify(waveform: np.ndarray, sr: int = SAMPLE_RATE) -> dict | None:
    """The catalogue track one window comes from and where, or None."""
    segments = segment_audio(waveform, sr, SEGMENT_SECONDS, HOP_SECONDS)
    if segments:
        vectors = [extract_embedding(s.samples, sr) for s in segments]
        times = [(s.start_time, s.end_time) for s in segments]
    else:
        vectors = [extract_embedding(waveform, sr)]
        times = [(0.0, waveform.size / sr)]
    nominated = landmarks.nominate(waveform, sr, PEAK_NOMINEES)
    rows = match_catalogue(
        vectors, top_k=AUDIO_CHECK_TOP_K, always_keep=AUDIO_CHECK_TOP_K, include=nominated
    )
    rows, found = check_against_audio(rows, waveform, sr, times, nominated)
    if not found or not found.placed:
        return None
    return {
        "id": str(rows[0]["track_id"]),
        "filename": str(rows[0]["filename"]),
        "fit": found.score,
        "placed": True,
        "start": found.start,
        "rate": found.rate,
        "semitones": found.semitones,
    }


def _carry_on(before: tuple[float, dict], begin: float, piece: np.ndarray, sr: int) -> dict | None:
    """The answer for a window that continues the one before, if it still fits well."""
    earlier, answer = before
    start = answer["start"] + (begin - earlier) * answer["rate"]
    found = follow(answer["id"], piece, sr, start, answer["rate"], answer["semitones"])
    if not found or found.score < found.confident_fit:
        return None
    return {**answer, "fit": found.score, "placed": True, "start": found.start, "rate": found.rate}


def scan(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
    identify: Callable[..., dict | None] = identify,
) -> Iterator[tuple[float, float, dict | None]]:
    """Identify the clip window by window. ``identify`` searches the catalogue; it is
    only needed where the track of the window before can't be followed."""
    playing = None
    for begin, end in windows(waveform.size / sr):
        piece = waveform[int(begin * sr) : int(end * sr)]
        answer = _carry_on(playing, begin, piece, sr) if playing else None
        if answer is None:
            answer = identify(piece, sr)
        playing = (begin, answer) if answer and answer["fit"] >= CONFIDENT_FIT else None
        yield begin, end, answer


def _change_over(old: dict, new: dict, lo: float, hi: float, waveform: np.ndarray, sr: int) -> float:
    """When, between ``lo`` and ``hi``, the audio stops following ``old`` and starts to
    follow ``new``. The middle if their audio can't be compared."""
    first = max(0.0, lo - _CONTEXT_SECONDS)
    piece = waveform[int(first * sr) : int((hi + _CONTEXT_SECONDS) * sr)]
    fits = []
    for section, (begin, start, rate, semitones) in ((old, old["last"]), (new, new["first"])):
        at = start + (first - begin) * rate
        fits.append(fit_over_time(section["reference_id"], piece, sr, at, rate, semitones))
    if fits[0] is None or fits[1] is None:
        return (lo + hi) / 2
    frame = (len(piece) / sr) / max(len(fits[0]) - 1, 1)
    times = first + np.arange(len(fits[0])) * frame
    inside = (times >= lo) & (times < hi)
    # Cut where the old track has gained the most over the new one.
    gained = np.concatenate([[0.0], np.cumsum(fits[0][inside] - fits[1][inside])])
    cut = int(gained.argmax())
    return float(min(lo + cut * frame, hi))


def trim(found: list[dict], waveform: np.ndarray, sr: int = SAMPLE_RATE) -> list[dict]:
    """Stop sections of different tracks from overlapping, by ending the earlier one and
    starting the later one where the audio changes over. A section that lies wholly
    inside another is left as it is."""
    out = [dict(s) for s in sorted(found, key=lambda s: s["query_begin"])]
    for i, old in enumerate(out):
        for new in out[i + 1 :]:
            if (
                new["reference_id"] == old["reference_id"]
                or new["query_begin"] >= old["query_end"]
                or new["query_end"] <= old["query_end"]
            ):
                continue
            lo = max(new["query_begin"], old["query_begin"] + 1.0)
            hi = old["query_end"]
            if lo >= hi:
                continue
            cut = _change_over(old, new, lo, hi, waveform, sr)
            old["reference_end"] = max(
                old["reference_begin"], old["reference_end"] - (old["query_end"] - cut) * old["rate"]
            )
            old["query_end"] = cut
            new["reference_begin"] += (cut - new["query_begin"]) * new["rate"]
            new["reference_end"] = max(new["reference_end"], new["reference_begin"])
            new["query_begin"] = cut
    return out


def sections(
    answers: list[tuple[float, float, dict | None]], waveform: np.ndarray, sr: int = SAMPLE_RATE
) -> list[dict]:
    """What ``scan`` heard, as the app lists it."""
    return trim(merge_overlaps(join(answers)), waveform, sr)


def join(answers: Iterable[tuple[float, float, dict | None]], least_fit: float = PLACED_FIT) -> list[dict]:
    """Turn ``(begin, end, answer)`` windows into sections, joining those that continue
    each other. Below "high", a standout counts too, as it does for a single clip."""
    sections: list[dict] = []
    for begin, end, answer in answers:
        if not answer:
            continue
        standout = least_fit < CONFIDENT_FIT and answer.get("placed", False)
        if answer["fit"] < least_fit and not standout:
            continue
        new = {
            "reference_id": answer["id"],
            "query_begin": begin,
            "query_end": end,
            "reference_begin": answer["start"],
            "reference_end": answer["start"] + (end - begin) * answer["rate"],
            "rate": answer["rate"],
            "semitones": answer["semitones"],
            "fit": answer["fit"],
        }
        # Where the first and last windows placed the audio, for ``trim``.
        new["first"] = new["last"] = (begin, answer["start"], answer["rate"], answer["semitones"])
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
                old["fit"] = max(old["fit"], new["fit"])
                old["last"] = new["last"]
                break
        else:
            sections.append(new)
    return sections


def merge_overlaps(sections: list[dict]) -> list[dict]:
    """One entry per stretch a track is heard. Looping or repetitive audio can place two
    overlapping windows at different spots in the same track; the first spot is kept."""
    merged: list[dict] = []
    latest: dict[str, dict] = {}
    for section in sorted(sections, key=lambda s: s["query_begin"]):
        old = latest.get(section["reference_id"])
        if old and section["query_begin"] <= old["query_end"]:
            if section["query_end"] > old["query_end"]:
                old["query_end"] = section["query_end"]
                old["last"] = section["last"]
                old["reference_end"] = max(old["reference_end"], section["reference_end"])
            old["fit"] = max(old["fit"], section["fit"])
        else:
            latest[section["reference_id"]] = new = dict(section)
            merged.append(new)
    return merged
