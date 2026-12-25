"""
Find every song in a clip that holds several, such as a DJ mix.

Short windows along the clip are identified one at a time. Neighbouring windows that
name the same track and continue the same place in it are joined into a section.
"""

from __future__ import annotations

from typing import Iterable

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
from .alignment import check_against_audio
from .embedding import extract_embedding
from .ranking import match_catalogue
from .segmentation import segment_audio

WINDOW_SECONDS = 6.0
WINDOW_HOP_SECONDS = 2.0
JOIN_TOLERANCE_SECONDS = 1.5  # neighbouring windows must agree on the place this closely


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
                old["reference_end"] = max(old["reference_end"], section["reference_end"])
            old["fit"] = max(old["fit"], section["fit"])
        else:
            latest[section["reference_id"]] = new = dict(section)
            merged.append(new)
    return merged
