"""
Find every song in a clip that holds several, such as a DJ mix.

Short windows along the clip are identified one at a time. Neighbouring windows that
name the same track and continue the same place in it are joined into a section.
While a window still fits where the one before left off, the search is skipped. Where
sections of different songs overlap, the cut is made where the audio changes over.

A song with another playing over it may never fit well enough in any one window. Such
weak fits count when window after window puts it at the next spot, at the same speed
and pitch; those sections are marked ``weak`` and may overlap others. How sure they are
depends on how well the voice fits, and for how long: a remix can put another beat
under a song, and songs with the same beat fit each other by all but the voice. Without
the voice, a weak section can only extend a surer one of the same track.

Such a song can drop out of hearing for a while, or be heard at another spot that sounds
the same. Two sections that lie on one line through the track are joined if the voice is
there all the way between them.

A DJ may also loop a phrase of one song under another, and many songs repeat a phrase by
themselves. Window after window is then found a whole number of phrases away from where the
one before would have it. ``repeats`` looks for that around every section, and never names a
track that has none: over a clip that loops, songs that aren't there seem to repeat as well.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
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
from .alignment import check_against_audio, find_voice, fit_over_time, follow, voice_fit
from .catalogue import list_tracks
from .confidence import ConfidenceLabel
from .embedding import extract_embedding
from .ranking import match_catalogue
from .segmentation import segment_audio

WINDOW_SECONDS = 6.0
WINDOW_HOP_SECONDS = 2.0
JOIN_TOLERANCE_SECONDS = 1.5  # neighbouring windows must agree on the place this closely
_CONTEXT_SECONDS = 1.0  # audio either side of an overlap that is read with it
WEAK_FIT = 0.22  # the least a window may fit and still count towards a weak section
WEAK_WINDOWS = 4  # how many must line up
WEAK_SECONDS = 16.0  # and how much of the clip they must cover: shorter runs happen by chance
# How well the voice must fit along a weak section for "medium" and "high" (the median of
# its windows), and how long "high" must last. Below "medium" it is not listed: songs that
# aren't there reach 0.26.
PROBABLE_VOICE = 0.28
CONFIDENT_VOICE = 0.35
CONFIDENT_SECONDS = 24.0
ABSENT_VOICE = 0.2  # two windows in a row below this, and the track has stopped
_AHEAD = 3  # windows searched at once while no track is followed
_LISTEN_EVERY = 2  # windows between searches for a second song under a strong one
_WEAK_GAP_SECONDS = 6.0  # between the starts of neighbours in a line
_WEAK_DRIFT_SECONDS = 0.6  # from where the neighbour before says the track should be
_WEAK_RATE_STEP = 0.03
_STEADY_SECONDS = 0.08  # how far a window may be from where the tempo so far would have it
REPEAT_VOICE = 0.22  # the least the voice may fit for a window to count towards a repeat
PHRASE_SECONDS = 2.0, 16.0  # how long a repeated phrase may be
_PHRASE_SLACK = 0.12  # seconds a window may be from a whole number of phrases
_REPEAT_GAP_SECONDS = 10.0  # between windows that count, as the louder song can cover it
REPEAT_WINDOWS = 8  # how many windows must count
_REPEAT_FAINT = 0.6  # of the usual fit: less than this can't be where a section begins or ends
_searchers = ThreadPoolExecutor(_AHEAD, "mix")
_lookup_lock = threading.Lock()


def windows(total: float) -> list[tuple[float, float]]:
    """Where to listen: overlapping windows that together cover the whole clip."""
    last = max(0.0, total - WINDOW_SECONDS)
    starts = [*np.arange(0, last, WINDOW_HOP_SECONDS), last]
    return [(float(begin), float(min(begin + WINDOW_SECONDS, total))) for begin in starts]


def identify(
    waveform: np.ndarray, sr: int = SAMPLE_RATE, heard: list | None = None
) -> dict | None:
    """The catalogue track one window comes from and where, or None. Give ``heard`` a
    list to have every compared track that fits at all added to it."""
    segments = segment_audio(waveform, sr, SEGMENT_SECONDS, HOP_SECONDS)
    if segments:
        vectors = [extract_embedding(s.samples, sr) for s in segments]
        times = [(s.start_time, s.end_time) for s in segments]
    else:
        vectors = [extract_embedding(waveform, sr)]
        times = [(0.0, waveform.size / sr)]
    with _lookup_lock:  # these load and index the catalogue when first needed
        nominated = landmarks.nominate(waveform, sr, PEAK_NOMINEES)
        rows = match_catalogue(
            vectors, top_k=AUDIO_CHECK_TOP_K, always_keep=AUDIO_CHECK_TOP_K, include=nominated
        )
    compared: list | None = None if heard is None else []
    rows, found = check_against_audio(rows, waveform, sr, times, nominated, compared)
    if compared:
        names = {str(t["track_id"]): str(t["filename"]) for t in list_tracks()}
        heard.extend(
            {
                "id": track_id,
                "filename": names[track_id],
                "fit": one.score,
                "start": one.start,
                "rate": one.rate,
                "semitones": one.semitones,
            }
            for track_id, one in compared
            if one.score >= WEAK_FIT and track_id in names
        )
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


def _still_heard(
    faint: dict[str, tuple[float, dict]],
    heard: list[dict],
    answer: dict | None,
    begin: float,
    piece: np.ndarray,
    sr: int,
) -> list[dict]:
    """Tracks heard shortly before that weren't found this time, if they still fit where
    they should be by now."""
    placed = {one["id"]: one for one in heard}
    out = []
    for track_id, (earlier, last) in list(faint.items()):
        if begin - earlier > _WEAK_GAP_SECONDS:
            del faint[track_id]
            continue
        if track_id in placed or (answer and answer["id"] == track_id):
            continue
        start = last["start"] + (begin - earlier) * last["rate"]
        found = follow(track_id, piece, sr, start, last["rate"], last["semitones"])
        if found and found.score >= WEAK_FIT:
            out.append({**last, "fit": found.score, "start": found.start, "rate": found.rate})
    return out


def scan(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
    identify: Callable[..., dict | None] = identify,
    hits: list | None = None,
) -> Iterator[tuple[float, float, dict | None]]:
    """Identify the clip window by window. ``identify`` searches the catalogue; it is
    only needed where the track of the window before can't be followed. Give ``hits``
    a list to collect what ``weak_sections`` needs: the search is then also made now and
    then while a track is followed, as another may be playing under it."""
    playing = None
    since = 0  # windows since the last search
    faint: dict[str, tuple[float, dict]] = {}  # where each track was last heard
    places = windows(waveform.size / sr)
    ready: dict[float, tuple[dict | None, list]] = {}  # searches made ahead

    def search(place: tuple[float, float]) -> tuple[dict | None, list]:
        heard: list = []
        return identify(waveform[int(place[0] * sr) : int(place[1] * sr)], sr, heard), heard

    for i, (begin, end) in enumerate(places):
        piece = waveform[int(begin * sr) : int(end * sr)]
        answer = _carry_on(playing, begin, piece, sr) if playing else None
        since += 1
        if hits is None:
            answer = answer or identify(piece, sr)
        else:
            heard: list = []
            if answer is None or since >= _LISTEN_EVERY:
                if begin not in ready:
                    # With a track to follow, the next window may need no search.
                    ahead = places[i : i + (1 if answer else _AHEAD)]
                    ready = dict(zip((b for b, _ in ahead), _searchers.map(search, ahead)))
                searched, heard = ready.pop(begin)
                answer = answer or searched
                since = 0
            heard += _still_heard(faint, heard, answer, begin, piece, sr)
            faint.update((one["id"], (begin, one)) for one in heard)
            for one in heard:
                place = one["start"], one["rate"], one["semitones"]
                hits.append((begin, end, {**one, "voice": voice_fit(one["id"], piece, sr, *place)}))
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


_SURENESS: list[ConfidenceLabel] = ["low", "medium", "high"]


def _surest(*labels: ConfidenceLabel) -> ConfidenceLabel:
    return max(labels, key=_SURENESS.index)


def _weak_confidence(voice: float, seconds: float) -> ConfidenceLabel:
    if voice >= CONFIDENT_VOICE and seconds >= CONFIDENT_SECONDS:
        return "high"
    return "medium" if voice >= PROBABLE_VOICE else "low"


def weak_sections(hits: list[tuple[float, float, dict]]) -> list[dict]:
    """Sections made of weak fits that line up, from ``(begin, end, hit)`` windows."""
    lines: list[list[tuple[float, float, dict]]] = []
    for begin, end, hit in sorted(hits, key=lambda h: h[0]):
        for line in lines:
            earlier, _, last = line[-1]
            if (
                last["id"] == hit["id"]
                and 0 < begin - earlier <= _WEAK_GAP_SECONDS
                and last["semitones"] == hit["semitones"]
                and abs(last["rate"] - hit["rate"]) <= _WEAK_RATE_STEP
                and abs(last["start"] + (begin - earlier) * last["rate"] - hit["start"])
                <= _WEAK_DRIFT_SECONDS
            ):
                line.append((begin, end, hit))
                break
        else:
            lines.append([(begin, end, hit)])
    found = []
    for line in lines:
        if len(line) < WEAK_WINDOWS or line[-1][1] - line[0][0] < WEAK_SECONDS:
            continue
        (begin, _, first), (last_begin, end, last) = line[0], line[-1]
        voice = float(np.median([hit["voice"] for _, _, hit in line]))
        found.append(
            {
                "reference_id": first["id"],
                "filename": first["filename"],
                "query_begin": begin,
                "query_end": end,
                "reference_begin": first["start"],
                "reference_end": last["start"] + (end - last_begin) * last["rate"],
                "rate": first["rate"],
                "semitones": first["semitones"],
                "fit": max(h["fit"] for _, _, h in line),
                "weak": True,
                "confidence": _weak_confidence(voice, end - begin),
                "voices": [hit["voice"] for _, _, hit in line],
            }
        )
    return found


def add_weak(found: list[dict], hits: list[tuple[float, float, dict]]) -> list[dict]:
    """``found`` with the weak sections of ``hits``. One that overlaps a section of its
    own track becomes part of it; any other needs the voice to fit."""
    out = [
        {**s, "weak": False, "confidence": "high" if s["fit"] >= CONFIDENT_FIT else "medium"}
        for s in found
    ]
    return _combine(out, weak_sections(hits))


def _combine(found: list[dict], more: list[dict]) -> list[dict]:
    """``found`` with the sections of ``more``, each track listed once at a time."""
    out = [dict(s) for s in found]
    for new in more:
        for old in out:
            if (
                old["reference_id"] == new["reference_id"]
                and new["query_begin"] <= old["query_end"]
                and old["query_begin"] <= new["query_end"]
            ):
                # Less than a window more is only the edge that ``trim`` cut off.
                if new["query_begin"] < old["query_begin"] - WINDOW_SECONDS:
                    old["query_begin"] = new["query_begin"]
                    old["reference_begin"] = new["reference_begin"]
                if new["query_end"] > old["query_end"] + WINDOW_SECONDS:
                    old["query_end"] = new["query_end"]
                    old["reference_end"] = new["reference_end"]
                old["fit"] = max(old["fit"], new["fit"])
                old["confidence"] = _surest(old["confidence"], new["confidence"])
                break
        else:
            out.append(new)
    # A track that is looped or jumps can be in two sections at once: list it once.
    merged: list[dict] = []
    for section in sorted(out, key=lambda s: s["query_begin"]):
        for old in merged:
            if old["reference_id"] == section["reference_id"] and section["query_begin"] <= old["query_end"]:
                if section["query_end"] > old["query_end"]:
                    old["query_end"] = section["query_end"]
                    old["reference_end"] = max(old["reference_end"], section["reference_end"])
                old["fit"] = max(old["fit"], section["fit"])
                old["weak"] = old["weak"] and section["weak"]
                old["confidence"] = _surest(old["confidence"], section["confidence"])
                break
        else:
            merged.append(section)
    return [s for s in merged if s["confidence"] != "low"]


def _voices_between(old: dict, new: dict, waveform: np.ndarray, sr: int) -> list[float] | None:
    """How well the voice fits, window by window, from where ``old`` ends to where ``new``
    starts, if both are the same playing of a track. None if they aren't."""
    span = new["query_begin"] - old["query_begin"]
    if span <= 0 or old["semitones"] != new["semitones"]:
        return None
    rate = (new["reference_begin"] - old["reference_begin"]) / span
    if max(abs(rate - old["rate"]), abs(rate - new["rate"])) > _WEAK_RATE_STEP:
        return None
    voices: list[float] = []
    # From the first window that reaches into the gap to the last one that does.
    first = max(old["query_begin"], old["query_end"] - WINDOW_SECONDS + WINDOW_HOP_SECONDS)
    for begin in np.arange(first, new["query_begin"], WINDOW_HOP_SECONDS):
        piece = waveform[int(begin * sr) : int((begin + WINDOW_SECONDS) * sr)]
        start = old["reference_begin"] + (begin - old["query_begin"]) * rate
        place = start, rate, old["semitones"]
        found = follow(old["reference_id"], piece, sr, *place)
        if found:
            place = found.start, found.rate, found.semitones
        voices.append(voice_fit(old["reference_id"], piece, sr, *place))
        if max(voices[-2:]) < ABSENT_VOICE and len(voices) > 1:
            return None
    return voices if voices and np.median(voices) >= PROBABLE_VOICE else None


def bridge(found: list[dict], waveform: np.ndarray, sr: int = SAMPLE_RATE) -> list[dict]:
    """``found`` with the sections joined between which their track never stopped."""
    out: list[dict] = []
    latest: dict[str, dict] = {}
    for section in sorted(found, key=lambda s: s["query_begin"]):
        old = latest.get(section["reference_id"])
        between = _voices_between(old, section, waveform, sr) if old else None
        if old is None or between is None:
            latest[section["reference_id"]] = new = dict(section)
            out.append(new)
            continue
        old["query_end"] = max(old["query_end"], section["query_end"])
        old["reference_end"] = max(old["reference_end"], section["reference_end"])
        old["fit"] = max(old["fit"], section["fit"])
        old["weak"] = old["weak"] and section["weak"]
        old["voices"] = [*old.get("voices", []), *between, *section.get("voices", [])]
        old["confidence"] = _surest(
            old["confidence"],
            section["confidence"],
            _weak_confidence(
                float(np.median(old["voices"])), old["query_end"] - old["query_begin"]
            ),
        )
    return out


def _phrase_chain(
    windows: list[tuple[float, float, float]], rate: float
) -> tuple[list[tuple[float, float, float]], float]:
    """The longest run of ``(begin, place, voice)`` windows in which each is a whole number
    of phrases away from where the one before would have it, and how long the phrase is."""

    def off(i: int, j: int) -> float:
        return windows[i][1] + (windows[j][0] - windows[i][0]) * rate - windows[j][1]

    def near(i: int) -> range:  # the windows before this one that it may follow
        first = i
        while first and windows[i][0] - windows[first - 1][0] <= _REPEAT_GAP_SECONDS:
            first -= 1
        return range(first, i)

    shortest, longest = PHRASE_SECONDS
    jumps = {round(abs(off(i, i + 1)), 2) for i in range(len(windows) - 1)}
    phrases = {jump / n for jump in jumps for n in range(1, 11) if shortest <= jump / n <= longest}
    best: tuple[list[int], float] = [], 0.0
    for phrase in sorted(phrases, reverse=True):  # the longest that explains as much
        runs: list[list[int]] = []
        for i in range(len(windows)):
            run: list[int] = []
            for j in near(i):
                away = off(j, i)
                if abs(away - round(away / phrase) * phrase) <= _PHRASE_SLACK and len(runs[j]) > len(run):
                    run = runs[j]
            runs.append([*run, i])
        run = max(runs, key=len)
        if len(run) > len(best[0]):
            best = run, phrase
    return [windows[i] for i in best[0]], best[1]


def _around(
    track_id: str,
    first: float,
    last: float,
    rate: float,
    semitones: int,
    waveform: np.ndarray,
    sr: int,
    known: dict,
) -> list[tuple[float, float, float]]:
    """``(begin, place, voice)`` of the windows in which a track is heard, from ``first`` to
    ``last`` and on from there both ways until it is gone."""
    total = waveform.size / sr
    out = []

    def listen(begin: float) -> bool:
        key = track_id, rate, semitones, begin
        if key not in known:
            piece = waveform[int(begin * sr) : int((begin + WINDOW_SECONDS) * sr)]
            known[key] = find_voice(track_id, piece, sr, rate, semitones)
        there = known[key]
        if there and there[1] >= REPEAT_VOICE:
            out.append((begin, *there))
            return True
        return False

    # At the same places for every seed, so that what is known can be used again.
    first, last = (round(at / WINDOW_HOP_SECONDS) * WINDOW_HOP_SECONDS for at in (first, last))
    last = max(first, min(last, (total - WINDOW_SECONDS) // WINDOW_HOP_SECONDS * WINDOW_HOP_SECONDS))
    for begin in np.arange(first, last + 0.01, WINDOW_HOP_SECONDS):
        listen(float(begin))
    for edge, step in ((first, -WINDOW_HOP_SECONDS), (last, WINDOW_HOP_SECONDS)):
        begin = heard = edge
        while abs(begin + step - heard) <= _REPEAT_GAP_SECONDS:
            begin += step
            if begin < 0 or begin + WINDOW_SECONDS > total:
                break
            if listen(begin):
                heard = begin
    return sorted(out)


def repeats(
    found: list[dict],
    hits: list[tuple[float, float, dict]],
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
    known: dict | None = None,
) -> tuple[list[dict], list[tuple[float, float, dict]]]:
    """Where the tracks of ``found`` repeat a phrase around the place they were found, as
    sections, and the windows of these as further hits. Give the same ``known`` as a scan
    goes on, and no window is compared twice."""
    known = {} if known is None else known
    names = {hit["id"]: hit["filename"] for _, _, hit in hits}
    out: list[dict] = []
    more: list[tuple[float, float, dict]] = []
    for section in found:
        track_id, rate, semitones = (section[k] for k in ("reference_id", "rate", "semitones"))
        first, last = section["query_begin"], section["query_end"] - WINDOW_SECONDS
        if any(
            s["reference_id"] == track_id
            and s["query_begin"] <= first
            and last + WINDOW_SECONDS <= s["query_end"]
            for s in out
        ):
            continue
        heard = _around(track_id, first, last, rate, semitones, waveform, sr, known)
        chain, phrase = _phrase_chain(heard, rate)
        # Chance fits near a clear voice are faint next to it: don't let them stretch the ends.
        clear = _REPEAT_FAINT * float(np.median([voice for _, _, voice in chain] or [0]))
        while chain and chain[0][2] < clear:
            chain = chain[1:]
        while chain and chain[-1][2] < clear:
            chain = chain[:-1]
        if len(chain) < REPEAT_WINDOWS or not phrase:
            continue
        begin, end = chain[0][0], chain[-1][0] + WINDOW_SECONDS
        if begin > section["query_end"] or end < section["query_begin"]:
            continue
        # Straight on all the way is for ``weak_sections`` to judge.
        jumps = sum(
            abs(a[1] + (b[0] - a[0]) * rate - b[1]) > phrase / 2 for a, b in zip(chain, chain[1:])
        )
        voices = [voice for _, _, voice in chain]
        confidence = _weak_confidence(float(np.median(voices)), end - begin)
        if end - begin < WEAK_SECONDS or jumps < 2 or confidence == "low":
            continue
        out.append(
            {
                "reference_id": track_id,
                "filename": names.get(track_id, ""),
                "query_begin": begin,
                "query_end": end,
                "reference_begin": chain[0][1],
                "reference_end": chain[-1][1] + WINDOW_SECONDS * rate,
                "rate": rate,
                "semitones": semitones,
                "fit": max(voices),
                "weak": True,
                "confidence": confidence,
                "voices": voices,
            }
        )
        for at, place, voice in chain:
            hit = {"id": track_id, "filename": names.get(track_id, ""), "fit": voice, "start": place}
            more.append(
                (at, at + WINDOW_SECONDS, {**hit, "rate": rate, "semitones": semitones, "voice": voice})
            )
    return out, more


def with_repeats(
    found: list[dict],
    hits: list[tuple[float, float, dict]],
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
    known: dict | None = None,
) -> tuple[list[dict], list[tuple[float, float, dict]]]:
    """``found`` with the sections of ``repeats``, and ``hits`` with their windows."""
    repeated, more = repeats(found, hits, waveform, sr, known)
    # Where both have placed a window, what the scan heard comes last, and counts.
    return _combine(found, repeated), [*more, *hits]


def sections(
    answers: list[tuple[float, float, dict | None]],
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
    hits: list | None = None,
    known: dict | None = None,
) -> list[dict]:
    """What ``scan`` heard, as the app lists it. The windows of ``repeats`` are added to
    ``hits``; see there for ``known``."""
    found = add_weak(trim(merge_overlaps(join(answers)), waveform, sr), hits or [])
    if hits:
        found, hits[:] = with_repeats(found, hits, waveform, sr, known)
    return bridge(found, waveform, sr)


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


def steady_parts(section: dict, windows: dict[float, tuple[float, dict]]) -> list[dict]:
    """The stretches of a section over which its track runs at one speed. A DJ may bend the
    tempo all through a song, or loop part of it, so that the section as a whole says little
    about the place in the track at any one moment. ``windows`` is one track's, from
    ``windows_by_track``."""
    inside = [
        (begin, end, hit)
        for begin, (end, hit) in sorted(windows.items())
        if begin >= section["query_begin"] - WINDOW_HOP_SECONDS
        and end <= section["query_end"] + WINDOW_HOP_SECONDS
    ]
    parts: list[list[tuple[float, float, dict]]] = []
    slowest = fastest = 0.0  # speeds that every window of the part so far allows
    for begin, end, hit in inside:
        if parts:
            first_begin, _, first = parts[-1][0]
            span = begin - first_begin
            low = max(slowest, (hit["start"] - first["start"] - _STEADY_SECONDS) / span)
            high = min(fastest, (hit["start"] - first["start"] + _STEADY_SECONDS) / span)
            if begin - parts[-1][-1][0] <= 2 * WINDOW_HOP_SECONDS and low <= high:
                parts[-1].append((begin, end, hit))
                slowest, fastest = low, high
                continue
        parts.append([(begin, end, hit)])
        slowest, fastest = hit["rate"] - _WEAK_RATE_STEP, hit["rate"] + _WEAK_RATE_STEP
    out = []
    for part in parts:
        begins = np.array([begin for begin, _, _ in part])
        starts = np.array([hit["start"] for _, _, hit in part])
        rate = part[0][2]["rate"]
        if len(part) > 2:  # fewer say less than the speed each was found at
            rate = float(np.polyfit(begins, starts, 1)[0])
        begin = max(part[0][0], section["query_begin"])
        end = min(part[-1][1], section["query_end"])
        if end > begin:
            out.append(
                {
                    "query_begin": begin,
                    "query_end": end,
                    "reference_begin": float(np.mean(starts + (begin - begins) * rate)),
                    "rate": rate,
                    "fit": float(np.mean([hit["fit"] for _, _, hit in part])),
                }
            )
    return out


def windows_by_track(
    answers: list[tuple[float, float, dict | None]], hits: list[tuple[float, float, dict]]
) -> dict[str, dict[float, tuple[float, dict]]]:
    """Where each window that a track was heard in puts it, by when the window begins."""
    out: dict[str, dict[float, tuple[float, dict]]] = {}
    for begin, end, hit in [*hits, *answers]:
        if hit:
            out.setdefault(hit["id"], {})[begin] = (end, hit)
    return out


def with_parts(
    found: list[dict],
    answers: list[tuple[float, float, dict | None]],
    hits: list[tuple[float, float, dict]],
) -> list[dict]:
    """``found``, each section with its ``steady_parts`` as ``parts``."""
    heard = windows_by_track(answers, hits)
    return [{**s, "parts": steady_parts(s, heard.get(s["reference_id"], {}))} for s in found]
