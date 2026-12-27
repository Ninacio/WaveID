"""
Which of two songs that play at once gives the beat, and whose singing is heard.

``mix`` finds both songs and where each is in its track. Here short windows of the clip are
set against both originals, side by side. The bass range tells whose beat it is: a DJ keeps
one song's bass and drums and turns the other's down. For the singing, each original is taken
apart into what a voice is like (in the middle of the stereo image, and held rather than
struck), its hits, and the rest, to see whose voice-like part the clip follows.

Most mixes are less clear than that. Then the answer is None: a wrong one is worse.
"""

from __future__ import annotations

import io
import logging
from functools import lru_cache

import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import istft, stft

from .audio_io import excerpt_wav
from .catalogue import reference_audio_path

logger = logging.getLogger(__name__)

WINDOW_SECONDS = 10.0
TOGETHER_SECONDS = 12.0  # songs that cross for less are only changing over
_STEP = 6.0  # seconds between them, or a multiple in a long overlap
_MOST_WINDOWS = 5
_LEAST_WINDOWS = 2  # one alone can be a break, or chance
_FRAME = 2048
_HOP = 512
_LEAST_COVERED = 6.0  # seconds of a window over which a song must keep its speed
_SILENT = 0.0005  # what an MP3 leaves of silence stays below this
_SLACK = 5  # frames either way that a song may be from where it was placed
_CENTRES = 60 * 2 ** (np.arange(80) / 12)  # semitone bands, 60 Hz to 5.8 kHz
_BASS = (_CENTRES >= 60) & (_CENTRES < 170)
_VOICE = (_CENTRES >= 250) & (_CENTRES < 4000)
# How closely the clip follows a song, next to the other: 1 if it alone explains the clip.
_BEAT_THERE = 0.6
_BEAT_GONE = 0.15
_VOICE_THERE = 0.15
_VOICE_LEAD = 3.0  # times as closely as the other song's
# The share of a song's middle range that wavers as a voice does. Instrumental songs of the
# catalogue reach 0.05, and nine in ten classical recordings of GTZAN 0.07.
_SINGING = 0.1


def _bank(sr: int) -> np.ndarray:
    freqs = np.arange(_FRAME // 2 + 1) * sr / _FRAME
    width = np.maximum(_CENTRES * (2 ** (1 / 12) - 1), 1.2 * sr / _FRAME)
    return np.maximum(0, 1 - np.abs(freqs[None] - _CENTRES[:, None]) / width[:, None])


def _bands(waveform: np.ndarray, sr: int) -> np.ndarray:
    spectrum = stft(waveform, sr, nperseg=_FRAME, noverlap=_FRAME - _HOP)[2]
    return _bank(sr) @ np.abs(spectrum) ** 2


def _steady(level: np.ndarray, along: int, across: int) -> np.ndarray:
    """How far each spot belongs to a held note rather than a hit, 0 to 1."""
    held = median_filter(level, (1, along)) ** 2
    struck = median_filter(level, (across, 1)) ** 2
    return held / (held + struck + 1e-15)


def _take_apart(stereo: np.ndarray, sr: int) -> list[np.ndarray]:
    """The voice-like part of a song, its hits, the rest, and the whole."""
    left, right = stereo
    middle, sides = _bands((left + right) / 2, sr), _bands((left - right) / 2, sr)
    whole = middle + sides
    held = _steady(np.sqrt(whole), 13, 13)
    central = np.clip((middle - sides) / (whole + 1e-15), 0, 1) ** 2
    return [whole * central * held, whole * (1 - held), whole * (1 - central) * held, whole]


def singing(waveform: np.ndarray, sr: int) -> float:
    """The share of the middle range that is neither held perfectly still nor struck: a
    voice wavers, so a long look takes it for a hit and a short one for a note."""

    def inside(frame: int, sound: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        freqs, _, spectrum = stft(sound, sr, nperseg=frame, noverlap=frame * 3 // 4)
        return spectrum, (freqs > 250) & (freqs < 4000)

    spectrum, middle = inside(4096, waveform)
    part = spectrum[middle]
    spectrum[:] = 0
    spectrum[middle] = part * (1 - _steady(np.abs(part), 9, 21))
    moving = istft(spectrum, sr, nperseg=4096, noverlap=3072)[1][: waveform.size]
    short, middle = inside(512, moving)
    level = np.abs(short[middle])
    voice = ((level * _steady(level, 17, 9)) ** 2).sum()
    everything, middle = inside(512, waveform)
    return float(voice / ((np.abs(everything[middle]) ** 2).sum() + 1e-12))


def _follow(bands: np.ndarray, rate: float, semitones: int, frames: int, late: float) -> np.ndarray:
    """Bands of a song on the clip's clock and at its pitch."""
    at = np.arange(frames) * rate + late
    low = np.clip(at.astype(int), 0, bands.shape[1] - 2)
    part = np.clip(at - low, 0, 1)
    moved = bands[:, low] * (1 - part) + bands[:, low + 1] * part
    moved[:, (at < 0) | (at > bands.shape[1] - 1)] = 0
    return np.roll(moved, semitones, axis=0) if semitones else moved


def _pattern(bands: np.ndarray) -> np.ndarray:
    """What changes along each band, however loud the band is."""
    level = np.log(bands + 1e-3 * bands.mean() + 1e-15)
    return level - level.mean(axis=1, keepdims=True)


def _shares(clip: np.ndarray, parts: list[np.ndarray], bands: np.ndarray) -> np.ndarray:
    """How far the clip follows each part while the others are accounted for."""

    def flat(values: np.ndarray) -> np.ndarray:
        pattern = _pattern(values[bands]).ravel()
        return pattern / (pattern.std() + 1e-9)

    return np.linalg.lstsq(np.stack([flat(p) for p in parts], 1), flat(clip), rcond=None)[0]


def compare(
    clip: np.ndarray, songs: list[tuple[np.ndarray, float, int]], sr: int
) -> tuple[list[float], list[float], list[float]]:
    """For a clip and two ``(stereo sound from where it is in the track, rate, semitones)``:
    how far it follows the bass of each and the voice of each, and how much each sings."""
    heard = _bands(clip, sr)
    frames = heard.shape[1]
    wanted = _pattern(heard)
    wanted -= wanted.mean(axis=0)
    placed = []
    for stereo, rate, semitones in songs:
        parts = _take_apart(stereo, sr)

        def closeness(late: float) -> float:
            pattern = _pattern(_follow(parts[-1], rate, semitones, frames, late))
            return float(((pattern - pattern.mean(axis=0)) * wanted).sum())

        late = max(np.arange(-_SLACK, _SLACK + 0.1, 0.5), key=closeness)
        placed.append([_follow(part, rate, semitones, frames, late) for part in parts])
    bass = _shares(heard, [parts[-1] for parts in placed], _BASS)
    voice = _shares(heard, [part for parts in placed for part in parts[:-1]], _VOICE)
    sung = [singing(stereo.mean(axis=0), sr) for stereo, _, _ in songs]
    return bass.tolist(), voice[::3].tolist(), sung


@lru_cache(maxsize=24)
def _original(track_id: str, start: float, seconds: float, sr: int) -> np.ndarray | None:
    path = reference_audio_path(track_id)
    if path is None:
        return None
    sound, own = sf.read(io.BytesIO(excerpt_wav(path, start, seconds)), dtype="float32", always_2d=True)
    if len(sound) < (seconds - 1) * own:
        return None
    left, right = sound[:, 0], sound[:, min(1, sound.shape[1] - 1)]
    # Some files hold sound on one side only: that is a song in mono, not one without a middle.
    if not np.any(np.abs(left) > _SILENT) or not np.any(np.abs(right) > _SILENT):
        left = right = left + right
    return librosa.resample(np.stack([left, right]), orig_sr=own, target_sr=sr)


def _place(section: dict, begin: float) -> tuple[float, float] | None:
    """Where in its track a section is at a time of the clip, and how fast it runs there."""
    covered, best = _LEAST_COVERED, None
    for part in section["parts"]:
        shared = min(begin + WINDOW_SECONDS, part["query_end"]) - max(begin, part["query_begin"])
        start = part["reference_begin"] + (begin - part["query_begin"]) * part["rate"]
        if shared >= covered and start >= 0:
            covered, best = shared, (start, part["rate"])
    return best


def _windows(first: float, last: float) -> list[float]:
    """Where to measure, spread over an overlap. As it grows, fewer of the same places are
    taken, so that what was measured before can be used again."""
    step = _STEP
    while True:
        places = np.arange(np.ceil(first / step) * step, last - WINDOW_SECONDS + 0.01, step)
        if len(places) <= _MOST_WINDOWS:
            return places.tolist()
        step *= 2


class Layers:
    """What each pair of songs in one clip does while both play."""

    def __init__(self, waveform: np.ndarray, sr: int) -> None:
        self.waveform, self.sr = waveform, sr
        self._measured: dict[tuple, tuple | None] = {}

    def _measure(self, pair: tuple[dict, dict], begin: float) -> tuple | None:
        key = pair[0]["reference_id"], pair[1]["reference_id"], begin
        if key in self._measured:
            return self._measured[key]
        songs = []
        for section in pair:
            place = _place(section, begin)
            if place is None:
                return None  # not measured: the section may still grow
            start, rate = place
            sound = _original(
                section["reference_id"], round(start, 3), WINDOW_SECONDS * rate + 0.5, self.sr
            )
            if sound is None:
                return None
            songs.append((sound, rate, section["semitones"]))
        clip = self.waveform[int(begin * self.sr) : int((begin + WINDOW_SECONDS) * self.sr)]
        self._measured[key] = found = compare(clip, songs, self.sr)
        return found

    def of(self, sections: list[dict]) -> list[dict]:
        """Every two songs that play at once, when, and by which the beat and the singing
        are, or None. ``sections`` are from ``mix``, each with its ``steady_parts`` as
        ``parts``."""
        out = []
        sure = [s for s in sections if s["confidence"] != "low"]
        for i, one in enumerate(sure):
            for other in sure[i + 1 :]:
                begin = max(one["query_begin"], other["query_begin"])
                end = min(one["query_end"], other["query_end"])
                if one["reference_id"] == other["reference_id"] or end - begin < TOGETHER_SECONDS:
                    continue
                pair = one, other
                try:
                    windows = [self._measure(pair, at) for at in _windows(begin, end)]
                except Exception:  # both songs were still found
                    logger.exception("Could not tell the beat from the singing")
                    windows = []
                beat, voice = judge([w for w in windows if w])
                ids = one["reference_id"], other["reference_id"]
                out.append(
                    {
                        "tracks": list(ids),
                        "query_begin": begin,
                        "query_end": end,
                        "beat": None if beat is None else ids[beat],
                        "voice": None if voice is None else ids[voice],
                    }
                )
        return out


def judge(windows: list[tuple[list[float], list[float], list[float]]]) -> tuple[int | None, int | None]:
    """Which of the two songs, 0 or 1, the beat and the singing are from. The singing is
    only told where the beat is the other's: that is when it is worth knowing."""
    if len(windows) < _LEAST_WINDOWS:
        return None, None
    bass, voice, sung = (np.median([w[k] for w in windows], axis=0) for k in range(3))
    for beat, over in ((0, 1), (1, 0)):
        if bass[beat] >= _BEAT_THERE and bass[over] <= _BEAT_GONE:
            alone = voice[over] >= max(_VOICE_THERE, _VOICE_LEAD * voice[beat])
            return beat, over if alone and sung[over] >= _SINGING else None
    return None, None
