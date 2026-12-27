"""Windows of a long clip are joined into one entry for each stretch a track is heard.

Run from waveid_platform with: python -m unittest
"""

from __future__ import annotations

import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from waveid_backend.services import alignment, mix

_SR = 16000


def _noise(seed: int, seconds: float = 30) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 0.1, int(seconds * _SR)).astype(np.float32)


def _answer(track: str, start: float, fit: float = 0.7) -> dict:
    return {"id": track, "start": start, "rate": 1.0, "semitones": 0, "fit": fit, "placed": True}


def _heard(answers: list) -> list[tuple[str, float, float]]:
    windows = [(2.0 * i, 2.0 * i + 6, answer) for i, answer in enumerate(answers)]
    return [
        (s["reference_id"], s["query_begin"], s["query_end"])
        for s in mix.merge_overlaps(mix.join(windows))
    ]


class MixTest(unittest.TestCase):
    def test_windows_that_continue_each_other_are_one_section(self) -> None:
        self.assertEqual(_heard([_answer("a", 10), _answer("a", 12), _answer("a", 14)]), [("a", 0.0, 10.0)])

    def test_a_new_track_starts_a_new_section(self) -> None:
        answers = [_answer("a", 10), _answer("a", 12), _answer("b", 40), None, _answer("b", 44)]
        self.assertEqual(_heard(answers), [("a", 0.0, 8.0), ("b", 4.0, 14.0)])

    def test_overlapping_spots_in_one_track_are_listed_once(self) -> None:
        self.assertEqual(_heard([_answer("a", 17), _answer("a", 17)]), [("a", 0.0, 8.0)])

    def test_windows_that_fit_nothing_are_left_out(self) -> None:
        self.assertEqual(_heard([None, None]), [])

    def test_sections_of_different_tracks_are_cut_where_the_audio_changes(self) -> None:
        # "a" plays from 3 s into it for 9 s, then "b" from 5 s into it.
        songs = {"a": _noise(1), "b": _noise(2)}
        heard = np.concatenate([songs["a"][3 * _SR : 12 * _SR], songs["b"][5 * _SR : 14 * _SR]])
        answers = [(0.0, 6.0, _answer("a", 3)), (6.0, 12.0, _answer("a", 9)), (8.0, 14.0, _answer("b", 4))]
        answers.append((12.0, 18.0, _answer("b", 8)))
        with _stored(songs):
            found = mix.sections(answers, heard, _SR)
        self.assertEqual([s["reference_id"] for s in found], ["a", "b"])
        self.assertAlmostEqual(found[0]["query_end"], 9.0, delta=0.2)
        self.assertEqual(found[1]["query_begin"], found[0]["query_end"])
        self.assertAlmostEqual(found[0]["reference_end"], 12.0, delta=0.2)
        self.assertAlmostEqual(found[1]["reference_begin"], 5.0, delta=0.2)

    def test_a_section_is_split_where_its_tempo_or_place_changes(self) -> None:
        # 16 s at one speed, 16 s at another, then a jump back in the track.
        starts = [10 + 2.1 * i for i in range(9)]
        starts += [starts[-1] + 1.96 * i for i in range(1, 9)]
        starts += [20.0 + 2 * i for i in range(4)]
        answers = [(2.0 * i, 2.0 * i + 6, _answer("a", start)) for i, start in enumerate(starts)]
        section = {"reference_id": "a", "query_begin": 0.0, "query_end": answers[-1][1]}
        parts = mix.steady_parts(section, mix.windows_by_track(answers, [])["a"])
        self.assertEqual(parts[0]["query_begin"], 0.0)
        self.assertAlmostEqual(parts[0]["rate"], 1.05, delta=0.01)
        self.assertAlmostEqual(parts[-1]["reference_begin"], 20.0, delta=0.01)
        for part in parts:
            for begin, _, answer in answers:
                if part["query_begin"] <= begin <= part["query_end"] - 6:
                    place = part["reference_begin"] + (begin - part["query_begin"]) * part["rate"]
                    self.assertAlmostEqual(place, answer["start"], delta=0.1)

    def test_a_track_that_carries_on_is_not_searched_for_again(self) -> None:
        songs = {"a": _noise(1), "b": _noise(2)}
        heard = np.concatenate([songs["a"][3 * _SR : 17 * _SR], songs["b"][: 10 * _SR]])
        searched = []

        def identify(piece: np.ndarray, sr: int) -> dict:
            searched.append(len(piece))
            return _answer("a", 3) if len(searched) == 1 else None

        with _stored(songs):
            answers = list(mix.scan(heard, _SR, identify))
        followed = [(begin, a) for begin, _, a in answers if a]
        # "a" plays until 14 s, so the window from 10 s is still mostly "a".
        self.assertEqual([begin for begin, _ in followed], [0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
        for begin, answer in followed[1:]:
            self.assertAlmostEqual(answer["start"], 3 + begin, delta=0.1)
        # Once "a" stops fitting, every window is searched.
        self.assertEqual(len(searched), 1 + len(answers) - len(followed))

    def test_following_holds_a_nearly_silent_window_to_a_higher_fit(self) -> None:
        song = _noise(1)
        with _stored({"a": song}):
            whole = alignment.follow("a", song[: 6 * _SR], _SR, 0.0, 1.0, 0)
            piece = np.zeros(6 * _SR, np.float32)
            piece[: _SR // 2] = song[: _SR // 2]
            brief = alignment.follow("a", piece, _SR, 0.0, 1.0, 0)
        self.assertEqual(whole.confident_fit, alignment.CONFIDENT_FIT)
        self.assertGreater(brief.confident_fit, alignment.CONFIDENT_FIT)


@contextmanager
def _stored(songs: dict[str, np.ndarray]):
    """Let the audio check read these songs."""
    with tempfile.TemporaryDirectory() as folder:
        for name, song in songs.items():
            sf.write(Path(folder) / f"{name}.wav", song, _SR)
        with mock.patch.object(alignment, "reference_audio_path", lambda name: Path(folder) / f"{name}.wav"):
            yield


def _hits(places: list[tuple[float, float]], track: str = "a", voice: float = 0.1) -> list:
    """One weak hit per window: (when the window begins, where it puts the track)."""
    return [
        (
            begin,
            begin + 6,
            {"id": track, "filename": track, "fit": 0.3, "voice": voice, "start": start, "rate": 1.04, "semitones": 0},
        )
        for begin, start in places
    ]


class WeakTest(unittest.TestCase):
    def test_fits_that_move_on_with_the_clip_make_a_section(self) -> None:
        (found,) = mix.weak_sections(_hits([(0, 50), (2, 52.1), (4, 54.2), (8, 58.3), (10, 60.4)]))
        self.assertEqual((found["query_begin"], found["query_end"], found["weak"]), (0, 16, True))

    def test_fits_scattered_over_the_track_make_none(self) -> None:
        self.assertEqual(mix.weak_sections(_hits([(0, 50), (2, 9), (4, 120), (6, 33), (8, 70)])), [])

    def test_a_line_that_is_too_short_makes_none(self) -> None:
        self.assertEqual(mix.weak_sections(_hits([(0, 50), (2, 52.1), (4, 54.2), (6, 56.2)])), [])

    def test_confidence_follows_the_voice_and_the_length(self) -> None:
        def label(windows: int, voice: float) -> str:
            hits = _hits([(2 * i, 50 + 2.08 * i) for i in range(windows)], voice=voice)
            return mix.weak_sections(hits)[0]["confidence"]

        self.assertEqual(label(20, 0.1), "low")  # only the beat is the same
        self.assertEqual(label(8, 0.5), "medium")
        self.assertEqual(label(20, 0.5), "high")

    def test_a_long_faint_line_raises_a_strong_section_of_its_track(self) -> None:
        strong = {"reference_id": "a", "query_begin": 0, "query_end": 6, "reference_begin": 50,
                  "reference_end": 56, "fit": 0.5}  # fmt: skip
        hits = _hits([(2 * i, 50 + 2.08 * i) for i in range(20)], voice=0.5)
        self.assertEqual(mix.add_weak([strong], [])[0]["confidence"], "medium")
        self.assertEqual(mix.add_weak([strong], hits)[0]["confidence"], "high")

    def test_a_faint_line_without_the_voice_only_extends_a_section(self) -> None:
        hits = _hits([(2 * i, 50 + 2.08 * i) for i in range(20)], voice=0.25)
        self.assertEqual(mix.add_weak([], hits), [])
        strong = {"reference_id": "a", "query_begin": 0, "query_end": 6, "reference_begin": 50,
                  "reference_end": 56, "fit": 0.5}  # fmt: skip
        (found,) = mix.add_weak([strong], hits)
        self.assertEqual((found["query_end"], found["confidence"]), (44, "medium"))

    def test_overlapping_sections_of_one_track_are_listed_once(self) -> None:
        def section(begin: float, end: float, at: float) -> dict:
            return {"reference_id": "a", "query_begin": begin, "query_end": end,
                    "reference_begin": at, "reference_end": at + end - begin, "fit": 0.6}  # fmt: skip

        (found,) = mix.add_weak([section(0, 40, 0), section(30, 60, 90)], [])
        self.assertEqual((found["query_begin"], found["query_end"], found["reference_begin"]), (0, 60, 0))


class BridgeTest(unittest.TestCase):
    """The same track heard twice, 20 s apart, on one line."""

    song = _noise(1, 80)

    def _joined(self, clip: np.ndarray, second_at: float = 40) -> list[tuple[float, float, str]]:
        def section(begin: float, end: float, at: float) -> dict:
            return {"reference_id": "song", "query_begin": begin, "query_end": end, "reference_begin": at,
                    "reference_end": at + end - begin, "rate": 1.0, "semitones": 0, "fit": 0.3,
                    "weak": True, "confidence": "medium", "voices": [0.5]}  # fmt: skip

        with _stored({"song": self.song}):
            found = mix.bridge([section(0, 20, 0), section(40, 60, second_at)], clip, _SR)
        return [(s["query_begin"], s["query_end"], s["confidence"]) for s in found]

    def test_a_track_that_never_stopped_is_one_section(self) -> None:
        self.assertEqual(self._joined(self.song), [(0, 60, "high")])

    def test_a_track_that_stopped_and_came_back_stays_two(self) -> None:
        clip = self.song.copy()
        clip[20 * _SR : 40 * _SR] = _noise(2, 20)
        self.assertEqual(len(self._joined(clip)), 2)

    def test_a_track_that_jumped_to_another_place_stays_two(self) -> None:
        self.assertEqual(len(self._joined(self.song, second_at=55)), 2)


class RepeatTest(unittest.TestCase):
    """A DJ holds ten seconds of a song by starting them over, under another song."""

    song, other = _noise(1, 80), _noise(2, 60)
    held = np.tile(song[20 * _SR : 30 * _SR], 6)

    def _repeats(self, clip: np.ndarray, track: str = "song") -> list[tuple[str, float, float]]:
        first = {"reference_id": track, "query_begin": 0, "query_end": 10, "reference_begin": 20,
                 "reference_end": 30, "rate": 1.0, "semitones": 0, "fit": 0.6}  # fmt: skip
        with _stored({"song": self.song, "other": self.other}):
            found, hits = mix.with_repeats(mix.add_weak([first], []), [], clip, _SR)
        self.assertTrue(all(hit["id"] == track for _, _, hit in hits))
        return [(s["reference_id"], s["query_begin"], s["query_end"]) for s in found]

    def test_a_held_phrase_is_followed_until_it_ends(self) -> None:
        clip = self.held + self.other
        clip[42 * _SR :] = _noise(3, 18)
        ((track, begin, end),) = self._repeats(clip)
        self.assertEqual((track, begin), ("song", 0))
        self.assertAlmostEqual(end, 42, delta=4)

    def test_a_song_heard_once_does_not_grow(self) -> None:
        clip = self.other.copy()
        clip[: 10 * _SR] += self.song[20 * _SR : 30 * _SR]
        self.assertEqual(self._repeats(clip), [("song", 0, 10)])

    def test_a_song_that_is_not_there_does_not_grow(self) -> None:
        self.assertEqual(self._repeats(self.held, "other"), [("other", 0, 10)])


class VoiceFitTest(unittest.TestCase):
    def test_a_voice_fits_over_another_beat_and_a_beat_alone_does_not(self) -> None:
        def band(low: float, high: float, seed: int) -> np.ndarray:
            return sosfilt(butter(4, (low, high), "bandpass", fs=_SR, output="sos"), _noise(seed)).astype(np.float32)

        voice, beat = band(400, 2500, 1), band(120, 180, 2)
        clip = slice(5 * _SR, 11 * _SR)
        with _stored({"song": voice + beat}):
            remix = alignment.voice_fit("song", (voice + band(120, 180, 3))[clip], _SR, 5, 1.0, 0)
            same_beat = alignment.voice_fit("song", (band(400, 2500, 4) + beat)[clip], _SR, 5, 1.0, 0)
        self.assertGreater(remix, 0.7)
        self.assertLess(same_beat, 0.1)


if __name__ == "__main__":
    unittest.main()
