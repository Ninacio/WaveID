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


if __name__ == "__main__":
    unittest.main()
