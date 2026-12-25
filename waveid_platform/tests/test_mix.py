"""Windows of a long clip are joined into one entry for each stretch a track is heard.

Run from waveid_platform with: python -m unittest
"""

from __future__ import annotations

import unittest

from waveid_backend.services import mix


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


if __name__ == "__main__":
    unittest.main()
