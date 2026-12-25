"""Very short clips against long tracks must fit better before they count.

Run from waveid_platform with: python -m unittest
"""

from __future__ import annotations

import unittest
from unittest import mock

from waveid_backend.config import CONFIDENT_FIT, PLACED_FIT
from waveid_backend.services import alignment
from waveid_backend.services.confidence import confidence_label


def _found(fit: float, clip: float, track: float) -> alignment.Alignment:
    return alignment.Alignment(0.0, 1.0, 0, fit, clip_seconds=clip, track_seconds=track)


def _best(*found: alignment.Alignment) -> tuple[int, alignment.Alignment]:
    by_id = {str(i): one for i, one in enumerate(found)}
    with mock.patch.object(alignment, "locate", lambda track_id, *_: by_id[track_id]):
        return alignment.locate_best(list(by_id), None, 16000, [])


class FitByLengthTest(unittest.TestCase):
    def test_clips_of_three_seconds_and_more_are_unchanged(self) -> None:
        for clip in (3, 6, 16, 30):
            for track in (30, 300, 600):
                one = _found(0.5, clip, track)
                self.assertAlmostEqual(one.placed_fit, PLACED_FIT, places=3)
                self.assertEqual(one.confident_fit, CONFIDENT_FIT)

    def test_the_bar_rises_as_the_clip_shortens_and_the_track_grows(self) -> None:
        self.assertGreater(alignment.fit_needed(1, 300), alignment.fit_needed(2, 300))
        self.assertGreater(alignment.fit_needed(2, 600), alignment.fit_needed(2, 300))
        self.assertGreater(alignment.fit_needed(2, 300), PLACED_FIT)

    def test_a_two_second_clip_needs_more_of_a_long_track(self) -> None:
        self.assertTrue(_found(0.47, 2, 30).placed)
        long = _found(0.47, 2, 300)
        self.assertFalse(long.placed)
        self.assertEqual(confidence_label(0.9, None, 0, 1, fit=long.score, **long.cutoffs), "low")

    def test_a_short_track_that_clears_its_bar_beats_a_long_one_that_does_not(self) -> None:
        position, found = _best(_found(0.2, 2, 30), _found(0.47, 2, 300), _found(0.46, 2, 30))
        self.assertEqual(position, 2)
        self.assertTrue(found.placed)

    def test_a_fit_that_is_not_confident_enough_does_not_end_the_search(self) -> None:
        position, _ = _best(_found(0.56, 1, 300), _found(0.8, 1, 300))
        self.assertEqual(position, 1)

    def test_a_long_track_does_not_stand_out_on_a_chance_fit(self) -> None:
        others = [_found(0.12, 1, 30) for _ in range(4)]
        self.assertFalse(_best(*others, _found(0.38, 1, 300))[1].placed)
        others = [_found(0.12, 6, 30) for _ in range(4)]
        self.assertTrue(_best(*others, _found(0.38, 6, 300))[1].placed)


if __name__ == "__main__":
    unittest.main()
