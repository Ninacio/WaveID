"""A fit under the usual cut-off counts when no other track comes close.

Run from waveid_platform with: python -m unittest
"""

from __future__ import annotations

import unittest
from unittest import mock

from waveid_backend.services import alignment
from waveid_backend.services.confidence import confidence_label


def _best(*fits: float) -> tuple[int, alignment.Alignment]:
    """The track chosen when the compared tracks fit this well, best-ranked first."""
    found = {str(i): alignment.Alignment(0.0, 1.0, 0, fit) for i, fit in enumerate(fits)}
    with mock.patch.object(alignment, "locate", lambda track_id, *_: found[track_id]):
        return alignment.locate_best(list(found), None, 16000, [])


class StandoutTest(unittest.TestCase):
    def test_a_fit_far_ahead_of_the_rest_is_taken(self) -> None:
        position, found = _best(0.1, 0.12, 0.35, 0.09, 0.11)
        self.assertEqual(position, 2)
        self.assertTrue(found.placed)
        label = confidence_label(0.9, None, 0, 9, fit=found.score, standout=found.standout)
        self.assertEqual(label, "medium")

    def test_not_taken_when_another_is_close(self) -> None:
        position, found = _best(0.1, 0.2, 0.35, 0.09, 0.11)
        self.assertEqual(position, 0)
        self.assertFalse(found.placed)

    def test_not_taken_below_the_floor(self) -> None:
        self.assertFalse(_best(0.29, 0.05, 0.05, 0.05, 0.05)[1].placed)

    def test_not_taken_with_too_few_tracks_to_judge_by(self) -> None:
        self.assertFalse(_best(0.4, 0.05, 0.05, 0.05)[1].placed)


if __name__ == "__main__":
    unittest.main()
