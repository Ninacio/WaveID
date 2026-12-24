"""Deleting a track must leave every other track's fingerprints alone.

Run from waveid_platform with: python -m unittest
"""

from __future__ import annotations

import unittest

from scripts.isolated_index import isolated_index
from waveid_backend.services import catalogue, search
from waveid_backend.services.integrity import damaged_tracks

SEGMENTS = 3


def _ingest(name: str, value: float, ids: list[str] | None = None) -> str:
    """Add a track whose fingerprints all hold ``value``, as the ingest route does.

    ``ids`` forces the fingerprint identifiers, to rebuild catalogues saved when they
    were still reused."""
    track_id = catalogue.add_track(name, SEGMENTS, 16000, "test")
    ids = search.add_reference_embeddings([[value, 1.0]] * SEGMENTS, ids)
    catalogue.add_segments(
        track_id,
        [
            {"start_time": i, "end_time": i + 2, "embedding_id": embedding_id}
            for i, embedding_id in enumerate(ids)
        ],
    )
    return track_id


def _delete(track_id: str) -> int:
    """Delete a track as the delete route does."""
    return search.remove_embeddings(catalogue.delete_track(track_id)["embedding_ids"])


def _embedding_ids(track_id: str) -> list[str]:
    return [s["embedding_id"] for s in catalogue.get_track(track_id)["segments"]]


def _fingerprints(track_id: str) -> list[float]:
    """The value held by each of the track's stored fingerprints."""
    vectors = search.get_embeddings(_embedding_ids(track_id))
    return [float(vectors[i][0]) for i in _embedding_ids(track_id) if i in vectors]


class TrackDeletionTest(unittest.TestCase):
    def setUp(self) -> None:
        index = isolated_index()
        index.__enter__()
        self.addCleanup(index.__exit__, None, None, None)

    def test_track_added_after_a_deletion_leaves_others_alone(self) -> None:
        a, b = _ingest("a.wav", 1.0), _ingest("b.wav", 2.0)
        _delete(a)
        c = _ingest("c.wav", 3.0)
        self.assertEqual(_fingerprints(b), [2.0] * SEGMENTS)
        self.assertEqual(_fingerprints(c), [3.0] * SEGMENTS)

    def test_deleting_the_later_track_leaves_others_alone(self) -> None:
        a, b = _ingest("a.wav", 1.0), _ingest("b.wav", 2.0)
        _delete(a)
        self.assertEqual(_delete(_ingest("c.wav", 3.0)), SEGMENTS)
        self.assertEqual(_fingerprints(b), [2.0] * SEGMENTS)

    def test_ids_are_not_reused_once_the_index_is_empty(self) -> None:
        a = _ingest("a.wav", 1.0)
        old_ids = _embedding_ids(a)
        _delete(a)
        self.assertTrue(set(old_ids).isdisjoint(_embedding_ids(_ingest("b.wav", 2.0))))


class DamagedTracksTest(unittest.TestCase):
    OLD_IDS = ["emb_4", "emb_5", "emb_6"]

    def setUp(self) -> None:
        index = isolated_index()
        index.__enter__()
        self.addCleanup(index.__exit__, None, None, None)

    def _damage(self) -> dict[str, tuple[int, int]]:
        return {t.filename: (t.shared, t.missing) for t in damaged_tracks()}

    def test_healthy_catalogue_with_old_and_new_ids(self) -> None:
        _ingest("old.wav", 1.0, self.OLD_IDS)
        _delete(_ingest("new.wav", 2.0))
        _ingest("newer.wav", 3.0)
        self.assertEqual(self._damage(), {})

    def test_shared_fingerprints(self) -> None:
        _ingest("b.wav", 2.0, self.OLD_IDS)
        _ingest("c.wav", 3.0, self.OLD_IDS)
        _ingest("fine.wav", 4.0)
        self.assertEqual(self._damage(), {"b.wav": (3, 0), "c.wav": (3, 0)})

    def test_wiped_fingerprints(self) -> None:
        _ingest("b.wav", 2.0, self.OLD_IDS)
        _delete(_ingest("c.wav", 3.0, self.OLD_IDS))
        self.assertEqual(self._damage(), {"b.wav": (0, 3)})

    def test_wiped_fingerprints_replaced_by_a_later_track(self) -> None:
        _ingest("b.wav", 2.0, self.OLD_IDS)
        _delete(_ingest("c.wav", 3.0, self.OLD_IDS))
        _ingest("d.wav", 4.0, self.OLD_IDS)
        self.assertEqual(self._damage(), {"b.wav": (3, 0), "d.wav": (3, 0)})

    def test_deleting_and_adding_the_listed_tracks_repairs_them(self) -> None:
        _ingest("b.wav", 2.0, self.OLD_IDS)
        _ingest("c.wav", 3.0, self.OLD_IDS)
        for track in damaged_tracks():
            _delete(track.track_id)
        b, c = _ingest("b.wav", 2.0), _ingest("c.wav", 3.0)
        self.assertEqual(self._damage(), {})
        self.assertEqual(_fingerprints(b) + _fingerprints(c), [2.0] * 3 + [3.0] * 3)


if __name__ == "__main__":
    unittest.main()
