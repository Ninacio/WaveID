"""The shortcuts for large catalogues must give exactly what the plain way gives."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.isolated_index import isolated_index
from waveid_backend.services import landmarks, search


def _plain_search(query: np.ndarray, vectors: list, ids: list, top_k: int) -> list:
    """Compare with one stored fingerprint at a time."""
    query_length = np.linalg.norm(query) + 1e-9
    scores = [
        (i, float(np.dot(query, v) / (query_length * (np.linalg.norm(v) + 1e-9))))
        for i, v in zip(ids, vectors)
    ]
    scores.sort(key=lambda item: item[1], reverse=True)
    return [{"id": i, "score": score} for i, score in scores[:top_k]]


class SearchTest(unittest.TestCase):
    def test_same_matches_and_scores_as_one_at_a_time(self) -> None:
        rng = np.random.default_rng(0)
        vectors = list(rng.standard_normal((300, 128)))
        # Equal and nearly equal scores, where the order is easiest to get wrong.
        vectors += [vectors[0], vectors[1] * 3, vectors[0] + 1e-12, np.zeros(128)]
        queries = [vectors[0], vectors[1], rng.standard_normal(128), np.zeros(128)]
        with isolated_index():
            ids = search.add_reference_embeddings([v.tolist() for v in vectors])
            for top_k in (1, 3, len(vectors) + 5):
                found = search.query_similar_many([q.tolist() for q in queries], top_k)
                self.assertEqual(found, [_plain_search(q, vectors, ids, top_k) for q in queries])

    def test_follows_additions_and_removals(self) -> None:
        with isolated_index():
            first = search.add_reference_embeddings([[1.0, 0.0]])[0]
            self.assertEqual(search.query_similar([0.0, 1.0], 1)[0]["id"], first)
            second = search.add_reference_embeddings([[0.0, 1.0]])[0]
            self.assertEqual(search.query_similar([0.0, 1.0], 1)[0]["id"], second)
            search.remove_embeddings([second])
            self.assertEqual(search.query_similar([0.0, 1.0], 1)[0]["id"], first)
            search.remove_embeddings([first])
            self.assertEqual(search.query_similar([0.0, 1.0], 1), [])


class PeakTableTest(unittest.TestCase):
    def test_extending_gives_the_rebuilt_table(self) -> None:
        rng = np.random.default_rng(0)

        def pairs(count: int, highest_key: int) -> np.ndarray:
            keys = rng.integers(0, highest_key, count)
            return np.stack([keys, rng.integers(0, 900, count)]).astype(np.int32)

        with isolated_index():
            # Shared keys, keys above any stored one, and a track with no peaks.
            added = [pairs(500, 40), pairs(400, 40), pairs(300, 900), pairs(0, 1), pairs(200, 20)]
            landmarks.use({"0": added[0]})
            table = landmarks._build_table()
            for i, new in enumerate(added[1:], 1):
                landmarks._tracks[str(i)] = new
                table = landmarks._extend_table(table, str(i))
                rebuilt = landmarks._build_table()
                self.assertEqual(table[0], rebuilt[0])
                for extended, expected in zip(table[1:], rebuilt[1:]):
                    np.testing.assert_array_equal(extended, expected)
                    self.assertEqual(extended.dtype, expected.dtype)


if __name__ == "__main__":
    unittest.main()
