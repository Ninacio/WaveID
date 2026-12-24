"""
Rank catalogue tracks against a query clip.

Each track is scored by its best run of consecutive segments: if the clip really
comes from the track, its segments match the track's in the same order. A small
share of the older "how many nearest neighbours belong to this track" score is
blended in, which helps on full-length songs with repeated sections.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from ..config import (
    HIT_SCORE_WEIGHT,
    MIN_TRACK_SCORE,
    PATH_WINDOW_SEGMENTS,
    QUERY_EMBEDDING_TOP_K,
)
from .catalogue import segments_by_track, track_filename
from .search import get_embeddings


@dataclass
class RankedTrack:
    track_id: str
    score: float  # blended score used for ordering
    similarity: float  # mean similarity along the best run
    margin: float | None  # similarity lead over the best other track
    path: np.ndarray  # reference segment for each query segment, -1 if none
    path_scores: np.ndarray  # similarity at each path position
    agrees: np.ndarray  # query segments whose own best moment is on the path
    is_near: bool  # owns a nearest neighbour of at least one query segment


def _unit(vectors: np.ndarray) -> np.ndarray:
    vectors = np.atleast_2d(np.asarray(vectors, dtype=float))
    return vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)


def _best_run(sims: np.ndarray) -> tuple[float, int]:
    """Best mean similarity along a diagonal, and the reference index it starts at.

    When the track is shorter than the clip the start is negative or zero: the
    whole track slides along the clip instead.
    """
    n, m = sims.shape
    if n > m:
        score, start = _best_run(sims.T)
        return score, -start
    steps = np.arange(n)[:, None]
    means = sims[steps, steps + np.arange(m - n + 1)[None]].mean(axis=0)
    start = int(means.argmax())
    return float(means[start]), start


def _best_path(sims: np.ndarray) -> tuple[float, np.ndarray]:
    """Score a track, following long clips in short stretches so that sped-up or
    slowed-down audio does not drift out of alignment."""
    n, m = sims.shape
    stretches = np.array_split(np.arange(n), max(math.ceil(n / PATH_WINDOW_SEGMENTS), 1))
    path = np.full(n, -1)
    total = 0.0
    for rows in stretches:
        score, start = _best_run(sims[rows])
        total += score * len(rows)
        refs = np.arange(len(rows)) + start
        path[rows] = np.where((refs >= 0) & (refs < m), refs, -1)
    return total / n, path


def _hit_scores(sims: np.ndarray, owners: np.ndarray, num_tracks: int) -> np.ndarray:
    """65% similarity + 30% coverage + 5% density over each segment's nearest neighbours."""
    n, total = sims.shape
    k = min(QUERY_EMBEDDING_TOP_K, total)
    nearest = np.argpartition(-sims, k - 1, axis=1)[:, :k]
    hits = np.zeros((n, num_tracks))
    sums = np.zeros(num_tracks)
    for row, columns in enumerate(nearest):
        np.add.at(hits[row], owners[columns], 1)
        np.add.at(sums, owners[columns], sims[row, columns])
    counts = hits.sum(axis=0)
    mean = np.divide(sums, counts, out=np.zeros(num_tracks), where=counts > 0)
    coverage = (hits > 0).mean(axis=0)
    density = counts / (n * QUERY_EMBEDDING_TOP_K)
    return np.where(counts > 0, 0.65 * mean + 0.3 * coverage + 0.05 * density, 0.0)


def rank_tracks(query: np.ndarray, references: Mapping[str, np.ndarray]) -> list[RankedTrack]:
    """Rank tracks, best first. ``references`` maps track id to its segment
    embeddings in time order."""
    references = {tid: ref for tid, ref in references.items() if len(ref)}
    if not references or not len(query):
        return []
    unit_query = _unit(query)
    sims = [unit_query @ _unit(ref).T for ref in references.values()]
    owners = np.repeat(np.arange(len(sims)), [s.shape[1] for s in sims])
    hit_scores = _hit_scores(np.hstack(sims), owners, len(sims))
    paths = [_best_path(s) for s in sims]
    similarities = np.array([score for score, _ in paths])

    rows = np.arange(len(unit_query))
    ranked = []
    for i, track_id in enumerate(references):
        path = paths[i][1]
        others = np.delete(similarities, i)
        ranked.append(
            RankedTrack(
                track_id=track_id,
                score=float(similarities[i] + HIT_SCORE_WEIGHT * hit_scores[i]),
                similarity=float(similarities[i]),
                margin=float(similarities[i] - others.max()) if len(others) else None,
                path=path,
                path_scores=np.where(path >= 0, sims[i][rows, path], 0.0),
                agrees=(path >= 0) & (np.abs(sims[i].argmax(axis=1) - path) <= 1),
                is_near=bool(hit_scores[i] > 0),
            )
        )
    ranked.sort(key=lambda track: track.score, reverse=True)
    return ranked


def match_catalogue(
    query_embeddings: Sequence[Sequence[float]],
    top_k: int,
    always_keep: int = 1,
    include: Sequence[str] = (),
) -> list[dict[str, object]]:
    """Rank the stored catalogue. ``segments`` pairs each lined-up query segment
    index with its reference segment. Tracks that are close to no part of the clip
    are left out, except for the ``always_keep`` best. Tracks in ``include`` are listed
    wherever they rank."""
    tracks = segments_by_track()
    vectors = get_embeddings(
        [str(s.get("embedding_id", "")) for segs in tracks.values() for s in segs]
    )
    tracks = {
        track_id: [s for s in segs if str(s.get("embedding_id", "")) in vectors]
        for track_id, segs in tracks.items()
    }
    ranked = rank_tracks(
        np.asarray(query_embeddings, dtype=float),
        {
            track_id: np.array([vectors[str(s["embedding_id"])] for s in segs])
            for track_id, segs in tracks.items()
        },
    )
    kept = [
        track
        for position, track in enumerate(ranked)
        if track.track_id in include
        or (track.similarity >= MIN_TRACK_SCORE and (position < always_keep or track.is_near))
    ]
    kept = [t for i, t in enumerate(kept) if i < top_k or t.track_id in include]
    return [
        {
            "track_id": track.track_id,
            "filename": track_filename(track.track_id),
            "score": track.score,
            "similarity": track.similarity,
            "margin": track.margin,
            "is_near": track.is_near,
            "hits": int(track.agrees.sum()),
            "coverage": float(track.agrees.mean()),
            "segments": [
                (int(i), tracks[track.track_id][track.path[i]], float(track.path_scores[i]))
                for i in np.flatnonzero(track.agrees)
            ],
        }
        for track in kept
    ]
