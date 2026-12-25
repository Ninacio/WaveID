"""
Search Service
--------------

This module implements a minimal in-memory search service using
FAISS-like functionality. In the production system you would use
``faiss.IndexFlatL2`` or a more sophisticated index (e.g., HNSW) to
support efficient nearest neighbour search at scale. Here we fall
back to a naive list and compute cosine similarity by hand. This
implementation supports adding reference embeddings and querying
similar embeddings.

The search state is stored in the module-level lists ``_embeddings``
and ``_identifiers``. Each embedding corresponds to a track or
segment identifier. Each added embedding gets a random identifier that
is never used again, even after it is removed. When query_similar
is called, the query is compared with all stored embeddings and the top_k
results are returned.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List
from uuid import uuid4

import numpy as np

from ..config import INDEX_DIR


# Global in-memory store for embeddings and their identifiers
_embeddings: List[np.ndarray] = []
_identifiers: List[str] = []
# The embeddings stacked into one array and their lengths, until they next change.
_stack: tuple[np.ndarray, np.ndarray] | None = None
_loaded = False
_EMBEDDINGS_PATH = INDEX_DIR / "embeddings.npy"
_IDS_PATH = INDEX_DIR / "embedding_ids.json"


def _load_state() -> None:
    """Load up thefingerprints from disk into memory if not already loaded."""
    global _embeddings, _identifiers, _stack, _loaded
    if _loaded:
        return  # already loaded - nothing to do
    _loaded, _stack = True, None
    if _EMBEDDINGS_PATH.exists() and _IDS_PATH.exists():
        array = np.load(_EMBEDDINGS_PATH)
        if array.ndim == 1:
            array = array.reshape(0, -1) if array.size else np.empty((0, 0))
        _embeddings = [row.astype(float) for row in array]
        _identifiers = json.loads(_IDS_PATH.read_text(encoding="utf-8"))


def _stacked() -> tuple[np.ndarray, np.ndarray]:
    global _embeddings, _stack
    if _stack is None:
        matrix = np.vstack(_embeddings)
        _embeddings = list(matrix)  # views, so the vectors are only held once
        _stack = matrix, np.linalg.norm(matrix, axis=1) + 1e-9
    return _stack


def _save_state() -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    if _embeddings:
        matrix, _ = _stacked()
        np.save(_EMBEDDINGS_PATH, matrix)
        _IDS_PATH.write_text(
            json.dumps(_identifiers, indent=2), encoding="utf-8"
        )
    else:
        if _EMBEDDINGS_PATH.exists():
            _EMBEDDINGS_PATH.unlink()
        if _IDS_PATH.exists():
            _IDS_PATH.unlink()


def reset_state(persist: bool = False) -> None:
    """Reset search state for isolated evaluation runs."""
    global _embeddings, _identifiers, _stack, _loaded
    _embeddings = []
    _identifiers = []
    _stack = None
    _loaded = True
    if persist:
        _save_state()


def add_reference_embeddings(
    embeddings: List[list[float]], embedding_ids: List[str] | None = None
) -> List[str]:
    """Add a batch of reference embeddings to the store.

    Args:
        embeddings: List of embedding vectors (list of floats).
        embedding_ids: Optional list of identifiers for each embedding.

    Returns:
        List of embedding identifiers stored in the index.
    """
    global _stack
    _load_state()
    if embedding_ids is not None and len(embedding_ids) != len(embeddings):
        raise ValueError("embedding_ids must match embeddings length.")

    new_ids: List[str] = []
    for idx, emb in enumerate(embeddings):
        vector = np.array(emb, dtype=float)
        _embeddings.append(vector)
        if embedding_ids is None:
            # Not a count: that repeats after a deletion, so two tracks would share it.
            embedding_id = f"emb_{uuid4().hex}"
        else:
            embedding_id = embedding_ids[idx]
        _identifiers.append(embedding_id)
        new_ids.append(embedding_id)
    _stack = None
    _save_state()
    return new_ids


def remove_embeddings(embedding_ids: List[str]) -> int:
    """Remove embeddings from the index by identifier.

    Returns the number of embeddings removed.
    """
    global _embeddings, _identifiers, _stack
    _load_state()
    targets = set(embedding_ids)
    if not targets:
        return 0

    kept_embeddings: List[np.ndarray] = []
    kept_identifiers: List[str] = []
    removed = 0
    for vec, ident in zip(_embeddings, _identifiers):
        if ident in targets:
            removed += 1
            continue
        kept_embeddings.append(vec)
        kept_identifiers.append(ident)

    _embeddings = kept_embeddings
    _identifiers = kept_identifiers
    _stack = None
    _save_state()
    return removed


def stored_ids() -> List[str]:
    """The identifier of every stored embedding, repeats included."""
    _load_state()
    return [ident for _, ident in zip(_embeddings, _identifiers)]


def get_embeddings(embedding_ids: List[str]) -> Dict[str, np.ndarray]:
    """Return the stored embedding for each known identifier."""
    _load_state()
    wanted = set(embedding_ids)
    return {i: vec for i, vec in zip(_identifiers, _embeddings) if i in wanted}


def query_similar(query_embedding: list[float], top_k: int = 5) -> List[Dict[str, float]]:
    """
    Compares the query fingerprint against every stored reference fingerprint
    and returns the closest matches in ranked order.

    Args:
        query_embedding: The fingerprint of the query clip.
        top_k: Number of matches to return.

    Returns:
        List of matches with identifier and similarity score (highest first).
    """
    return query_similar_many([query_embedding], top_k)[0]


def query_similar_many(
    query_embeddings: List[list[float]], top_k: int = 5
) -> List[List[Dict[str, float]]]:
    """``query_similar`` for several fingerprints at once, which is much quicker."""
    _load_state()
    if not _embeddings or not query_embeddings:
        return [[] for _ in query_embeddings]  # no reference tracks have been ingested yet
    matrix, norms = _stacked()
    queries = np.array(query_embeddings, dtype=float)
    # One matrix product finds the closest few. Its rounding can differ in the last
    # digits from comparing one pair at a time, so those few are then scored that way.
    rough = matrix @ queries.T
    rough /= norms[:, None] * (np.linalg.norm(queries, axis=1) + 1e-9)
    last = max(len(matrix) - top_k, 0)
    results = []
    for query_vec, column in zip(queries, rough.T):
        cutoff = np.partition(column, last)[last] - 1e-9
        # Normalise the query so comparisons are based on direction, not magnitude.
        # The small offset (1e-9) prevents division by zero if the vector is all zeros.
        q_norm = np.linalg.norm(query_vec) + 1e-9
        scores = []
        for i in np.flatnonzero(~(column < cutoff)):
            vec = _embeddings[i]
            v_norm = np.linalg.norm(vec) + 1e-9
            # Cosine similarity: 1.0 = identical direction, 0.0 = completely unrelated
            score = float(np.dot(query_vec, vec) / (q_norm * v_norm))
            scores.append((_identifiers[i], score))
        # Put the best match first
        scores.sort(key=lambda x: x[1], reverse=True)
        results.append([{"id": ident, "score": score} for ident, score in scores[:top_k]])
    return results
