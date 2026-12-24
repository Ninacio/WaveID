"""
Decide how far to trust a match.

Similarity alone cannot: unrelated songs often score above 0.95, and the gap to
the runner-up is tiny even for correct matches. Timing is a better signal. In a
real match the matched moments run in the same order as in the reference track,
so (reference time - clip time) stays roughly constant; chance matches jump
around.
"""

from __future__ import annotations

from typing import Iterable, Literal, Mapping

from ..config import (
    ALIGNMENT_TOLERANCE_SECONDS,
    CONFIDENT_ALIGNMENT,
    LONE_MATCH_SIMILARITY,
    MIN_CONFIDENT_SIMILARITY,
    PROBABLE_ALIGNMENT,
)

ConfidenceLabel = Literal["high", "medium", "low"]


def aligned_segments(alignments: Iterable[Mapping[str, float]]) -> int:
    """Largest number of matched segments that agree on one time offset."""
    offsets = [a["ref_start"] - a["query_start"] for a in alignments]
    return max(
        (
            sum(abs(other - offset) <= ALIGNMENT_TOLERANCE_SECONDS for other in offsets)
            for offset in offsets
        ),
        default=0,
    )


def confidence_label(
    similarity: float, aligned: int, total_segments: int, is_only_candidate: bool
) -> ConfidenceLabel:
    """Label the top match. Having no runner-up is not proof on its own."""
    if similarity < MIN_CONFIDENT_SIMILARITY:
        return "low"
    share = aligned / max(total_segments, 1)
    # Minimum counts stop very short clips from looking aligned by default.
    if share >= CONFIDENT_ALIGNMENT and aligned >= 4:
        return "high"
    if share >= PROBABLE_ALIGNMENT and aligned >= 3:
        return "medium"
    if is_only_candidate and similarity >= LONE_MATCH_SIMILARITY:
        return "medium"
    return "low"
