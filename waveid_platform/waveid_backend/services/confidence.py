"""
Decide how far to trust a match.

Similarity alone cannot: unrelated songs often score above 0.95. Two other signals
help: how far the track leads every other track, and how many of the clip's
segments, matched on their own, land where the best run says they should. A lead
over a handful of tracks proves little, so "high" always needs the second signal.
"""

from __future__ import annotations

from typing import Literal

from ..config import (
    ALIGNED_SIMILARITY,
    CONFIDENT_ALIGNMENT,
    CONFIDENT_LEAD,
    LEAD_SIMILARITY,
    MIN_LEAD_ALIGNMENT,
    PROBABLE_ALIGNMENT,
    PROBABLE_LEAD,
)

ConfidenceLabel = Literal["high", "medium", "low"]


def confidence_label(
    similarity: float, lead: float | None, aligned: int, total_segments: int
) -> ConfidenceLabel:
    """Label a match. ``lead`` is None when there is no other track to compare with."""
    share = aligned / max(total_segments, 1)
    lead = lead if lead is not None and similarity >= LEAD_SIMILARITY else 0.0
    well_matched = similarity >= ALIGNED_SIMILARITY

    # Minimum counts stop very short clips from looking aligned by chance.
    if lead >= CONFIDENT_LEAD and share >= MIN_LEAD_ALIGNMENT and aligned >= 3:
        return "high"
    if well_matched and share >= CONFIDENT_ALIGNMENT and aligned >= 4:
        return "high"
    if lead >= PROBABLE_LEAD:
        return "medium"
    if well_matched and share >= PROBABLE_ALIGNMENT and aligned >= 3:
        return "medium"
    return "low"
