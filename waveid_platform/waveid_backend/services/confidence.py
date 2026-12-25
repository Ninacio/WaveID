"""
Decide how far to trust a match.

The best evidence is ``fit``: how well the clip matches the track's own audio when
the two are laid over each other. Without it (no stored audio, or a clip too short
to compare) the embeddings decide.

Embedding similarity alone cannot: unrelated songs often score above 0.95. Two other
signals help: how far the track leads every other track, and how many of the clip's
segments, matched on their own, land where the best run says they should. A lead
over a handful of tracks proves little, so "high" always needs the second signal.
"""

from __future__ import annotations

from typing import Literal

from ..config import (
    ALIGNED_SIMILARITY,
    CONFIDENT_ALIGNMENT,
    CONFIDENT_FIT,
    CONFIDENT_LEAD,
    LEAD_SIMILARITY,
    MIN_LEAD_ALIGNMENT,
    PLACED_FIT,
    PROBABLE_ALIGNMENT,
    PROBABLE_LEAD,
)

ConfidenceLabel = Literal["high", "medium", "low"]


def confidence_label(
    similarity: float,
    lead: float | None,
    aligned: int,
    total_segments: int,
    fit: float | None = None,
    standout: bool = False,
    placed_fit: float = PLACED_FIT,
    confident_fit: float = CONFIDENT_FIT,
) -> ConfidenceLabel:
    """Label a match. ``lead`` is None when there is no other track to compare with,
    ``fit`` when the clip was not compared with the track's audio. ``standout`` marks
    a low fit that is still far ahead of every other track's. ``placed_fit`` and
    ``confident_fit`` are the cut-offs for this clip and track (see ``Alignment``)."""
    if fit is not None:
        if fit >= confident_fit:
            return "high"
        return "medium" if fit >= placed_fit or standout else "low"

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
