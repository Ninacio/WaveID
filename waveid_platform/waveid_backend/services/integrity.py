"""
Finds tracks whose fingerprints were damaged by reused identifiers.

Fingerprint identifiers used to be reused after a track was deleted. A track added
later could then share identifiers with an older one, and deleting either removed the
fingerprints of both. New identifiers are unique, but a catalogue saved before that
change may still hold damaged tracks.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import List

from .catalogue import segments_by_track, track_filename
from .search import stored_ids


@dataclass(frozen=True)
class DamagedTrack:
    track_id: str
    filename: str
    shared: int  # segments whose fingerprint identifier is also used elsewhere
    missing: int  # segments whose fingerprint is no longer stored

    @property
    def problem(self) -> str:
        parts = []
        if self.shared:
            parts.append(f"{self.shared} shared with another track")
        if self.missing:
            parts.append(f"{self.missing} missing")
        return ", ".join(parts)


def damaged_tracks() -> List[DamagedTrack]:
    """Every track with shared or missing fingerprints. Reads only, changes nothing.

    Each track that shares an identifier is listed, because the catalogue does not
    record which of them the stored fingerprint came from.
    """
    tracks = {
        track_id: [str(s.get("embedding_id", "")) for s in segments]
        for track_id, segments in segments_by_track().items()
    }
    stored = Counter(stored_ids())
    used = Counter(i for ids in tracks.values() for i in ids)

    damaged = []
    for track_id, ids in tracks.items():
        missing = sum(1 for i in ids if i not in stored)
        shared = sum(1 for i in ids if i in stored and (used[i] > 1 or stored[i] > 1))
        if shared or missing:
            damaged.append(
                DamagedTrack(track_id, track_filename(track_id), shared, missing)
            )
    return damaged
