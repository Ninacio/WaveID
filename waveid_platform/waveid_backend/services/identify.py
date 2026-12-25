"""
Orchestrate global track identification from SoundCloud URLs or uploaded audio.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .chromaprint_id import AcoustIdCandidate, lookup_audio_file
from .musicbrainz import (
    ExternalLink,
    RecordingDetails,
    fetch_recording_details,
    search_by_name,
)
from .soundcloud import SoundCloudTrack, fetch_track, song_guesses


@dataclass
class IdentifyCandidate:
    score: float
    title: str
    artist: str
    recording_id: str | None = None
    release: str | None = None
    isrc: str | None = None
    links: list[ExternalLink] = field(default_factory=list)


@dataclass
class IdentifyResult:
    source_type: str
    duration_seconds: float
    identified: bool
    message: str
    soundcloud: SoundCloudTrack | None = None
    candidates: list[IdentifyCandidate] = field(default_factory=list)


def identify_soundcloud_url(url: str) -> IdentifyResult:
    """Match a SoundCloud link by its title and artist. Its audio is not used."""
    track = fetch_track(url)
    matches = []
    for title, artist in song_guesses(track):
        matches = search_by_name(title, artist)
        if matches:
            break

    candidates = [
        _enrich_candidate(AcoustIdCandidate(m.likeness, m.recording_id, m.title, m.artist))
        for m in matches[:3]
    ]
    if candidates:
        top = candidates[0]
        message = (
            f"“{top.title}” by {top.artist} has the same title and artist as this link. "
            "The audio was not compared."
        )
    else:
        message = (
            f"No release found with the title and artist of “{track.title}”. It may be "
            "unreleased, or named differently. If you have the file, upload it instead."
        )
    return IdentifyResult(
        source_type="soundcloud_url",
        duration_seconds=0.0,
        identified=bool(candidates),
        message=message,
        soundcloud=track,
        candidates=candidates,
    )


def identify_uploaded_file(path: Path) -> IdentifyResult:
    source_type = "file_upload"
    lookup = lookup_audio_file(path)
    if lookup.error:
        return IdentifyResult(
            source_type=source_type,
            duration_seconds=lookup.duration_seconds,
            identified=False,
            message=lookup.error,
        )

    candidates = [_enrich_candidate(c) for c in lookup.candidates[:5]]
    identified = bool(candidates and candidates[0].score >= 0.15)

    if identified:
        top = candidates[0]
        message = f"Best match: “{top.title}” by {top.artist} ({top.score * 100:.0f}% confidence)."
    else:
        message = "No confident match found in global music databases."

    return IdentifyResult(
        source_type=source_type,
        duration_seconds=lookup.duration_seconds,
        identified=identified,
        message=message,
        candidates=candidates,
    )


def _enrich_candidate(raw: AcoustIdCandidate) -> IdentifyCandidate:
    if not raw.recording_id:
        return IdentifyCandidate(
            score=raw.score,
            title=raw.title,
            artist=raw.artist,
        )

    details: RecordingDetails | None = fetch_recording_details(raw.recording_id)
    if details is None:
        return IdentifyCandidate(
            score=raw.score,
            title=raw.title,
            artist=raw.artist,
            recording_id=raw.recording_id,
        )

    return IdentifyCandidate(
        score=raw.score,
        title=details.title or raw.title,
        artist=details.artist or raw.artist,
        recording_id=details.recording_id,
        release=details.release,
        isrc=details.isrc,
        links=details.links,
    )


def save_upload_to_temp(contents: bytes, suffix: str) -> Path:
    handle, name = tempfile.mkstemp(suffix=suffix)
    os.close(handle)  # Windows can't delete a file that is still open
    temp_path = Path(name)
    temp_path.write_bytes(contents)
    return temp_path
