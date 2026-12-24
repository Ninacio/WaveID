"""
Orchestrate global track identification from SoundCloud URLs or uploaded audio.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .chromaprint_id import AcoustIdCandidate, lookup_audio_file
from .musicbrainz import ExternalLink, RecordingDetails, fetch_recording_details
from .soundcloud import SoundCloudTrack, resolve_and_download_preview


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
    track, temp_path = resolve_and_download_preview(url)
    try:
        result = _identify_path(temp_path, source_type="soundcloud_url", soundcloud=track)
    finally:
        temp_path.unlink(missing_ok=True)
    return result


def identify_uploaded_file(path: Path) -> IdentifyResult:
    return _identify_path(path, source_type="file_upload", soundcloud=None)


def _identify_path(
    path: Path,
    *,
    source_type: str,
    soundcloud: SoundCloudTrack | None,
) -> IdentifyResult:
    lookup = lookup_audio_file(path)
    if lookup.error:
        sc_hint = ""
        if soundcloud:
            sc_hint = (
                f" SoundCloud track resolved as “{soundcloud.title}” by {soundcloud.artist}, "
                "but global fingerprint lookup could not run."
            )
        return IdentifyResult(
            source_type=source_type,
            duration_seconds=lookup.duration_seconds,
            identified=False,
            message=lookup.error + sc_hint,
            soundcloud=soundcloud,
            candidates=[],
        )

    candidates = [_enrich_candidate(c) for c in lookup.candidates[:5]]
    identified = bool(candidates and candidates[0].score >= 0.15)

    if identified:
        top = candidates[0]
        message = f"Best match: “{top.title}” by {top.artist} ({top.score * 100:.0f}% confidence)."
    elif soundcloud:
        message = (
            f"No confident match in global databases for “{soundcloud.title}”. "
            "This may be a SoundCloud-only upload with no linked commercial release."
        )
    else:
        message = "No confident match found in global music databases."

    return IdentifyResult(
        source_type=source_type,
        duration_seconds=lookup.duration_seconds,
        identified=identified,
        message=message,
        soundcloud=soundcloud,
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
    temp_path = Path(tempfile.mkstemp(suffix=suffix)[1])
    temp_path.write_bytes(contents)
    return temp_path
