"""
Chromaprint fingerprinting + AcoustID lookup for global track identification.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import ACOUSTID_API_KEY, ACOUSTID_CONFIGURED, FPCALC_PATH

logger = logging.getLogger(__name__)


@dataclass
class AcoustIdCandidate:
    score: float
    recording_id: str | None
    title: str
    artist: str


@dataclass
class AcoustIdLookupResult:
    duration_seconds: float
    candidates: list[AcoustIdCandidate] = field(default_factory=list)
    error: str | None = None


def fpcalc_available() -> bool:
    """Return True if the Chromaprint fpcalc binary is on PATH or configured."""
    if Path(FPCALC_PATH).is_file():
        return True
    return shutil.which(FPCALC_PATH) is not None


def lookup_audio_file(path: Path, max_length: int = 120) -> AcoustIdLookupResult:
    """Fingerprint an audio file and query the AcoustID web service."""
    if not ACOUSTID_CONFIGURED:
        return AcoustIdLookupResult(
            duration_seconds=0.0,
            error="AcoustID is not configured. Set WAVEID_ACOUSTID_API_KEY in the server environment.",
        )
    if not fpcalc_available():
        return AcoustIdLookupResult(
            duration_seconds=0.0,
            error=(
                f"Chromaprint fpcalc not found at '{FPCALC_PATH}'. "
                "Install Chromaprint and set FPCALC to the fpcalc binary path."
            ),
        )

    try:
        import acoustid
    except ImportError as exc:
        return AcoustIdLookupResult(
            duration_seconds=0.0,
            error=f"pyacoustid is not installed: {exc}",
        )

    try:
        duration, fingerprint = acoustid.fingerprint_file(str(path), max_length=max_length)
    except acoustid.FingerprintGenerationError as exc:
        return AcoustIdLookupResult(duration_seconds=0.0, error=f"Could not fingerprint audio: {exc}")
    except FileNotFoundError:
        return AcoustIdLookupResult(
            duration_seconds=0.0,
            error=f"fpcalc executable not found at '{FPCALC_PATH}'.",
        )
    except OSError as exc:
        return AcoustIdLookupResult(duration_seconds=0.0, error=f"Fingerprint failed: {exc}")

    duration_seconds = float(duration) if duration else 0.0
    try:
        response = acoustid.lookup(
            ACOUSTID_API_KEY,
            fingerprint,
            int(duration),
            meta=["recordings"],
        )
    except acoustid.WebServiceError as exc:
        logger.warning("AcoustID lookup failed: %s", exc)
        return AcoustIdLookupResult(duration_seconds=duration_seconds, error=str(exc))

    candidates = _parse_acoustid_response(response)
    return AcoustIdLookupResult(duration_seconds=duration_seconds, candidates=candidates)


def _parse_acoustid_response(response: dict[str, Any]) -> list[AcoustIdCandidate]:
    results: list[AcoustIdCandidate] = []
    for item in response.get("results") or []:
        score = float(item.get("score") or 0.0)
        recordings = item.get("recordings") or []
        if recordings:
            rec = recordings[0]
            title = str(rec.get("title") or "Unknown title")
            artist = _format_artists(rec.get("artists") or [])
            recording_id = rec.get("id")
            results.append(
                AcoustIdCandidate(
                    score=score,
                    recording_id=str(recording_id) if recording_id else None,
                    title=title,
                    artist=artist,
                )
            )
        elif item.get("id"):
            results.append(
                AcoustIdCandidate(
                    score=score,
                    recording_id=str(item["id"]),
                    title="Unknown title",
                    artist="Unknown artist",
                )
            )
    results.sort(key=lambda c: c.score, reverse=True)
    return results


def _format_artists(artists: list[dict[str, Any]]) -> str:
    names: list[str] = []
    for artist in artists:
        name = artist.get("name") or artist.get("artist", {}).get("name")
        if name:
            names.append(str(name))
    return ", ".join(names) if names else "Unknown artist"
