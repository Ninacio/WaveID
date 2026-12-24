"""
Fetch recording metadata and streaming links from MusicBrainz.
"""

from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from difflib import SequenceMatcher

logger = logging.getLogger(__name__)

USER_AGENT = "WaveID/0.2 (https://github.com/WaveID)"
MAX_ATTEMPTS = 5
_last_request_at = 0.0

# How alike two names must be, from 0 to 1, to count as the same.
MIN_NAME_LIKENESS = 0.85


@dataclass
class ExternalLink:
    type: str
    url: str


@dataclass
class RecordingDetails:
    recording_id: str
    title: str
    artist: str
    release: str | None = None
    isrc: str | None = None
    links: list[ExternalLink] = field(default_factory=list)


@dataclass
class NameMatch:
    likeness: float
    recording_id: str
    title: str
    artist: str


def search_by_name(title: str, artist: str) -> list[NameMatch]:
    """Find recordings whose title and artist both match, best first.

    MusicBrainz scores are relative (the best hit always gets 100, however poor), so
    the names are compared here instead.
    """
    query = f'recording:"{_escape(title)}" AND artist:"{_escape(artist)}"'
    params = urllib.parse.urlencode({"query": query, "fmt": "json", "limit": 25})
    try:
        payload = _get_json(f"https://musicbrainz.org/ws/2/recording?{params}")
    except (OSError, ValueError) as exc:
        raise RuntimeError("Could not reach MusicBrainz. Try again in a moment.") from exc

    matches: dict[tuple[str, str], NameMatch] = {}
    for recording in payload.get("recordings") or []:
        found_title = str(recording.get("title") or "")
        credits = recording.get("artist-credit") or []
        found_artist = _format_artist_credit(credits)
        # The uploader may be only one of several credited artists.
        names = [found_artist, *(str(c.get("name") or "") for c in credits)]
        likeness = min(
            _likeness(title, found_title), max(_likeness(artist, name) for name in names)
        )
        if likeness < MIN_NAME_LIKENESS or not recording.get("id"):
            continue
        # A song usually has many recordings with the same names; keep the first.
        key = (_normalise(found_title), _normalise(found_artist))
        if key not in matches:
            matches[key] = NameMatch(likeness, str(recording["id"]), found_title, found_artist)
    return sorted(matches.values(), key=lambda m: m.likeness, reverse=True)


def _escape(text: str) -> str:
    return re.sub(r'(["\\])', r"\\\1", text)


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).casefold()
    return "".join(ch for ch in text if ch.isalnum())


def _likeness(a: str, b: str) -> float:
    a, b = _normalise(a), _normalise(b)
    return SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def fetch_recording_details(recording_id: str) -> RecordingDetails | None:
    """Load artist, release, ISRC, and external URLs for a MusicBrainz recording."""
    if not recording_id:
        return None

    params = urllib.parse.urlencode(
        {"inc": "artist-credits+releases+isrcs+url-rels", "fmt": "json"}
    )
    url = f"https://musicbrainz.org/ws/2/recording/{urllib.parse.quote(recording_id)}?{params}"
    try:
        payload = _get_json(url)
    except (urllib.error.URLError, json.JSONDecodeError, TimeoutError) as exc:
        logger.warning("MusicBrainz lookup failed for %s: %s", recording_id, exc)
        return None

    title = str(payload.get("title") or "Unknown title")
    artist = _format_artist_credit(payload.get("artist-credit") or [])
    release = _first_release_title(payload.get("releases") or [])
    isrc = _first_isrc(payload.get("isrcs") or [])
    links = _extract_links(payload.get("relations") or [])

    return RecordingDetails(
        recording_id=recording_id,
        title=title,
        artist=artist,
        release=release,
        isrc=isrc,
        links=links,
    )


def _get_json(url: str) -> dict:
    global _last_request_at
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    attempt = 1
    while True:
        # MusicBrainz asks for max 1 request per second.
        elapsed = time.time() - _last_request_at
        if elapsed < 1.05:
            time.sleep(1.05 - elapsed)
        _last_request_at = time.time()
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # 503 means it is busy, often because of other people's requests.
            if exc.code != 503 or attempt == MAX_ATTEMPTS:
                raise
            attempt += 1


def _format_artist_credit(credits: list[dict]) -> str:
    parts: list[str] = []
    for credit in credits:
        if credit.get("name"):
            parts.append(str(credit["name"]))
        elif credit.get("artist", {}).get("name"):
            parts.append(str(credit["artist"]["name"]))
    return ", ".join(parts) if parts else "Unknown artist"


def _first_release_title(releases: list[dict]) -> str | None:
    for release in releases:
        if release.get("title"):
            return str(release["title"])
    return None


def _first_isrc(isrcs: list[str]) -> str | None:
    return str(isrcs[0]) if isrcs else None


def _extract_links(relations: list[dict]) -> list[ExternalLink]:
    links: list[ExternalLink] = []
    seen: set[str] = set()
    for rel in relations:
        if rel.get("target-type") != "url":
            continue
        resource = (rel.get("url") or {}).get("resource")
        if not resource or resource in seen:
            continue
        seen.add(resource)
        link_type = _link_type_from_url(str(resource), str(rel.get("type") or "link"))
        links.append(ExternalLink(type=link_type, url=str(resource)))
    return links


def _link_type_from_url(url: str, fallback: str) -> str:
    lower = url.lower()
    if "spotify.com" in lower:
        return "spotify"
    if "soundcloud.com" in lower:
        return "soundcloud"
    if "music.apple.com" in lower or "itunes.apple.com" in lower:
        return "apple_music"
    if "youtube.com" in lower or "youtu.be" in lower:
        return "youtube"
    if "deezer.com" in lower:
        return "deezer"
    if "tidal.com" in lower:
        return "tidal"
    return fallback.replace(" ", "_").lower() or "link"
