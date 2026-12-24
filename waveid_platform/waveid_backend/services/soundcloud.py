"""
Read a SoundCloud track's public title and uploader from its link.

Uses SoundCloud's oEmbed endpoint, which needs no keys. The audio is never fetched:
SoundCloud's API terms do not allow fingerprinting it.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

OEMBED_URL = "https://soundcloud.com/oembed"

# Bracketed notes that are not part of the song's name. Remixes, live versions and
# edits are different recordings, so those notes stay.
_NOISE_RE = re.compile(
    r"\s*[(\[][^)\]]*\b(?:official|free (?:download|dl)|out now|premiere|lyrics?|"
    r"audio|video|visuali[sz]er|hq|hd)\b[^)\]]*[)\]]",
    re.IGNORECASE,
)


@dataclass
class SoundCloudTrack:
    title: str
    artist: str  # The uploader, who may be a label or a fan.
    permalink_url: str


def is_soundcloud_url(url: str) -> bool:
    try:
        parsed = urllib.parse.urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"}:
        return False
    host = parsed.netloc.lower().removeprefix("www.")
    return host in {"soundcloud.com", "m.soundcloud.com", "on.soundcloud.com"}


def _is_track_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    if parsed.netloc.lower() == "on.soundcloud.com":  # Short link: can't tell.
        return True
    parts = [part for part in parsed.path.split("/") if part]
    return len(parts) >= 2 and parts[1] not in {
        "sets", "tracks", "albums", "reposts", "likes", "popular-tracks",
    }


def fetch_track(url: str) -> SoundCloudTrack:
    """Return the track behind a SoundCloud link. ValueError means the link is unusable."""
    url = url.strip()
    if not is_soundcloud_url(url):
        raise ValueError("Not a valid SoundCloud URL.")
    if not _is_track_url(url):
        raise ValueError("Use a link to a single SoundCloud track, not a profile or playlist.")

    query = urllib.parse.urlencode({"format": "json", "url": url})
    request = urllib.request.Request(
        f"{OEMBED_URL}?{query}", headers={"Accept": "application/json", "User-Agent": "WaveID/0.2"}
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code in {403, 404}:
            raise ValueError("SoundCloud track not found, or it is private.") from exc
        raise RuntimeError(f"SoundCloud lookup failed ({exc.code}).") from exc
    except (OSError, ValueError) as exc:
        raise RuntimeError("Could not reach SoundCloud.") from exc

    artist = str(payload.get("author_name") or "").strip()
    title = str(payload.get("title") or "").strip()
    # oEmbed titles read "Track by Uploader".
    if artist:
        title = title.removesuffix(f" by {artist}").strip()
    if not title:
        raise RuntimeError("SoundCloud did not return a title for this track.")
    return SoundCloudTrack(title=title, artist=artist or "Unknown artist", permalink_url=url)


def song_guesses(track: SoundCloudTrack) -> list[tuple[str, str]]:
    """Possible (title, artist) pairs, most likely first."""
    title = _NOISE_RE.sub("", track.title).strip() or track.title
    guesses = [(title, track.artist)]
    # Labels and fans usually write "Artist - Title".
    parts = re.split(r"\s+[-\u2013\u2014]\s+", title, maxsplit=1)
    if len(parts) == 2 and all(parts):
        guesses.insert(0, (parts[1], parts[0]))
    return guesses
