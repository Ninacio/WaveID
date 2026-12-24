"""
Resolve SoundCloud URLs and fetch preview audio for in-session fingerprinting.

Audio is downloaded into memory only — never written to the reference catalogue
or persisted beyond the identify request (SoundCloud API terms).
"""

from __future__ import annotations

import json
import logging
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from ..config import SOUNDCLOUD_CLIENT_ID, SOUNDCLOUD_CLIENT_SECRET, SOUNDCLOUD_CONFIGURED

logger = logging.getLogger(__name__)

SOUNDCLOUD_HOSTS = {"soundcloud.com", "www.soundcloud.com", "m.soundcloud.com", "on.soundcloud.com"}
TOKEN_URL = "https://secure.soundcloud.com/oauth/token"
API_BASE = "https://api.soundcloud.com"

_token_cache: tuple[str, float] | None = None


@dataclass
class SoundCloudTrack:
    track_id: str
    title: str
    artist: str
    permalink_url: str
    artwork_url: str | None
    duration_ms: int


def is_soundcloud_url(url: str) -> bool:
    try:
        parsed = urllib.parse.urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"}:
        return False
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    return host in {"soundcloud.com", "m.soundcloud.com", "on.soundcloud.com"}


def resolve_and_download_preview(url: str, max_bytes: int = 8 * 1024 * 1024) -> tuple[SoundCloudTrack, Path]:
    """
    Resolve a SoundCloud page URL, download a preview/stream clip to a temp file,
    and return track metadata plus the temp path (caller must delete the file).
    """
    if not SOUNDCLOUD_CONFIGURED:
        raise RuntimeError(
            "SoundCloud is not configured. Set WAVEID_SOUNDCLOUD_CLIENT_ID and "
            "WAVEID_SOUNDCLOUD_CLIENT_SECRET in the server environment."
        )
    if not is_soundcloud_url(url):
        raise ValueError("Not a valid SoundCloud URL.")

    token = _get_access_token()
    track = _resolve_track(url.strip(), token)
    audio_url = _pick_stream_url(track.track_id, token)
    suffix = ".mp3" if ".mp3" in audio_url.lower() else ".m4a"
    temp_path = Path(tempfile.mkstemp(suffix=suffix)[1])
    try:
        _download_limited(audio_url, token, temp_path, max_bytes=max_bytes)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return track, temp_path


def _get_access_token() -> str:
    global _token_cache
    now = time.time()
    if _token_cache and _token_cache[1] > now + 30:
        return _token_cache[0]

    body = urllib.parse.urlencode(
        {
            "grant_type": "client_credentials",
            "client_id": SOUNDCLOUD_CLIENT_ID,
            "client_secret": SOUNDCLOUD_CLIENT_SECRET,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        TOKEN_URL,
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        payload = json.loads(response.read().decode("utf-8"))
    token = str(payload["access_token"])
    expires_in = int(payload.get("expires_in") or 3600)
    _token_cache = (token, now + expires_in)
    return token


def _api_get(path: str, token: str, *, params: dict[str, str] | None = None) -> dict:
    query = f"?{urllib.parse.urlencode(params)}" if params else ""
    url = f"{API_BASE}{path}{query}"
    request = urllib.request.Request(
        url,
        headers={"Authorization": f"OAuth {token}", "Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=25) as response:
        return json.loads(response.read().decode("utf-8"))


def _resolve_track(url: str, token: str) -> SoundCloudTrack:
    try:
        payload = _api_get("/resolve", token, params={"url": url})
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise ValueError("SoundCloud track not found or URL could not be resolved.") from exc
        raise RuntimeError(f"SoundCloud resolve failed ({exc.code}).") from exc

    return _track_from_payload(payload)


def _track_from_payload(payload: dict) -> SoundCloudTrack:
    track_id = str(payload.get("id") or payload.get("urn") or "")
    if not track_id:
        raise RuntimeError("SoundCloud response did not include a track id.")

    user = payload.get("user") or {}
    artist = str(user.get("username") or user.get("full_name") or "Unknown artist")
    artwork = payload.get("artwork_url") or user.get("avatar_url")
    if artwork and isinstance(artwork, str):
        artwork = artwork.replace("-large", "-t500x500")

    return SoundCloudTrack(
        track_id=track_id,
        title=str(payload.get("title") or "Untitled"),
        artist=artist,
        permalink_url=str(payload.get("permalink_url") or ""),
        artwork_url=str(artwork) if artwork else None,
        duration_ms=int(payload.get("duration") or 0),
    )


def _pick_stream_url(track_id: str, token: str) -> str:
    numeric_id = re.sub(r"[^\d]", "", track_id) or track_id
    try:
        streams = _api_get(f"/tracks/{numeric_id}/streams", token)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise ValueError("This track is not available for streaming via the API.") from exc
        raise RuntimeError(f"SoundCloud streams lookup failed ({exc.code}).") from exc

    for key in ("preview_mp3_128_url", "hls_aac_160_url", "hls_aac_96_url", "http_mp3_128_url"):
        url = streams.get(key)
        if url:
            return str(url)

    raise ValueError("No playable stream URL returned for this SoundCloud track.")


def _download_limited(url: str, token: str, dest: Path, max_bytes: int) -> None:
    request = urllib.request.Request(url, headers={"Authorization": f"OAuth {token}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise RuntimeError("Preview audio exceeded the maximum allowed download size.")
    dest.write_bytes(data)
