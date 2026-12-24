"""SoundCloud links are matched by title and artist, never by audio."""

import io
import json
import urllib.error
import urllib.parse

import pytest
from fastapi.testclient import TestClient

from waveid_backend import main
from waveid_backend.services import musicbrainz
from waveid_backend.services.soundcloud import SoundCloudTrack, song_guesses

client = TestClient(main.app)
LINK = "https://soundcloud.com/forss/flickermood"


def _recording(rid, title, *artists):
    return {"id": rid, "title": title, "artist-credit": [{"name": a} for a in artists]}


@pytest.fixture
def web(monkeypatch):
    """Answer the outside requests from `replies` and list the addresses asked for."""
    replies = {"oembed": {}, "search": {"recordings": []}, "details": {}}
    asked = []

    def urlopen(request, timeout=None):
        url = request.full_url
        asked.append(url)
        if url.startswith("https://soundcloud.com/oembed"):
            reply = replies["oembed"]
        elif "/ws/2/recording?" in url:
            reply = replies["search"]
        else:
            reply = replies["details"]
        if isinstance(reply, list):  # One reply per request.
            reply = reply.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setattr(musicbrainz.time, "sleep", lambda _: None)
    replies["asked"] = asked
    return replies


def _identify(link=LINK):
    return client.post("/identify", data={"soundcloud_url": link})


def test_link_is_matched_by_title_and_artist(web):
    web["oembed"] = {"title": "Flickermood by Forss", "author_name": "Forss"}
    web["search"] = {
        "recordings": [
            _recording("other", "Flickermood", "Someone Else"),
            _recording("right", "Flickermood", "Forss"),
        ]
    }
    web["details"] = {
        "title": "Flickermood",
        "artist-credit": [{"name": "Forss"}],
        "releases": [{"title": "Soulhack"}],
    }

    body = _identify().json()

    assert body["identified"] is True
    assert [c["recording_id"] for c in body["candidates"]] == ["right"]
    assert body["candidates"][0]["release"] == "Soulhack"
    assert "audio was not compared" in body["message"]
    hosts = {urllib.parse.urlparse(u).netloc for u in web["asked"]}
    assert hosts == {"soundcloud.com", "musicbrainz.org"}


def test_similar_names_are_not_a_match(web):
    web["oembed"] = {"title": "Flickermood by Forss", "author_name": "Forss"}
    web["search"] = {"recordings": [_recording("x", "Flicker", "Forss")]}
    body = _identify().json()
    assert body["identified"] is False
    assert body["candidates"] == []


def test_label_upload_uses_the_artist_in_the_title():
    track = SoundCloudTrack("Daft Punk - One More Time (Official Audio)", "Some Label", LINK)
    assert song_guesses(track)[0] == ("One More Time", "Daft Punk")


def test_remix_note_is_kept():
    track = SoundCloudTrack("Song (Someone Remix)", "Artist", LINK)
    assert song_guesses(track) == [("Song (Someone Remix)", "Artist")]


@pytest.mark.parametrize(
    "link",
    [
        "https://example.com/a/b",
        "https://soundcloud.com/forss",
        "https://soundcloud.com/forss/sets/soulhack",
    ],
)
def test_links_that_are_not_tracks_are_refused(web, link):
    assert _identify(link).status_code == 400
    assert web["asked"] == []


def test_busy_musicbrainz_is_retried(web):
    web["oembed"] = {"title": "Flickermood by Forss", "author_name": "Forss"}
    busy = urllib.error.HTTPError(LINK, 503, "Busy", {}, None)
    web["search"] = [busy, {"recordings": [_recording("right", "Flickermood", "Forss")]}]
    assert _identify().json()["identified"] is True


def test_missing_track_and_outage(web):
    web["oembed"] = urllib.error.HTTPError(LINK, 404, "Not Found", {}, None)
    assert _identify().status_code == 400
    web["oembed"] = urllib.error.URLError("offline")
    assert _identify().status_code == 503
