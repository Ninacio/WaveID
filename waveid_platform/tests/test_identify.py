"""POST /identify and the API key checks, with the outside services replaced."""

import io
import shutil
import wave

import acoustid
import numpy as np
import pytest
from fastapi.testclient import TestClient

from waveid_backend import main
from waveid_backend.security import auth
from waveid_backend.services import chromaprint_id, identify
from waveid_backend.services.musicbrainz import RecordingDetails

# Not used as a context manager, so startup (which can wipe the catalogue) never runs.
client = TestClient(main.app)

needs_fpcalc = pytest.mark.skipif(
    not chromaprint_id.fpcalc_available(), reason="Chromaprint fpcalc is not installed"
)


def _wav(seconds=15, rate=16000):
    t = np.arange(seconds * rate) / rate
    tone = np.sin(2 * np.pi * (220 + 40 * np.floor(t)) * t)
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((tone * 20000).astype("<i2").tobytes())
    return out.getvalue()


@pytest.fixture
def acoustid_on(monkeypatch):
    monkeypatch.setattr(chromaprint_id, "ACOUSTID_CONFIGURED", True)
    monkeypatch.setattr(chromaprint_id, "ACOUSTID_API_KEY", "test-key")


def _upload():
    return client.post("/identify", files={"file": ("song.wav", _wav(), "audio/wav")})


@needs_fpcalc
def test_upload_is_fingerprinted_and_identified(monkeypatch, acoustid_on):
    sent = {}

    def lookup(key, fingerprint, duration, **_):
        sent.update(key=key, fingerprint=fingerprint, duration=duration)
        recording = {"id": "mbid-1", "title": "Song", "artists": [{"name": "Singer"}]}
        return {"status": "ok", "results": [{"id": "a", "score": 0.97, "recordings": [recording]}]}

    monkeypatch.setattr(acoustid, "lookup", lookup)
    monkeypatch.setattr(
        identify,
        "fetch_recording_details",
        lambda rid: RecordingDetails(rid, "Song", "Singer", release="Album"),
    )

    response = _upload()

    assert response.status_code == 200
    body = response.json()
    assert body["identified"] is True
    assert body["candidates"][0]["release"] == "Album"
    assert sent["key"] == "test-key" and sent["duration"] == 15 and len(sent["fingerprint"]) > 20


@needs_fpcalc
def test_rejected_acoustid_key_is_reported(monkeypatch, acoustid_on):
    monkeypatch.setattr(
        acoustid,
        "lookup",
        lambda *a, **k: {"status": "error", "error": {"code": 4, "message": "invalid API key"}},
    )
    body = _upload().json()
    assert body["identified"] is False
    assert "invalid API key" in body["message"]


def test_missing_acoustid_key_is_reported(monkeypatch):
    monkeypatch.setattr(chromaprint_id, "ACOUSTID_CONFIGURED", False)
    assert "WAVEID_ACOUSTID_API_KEY" in _upload().json()["message"]


def test_configured_key_protects_reset(monkeypatch):
    monkeypatch.setattr(main, "API_KEY_CONFIGURED", True)
    monkeypatch.setattr(auth, "API_KEY_CONFIGURED", True)
    monkeypatch.setattr(auth, "API_KEY", "server-key")
    monkeypatch.setattr(main, "reset_catalogue", lambda **_: pytest.fail("reset without a key"))
    assert client.post("/reset-catalogue").status_code == 401
    assert client.post("/reset-catalogue", headers={"X-API-Key": "wrong"}).status_code == 401


def test_ingest_stays_closed_when_key_is_required_but_missing(monkeypatch):
    monkeypatch.setattr(main, "REQUIRE_API_KEY", True)
    monkeypatch.setattr(main, "API_KEY_CONFIGURED", False)
    response = client.post("/ingest-track", files={"file": ("song.wav", b"x", "audio/wav")})
    assert response.status_code == 503
