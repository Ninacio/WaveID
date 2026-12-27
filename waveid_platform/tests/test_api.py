"""Upload, query, delete and reset through the API, with generated audio."""

import asyncio
import io
import json
import subprocess
import unicodedata
import wave

import numpy as np
import pytest
import soundfile as sf
from fastapi import HTTPException, Request
from fastapi.testclient import TestClient
from pydub import AudioSegment

from scripts.isolated_index import isolated_index
from tests.test_song_details import tag, text
from waveid_backend import main
from waveid_backend.middleware.frontend import built_files
from waveid_backend.security.local import is_this_computer
from waveid_backend.security.validation import sanitize_filename
from waveid_backend.services import catalogue, landmarks, search

# Not used as a context manager, so startup (which can wipe the catalogue) never runs.
client = TestClient(main.app)
# Somebody at the computer the server runs on.
at_home = TestClient(main.app, base_url="http://localhost:8000", client=("127.0.0.1", 50000))

RATE = 16000


@pytest.fixture(autouse=True)
def empty_catalogue(tmp_path, monkeypatch):
    """Each test starts with no tracks and its own audio folders."""
    with isolated_index():
        monkeypatch.setattr(main, "REFERENCE_DIR", catalogue.REFERENCE_DIR)
        monkeypatch.setattr(main, "QUERY_DIR", tmp_path / "query")
        yield


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    """A key in a developer's .env must not change what these tests see."""
    monkeypatch.setattr(main, "API_KEY_CONFIGURED", False)
    monkeypatch.setattr(main, "REQUIRE_API_KEY", False)


def _song(seed: int, seconds: int = 20) -> np.ndarray:
    """A tune of its own for each seed: short notes with overtones over light noise."""
    rng = np.random.default_rng(seed)
    note = RATE // 4
    t = np.arange(note) / RATE
    notes = []
    for _ in range(seconds * 4):
        tone = sum(
            np.sin(2 * np.pi * pitch * overtone * t) / overtone
            for pitch in rng.uniform(150, 900, size=3)
            for overtone in (1, 2, 3)
        )
        notes.append(tone * np.exp(-6 * t))
    song = np.concatenate(notes) + 0.01 * rng.standard_normal(seconds * RATE)
    return 0.8 * song / np.abs(song).max()


def _wav(samples: np.ndarray) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((samples * 32767).astype("<i2").tobytes())
    return out.getvalue()


def _post(route: str, samples: np.ndarray, name: str = "clip.wav"):
    return client.post(route, files={"file": (name, _wav(samples), "audio/wav")})


def _upload(samples: np.ndarray, name: str) -> str:
    response = _post("/ingest-track", samples, name)
    assert response.status_code == 200, response.text
    return response.json()["track_id"]


def _stored_peaks() -> set[str]:
    """The tracks whose spectral peaks are in the saved file."""
    with np.load(landmarks._PATH) as stored:
        return set(stored.files) - {"settings"}


def _embedding_ids(track_id: str) -> set[str]:
    return {s["embedding_id"] for s in catalogue.get_track(track_id)["segments"]}


def _files(folder) -> list[str]:
    return sorted(p.name for p in folder.glob("*"))


def test_upload_stores_the_track():
    response = _post("/ingest-track", _song(1), "first.wav")

    assert response.status_code == 200
    body = response.json()
    track_id = body["track_id"]
    assert body["duration_seconds"] == 20
    assert body["num_segments"] > 0
    assert body["duplicate_of"] is None
    assert [t["filename"] for t in client.get("/catalogue").json()] == ["first.wav"]
    assert _files(main.REFERENCE_DIR) == [f"{track_id}.wav"]
    assert set(search.stored_ids()) == _embedding_ids(track_id)
    assert _stored_peaks() == {track_id}
    assert landmarks._tracks[track_id].shape[1] > 0


def _mp3(samples: np.ndarray, *frames) -> bytes:
    out = io.BytesIO()
    sf.write(out, samples, RATE, format="MP3")
    return tag(*frames) + out.getvalue()


def _add_mp3(name: str, *frames, **details) -> str:
    response = client.post(
        "/ingest-track",
        files={"file": (name, _mp3(_song(1), *frames), "audio/mpeg")},
        data=details,
    )
    assert response.status_code == 200, response.text
    return response.json()["track_id"]


def test_upload_takes_the_details_from_the_file():
    _add_mp3("a.mp3", text("TIT2", "First Light"), text("TPE1", "Ada"), text("TSRC", "GBX012600001"))

    [track] = client.get("/catalogue").json()
    assert (track["title"], track["artist"], track["isrc"]) == ("First Light", "Ada", "GBX012600001")


def test_details_given_with_the_upload_win():
    _add_mp3("a.mp3", text("TIT2", "Tagged"), text("TPE1", "Ada"), title="Typed")

    [track] = client.get("/catalogue").json()
    assert (track["title"], track["artist"]) == ("Typed", "Ada")


def test_filling_in_details_keeps_what_is_there():
    track_id = _upload(_song(1), "plain.wav")
    client.patch(f"/catalogue/{track_id}", json={"title": "Typed"})

    assert catalogue.fill_details(track_id, {"title": "Tagged", "artist": "Ada"})
    assert not catalogue.fill_details(track_id, {"title": "Other", "artist": "Bob"})

    track = catalogue.get_track(track_id)
    assert (track["title"], track["artist"]) == ("Typed", "Ada")


def test_built_files_are_compressed_and_kept(tmp_path):
    (tmp_path / "app-abc123.js").write_bytes(b"let a = 1;\n" * 500)
    files = TestClient(built_files(tmp_path))

    found = files.get("/app-abc123.js", headers={"Accept-Encoding": "gzip"})

    assert found.headers["content-encoding"] == "gzip"
    assert "immutable" in found.headers["cache-control"]
    assert len(found.text) == 5500
    assert "content-encoding" not in files.get("/app-abc123.js", headers={"Accept-Encoding": ""}).headers


def test_different_songs_are_not_called_duplicates():
    # Their embeddings are alike, as those of most music are.
    answers = [_post("/ingest-track", _song(seed), f"{seed}.wav").json() for seed in range(1, 6)]

    assert [answer["duplicate_of"] for answer in answers] == [None] * 5


@pytest.mark.parametrize(
    "copy",
    [
        lambda song: song,
        lambda song: song[5 * RATE :],
        lambda song: 0.4 * song + 0.01 * np.random.default_rng(0).standard_normal(song.size),
        # 5% faster, and so higher too
        lambda song: np.interp(np.arange(0, song.size - 1, 1.05), np.arange(song.size), song),
    ],
    ids=["same", "trimmed", "noisy", "faster"],
)
def test_a_copy_of_a_stored_song_is_reported(copy):
    _upload(_song(1), "other.wav")
    first = _upload(_song(2, 40), "first.wav")
    client.patch(f"/catalogue/{first}", json={"title": "First"})

    body = _post("/ingest-track", copy(_song(2, 40)), "copy.wav").json()

    found = body["duplicate_of"]
    assert (found["track_id"], found["filename"], found["title"]) == (first, "first.wav", "First")
    assert 0.55 <= found["fit"] <= 1.001
    # It is only a warning: the copy is stored all the same.
    assert len(client.get("/catalogue").json()) == 3


def test_a_copy_is_still_reported_once_there_are_two():
    stored = {_upload(_song(2, 40), "a.wav"), _upload(_song(2, 40), "b.wav")}

    body = _post("/ingest-track", _song(2, 40), "c.wav").json()

    assert body["duplicate_of"]["track_id"] in stored


def test_one_shared_passage_is_not_a_duplicate():
    _upload(_song(2, 40), "first.wav")
    borrowed = np.concatenate([_song(3, 40), _song(2, 40)[:15 * RATE]])

    body = _post("/ingest-track", borrowed, "borrowed.wav").json()

    assert body["duplicate_of"] is None


def test_upload_of_something_that_is_not_audio_stores_nothing():
    response = client.post("/ingest-track", files={"file": ("a.wav", b"not audio", "audio/wav")})

    assert response.status_code == 400
    assert client.get("/catalogue").json() == []
    assert not main.REFERENCE_DIR.exists()


def _au(samples: np.ndarray) -> bytes:
    out = io.BytesIO()
    sf.write(out, samples, RATE, format="AU", subtype="PCM_16")
    return out.getvalue()


def test_au_files_can_be_added_and_queried():
    def post(route: str, samples: np.ndarray):
        return client.post(route, files={"file": ("tune.au", _au(samples), "audio/basic")})

    added = post("/ingest-track", _song(4))
    assert added.status_code == 200, added.text

    best = post("/query", _song(4)[5 * RATE : 13 * RATE]).json()["matches"][0]

    assert best["track_id"] == added.json()["track_id"]
    assert best["position"]["start"] == pytest.approx(5, abs=0.5)


def _m4a(samples: np.ndarray, tmp_path) -> bytes:
    """As a phone records it."""
    source, target = tmp_path / "in.wav", tmp_path / "out.m4a"
    source.write_bytes(_wav(samples))
    command = [AudioSegment.converter, "-v", "error", "-y", "-i", str(source), "-ar", "48000"]
    subprocess.run([*command, "-c:a", "aac", "-b:a", "64k", str(target)], check=True)
    return target.read_bytes()


def test_voice_memos_can_be_added_queried_and_played(tmp_path):
    def post(route: str, samples: np.ndarray):
        file = ("New Recording 5.m4a", _m4a(samples, tmp_path), "audio/x-m4a")
        return client.post(route, files={"file": file})

    added = post("/ingest-track", _song(4))
    assert added.status_code == 200, added.text
    track_id = added.json()["track_id"]

    best = post("/query", _song(4)[5 * RATE : 13 * RATE]).json()["matches"][0]
    assert best["track_id"] == track_id
    assert best["position"]["start"] == pytest.approx(5, abs=0.2)

    whole = client.get(f"/catalogue/{track_id}/audio")
    assert whole.headers["content-type"] == "audio/mp4"
    part = client.get(f"/catalogue/{track_id}/audio", params={"start": 7.3, "duration": 4})
    sound, rate = sf.read(io.BytesIO(part.content))
    assert len(sound) / rate == pytest.approx(4, abs=0.01)
    # The very same moment, to within 5 ms.
    sound = sound[:: rate // RATE]
    near = _song(4)[int(7.3 * RATE) - 800 : int(11.3 * RATE) + 800]
    fits = np.correlate(near, sound[: 4 * RATE], mode="valid")
    assert abs(int(np.argmax(fits)) - 800) < 80


def test_a_file_that_only_calls_itself_a_voice_memo_is_refused():
    for contents in (b"#EXTM3U\nfile:///secret.wav", _wav(_song(1))):
        files = {"file": ("memo.m4a", contents, "audio/x-m4a")}
        assert client.post("/query", files=files).status_code == 400
    broken = {"file": ("memo.m4a", b"\0\0\0\x18ftypM4A " + bytes(200), "audio/x-m4a")}
    assert client.post("/query", files=broken).status_code == 400


@pytest.mark.parametrize(
    "name",
    [
        "Beyonc\u00e9 - D\u00e9j\u00e0 Vu.wav",
        "\uc544\uc774\uc720 - \uc88b\uc740 \ub0a0.wav",
        "\u5b87\u591a\u7530\u30d2\u30ab\u30eb - \u5149.wav",
        "\u0641\u064a\u0631\u0648\u0632.wav",
        "What song is this?.wav",
        "Excuse Me [Han_Rom_Eng].wav",
        "Don\u2019t \u2013 Stop \U0001f525.wav",
    ],
)
def test_names_in_any_language_are_kept(name):
    _upload(_song(1), name)
    assert [t["filename"] for t in client.get("/catalogue").json()] == [name]
    catalogue._loaded = False  # as after a restart
    assert [t["filename"] for t in client.get("/catalogue").json()] == [name]


def test_names_are_stored_one_way_and_without_invisible_marks():
    assert sanitize_filename(unicodedata.normalize("NFD", "Beyonc\u00e9.mp3")) == "Beyonc\u00e9.mp3"
    assert sanitize_filename("song\u202e3pm.mp3") == "song3pm.mp3"
    assert sanitize_filename("../../etc/caf\u00e9.mp3") == "caf\u00e9.mp3"


@pytest.mark.parametrize(
    "name", ["<b>.mp3", 'a"b.mp3', "a|b.mp3", "a\\b.mp3", "a\nb.mp3", "a\u2028b.mp3", "\u202e", "song.exe"]
)
def test_unsafe_names_are_still_refused(name):
    with pytest.raises(HTTPException):
        sanitize_filename(name)


def test_only_the_app_itself_may_use_the_microphone():
    assert "microphone=(self)" in client.get("/health").headers["permissions-policy"]


def test_upload_is_prepared_off_the_event_loop(monkeypatch):
    """So that the server keeps answering while a long track is added."""
    loops = []

    def prepare(*args):
        try:
            loops.append(asyncio.get_running_loop())
        except RuntimeError:
            loops.append(None)
        return real(*args)

    real = main._prepare_reference
    monkeypatch.setattr(main, "_prepare_reference", prepare)

    _upload(_song(5), "off.wav")

    assert loops == [None]


def test_query_names_the_track_and_the_place():
    ids = [_upload(_song(seed), f"song{seed}.wav") for seed in (1, 2, 3)]

    response = _post("/query", _song(2)[5 * RATE : 13 * RATE])

    assert response.status_code == 200
    body = response.json()
    assert body["query_duration"] == 8
    assert body["confidence_label"] == "high"
    best = body["matches"][0]
    assert best["track_id"] == ids[1]
    assert best["position"]["start"] == pytest.approx(5, abs=0.5)
    # The clip itself is not kept.
    assert not main.QUERY_DIR.exists()


def test_query_mix_lists_each_track_in_turn():
    ids = [_upload(_song(seed), f"song{seed}.wav") for seed in (1, 2, 3)]
    clip = np.concatenate([_song(1)[2 * RATE : 14 * RATE], _song(3)[4 * RATE : 16 * RATE]])

    response = _post("/query/mix", clip)

    assert response.status_code == 200
    lines = [json.loads(line) for line in response.text.splitlines()]
    assert [line["done"] for line in lines] == [False] * (len(lines) - 1) + [True]
    body = lines[-1]
    assert body["query_duration"] == 24
    first, second = body["sections"]
    assert (first["track_id"], second["track_id"]) == (ids[0], ids[2])
    # Windows are 6 s long and 2 s apart, so the joins are only this exact.
    assert first["query_start"] == pytest.approx(0, abs=2)
    assert first["query_end"] == pytest.approx(12, abs=4)
    assert second["query_start"] == pytest.approx(12, abs=4)
    assert second["query_end"] == pytest.approx(24, abs=2)
    assert first["ref_start"] == pytest.approx(2, abs=1)
    # One follows the other, so none are mixed together.
    assert body["layers"] == []
    # The outline to draw the clip by comes once, at the end.
    assert len(body["outline"]) == 300 and max(body["outline"]) == 1
    assert not any(line["outline"] for line in lines[:-1])


def test_query_mix_lists_songs_that_play_at_once():
    ids = {_upload(_song(seed, 30), f"song{seed}.wav") for seed in (1, 2)}
    clip = _song(1, 30)[2 * RATE : 26 * RATE] + _song(2, 30)[4 * RATE : 28 * RATE]

    response = _post("/query/mix", clip / 2)

    body = json.loads(response.text.splitlines()[-1])
    assert {section["track_id"] for section in body["sections"]} == ids
    (layer,) = body["layers"]
    assert set(layer["track_ids"]) == ids
    assert layer["query_end"] - layer["query_start"] >= 12


def test_delete_removes_everything_about_one_track():
    gone = _upload(_song(1), "gone.wav")
    kept = _upload(_song(2), "kept.wav")
    gone_ids, kept_ids = _embedding_ids(gone), _embedding_ids(kept)

    response = client.delete(f"/catalogue/{gone}")

    assert response.status_code == 200
    assert response.json()["removed_embeddings"] == len(gone_ids)
    assert [t["track_id"] for t in client.get("/catalogue").json()] == [kept]
    assert set(search.stored_ids()) == kept_ids
    assert _files(main.REFERENCE_DIR) == [f"{kept}.wav"]
    assert _stored_peaks() == {kept}
    assert set(landmarks._tracks) == {kept}
    # The peak search no longer offers the deleted track.
    assert gone not in landmarks.scores(_song(1)[: 8 * RATE], RATE)
    assert client.delete(f"/catalogue/{gone}").status_code == 404


def test_reset_removes_everything():
    for seed in (1, 2):
        _upload(_song(seed), f"song{seed}.wav")
    assert _post("/query", _song(1)[: 8 * RATE]).status_code == 200
    # Earlier versions kept every clip.
    main.QUERY_DIR.mkdir()
    (main.QUERY_DIR / "old.wav").write_bytes(b"clip")

    response = at_home.post("/reset-catalogue")

    assert response.status_code == 200
    assert client.get("/catalogue").json() == []
    assert search.stored_ids() == []
    assert not search._EMBEDDINGS_PATH.exists() and not search._IDS_PATH.exists()
    assert _files(main.REFERENCE_DIR) == [] and _files(main.QUERY_DIR) == []
    assert _stored_peaks() == set()
    assert landmarks._tracks == {}
    assert landmarks.scores(_song(1)[: 8 * RATE], RATE) == {}


@pytest.mark.parametrize(
    ("client_host", "host", "headers"),
    [
        ("192.168.1.50", "192.168.1.10:8000", {}),  # a phone on the same Wi-Fi
        ("192.168.1.50", "localhost:8000", {}),
        ("127.0.0.1", "songs.example.com", {}),  # a tunnel, or a name made to lead here
        ("127.0.0.1", "localhost:8000", {"X-Forwarded-For": "127.0.0.1"}),
        ("127.0.0.1", "localhost:8000", {"CF-Connecting-IP": "203.0.113.9"}),
        ("127.0.0.1", "localhost:8000", {"Origin": "https://example.com"}),  # another website
        ("127.0.0.1", "localhost:8000", {"Origin": "null"}),
    ],
)
def test_nobody_else_can_clear_the_catalogue(client_host, host, headers):
    track_id = _upload(_song(1), "mine.wav")
    other = TestClient(main.app, base_url=f"http://{host}", client=(client_host, 50000))

    response = other.post("/reset-catalogue", headers=headers)

    assert response.status_code == 403
    assert [t["track_id"] for t in client.get("/catalogue").json()] == [track_id]
    assert _files(main.REFERENCE_DIR) == [f"{track_id}.wav"]


@pytest.mark.parametrize(
    ("client_host", "host", "origin"),
    [
        ("127.0.0.1", "localhost:8000", "http://localhost:8000"),
        ("127.0.0.1", "127.0.0.1:8000", "http://127.0.0.1:8000"),
        ("127.0.0.1", "localhost:8000", "http://localhost:5173"),  # the development server
    ],
)
def test_the_app_clears_the_catalogue_at_home(client_host, host, origin):
    home = TestClient(main.app, base_url=f"http://{host}", client=(client_host, 50000))
    assert home.post("/reset-catalogue", headers={"Origin": origin}).status_code == 200


def test_home_can_have_an_ipv6_address():
    # The test client can't send to one.
    def asked_by(client_host: str, host: bytes) -> bool:
        scope = {"type": "http", "client": (client_host, 50000), "headers": [(b"host", host)]}
        return is_this_computer(Request(scope))

    assert asked_by("::1", b"[::1]:8000") and asked_by("::ffff:127.0.0.1", b"localhost:8000")
    assert not asked_by("fe80::1", b"[::1]:8000") and not asked_by("::1", b"[fe80::1]:8000")


def test_health_says_whether_a_key_is_needed(monkeypatch):
    assert client.get("/health").json() == {
        "status": "ok",
        "key_needed": False,
        "secure_port": None,
    }
    monkeypatch.setattr(main, "API_KEY_CONFIGURED", True)
    assert client.get("/health").json()["key_needed"] is True
