"""Reference tracks longer than the limit for clips can be added and found.

Run from waveid_platform with: python -m pytest tests
"""

from __future__ import annotations

import io
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from scipy.signal import stft

from scripts.isolated_index import isolated_index
from waveid_backend import main
from waveid_backend.services import catalogue, spectrum

SR = 16000


def _music(seconds: float, seed: int) -> np.ndarray:
    """Chords and short notes that never repeat, so every place in it is distinct."""
    rng = np.random.default_rng(seed)
    t = np.arange(SR // 4) / SR
    notes = []
    chord = 0.0
    for i in range(int(seconds * 4)):
        if i % 8 == 0:
            root = 110 * 2 ** (rng.integers(0, 24) / 12)
            third = rng.choice([3, 4])
            chord = sum(
                np.sin(2 * np.pi * root * 2 ** (step / 12) * h * t) / (3 * h)
                for step in (0, third, 7)
                for h in (1, 2, 3)
            )
        pitch = 440 * 2 ** (rng.integers(-5, 20) / 12)
        click = rng.standard_normal(len(t)) * np.exp(-t * 60) * rng.random()
        notes.append(chord + np.sin(2 * np.pi * pitch * t) * np.exp(-t * 8) + click)
    waveform = np.concatenate(notes)
    return (0.8 * waveform / np.abs(waveform).max()).astype(np.float32)


def _file(waveform: np.ndarray, form: str = "WAV") -> bytes:
    out = io.BytesIO()
    sf.write(out, waveform, SR, format=form)
    return out.getvalue()


class _ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        index = isolated_index()
        index.__enter__()
        cls.addClassCleanup(index.__exit__, None, None, None)
        for name, value in (
            ("REFERENCE_DIR", catalogue.REFERENCE_DIR),
            ("QUERY_DIR", catalogue.INDEX_DIR / "query"),
        ):
            patch = mock.patch.object(main, name, value)
            patch.start()
            cls.addClassCleanup(patch.stop)
        limit = mock.patch.object(main.limiter, "enabled", False)
        limit.start()
        cls.addClassCleanup(limit.stop)
        cls.client = TestClient(main.app)

    def post(self, url: str, name: str, contents: bytes):
        return self.client.post(url, files={"file": (name, contents)})


class LongTrackTest(_ApiTest):
    MINUTES = 12

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        # A track may be longer than a clip is allowed to be.
        clips = mock.patch.object(main, "MAX_DURATION_SECONDS", cls.MINUTES * 60 - 120.0)
        clips.start()
        cls.addClassCleanup(clips.stop)
        cls.long = _music(cls.MINUTES * 60, seed=1)
        other = cls.client.post(
            "/ingest-track", files={"file": ("other.wav", _file(_music(60, seed=2)))}
        )
        added = cls.client.post(
            "/ingest-track", files={"file": ("long.mp3", _file(cls.long, "MP3"))}
        )
        assert other.status_code == added.status_code == 200, added.text
        cls.added = added.json()

    def test_the_whole_track_is_added(self) -> None:
        self.assertAlmostEqual(self.added["duration_seconds"], self.MINUTES * 60, delta=1)
        self.assertGreater(self.added["num_segments"], self.MINUTES * 60 - 5)

    def test_a_clip_from_late_in_it_is_found(self) -> None:
        start = self.MINUTES * 60 - 40.3
        clip = self.long[int(start * SR) : int((start + 10) * SR)]
        reply = self.post("/query", "clip.wav", _file(clip)).json()
        top = reply["matches"][0]
        self.assertEqual(top["filename"], "long.mp3")
        self.assertEqual(reply["confidence_label"], "high")
        self.assertAlmostEqual(top["position"]["start"], start, delta=0.2)

    def test_the_player_gets_just_the_stretch_it_plays(self) -> None:
        url = f"/catalogue/{self.added['track_id']}/audio"
        reply = self.client.get(url, params={"start": 680, "duration": 5})
        self.assertEqual(reply.headers["content-type"], "audio/wav")
        part, sr = sf.read(io.BytesIO(reply.content), dtype="float32")
        self.assertAlmostEqual(len(part) / sr, 5, delta=0.1)
        # The same music as at 680 s, within the MP3 encoder's delay of a few ms.
        expected = self.long[680 * SR - 800 : 685 * SR + 800]
        fit = np.correlate(expected, part[: 5 * SR - 800], mode="valid")
        fit /= np.linalg.norm(part[: 5 * SR - 800]) * np.linalg.norm(expected[: 5 * SR - 800])
        self.assertGreater(float(fit.max()), 0.9)

    def test_without_a_duration_the_stored_file_is_sent(self) -> None:
        reply = self.client.get(f"/catalogue/{self.added['track_id']}/audio")
        self.assertEqual(reply.headers["content-type"], "audio/mpeg")


class LimitTest(_ApiTest):
    def assertRejected(self, reply, status: int, message: str) -> None:
        self.assertEqual((reply.status_code, reply.json()["detail"]), (status, message))

    def test_clips_keep_the_shorter_limit(self) -> None:
        with mock.patch.object(main, "MAX_DURATION_SECONDS", 120.0):
            for url in ("/query", "/query/mix"):
                for form in ("WAV", "MP3"):
                    reply = self.post(url, f"clip.{form.lower()}", _file(np.zeros(121 * SR), form))
                    self.assertRejected(reply, 400, "Audio is longer than the limit of 2 minutes.")

    def test_tracks_over_their_own_limit_are_rejected(self) -> None:
        with mock.patch.object(main, "MAX_REFERENCE_SECONDS", 90.0):
            for form in ("WAV", "MP3"):
                reply = self.post("/ingest-track", f"a.{form.lower()}", _file(np.zeros(91 * SR), form))
                self.assertRejected(reply, 400, "Audio is longer than the limit of 1.5 minutes.")
        self.assertEqual(self.client.get("/catalogue").json(), [])

    def test_tracks_may_be_larger_files_than_clips(self) -> None:
        two_mb = _file(_music(66, seed=3))
        with mock.patch.object(main, "MAX_UPLOAD_MB", 1), mock.patch.object(
            main, "MAX_REFERENCE_UPLOAD_MB", 3
        ):
            added = self.post("/ingest-track", "a.wav", two_mb)
            self.assertEqual(added.status_code, 200, added.text)
            self.client.delete(f"/catalogue/{added.json()['track_id']}")
            self.assertRejected(
                self.post("/query", "a.wav", two_mb),
                413,
                "Uploaded file exceeds maximum size of 1 MB.",
            )
        with mock.patch.object(main, "MAX_REFERENCE_UPLOAD_MB", 1):
            self.assertRejected(
                self.post("/ingest-track", "a.wav", two_mb),
                413,
                "Uploaded file exceeds maximum size of 1 MB.",
            )

    def test_a_broken_file_gets_an_error_message(self) -> None:
        for name, contents in (("a.mp3", b"ID3" + bytes(100)), ("a.wav", b"RIFF\0\0\0\0WAVE")):
            self.assertRejected(
                self.post("/ingest-track", name, contents), 400, "Could not decode the audio file."
            )


class BlockSpectrumTest(unittest.TestCase):
    def test_stretches_join_into_the_whole_spectrum(self) -> None:
        rng = np.random.default_rng(0)
        with mock.patch.object(spectrum, "_BLOCK_FRAMES", 7):
            for length in (2048, 2049, 16000, 50001):
                x = rng.standard_normal(length).astype(np.float32)
                _, _, whole = stft(x, SR, nperseg=2048, noverlap=1536, padded=True)
                joined = np.hstack([s for _, s in spectrum.stft_blocks(x, SR, 2048, 512)])
                self.assertEqual(joined.shape, whole.shape)
                np.testing.assert_allclose(joined, whole, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
