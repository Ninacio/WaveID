"""Two songs that play at once: whose beat it is, and whose singing.

Run from waveid_platform with: python -m unittest
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from waveid_backend.services import layers

_SR = 16000


def _voice(seed: int, seconds: float) -> np.ndarray:
    """Notes of random pitch and length that waver, as a singer's do."""
    rng = np.random.default_rng(seed)
    clock = np.arange(int(seconds * _SR)) / _SR
    out = np.zeros(clock.size)
    at = 0.0
    while at < seconds:
        length = rng.uniform(0.3, 0.8)
        here = (clock >= at) & (clock < at + length)
        t = clock[here] - at
        pitch = 300 * 2 ** (rng.integers(0, 12) / 12)
        phase = 2 * np.pi * pitch * t + 4 * np.sin(2 * np.pi * 5.5 * t)
        out[here] = sum(np.sin(k * phase) / k for k in range(1, 7)) * np.sin(np.pi * t / length)
        at += length + rng.uniform(0, 0.2)
    return 0.12 * out


def _beat(seed: int, seconds: float) -> np.ndarray:
    """Bass notes and hits, at times of its own."""
    rng = np.random.default_rng(seed + 100)
    out = np.zeros(int(seconds * _SR))
    for at in np.cumsum(rng.uniform(0.2, 0.6, int(seconds * 3))):
        start = int(at * _SR)
        t = np.arange(min(int(0.3 * _SR), out.size - start)) / _SR
        if t.size < 100:
            break
        out[start:][: t.size] += np.sin(2 * np.pi * rng.uniform(65, 150) * t) * np.exp(-9 * t)
        out[start:][: t.size] += 0.3 * rng.normal(size=t.size) * np.exp(-60 * t)
    return 0.4 * out


def _song(seed: int, seconds: float = 40) -> np.ndarray:
    return _voice(seed, seconds) + _beat(seed, seconds)


def _section(track: str, begin: float, end: float, start: float, confidence: str = "high") -> dict:
    return {
        "reference_id": track,
        "query_begin": begin,
        "query_end": end,
        "semitones": 0,
        "confidence": confidence,
        "parts": [
            {"query_begin": begin, "query_end": end, "reference_begin": start, "rate": 1.0, "fit": 0.7}
        ],
    }


class LayersTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for name, seed in (("a", 1), ("b", 2)):
            sound = _song(seed)
            sf.write(Path(folder.name) / f"{name}.wav", np.stack([sound, sound], 1), _SR)
        layers._original.cache_clear()
        self.addCleanup(layers._original.cache_clear)
        where = mock.patch.object(
            layers, "reference_audio_path", lambda track: Path(folder.name) / f"{track}.wav"
        )
        where.start()
        self.addCleanup(where.stop)

    def _of(self, clip: np.ndarray, sections: list[dict] | None = None) -> list[dict]:
        sections = sections or [_section("a", 0, 30, 4), _section("b", 0, 30, 7)]
        return layers.Layers(clip.astype(np.float32), _SR).of(sections)

    def test_the_voice_of_one_song_over_the_beat_of_another(self) -> None:
        clip = _voice(1, 40)[4 * _SR : 34 * _SR] + _beat(2, 40)[7 * _SR : 37 * _SR]
        (pair,) = self._of(clip)
        self.assertEqual((pair["tracks"], pair["beat"], pair["voice"]), (["a", "b"], "b", "a"))
        self.assertEqual((pair["query_begin"], pair["query_end"]), (0, 30))

    def test_two_whole_songs_give_the_beat_together(self) -> None:
        (pair,) = self._of(_song(1)[4 * _SR : 34 * _SR] + _song(2)[7 * _SR : 37 * _SR])
        self.assertEqual((pair["beat"], pair["voice"]), (None, None))

    def test_songs_that_only_change_over_or_may_not_be_there_are_left_out(self) -> None:
        clip = _song(1)[:30 * _SR]
        self.assertEqual(self._of(clip, [_section("a", 0, 20, 0), _section("b", 12, 30, 0)]), [])
        self.assertEqual(self._of(clip, [_section("a", 0, 30, 0), _section("b", 0, 30, 0, "low")]), [])

    def test_a_missing_original_only_leaves_the_question_open(self) -> None:
        with mock.patch.object(layers, "reference_audio_path", lambda track: None):
            (pair,) = self._of(_song(1)[: 30 * _SR])
        self.assertEqual((pair["beat"], pair["voice"]), (None, None))

    def test_an_original_with_sound_on_one_side_only_is_heard_as_mono(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "left.wav"
            left = _song(3, 12).astype(np.float32)
            sf.write(path, np.stack([left, np.zeros_like(left)], 1), _SR)
            with mock.patch.object(layers, "reference_audio_path", lambda track: path):
                heard = layers._original("left", 0.0, 10.0, _SR)
        self.assertGreater(np.abs(heard[0]).max(), 0.1)
        np.testing.assert_array_equal(heard[0], heard[1])

    def test_a_longer_overlap_keeps_places_that_were_measured(self) -> None:
        short, long = layers._windows(1, 40), layers._windows(1, 80)
        self.assertEqual(short, [6, 12, 18, 24, 30])
        self.assertLessEqual(len(long), 5)
        self.assertTrue({12, 24} <= set(long))


class JudgeTest(unittest.TestCase):
    def test_one_window_is_not_enough(self) -> None:
        self.assertEqual(layers.judge([([0.9, 0.0], [0.0, 0.4], [0.1, 0.2])]), (None, None))

    def test_singing_needs_a_song_that_sings(self) -> None:
        for sung, voice in ((0.2, 1), (0.03, None)):
            windows = [([0.9, 0.0], [0.0, 0.4], [0.1, sung])] * 2
            self.assertEqual(layers.judge(windows), (0, voice))

    def test_a_voice_that_could_be_either_is_not_told(self) -> None:
        self.assertEqual(layers.judge([([0.0, 0.9], [0.3, 0.2], [0.2, 0.2])] * 2), (1, None))


if __name__ == "__main__":
    unittest.main()
