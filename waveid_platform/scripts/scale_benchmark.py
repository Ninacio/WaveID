"""
Time uploads and queries on catalogues of generated tracks.

    python -m scripts.scale_benchmark --cache /path/outside/the/repo --sizes 1000 10000

Each catalogue is built in a temporary folder, so the app's own one is never touched.
The tracks are random notes and noise bursts. Their fingerprints and audio are kept in
``--cache`` (about 1 MB a track) and reused by later runs; delete it after changing how
fingerprints are made. A cache on the same disk as the temporary folder saves copying
the audio.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import statistics
import time
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import soundfile as sf

from waveid_backend.config import HOP_SECONDS, SAMPLE_RATE, SEGMENT_SECONDS

_SECONDS = 30
_CHUNK = 250
_QUERY_SECONDS = 8
_REPEATS = 5


def generate(seed: int) -> np.ndarray:
    """A track of random notes with harmonics and noise bursts."""
    rng = np.random.default_rng(seed)
    audio = np.zeros(_SECONDS * SAMPLE_RATE, np.float32)
    for _ in range(3):  # voices
        start = 0
        while start < len(audio):
            length = min(int(rng.uniform(0.15, 0.6) * SAMPLE_RATE), len(audio) - start)
            clock = np.arange(length) / SAMPLE_RATE
            pitch = 110 * 2 ** (rng.integers(0, 48) / 12)
            note = sum(np.sin(2 * np.pi * pitch * h * clock) / h**1.5 for h in range(1, 5))
            audio[start : start + length] += (note * np.exp(-clock * rng.uniform(1, 8))).astype(
                np.float32
            )
            start += length
    for start in range(0, len(audio) - 800, SAMPLE_RATE // 2):
        audio[start : start + 800] += (rng.standard_normal(800) * np.linspace(1, 0, 800)).astype(
            np.float32
        )
    return audio / np.abs(audio).max()


def _wav(audio: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def _decoded(seed: int) -> np.ndarray:
    """The track as the app would hear it after an upload."""
    from waveid_backend.services.audio_io import load_audio_from_bytes

    return load_audio_from_bytes(_wav(generate(seed)), "t.wav", SAMPLE_RATE)[0]


def _fingerprint_chunk(job: tuple[int, str]) -> None:
    import torch

    from waveid_backend.services import landmarks
    from waveid_backend.services.embedding import extract_embedding
    from waveid_backend.services.segmentation import segment_audio

    first, path = job
    torch.set_num_threads(1)
    embeddings, pairs = [], {}
    for seed in range(first, first + _CHUNK):
        _reference(Path(path).parent, seed).write_bytes(_wav(generate(seed)))
        audio = _decoded(seed)
        segments = segment_audio(audio, SAMPLE_RATE, SEGMENT_SECONDS, HOP_SECONDS)
        embeddings.append([extract_embedding(s.samples, SAMPLE_RATE) for s in segments])
        pairs[f"p{seed}"] = landmarks.fingerprint(audio, SAMPLE_RATE)
    np.savez(path, embeddings=np.array(embeddings, np.float32), **pairs)


def _reference(cache: Path, seed: int) -> Path:
    return cache / "audio" / f"{seed}.wav"


def build_cache(cache: Path, count: int, workers: int) -> None:
    (cache / "audio").mkdir(parents=True, exist_ok=True)
    jobs = [(first, str(cache / f"{first:06d}.npz")) for first in range(0, count, _CHUNK)]
    jobs = [job for job in jobs if not Path(job[1]).exists()]
    if jobs:
        with get_context("spawn").Pool(workers) as pool:
            pool.map(_fingerprint_chunk, jobs, chunksize=1)


def populate(cache: Path, count: int) -> None:
    """Fill the (temporary) catalogue with the first ``count`` generated tracks."""
    from waveid_backend.services import catalogue, landmarks, search

    catalogue.REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    for first in range(0, count, _CHUNK):
        with np.load(cache / f"{first:06d}.npz") as stored:
            for row, seed in enumerate(range(first, min(first + _CHUNK, count))):
                track_id = f"{seed:032x}"
                catalogue._tracks[track_id] = {
                    "track_id": track_id,
                    "filename": f"generated_{seed}.wav",
                    "duration": float(_SECONDS),
                    "sample_rate": SAMPLE_RATE,
                    "model_version": "contrastive-v1",
                    "title": "",
                    "artist": "",
                    "isrc": "",
                    "tags": [],
                }
                catalogue._track_segments[track_id] = []
                for index, vector in enumerate(stored["embeddings"][row]):
                    segment_id = f"{seed:024x}{index:08x}"
                    catalogue._segments[segment_id] = {
                        "segment_id": segment_id,
                        "track_id": track_id,
                        "start_time": index * HOP_SECONDS,
                        "end_time": index * HOP_SECONDS + SEGMENT_SECONDS,
                        "embedding_id": f"emb_{segment_id}",
                    }
                    catalogue._track_segments[track_id].append(segment_id)
                    search._embeddings.append(vector.astype(float))
                    search._identifiers.append(f"emb_{segment_id}")
                landmarks._tracks[track_id] = stored[f"p{seed}"]
                stored_audio = catalogue.REFERENCE_DIR / f"{track_id}.wav"
                try:
                    os.link(_reference(cache, seed), stored_audio)
                except OSError:  # another disk
                    stored_audio.write_bytes(_reference(cache, seed).read_bytes())
    catalogue._save_state()
    search._save_state()
    landmarks._save_state()


class Stages:
    """Time the functions that the API handlers call."""

    def __init__(self) -> None:
        self.times: dict[str, float] = defaultdict(float)

    def wrap(self, owner, name: str) -> None:
        original = getattr(owner, name)

        label = f"{owner.__name__.rsplit('.', 1)[-1]}.{name}"

        def timed(*args, **kwargs):
            begin = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                self.times[label] += time.perf_counter() - begin

        setattr(owner, name, timed)

    def take(self) -> dict[str, float]:
        taken, self.times = dict(self.times), defaultdict(float)
        return taken


def _summary(runs: list[dict[str, float]]) -> dict[str, float]:
    names = dict.fromkeys(name for run in runs for name in run)
    return {name: round(statistics.median(run.get(name, 0.0) for run in runs), 4) for name in names}


def measure(cache: Path, count: int) -> dict:
    from fastapi.testclient import TestClient

    from scripts.isolated_index import isolated_index
    from waveid_backend import main
    from waveid_backend.services import catalogue, landmarks, search

    stages = Stages()
    for name in (
        "load_audio_from_bytes",
        "extract_embedding",
        "_detect_duplicate",
        "add_track",
        "add_reference_embeddings",
        "add_segments",
        "match_catalogue",
        "check_against_audio",
    ):
        stages.wrap(main, name)
    stages.wrap(landmarks, "add_track")
    stages.wrap(landmarks, "nominate")

    main.limiter.enabled = False
    client = TestClient(main.app)

    def post(url: str, audio: np.ndarray) -> tuple[dict, dict[str, float]]:
        stages.take()
        begin = time.perf_counter()
        response = client.post(url, files={"file": ("clip.wav", _wav(audio), "audio/wav")})
        total = time.perf_counter() - begin
        response.raise_for_status()
        return response.json(), {"total": total, **stages.take()}

    result: dict = {"tracks": count}
    before = main.REFERENCE_DIR, main.QUERY_DIR
    with isolated_index():
        main.REFERENCE_DIR = catalogue.REFERENCE_DIR
        main.QUERY_DIR = catalogue.INDEX_DIR / "query"
        try:
            populate(cache, count)
            result["index_megabytes"] = {
                path.name: round(path.stat().st_size / 1e6, 1)
                for path in sorted(catalogue.INDEX_DIR.glob("*.*"))
            }

            # As after a restart: the first query reads the index from disk.
            for module in (catalogue, search, landmarks):
                module.reset_state()
                module._loaded = False
            start = _QUERY_SECONDS * SAMPLE_RATE
            clips = [
                (seed, generate(seed)[start : 2 * start])
                for seed in np.linspace(0, count - 1, _REPEATS).astype(int)
            ]
            _, result["first_query"] = post("/query", clips[0][1])
            runs, right = [], 0
            for seed, clip in clips:
                answer, times = post("/query", clip)
                runs.append(times)
                right += answer["matches"][0]["filename"] == f"generated_{seed}.wav"
            result["query"] = _summary(runs)
            result["right"] = f"{right}/{len(clips)}"

            uploads, queries = [], []
            for i in range(_REPEATS):
                uploads.append(post("/ingest-track", generate(10**6 + i))[1])
                queries.append(post("/query", clips[i][1])[1])
            result["ingest"] = _summary(uploads)
            result["query_after_upload"] = _summary(queries)
        finally:
            main.REFERENCE_DIR, main.QUERY_DIR = before
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--cache", type=Path, required=True, help="Folder for fingerprints.")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, help="Also save the results as JSON.")
    args = parser.parse_args()
    if args.workers > 6 or any(size % _CHUNK for size in args.sizes):
        parser.error(f"use at most 6 workers, and sizes that are multiples of {_CHUNK}")

    build_cache(args.cache, max(args.sizes), args.workers)
    results = [measure(args.cache, size) for size in args.sizes]
    text = json.dumps(results, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
