"""
Audio I/O utilities.

Handles decoding from bytes, mono conversion, resampling and optional
normalisation for ingestion and query pipelines.
"""

from __future__ import annotations

import io
import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from pydub import AudioSegment


_BLOCK_FRAMES = 1 << 20


def _describe(seconds: float) -> str:
    return f"{seconds / 60:g} minutes" if seconds >= 60 else f"{seconds:g} seconds"


# What ffmpeg calls the formats it decodes here. It is told which, so that a file that
# only claims to be one of them is not opened as something else.
_FFMPEG_FORMATS = {".mp3": "mp3", ".m4a": "mp4"}


def _ffmpeg_to_wav(source: Path, target: Path, start: float, seconds: float | None) -> None:
    """Decode to 16-bit WAV at the file's own rate and channels, ``seconds`` at most."""
    form = _FFMPEG_FORMATS[source.suffix.lower()]
    opened = ["-f", form, "-i", str(source)]
    jump = ["-ss", str(start)] if start else []
    command = [AudioSegment.converter, "-v", "error", "-y"]
    # An M4A lists where every moment is, so ffmpeg can go straight to one. In an MP3 it
    # would have to guess, so there it decodes up to it.
    command += jump + opened if form == "mp4" else opened + jump
    command += ["-vn", "-acodec", "pcm_s16le"]
    if seconds is not None:
        command += ["-t", str(seconds)]
    if subprocess.run([*command, str(target)], capture_output=True).returncode:
        raise ValueError("Could not decode the audio file.")


def _read_waveform(source, mono: bool, limit: float | None) -> tuple[np.ndarray, int]:
    """Read in blocks, downmixing as they arrive, so that a long file needs little more
    memory than its result. The length is checked before anything is read."""
    try:
        with sf.SoundFile(source) as audio:
            sr, frames = audio.samplerate, audio.frames
            if limit is not None and frames > limit * sr:
                raise ValueError(f"Audio is longer than the limit of {_describe(limit)}.")
            channels = 1 if mono else audio.channels
            waveform = np.empty((frames, channels), dtype=np.float32)
            done = 0
            for block in audio.blocks(_BLOCK_FRAMES, dtype="float32", always_2d=True):
                if mono:
                    block = block.mean(axis=1, keepdims=True)
                waveform[done : done + len(block)] = block
                done += len(block)
    except sf.LibsndfileError as exc:
        raise ValueError("Could not decode the audio file.") from exc
    waveform = waveform[:done]
    return (waveform[:, 0] if channels == 1 else waveform), sr


def excerpt_wav(path: Path, start: float, seconds: float) -> bytes:
    """``seconds`` of an audio file from ``start``, as a WAV file."""
    try:
        # libsndfile jumps straight there, even in an MP3; ffmpeg would decode up to it.
        with sf.SoundFile(path) as audio:
            audio.seek(min(int(start * audio.samplerate), audio.frames))
            samples = audio.read(int(seconds * audio.samplerate), dtype="float32")
            out = io.BytesIO()
            sf.write(out, samples, audio.samplerate, format="WAV", subtype="PCM_16")
        return out.getvalue()
    except sf.LibsndfileError as exc:
        # libsndfile can't read M4A, and older versions of it no MP3 either.
        if path.suffix.lower() not in _FFMPEG_FORMATS:
            raise ValueError("Could not decode the audio file.") from exc
    with tempfile.TemporaryDirectory(prefix="waveid_audio_") as folder:
        target = Path(folder) / "excerpt.wav"
        _ffmpeg_to_wav(path, target, start, seconds)
        return target.read_bytes()


def load_audio_from_bytes(
    contents: bytes,
    filename: str,
    target_sr: int,
    mono: bool = True,
    normalise: bool = True,
    max_duration_seconds: float | None = None,
    *,
    normalize: bool | None = None,
) -> tuple[np.ndarray, int]:
    """Decode audio bytes into a waveform.

    Args:
        contents: Raw file bytes.
        filename: Original filename (used to infer format).
        target_sr: Target sampling rate.
        mono: Whether to downmix to mono.
        normalise: Whether to peak-normalise the waveform.
        max_duration_seconds: Optional maximum allowed duration.

    Returns:
        Tuple of (waveform, sample_rate).
    """
    if not contents:
        raise ValueError("Uploaded file is empty.")

    # Decode the file bytes into a waveform, handling MP3 and M4A separately
    ext = Path(filename).suffix.lower()
    if ext in (".wav", ".au"):
        waveform, sr = _read_waveform(io.BytesIO(contents), mono, max_duration_seconds)
    elif ext in _FFMPEG_FORMATS:
        # ffmpeg decodes these to a temporary WAV. It stops just past the limit, so that
        # a small file holding hours of audio is not decoded in full.
        with tempfile.TemporaryDirectory(prefix="waveid_audio_") as folder:
            source, target = Path(folder) / f"in{ext}", Path(folder) / "out.wav"
            source.write_bytes(contents)
            cap = None if max_duration_seconds is None else max_duration_seconds + 1
            _ffmpeg_to_wav(source, target, 0, cap)
            waveform, sr = _read_waveform(target, mono, max_duration_seconds)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")

    # Resample to the target rate if needed (all processing uses a fixed 16 kHz)
    if sr != target_sr:
        waveform = librosa.resample(y=waveform, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    if normalize is not None:
        normalise = normalize

    # Peak-normalise: scale so the loudest sample is 1.0
    if normalise:
        peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
        if peak > 0:
            waveform = waveform / peak

    return waveform.astype(np.float32), sr
