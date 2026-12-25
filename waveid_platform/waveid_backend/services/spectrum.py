"""
The short-time Fourier transform, a stretch at a time.

A whole hour's transform takes several gigabytes, but what is made from it is small, so
callers reduce each stretch before the next one is computed.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np
from scipy.signal import stft

_BLOCK_FRAMES = 4096


def stft_blocks(
    waveform: np.ndarray, sr: int, frame: int, hop: int
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Frequencies and spectrum of consecutive stretches. Joined, the spectra equal
    ``scipy.signal.stft(..., padded=True)`` of the whole waveform."""
    settings = dict(nperseg=frame, noverlap=frame - hop)
    if len(waveform) < frame:  # scipy shortens the frame itself
        freqs, _, spectrum = stft(waveform, sr, padded=True, **settings)
        yield freqs, spectrum
        return
    # The same zeros scipy adds: half a frame at each end, then up to a whole frame.
    extra = (-len(waveform) % hop) % frame
    padded = np.pad(waveform, (frame // 2, frame // 2 + extra))
    count = (len(padded) - frame) // hop + 1
    for first in range(0, count, _BLOCK_FRAMES):
        last = min(first + _BLOCK_FRAMES, count)
        freqs, _, spectrum = stft(
            padded[first * hop : (last - 1) * hop + frame],
            sr,
            boundary=None,
            padded=False,
            **settings,
        )
        yield freqs, spectrum
