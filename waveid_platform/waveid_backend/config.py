"""
WaveID configuration
--------------------

Centralises project paths and tunable parameters so that
code does not rely on hardcoded file locations.

Settings, including sensitive values (API keys, secrets), come from
environment variables or from `waveid_platform/.env`. Real environment
variables win over the file. See `.env.example` for the variables.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Project root (waveid_platform)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Must run before any os.getenv below. It fills os.environ, so libraries that read
# their own variables (pyacoustid reads FPCALC) see the file's values too.
load_dotenv(PROJECT_ROOT / ".env")

# The model's threads otherwise keep spinning for a while after each use, which takes
# cores from the audio check. Read when PyTorch is first imported.
os.environ.setdefault("KMP_BLOCKTIME", "0")

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
REFERENCE_DIR = DATA_DIR / "reference"
QUERY_DIR = DATA_DIR / "query"
INDEX_DIR = DATA_DIR / "index"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"

# Audio ingestion defaults
SAMPLE_RATE = int(os.getenv("WAVEID_SAMPLE_RATE", "16000"))
MONO = os.getenv("WAVEID_MONO", "true").lower() in {"1", "true", "yes"}
NORMALIZE = os.getenv("WAVEID_NORMALIZE", "true").lower() in {"1", "true", "yes"}
SEGMENT_SECONDS = float(os.getenv("WAVEID_SEGMENT_SECONDS", "2.0"))
HOP_SECONDS = float(os.getenv("WAVEID_HOP_SECONDS", "1.0"))
# Longest clip to identify, and the largest file to upload for it.
MAX_DURATION_SECONDS = float(os.getenv("WAVEID_MAX_DURATION_SECONDS", str(60 * 60)))
MAX_UPLOAD_MB = int(os.getenv("WAVEID_MAX_UPLOAD_MB", "150"))
# The same for reference tracks, which may be much longer (albums, mixes, broadcasts).
# 150 MB holds an hour of MP3 at 320 kbit/s.
MAX_REFERENCE_SECONDS = float(
    os.getenv("WAVEID_MAX_REFERENCE_SECONDS", str(max(60 * 60, MAX_DURATION_SECONDS)))
)
MAX_REFERENCE_UPLOAD_MB = int(
    os.getenv("WAVEID_MAX_REFERENCE_UPLOAD_MB", str(max(150, MAX_UPLOAD_MB)))
)
MAX_FILENAME_LENGTH = int(os.getenv("WAVEID_MAX_FILENAME_LENGTH", "255"))
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".au"}

# Embedding defaults
EMBEDDING_DIM = int(os.getenv("WAVEID_EMBEDDING_DIM", "128"))
MFCC_COEFFS = int(os.getenv("WAVEID_MFCC_COEFFS", "20"))
MODEL_VERSION = os.getenv("WAVEID_MODEL_VERSION", "contrastive-v1")
CONTRASTIVE_MODEL_PATH = Path(
    os.getenv(
        "WAVEID_CONTRASTIVE_MODEL_PATH",
        str(DATA_DIR / "models" / "contrastive_encoder.pt"),
    )
)

# Query/search defaults
QUERY_TRACK_TOP_K = int(os.getenv("WAVEID_QUERY_TRACK_TOP_K", "5"))
QUERY_EMBEDDING_TOP_K = int(os.getenv("WAVEID_QUERY_EMBEDDING_TOP_K", "5"))
MIN_TRACK_SCORE = float(os.getenv("WAVEID_MIN_TRACK_SCORE", "0.15"))
# Ranking (see services/ranking.py): weight of the nearest-neighbour score blended
# into the timing score, and how many segments to follow before re-aligning.
HIT_SCORE_WEIGHT = float(os.getenv("WAVEID_HIT_SCORE_WEIGHT", "0.1"))
PATH_WINDOW_SEGMENTS = int(os.getenv("WAVEID_PATH_WINDOW_SEGMENTS", "20"))

# Confidence labels (see services/confidence.py). Tuned on altered 3-20 s clips, with
# and without the right song in the catalogue; re-check if the model or ranking changes.
# Similarity lead over every other track, and the similarity it needs to count.
CONFIDENT_LEAD = float(os.getenv("WAVEID_CONFIDENT_LEAD", "0.02"))
PROBABLE_LEAD = float(os.getenv("WAVEID_PROBABLE_LEAD", "0.035"))
LEAD_SIMILARITY = float(os.getenv("WAVEID_LEAD_SIMILARITY", "0.94"))
# Share of segments that must also line up before a lead can mean "high".
MIN_LEAD_ALIGNMENT = float(os.getenv("WAVEID_MIN_LEAD_ALIGNMENT", "0.35"))
# Share of lined-up segments that is enough without a lead, and the similarity it needs.
CONFIDENT_ALIGNMENT = float(os.getenv("WAVEID_CONFIDENT_ALIGNMENT", "0.70"))
PROBABLE_ALIGNMENT = float(os.getenv("WAVEID_PROBABLE_ALIGNMENT", "0.60"))
ALIGNED_SIMILARITY = float(os.getenv("WAVEID_ALIGNED_SIMILARITY", "0.95"))

# Fit of the clip against the track's own audio (see services/alignment.py). In
# testing, other songs stayed below 0.33 (0.54 for clips of about 1 s) and 97% of
# right ones were above 0.55.
# Fit needed to report a time and call a match at least "medium", then "high".
PLACED_FIT = float(os.getenv("WAVEID_PLACED_FIT", "0.45"))
CONFIDENT_FIT = float(os.getenv("WAVEID_CONFIDENT_FIT", "0.55"))
# Clips of one or two seconds fit unrelated tracks better, more so the longer the track.
# "Medium" then needs SHORT_FIT, less SHORT_FIT_CLIP_DROP times the log of the clip's
# seconds, plus SHORT_FIT_TRACK_RISE times the log of the track's length over 30 s, if
# that is above PLACED_FIT, and "high" at least SHORT_FIT_MARGIN more. It changes
# nothing for clips of 3 s or more against tracks of up to 10 minutes. Measured with
# scripts/fit_by_length.py: about 1 unrelated track in 1,000 fits better than this.
SHORT_FIT = float(os.getenv("WAVEID_SHORT_FIT", "0.51"))
SHORT_FIT_CLIP_DROP = float(os.getenv("WAVEID_SHORT_FIT_CLIP_DROP", "0.12"))
SHORT_FIT_TRACK_RISE = float(os.getenv("WAVEID_SHORT_FIT_TRACK_RISE", "0.024"))
SHORT_FIT_MARGIN = float(os.getenv("WAVEID_SHORT_FIT_MARGIN", "0.05"))
# Noise can pull the right track's fit below PLACED_FIT. It still counts, as "medium",
# if it reaches this, is this many times every other track's fit, and there are enough
# others to judge that by.
STANDOUT_FIT = float(os.getenv("WAVEID_STANDOUT_FIT", "0.3"))
STANDOUT_RATIO = float(os.getenv("WAVEID_STANDOUT_RATIO", "2.0"))
STANDOUT_OTHERS = int(os.getenv("WAVEID_STANDOUT_OTHERS", "4"))
# How many of the best-ranked tracks to compare with the clip. On 155 songs, 5 put
# the right one first for 84% of altered clips, against 74% for 1 and 90% for 10.
AUDIO_CHECK_TOP_K = int(os.getenv("WAVEID_AUDIO_CHECK_TOP_K", "5"))
# How many more to compare that share the most spectral peaks with the clip
# (see services/landmarks.py).
PEAK_NOMINEES = int(os.getenv("WAVEID_PEAK_NOMINEES", "3"))
# Fit a single two-second moment needs to count as lined up.
MOMENT_FIT = float(os.getenv("WAVEID_MOMENT_FIT", "0.4"))

# Duplicate detection: when ingesting, warn if an existing track exceeds this
# average similarity against the new track's sampled segments.
DUPLICATE_THRESHOLD = float(os.getenv("WAVEID_DUPLICATE_THRESHOLD", "0.9"))
# Max segments sampled from a new track when checking for duplicates.
DUPLICATE_SAMPLE_SEGMENTS = int(os.getenv("WAVEID_DUPLICATE_SAMPLE_SEGMENTS", "32"))

# Security / auth (never commit real values; use .env locally)
API_KEY: str = os.getenv("WAVEID_API_KEY", "").strip()
API_KEY_CONFIGURED: bool = bool(API_KEY)
# When true, ingest and reset require a valid API key.
REQUIRE_API_KEY: bool = os.getenv("WAVEID_REQUIRE_API_KEY", "false").lower() in {
    "1",
    "true",
    "yes",
}
# Wipe catalogue on startup. Off by default so ingested tracks survive restarts.
RESET_ON_STARTUP: bool = os.getenv("WAVEID_RESET_ON_STARTUP", "false").lower() in {
    "1",
    "true",
    "yes",
}

# Rate limiting (slowapi format strings)
RATE_LIMIT_DEFAULT: str = os.getenv("WAVEID_RATE_LIMIT_DEFAULT", "100/minute")
RATE_LIMIT_AUTH: str = os.getenv("WAVEID_RATE_LIMIT_AUTH", "5/15minutes")

# CORS: comma-separated origins, empty = same-origin only (no CORS middleware)
CORS_ORIGINS: list[str] = [
    origin.strip()
    for origin in os.getenv("WAVEID_CORS_ORIGINS", "").split(",")
    if origin.strip()
]

# External tool paths (optional; no secrets)
FPCALC_PATH: str = os.getenv("FPCALC", "fpcalc")

# Global audio identification (AcoustID + MusicBrainz)
ACOUSTID_API_KEY: str = os.getenv("WAVEID_ACOUSTID_API_KEY", "").strip()
ACOUSTID_CONFIGURED: bool = bool(ACOUSTID_API_KEY)
