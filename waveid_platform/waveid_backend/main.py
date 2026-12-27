"""
WaveID Backend
================

This module implements a minimal FastAPI application for the WaveID
prototype. The application exposes endpoints for ingesting reference
tracks and identifying unknown audio clips. The heavy lifting (audio
preprocessing, embedding extraction, vector indexing and search) is
encapsulated in service modules.

Run this application with:
    uvicorn waveid_backend.main:app --reload
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from pathlib import Path

import numpy as np
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from .config import (
    API_KEY_CONFIGURED,
    ACOUSTID_CONFIGURED,
    AUDIO_CHECK_TOP_K,
    CORS_ORIGINS,
    DUPLICATE_FIT,
    HOP_SECONDS,
    MAX_DURATION_SECONDS,
    MAX_REFERENCE_SECONDS,
    MAX_REFERENCE_UPLOAD_MB,
    MAX_UPLOAD_MB,
    MODEL_VERSION,
    MOMENT_FIT,
    MONO,
    NORMALIZE,
    PEAK_NOMINEES,
    QUERY_DIR,
    QUERY_TRACK_TOP_K,
    RATE_LIMIT_AUTH,
    RATE_LIMIT_DEFAULT,
    REFERENCE_DIR,
    REQUIRE_API_KEY,
    RESET_ON_STARTUP,
    SAMPLE_RATE,
    SEGMENT_SECONDS,
)
from .middleware.frontend import FrontendMiddleware, built_files
from .middleware.security_headers import SecurityHeadersMiddleware
from .security.auth import verify_api_key_value
from .security.local import require_this_computer
from .security.validation import read_bounded_upload, validate_track_id, validate_upload
from .services import landmarks, mix
from .services.alignment import check_against_audio
from .services.audio_io import excerpt_wav, load_audio_from_bytes
from .services.catalogue import (
    add_segments,
    add_track,
    delete_track,
    get_track,
    list_tracks,
    reference_audio_path,
    reset_state as reset_catalogue,
    update_track_metadata,
)
from .services.confidence import confidence_label
from .services.embedding import extract_embedding
from .services.identify import (
    IdentifyResult,
    identify_soundcloud_url,
    identify_uploaded_file,
    save_upload_to_temp,
)
from .services.chromaprint_id import fpcalc_available
from .services.integrity import damaged_tracks
from .services.layers import Layers
from .services.ranking import match_catalogue
from .services.search import add_reference_embeddings
from .services.search import remove_embeddings
from .services.search import reset_state as reset_search
from .services.segmentation import segment_audio
from .services.song_details import read_details

logger = logging.getLogger(__name__)

limiter = Limiter(key_func=get_remote_address, default_limits=[RATE_LIMIT_DEFAULT])

app = FastAPI(
    title="WaveID Backend",
    version="0.2.0",
    docs_url="/docs",
    redoc_url="/redoc",
)
app.state.limiter = limiter
# Set by `python -m waveid_backend`, which also answers over HTTPS.
app.state.secure_port = None
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Built by `npm run build` in waveid_frontend (not committed).
_STATIC_DIR = Path(__file__).resolve().parent / "static"
app.add_middleware(FrontendMiddleware, static_dir=_STATIC_DIR)
# Added after the frontend so its responses get the security headers too.
app.add_middleware(SecurityHeadersMiddleware)

if CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key"],
    )


@app.on_event("startup")
async def _startup() -> None:
    if API_KEY_CONFIGURED:
        logger.info("API key authentication is configured.")
    elif REQUIRE_API_KEY:
        logger.warning(
            "WAVEID_REQUIRE_API_KEY is true but WAVEID_API_KEY is not set. "
            "Protected routes will return 503."
        )
    else:
        logger.warning(
            "WAVEID_API_KEY is not set. Authentication routes are disabled; "
            "ingest/reset are open (set WAVEID_REQUIRE_API_KEY=true for production)."
        )

    if not RESET_ON_STARTUP:
        damaged = damaged_tracks()
        if damaged:
            logger.warning(
                "%d track(s) have missing or mixed-up fingerprints. Delete all of them, "
                "then add them again. Deleting also removes the stored audio, so copy it "
                "from data/reference first if you have no other copy.\n%s",
                len(damaged),
                "\n".join(f"  {t.filename} ({t.track_id}): {t.problem}" for t in damaged),
            )
        return

    from .config import INDEX_DIR

    for filename in ("catalogue.json", "embeddings.npy", "embedding_ids.json", "landmarks.npz"):
        f = INDEX_DIR / filename
        if f.exists():
            f.unlink()
    reset_catalogue(persist=False)
    reset_search(persist=False)
    landmarks.reset_state()


_ASSETS_DIR = _STATIC_DIR / "assets"
if _ASSETS_DIR.is_dir():
    app.mount("/assets", built_files(_ASSETS_DIR), name="assets")


@app.get("/")
@limiter.limit(RATE_LIMIT_DEFAULT)
async def root(request: Request) -> dict[str, str]:
    """Fallback when the frontend has not been built."""
    return {"message": "WaveID API", "docs": "/docs"}


class DuplicateInfo(BaseModel):
    track_id: str
    filename: str
    title: str = ""
    # How well the new track's audio fits this one's, at most 1.
    fit: float


class IngestResponse(BaseModel):
    message: str
    track_id: str
    num_segments: int
    duration_seconds: float
    duplicate_of: DuplicateInfo | None = None


class CatalogueTrack(BaseModel):
    track_id: str
    filename: str
    num_segments: int
    duration: float
    title: str = ""
    artist: str = ""
    isrc: str = ""
    tags: list[str] = Field(default_factory=list)


class SegmentInfo(BaseModel):
    segment_id: str
    start_time: float
    end_time: float
    embedding_id: str


class TrackDetail(CatalogueTrack):
    segments: list[SegmentInfo]


class TrackMetadataUpdate(BaseModel):
    title: str | None = Field(default=None, max_length=300)
    artist: str | None = Field(default=None, max_length=300)
    isrc: str | None = Field(default=None, max_length=32)
    tags: list[str] | None = None


class SegmentMatch(BaseModel):
    query_start: float
    query_end: float
    ref_start: float
    ref_end: float
    score: float


class TrackPosition(BaseModel):
    # Track time where the clip begins; negative if the clip begins before the track.
    start: float
    # Track seconds per clip second: above 1 means the clip was sped up.
    rate: float
    semitones: int
    # Other start times where the track plays the same audio.
    repeats: list[float] = Field(default_factory=list)


class QueryMatch(BaseModel):
    track_id: str
    filename: str
    score: float
    similarity: float
    coverage: float
    hits: int
    segments: list[SegmentMatch] = Field(default_factory=list)
    match_strength: str = "moderate"
    # How well the clip fits the track's own audio, at most 1; only for the top match,
    # None if they could not be compared.
    fit: float | None = None
    # Exact placement of the clip; None unless the fit is good enough to trust.
    position: TrackPosition | None = None


class QueryResponse(BaseModel):
    query_embedding: list[float]
    matches: list[QueryMatch]
    confidence_gap: float
    confidence_label: str
    query_duration: float = 0.0
    # Top match's similarity lead over the best other track (negative if it trails);
    # None when the catalogue has no other track.
    similarity_gap: float | None = None


class SteadyPart(BaseModel):
    """Part of a section over which the track runs at one speed."""

    query_start: float
    query_end: float
    ref_start: float
    rate: float
    # How well it fits, at most 1.
    fit: float


class MixSection(BaseModel):
    """One stretch of the clip that comes from one track."""

    track_id: str
    filename: str
    query_start: float
    query_end: float
    ref_start: float
    ref_end: float
    rate: float
    semitones: int
    fit: float
    confidence_label: str
    parts: list[SteadyPart] = Field(default_factory=list)


class MixLayer(BaseModel):
    """Two songs that play at once."""

    track_ids: list[str]
    query_start: float
    query_end: float
    # The song that gives the beat, and the one whose singing is heard over it; None where
    # that isn't clear.
    beat: str | None = None
    voice: str | None = None


class MixProgress(BaseModel):
    """One line of the reply to ``POST /query/mix``."""

    query_duration: float
    sections: list[MixSection]
    heard: float  # seconds of the clip listened to so far
    done: bool
    layers: list[MixLayer] = Field(default_factory=list)
    # How loud the clip is along its length, 0 to 1; only on the last line.
    outline: list[float] = Field(default_factory=list)


class AuthVerifyRequest(BaseModel):
    api_key: str = Field(..., min_length=8, max_length=512)


class AuthVerifyResponse(BaseModel):
    authenticated: bool
    message: str


class ExternalLinkOut(BaseModel):
    type: str
    url: str


class SoundCloudSourceOut(BaseModel):
    title: str
    artist: str
    permalink_url: str


class IdentifyCandidateOut(BaseModel):
    score: float
    title: str
    artist: str
    recording_id: str | None = None
    release: str | None = None
    isrc: str | None = None
    links: list[ExternalLinkOut] = Field(default_factory=list)


class IdentifyResponse(BaseModel):
    source_type: str
    duration_seconds: float
    identified: bool
    message: str
    soundcloud: SoundCloudSourceOut | None = None
    candidates: list[IdentifyCandidateOut] = Field(default_factory=list)


class IdentifyStatusResponse(BaseModel):
    acoustid_configured: bool
    fpcalc_available: bool


def _identify_to_response(result: IdentifyResult) -> IdentifyResponse:
    sc = None
    if result.soundcloud is not None:
        sc = SoundCloudSourceOut(
            title=result.soundcloud.title,
            artist=result.soundcloud.artist,
            permalink_url=result.soundcloud.permalink_url,
        )
    return IdentifyResponse(
        source_type=result.source_type,
        duration_seconds=result.duration_seconds,
        identified=result.identified,
        message=result.message,
        soundcloud=sc,
        candidates=[
            IdentifyCandidateOut(
                score=c.score,
                title=c.title,
                artist=c.artist,
                recording_id=c.recording_id,
                release=c.release,
                isrc=c.isrc,
                links=[ExternalLinkOut(type=link.type, url=link.url) for link in c.links],
            )
            for c in result.candidates
        ],
    )


def _require_api_key_when_configured(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None),
) -> None:
    """Require API key only when WAVEID_API_KEY is configured."""
    if not API_KEY_CONFIGURED:
        return
    from .security.auth import _extract_api_key

    provided = _extract_api_key(x_api_key, authorization)
    if not verify_api_key_value(provided):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


_STRENGTH_BY_LABEL = {"high": "strong", "medium": "moderate", "low": "weak"}


_AUDIO_MEDIA_TYPES = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".au": "audio/basic",
}


@app.get("/health")
@limiter.limit(RATE_LIMIT_DEFAULT)
async def health(request: Request) -> dict[str, str | bool | int | None]:
    """Whether the server runs, whether changing the catalogue takes a key, and the port of its
    secure address, if it has one."""
    return {
        "status": "ok",
        "key_needed": API_KEY_CONFIGURED,
        "secure_port": request.app.state.secure_port,
    }


@app.post("/auth/verify", response_model=AuthVerifyResponse)
@limiter.limit(RATE_LIMIT_AUTH)
async def auth_verify(request: Request, body: AuthVerifyRequest) -> AuthVerifyResponse:
    """
    Verify an API key. Limited to 5 attempts per 15 minutes per client IP.
    """
    if not API_KEY_CONFIGURED:
        raise HTTPException(
            status_code=503,
            detail="Authentication is not configured on this server.",
        )

    if verify_api_key_value(body.api_key.strip()):
        return AuthVerifyResponse(authenticated=True, message="API key is valid.")

    raise HTTPException(status_code=401, detail="Invalid API key.")


# Held while the catalogue is changed, and by a mix scan while it reads it off the loop.
_catalogue_lock = threading.Lock()
_PROGRESS_SECONDS = 3.0

# One at a time: preparing an hour-long track takes about 2 GB of memory.
_preparing = threading.Lock()


# Pieces of a new track to look for in the catalogue: how long, and how far in.
_PIECE_SECONDS = 10.0
_PIECE_PLACES = (0.2, 0.5, 0.8)
_SHORTEST_PIECE = 3.0  # anything shorter fits unrelated tracks too easily


def _pieces(waveform: np.ndarray, sr: int) -> list[np.ndarray]:
    """The parts of a new track that ``_detect_duplicate`` looks for. Copies, so that the
    whole track need not be kept."""
    size = int(_PIECE_SECONDS * sr)
    if waveform.size < _SHORTEST_PIECE * sr:
        return []
    if waveform.size <= size:
        return [waveform]
    starts = [int((waveform.size - size) * place) for place in _PIECE_PLACES]
    return [waveform[start : start + size].copy() for start in starts]


def _detect_duplicate(pieces: list[np.ndarray], sr: int) -> DuplicateInfo | None:
    """The existing track that a new one is probably the same recording as, or None.

    ``pieces`` of it are compared with the audio of the likeliest tracks. Most of them
    must fit the same track, so a shared sample or loop is not enough. Runs off the event
    loop, before the new track is stored.
    """
    fits: dict[str, list[float]] = {}
    for piece in pieces:
        # Every track that fits is counted, as the catalogue may already hold two copies.
        heard: list[dict] = []
        with _catalogue_lock:
            mix.identify(piece, sr, heard)
        for one in heard:
            if one["fit"] >= DUPLICATE_FIT:
                fits.setdefault(one["id"], []).append(one["fit"])

    needed = len(pieces) // 2 + 1
    likely = {track_id: found for track_id, found in fits.items() if len(found) >= needed}
    if not likely:
        return None
    best = max(likely, key=lambda track_id: (len(likely[track_id]), sum(likely[track_id])))
    track = get_track(best)
    if track is None:  # deleted in the meantime
        return None
    return DuplicateInfo(
        track_id=best,
        filename=str(track["filename"]),
        title=str(track.get("title") or ""),
        fit=sum(likely[best]) / len(likely[best]),
    )


def _prepare_reference(contents: bytes, filename: str) -> tuple:
    """The slow part of adding a track, run off the event loop. It only reads its
    arguments: the catalogue is changed by the caller, on the loop."""
    with _preparing:
        waveform, sr = load_audio_from_bytes(
            contents,
            filename=filename,
            target_sr=SAMPLE_RATE,
            mono=MONO,
            normalize=NORMALIZE,
            max_duration_seconds=MAX_REFERENCE_SECONDS,
        )
        duration = float(waveform.size / sr) if sr else 0.0
        segments = segment_audio(waveform, sr, SEGMENT_SECONDS, HOP_SECONDS)
        embeddings = [extract_embedding(segment.samples, sr) for segment in segments]
        # Only the times are needed from here on, not every segment's audio.
        times = [(segment.start_time, segment.end_time) for segment in segments]
        peaks = landmarks.fingerprint(waveform, sr)
        return duration, sr, times, embeddings, peaks, _pieces(waveform, sr)


@app.post("/ingest-track", response_model=IngestResponse)
@limiter.limit(RATE_LIMIT_DEFAULT)
async def ingest_track(
    request: Request,
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    artist: str | None = Form(default=None),
    isrc: str | None = Form(default=None),
    tags: str | None = Form(default=None),
) -> IngestResponse:
    """Ingest a reference track into the catalogue."""
    if REQUIRE_API_KEY:
        if not API_KEY_CONFIGURED:
            raise HTTPException(
                status_code=503,
                detail="Authentication is not configured on this server.",
            )
        from .security.auth import _extract_api_key

        provided = _extract_api_key(
            request.headers.get("X-API-Key"),
            request.headers.get("Authorization"),
        )
        if not verify_api_key_value(provided):
            raise HTTPException(status_code=401, detail="Invalid or missing API key.")

    max_bytes = MAX_REFERENCE_UPLOAD_MB * 1024 * 1024
    contents = await read_bounded_upload(file, max_bytes)
    safe_filename = validate_upload(file.filename or "", contents, MAX_REFERENCE_UPLOAD_MB)

    try:
        duration_seconds, sr, times, embeddings, peaks, pieces = await run_in_threadpool(
            _prepare_reference, contents, safe_filename
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Before this track is added, or it would be found to be a duplicate of itself.
    duplicate_of = await run_in_threadpool(_detect_duplicate, pieces, sr)

    details = read_details(contents, safe_filename)
    metadata = {
        "title": title or details.title,
        "artist": artist or details.artist,
        "isrc": isrc or details.isrc,
        "tags": tags or "",
    }
    _catalogue_lock.acquire()
    try:
        track_id = add_track(
            safe_filename,
            duration_seconds,
            sr,
            MODEL_VERSION,
            metadata=metadata,
        )

        embedding_ids = add_reference_embeddings(embeddings)
        segment_records = [
            {
                "start_time": start,
                "end_time": end,
                "embedding_id": embedding_id,
            }
            for (start, end), embedding_id in zip(times, embedding_ids)
        ]
        add_segments(track_id, segment_records)
        landmarks.add_fingerprint(track_id, peaks)

        REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
        ext = Path(safe_filename).suffix.lower()
        reference_path = REFERENCE_DIR / f"{track_id}{ext}"
        reference_path.write_bytes(contents)
    finally:
        _catalogue_lock.release()

    message = f"Ingested {safe_filename}"
    if duplicate_of is not None:
        message += f" (possible duplicate of {duplicate_of.filename})"

    return IngestResponse(
        message=message,
        track_id=track_id,
        num_segments=len(times),
        duration_seconds=duration_seconds,
        duplicate_of=duplicate_of,
    )


@app.get("/identify/status", response_model=IdentifyStatusResponse)
@limiter.limit(RATE_LIMIT_DEFAULT)
async def identify_status(request: Request) -> IdentifyStatusResponse:
    """Report whether global identification of uploads (AcoustID / fpcalc) is configured."""
    return IdentifyStatusResponse(
        acoustid_configured=ACOUSTID_CONFIGURED,
        fpcalc_available=fpcalc_available(),
    )


@app.post("/identify", response_model=IdentifyResponse)
@limiter.limit(RATE_LIMIT_DEFAULT)
async def identify_global(
    request: Request,
    soundcloud_url: str | None = Form(default=None),
    file: UploadFile | None = File(default=None),
) -> IdentifyResponse:
    """
    Identify audio against global music databases (AcoustID / MusicBrainz).

    Provide either a SoundCloud page URL or an uploaded audio file — not both.
    Files are matched by their audio, SoundCloud links by their title and artist.
    """
    has_url = bool(soundcloud_url and soundcloud_url.strip())
    has_file = file is not None and file.filename

    if has_url and has_file:
        raise HTTPException(status_code=400, detail="Provide either soundcloud_url or file, not both.")
    if not has_url and not has_file:
        raise HTTPException(status_code=400, detail="Provide a SoundCloud URL or an audio file.")

    try:
        if has_url:
            result = identify_soundcloud_url(soundcloud_url.strip())
        else:
            max_bytes = MAX_UPLOAD_MB * 1024 * 1024
            contents = await read_bounded_upload(file, max_bytes)
            safe_filename = validate_upload(file.filename or "", contents)
            suffix = Path(safe_filename).suffix or ".mp3"
            temp_path = save_upload_to_temp(contents, suffix)
            try:
                result = identify_uploaded_file(temp_path)
            finally:
                temp_path.unlink(missing_ok=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return _identify_to_response(result)


def _decode_clip(contents: bytes, filename: str) -> tuple[np.ndarray, int]:
    return load_audio_from_bytes(
        contents,
        filename=filename,
        target_sr=SAMPLE_RATE,
        mono=MONO,
        normalize=NORMALIZE,
        max_duration_seconds=MAX_DURATION_SECONDS,
    )


def _embed_clip(waveform: np.ndarray, sr: int) -> tuple[list, list[tuple[float, float]]]:
    """An embedding for each segment of a clip, and when the segment is."""
    segments = segment_audio(waveform, sr, SEGMENT_SECONDS, HOP_SECONDS)
    if not segments:
        return [extract_embedding(waveform, sr)], [(0.0, float(waveform.size / sr) if sr else 0.0)]
    embeddings = [extract_embedding(segment.samples, sr) for segment in segments]
    return embeddings, [(s.start_time, s.end_time) for s in segments]


@app.post("/query", response_model=QueryResponse)
@limiter.limit(RATE_LIMIT_DEFAULT)
async def query_clip(
    request: Request,
    file: UploadFile = File(...),
) -> QueryResponse:
    """Identify an unknown audio clip."""
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    contents = await read_bounded_upload(file, max_bytes)
    safe_filename = validate_upload(file.filename or "", contents)

    # Decoding and embedding a long clip takes a while, so it runs off the event loop.
    try:
        waveform, sr = await run_in_threadpool(_decode_clip, contents, safe_filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    segment_embeddings, query_seg_times = await run_in_threadpool(_embed_clip, waveform, sr)
    query_embedding = np.mean(np.array(segment_embeddings, dtype=float), axis=0).tolist()
    query_duration = query_seg_times[-1][1] if query_seg_times else 0.0

    # Noise and filtering throw the embeddings off, so spectral peaks nominate tracks too.
    nominated = landmarks.nominate(waveform, sr, PEAK_NOMINEES)
    top_rows = match_catalogue(
        segment_embeddings,
        top_k=max(QUERY_TRACK_TOP_K, AUDIO_CHECK_TOP_K),
        always_keep=AUDIO_CHECK_TOP_K,
        include=nominated,
    )
    # The embeddings sometimes rank a similar song first; the audio settles it.
    top_rows, found = check_against_audio(top_rows, waveform, sr, query_seg_times, nominated)
    top_rows = [
        item for idx, item in enumerate(top_rows) if idx == 0 or item["is_near"]
    ][:QUERY_TRACK_TOP_K]

    if top_rows:
        logits = np.array([float(item["score"]) for item in top_rows], dtype=float)
        logits = logits - np.max(logits)
        temperature = 0.01  # blended scores sit close together
        probs = np.exp(logits / temperature)
        denom = float(np.sum(probs))
        confidences = probs / max(denom, 1e-12)
    else:
        confidences = np.array([], dtype=float)

    labels = [
        confidence_label(
            item["similarity"],
            item["margin"],
            item["hits"],
            len(segment_embeddings),
            fit=found.score if found and idx == 0 else None,
            standout=bool(found and idx == 0 and found.standout),
            **(found.cutoffs if found and idx == 0 else {}),
        )
        for idx, item in enumerate(top_rows)
    ]
    # Only the top result can be called the same song.
    strengths = [
        "moderate" if idx > 0 and label == "high" else _STRENGTH_BY_LABEL[label]
        for idx, label in enumerate(labels)
    ]

    matches = [
        QueryMatch(
            track_id=str(item["track_id"]),
            filename=str(item["filename"]),
            score=float(confidences[idx]) if idx < len(confidences) else 0.0,
            similarity=float(item["similarity"]),
            coverage=float(item["coverage"]),
            hits=int(item["hits"]),
            segments=[
                SegmentMatch(
                    query_start=float(query_seg_times[index][0]),
                    query_end=float(query_seg_times[index][1]),
                    ref_start=float(segment["start_time"]),
                    ref_end=float(segment["end_time"]),
                    score=score,
                )
                for index, segment, score in item["segments"]
            ],
            match_strength=strengths[idx],
        )
        for idx, item in enumerate(top_rows)
    ]

    if found:
        matches[0].fit = found.score
    if found and found.placed:
        top = matches[0]
        top.position = TrackPosition(
            start=found.start,
            rate=found.rate,
            semitones=found.semitones,
            repeats=found.repeats,
        )
        # The embeddings may have followed a similar section; use the exact place.
        top.segments = [
            SegmentMatch(
                query_start=begin,
                query_end=end,
                ref_start=max(0.0, found.start + begin * found.rate),
                ref_end=max(0.0, found.start + end * found.rate),
                score=fit,
            )
            for (begin, end), fit in zip(query_seg_times, found.moments)
            # A standout's moments fit no better than the clip as a whole.
            if fit >= min(MOMENT_FIT, found.score)
        ]
        top.hits = len(top.segments)
        top.coverage = top.hits / len(query_seg_times)

    if len(confidences) >= 2:
        confidence_gap = float(confidences[0] - confidences[1])
    elif len(confidences) == 1:
        confidence_gap = float(confidences[0])
    else:
        confidence_gap = 0.0

    return QueryResponse(
        query_embedding=query_embedding,
        matches=matches,
        confidence_gap=confidence_gap,
        confidence_label=labels[0] if labels else "low",
        query_duration=float(query_duration),
        similarity_gap=top_rows[0]["margin"] if top_rows else None,
    )


@app.post("/query/mix", response_class=StreamingResponse)
@limiter.limit(RATE_LIMIT_DEFAULT)
async def query_mix(request: Request, file: UploadFile = File(...)) -> StreamingResponse:
    """List every catalogue track heard in a clip, such as a DJ mix, and when."""
    contents = await read_bounded_upload(file, MAX_UPLOAD_MB * 1024 * 1024)
    safe_filename = validate_upload(file.filename or "", contents)
    try:
        waveform, sr = await run_in_threadpool(_decode_clip, contents, safe_filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    duration = float(waveform.size / sr)
    return StreamingResponse(
        _scan_lines(request, waveform, sr), media_type="application/x-ndjson"
    )


async def _scan_lines(request: Request, waveform: np.ndarray, sr: int):
    """Scan a clip, one JSON line at a time: what has been heard so far every few
    seconds, then the finished list with ``done`` true."""
    duration = float(waveform.size / sr)
    answers: list = []
    hits: list = []  # weak fits, which count if they line up
    known: dict = {}  # windows compared while looking for repeated phrases
    layers = Layers(waveform, sr)
    steps = mix.scan(waveform, sr, hits=hits)

    def step():
        with _catalogue_lock:
            return next(steps, None)

    told = time.monotonic()
    # An empty line first, so the page has a reply to read from the start.
    yield _mix_line([], [], 0.0, duration)
    # Windows are searched off the event loop, or uploads would crawl during a long scan.
    while (answer := await run_in_threadpool(step)) is not None:
        answers.append(answer)
        if await request.is_disconnected():
            return  # nobody is waiting for the rest
        if time.monotonic() - told >= _PROGRESS_SECONDS:
            told = time.monotonic()
            found = mix.add_weak(mix.merge_overlaps(mix.join(answers)), hits)
            heard = waveform[: int(answer[1] * sr)]
            found, there = await run_in_threadpool(mix.with_repeats, found, hits, heard, sr, known)
            found = mix.with_parts(found, answers, there)
            together = await run_in_threadpool(layers.of, found)
            yield _mix_line(_mix_sections(found, answers), together, answer[1], duration)
    found = await run_in_threadpool(mix.sections, answers, waveform, sr, hits, known)
    found = mix.with_parts(found, answers, hits)
    together = await run_in_threadpool(layers.of, found)
    outline = await run_in_threadpool(_outline, waveform)
    yield _mix_line(_mix_sections(found, answers), together, duration, duration, True, outline)


def _outline(waveform: np.ndarray, parts: int = 300) -> list[float]:
    """How loud each part of a clip is next to its loudest, to draw it by."""
    edges = np.linspace(0, waveform.size, min(parts, waveform.size) + 1).astype(int)
    loud = [float(np.sqrt(np.mean(np.square(waveform[a:b])))) for a, b in zip(edges, edges[1:])]
    top = max(loud, default=0.0) or 1.0
    return [round(value / top, 2) for value in loud]


def _mix_line(
    sections: list[MixSection],
    layers: list[dict],
    heard: float,
    duration: float,
    done: bool = False,
    outline: list[float] | None = None,
) -> str:
    progress = MixProgress(
        query_duration=duration,
        sections=sections,
        heard=heard,
        done=done,
        layers=[
            MixLayer(
                track_ids=pair["tracks"],
                query_start=pair["query_begin"],
                query_end=pair["query_end"],
                beat=pair["beat"],
                voice=pair["voice"],
            )
            for pair in layers
        ],
        outline=outline or [],
    )
    return progress.model_dump_json() + "\n"


def _mix_sections(found: list[dict], answers: list) -> list[MixSection]:
    names = {a["id"]: a["filename"] for _, _, a in answers if a}
    return [
        MixSection(
            track_id=s["reference_id"],
            filename=names.get(s["reference_id"]) or s["filename"],
            query_start=s["query_begin"],
            query_end=s["query_end"],
            ref_start=max(0.0, s["reference_begin"]),
            ref_end=max(0.0, s["reference_end"]),
            rate=s["rate"],
            semitones=s["semitones"],
            fit=s["fit"],
            confidence_label=s["confidence"],
            parts=[
                SteadyPart(
                    query_start=part["query_begin"],
                    query_end=part["query_end"],
                    ref_start=part["reference_begin"],
                    rate=part["rate"],
                    fit=part["fit"],
                )
                for part in s["parts"]
            ],
        )
        for s in found
    ]


@app.get("/catalogue", response_model=list[CatalogueTrack])
@limiter.limit(RATE_LIMIT_DEFAULT)
async def catalogue(request: Request) -> list[CatalogueTrack]:
    """List ingested tracks and segment counts."""
    return list_tracks()


@app.get("/catalogue/{track_id}", response_model=TrackDetail)
@limiter.limit(RATE_LIMIT_DEFAULT)
async def catalogue_track(request: Request, track_id: str) -> TrackDetail:
    """Get metadata and segment list for a track."""
    safe_id = validate_track_id(track_id)
    track = get_track(safe_id)
    if track is None:
        raise HTTPException(status_code=404, detail="Track not found.")
    return track


@app.get("/catalogue/{track_id}/audio")
@limiter.limit(RATE_LIMIT_DEFAULT)
async def stream_catalogue_audio(
    request: Request,
    track_id: str,
    start: float = Query(default=0.0, ge=0.0, allow_inf_nan=False),
    duration: float | None = Query(default=None, gt=0.0, allow_inf_nan=False),
):
    """Stream the stored reference audio for a catalogue track, or with ``duration``
    just that stretch of it from ``start``, as WAV."""
    from fastapi.responses import FileResponse

    safe_id = validate_track_id(track_id)
    if get_track(safe_id) is None:
        raise HTTPException(status_code=404, detail="Track not found.")

    ref = reference_audio_path(safe_id)
    if ref is None:
        raise HTTPException(status_code=404, detail="Reference audio not found.")
    if duration is not None:
        # Room for the longest clip played back at the fastest speed it can be matched at.
        duration = min(duration, MAX_DURATION_SECONDS * 1.3)
        try:
            return Response(excerpt_wav(ref, start, duration), media_type="audio/wav")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    media_type = _AUDIO_MEDIA_TYPES.get(ref.suffix.lower(), "application/octet-stream")
    return FileResponse(ref, media_type=media_type, filename=ref.name)


@app.patch("/catalogue/{track_id}", response_model=TrackDetail)
@limiter.limit(RATE_LIMIT_DEFAULT)
async def update_catalogue_track(
    request: Request,
    track_id: str,
    body: TrackMetadataUpdate,
    _: None = Depends(_require_api_key_when_configured),
) -> TrackDetail:
    """Update editable metadata (title, artist, ISRC, tags) for a track."""
    safe_id = validate_track_id(track_id)
    provided = body.model_dump(exclude_none=True)
    updated = update_track_metadata(safe_id, provided)
    if updated is None:
        raise HTTPException(status_code=404, detail="Track not found.")
    return updated


@app.delete("/catalogue/{track_id}")
@limiter.limit(RATE_LIMIT_DEFAULT)
async def delete_catalogue_track(
    request: Request,
    track_id: str,
    _: None = Depends(_require_api_key_when_configured),
) -> dict[str, str | int]:
    """Delete a single track, its segments, embeddings, and stored audio."""
    safe_id = validate_track_id(track_id)
    with _catalogue_lock:
        summary = delete_track(safe_id)
        if summary is None:
            raise HTTPException(status_code=404, detail="Track not found.")

        embedding_ids = [str(e) for e in summary.get("embedding_ids", [])]
        removed = remove_embeddings(embedding_ids)
        landmarks.remove_track(safe_id)

        if REFERENCE_DIR.exists():
            for ref in REFERENCE_DIR.glob(f"{safe_id}.*"):
                if ref.is_file():
                    ref.unlink()

    return {
        "message": f"Deleted {summary.get('filename', safe_id)}",
        "track_id": safe_id,
        "removed_embeddings": removed,
    }


@app.post("/reset-catalogue")
@limiter.limit(RATE_LIMIT_DEFAULT)
async def reset_catalogue_endpoint(
    request: Request,
    _: None = Depends(_require_api_key_when_configured),
    __: None = Depends(require_this_computer),
) -> dict[str, str]:
    """Wipe all ingested tracks and embeddings. Only from the computer the server runs on,
    and with its API key if it has one."""
    with _catalogue_lock:
        reset_catalogue(persist=True)
        reset_search(persist=True)
        landmarks.reset_state(persist=True)
        # Clips are no longer kept, but earlier versions stored every one.
        for folder in (REFERENCE_DIR, QUERY_DIR):
            if folder.exists():
                for f in folder.iterdir():
                    if f.is_file():
                        f.unlink()
    return {"message": "Catalogue cleared."}
