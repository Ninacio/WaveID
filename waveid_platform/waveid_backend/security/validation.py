"""
Input validation and sanitisation for uploads and path parameters.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import PurePosixPath

from fastapi import HTTPException, UploadFile

from ..config import ALLOWED_EXTENSIONS, MAX_FILENAME_LENGTH, MAX_UPLOAD_MB

# Titles come in every language, so a name may hold anything but these and control characters.
_UNSAFE_IN_FILENAME = set('<>"|*\\`')
# track_id values are uuid4().hex (32 lowercase hex chars).
_TRACK_ID_RE = re.compile(r"^[a-f0-9]{32}$")

# Magic-byte signatures for allowed audio formats.
_MAGIC_SIGNATURES: dict[str, tuple[bytes, ...]] = {
    ".wav": (b"RIFF",),
    ".mp3": (b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2", b"\xff\xfa"),
    ".m4a": (b"ftyp",),
    ".au": (b".snd",),
}


def _is_safe(char: str) -> bool:
    kind = unicodedata.category(char)
    return char not in _UNSAFE_IN_FILENAME and kind[0] != "C" and kind not in ("Zl", "Zp")


def sanitize_filename(raw: str | None) -> str:
    """Return a basename-only, sanitised filename or raise HTTP 400."""
    if not raw or not raw.strip():
        raise HTTPException(status_code=400, detail="Filename is required.")

    # Strip path components and null bytes.
    name = PurePosixPath(raw.replace("\x00", "").strip()).name
    # A Mac writes "é" as an "e" and an accent. Invisible marks can make a name look like
    # another, so they are left out.
    name = "".join(c for c in unicodedata.normalize("NFC", name) if unicodedata.category(c) != "Cf")
    if not name or name in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    if len(name) > MAX_FILENAME_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Filename exceeds maximum length of {MAX_FILENAME_LENGTH} characters.",
        )

    if not all(map(_is_safe, name)):
        raise HTTPException(
            status_code=400,
            detail="Filename contains disallowed characters.",
        )

    ext = PurePosixPath(name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    return name


def validate_track_id(track_id: str) -> str:
    """Validate catalogue track_id path parameter."""
    if not track_id or not _TRACK_ID_RE.fullmatch(track_id.strip()):
        raise HTTPException(status_code=400, detail="Invalid track ID format.")
    return track_id.strip()


def _matches_magic(contents: bytes, ext: str) -> bool:
    if len(contents) < 4:
        return False
    signatures = _MAGIC_SIGNATURES.get(ext, ())
    for sig in signatures:
        if ext == ".wav":
            if contents[:4] == b"RIFF" and len(contents) >= 12 and contents[8:12] == b"WAVE":
                return True
        elif ext == ".m4a":  # the size of the first box comes before its name
            if contents[4:8] == sig:
                return True
        elif contents[: len(sig)] == sig:
            return True
    return False


async def read_bounded_upload(file: UploadFile, max_bytes: int) -> bytes:
    """Read upload in chunks; reject empty or oversized payloads."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 1024 * 1024

    while True:
        piece = await file.read(chunk_size)
        if not piece:
            break
        total += len(piece)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds maximum size of {max_bytes // (1024 * 1024)} MB.",
            )
        chunks.append(piece)

    contents = b"".join(chunks)
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return contents


def validate_upload(filename: str, contents: bytes, max_mb: int = MAX_UPLOAD_MB) -> str:
    """
    Validate filename, size, and magic bytes.
    Returns the sanitised filename.
    """
    safe_name = sanitize_filename(filename)
    max_bytes = max_mb * 1024 * 1024

    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file exceeds maximum size of {max_mb} MB.",
        )

    ext = PurePosixPath(safe_name).suffix.lower()
    if not _matches_magic(contents, ext):
        raise HTTPException(
            status_code=400,
            detail="File content does not match the declared audio format.",
        )

    return safe_name
