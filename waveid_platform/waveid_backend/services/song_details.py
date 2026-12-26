"""
Title, artist and ISRC from the tags inside an uploaded song.

Tags are often wrong about the artist: files saved from video sites name whoever uploaded
the video, and put "Artist - Title (Official Audio)" in the title. So a title is only split
where the file name or the artist tag agrees with it. Without tags, a file called
"Artist - Title.mp3" still says both.
"""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Iterator

logger = logging.getLogger(__name__)

# Room for a tag with a large picture in it, and little enough to read at once.
_MAX_TAG_BYTES = 24 * 1024 * 1024
_MAX_TEXT = 300

# Frame names, with the three-letter ones of the oldest tags.
_TITLE = {"TIT2", "TT2"}
_ARTIST = {"TPE1", "TP1"}
_ISRC = {"TSRC", "TRC"}
_ENCODINGS = ("latin-1", "utf-16", "utf-16-be", "utf-8")

_DASH = re.compile(r"\s+[-\u2013\u2014]\s+")
_BRACKETS = re.compile(r"\s*[(\[]([^()\[\]]*)[)\]]")
# What video titles and downloaders add. "feat." and "remix" are part of the name and stay.
_NOISE = re.compile(
    r"\b(official|audio|video|lyrics?|visuali[sz]er|music video|mv|m/v|hd|hq|4k|"
    r"\d+\s*kbps|explicit|color coded|han/rom/eng)\b",
    re.IGNORECASE,
)
_CHANNEL = re.compile(r"\s+-\s+Topic$|VEVO$", re.IGNORECASE)


@dataclass(frozen=True)
class SongDetails:
    title: str = ""
    artist: str = ""
    isrc: str = ""


def _synchsafe(data: bytes) -> int:
    value = 0
    for byte in data:
        value = value << 7 | (byte & 0x7F)
    return value


def _frames(source: BinaryIO) -> Iterator[tuple[str, bytes]]:
    """Every frame of an ID3v2 tag at the start of a file."""
    header = source.read(10)
    if len(header) < 10 or header[:3] != b"ID3" or header[3] not in (2, 3, 4):
        return
    version, flags = header[3], header[5]
    size = _synchsafe(header[6:10])
    if size > _MAX_TAG_BYTES:
        return
    body = source.read(size)
    if flags & 0x80 and version < 4:
        body = body.replace(b"\xff\x00", b"\xff")
    at = 0
    if flags & 0x40 and version > 2 and len(body) >= 4:  # an extended header to skip
        at = _synchsafe(body[:4]) if version == 4 else int.from_bytes(body[:4], "big") + 4
    name_size, head = (3, 6) if version == 2 else (4, 10)
    while at + head <= len(body):
        name = body[at : at + name_size].decode("latin-1")
        if not re.fullmatch(r"[A-Z0-9]+", name):
            return
        length = body[at + name_size : at + 2 * name_size]
        count = _synchsafe(length) if version == 4 else int.from_bytes(length, "big")
        data = body[at + head : at + head + count]
        if version == 4:
            frame_flags = body[at + 9]
            if frame_flags & 0x01:  # the real length comes first
                data = data[4:]
            if frame_flags & 0x02:
                data = data.replace(b"\xff\x00", b"\xff")
        yield name, data
        at += head + count


def _text(data: bytes) -> str:
    if not data or data[0] >= len(_ENCODINGS):
        return ""
    text = data[1:].decode(_ENCODINGS[data[0]], "replace")
    # Several values are kept apart by a null.
    values = [" ".join(value.split()) for value in text.split("\0")]
    return ", ".join(value for value in values if value)[:_MAX_TEXT]


def _key(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).casefold()


def _clean(text: str) -> str:
    """Leaves out bracketed remarks such as "(Official Audio)"."""
    kept = _BRACKETS.sub(lambda m: "" if _NOISE.search(m[1]) or not m[1].strip() else m[0], text)
    return " ".join(kept.split()).strip(" -\u2013\u2014")


def _split(text: str) -> tuple[str, str] | None:
    """The two sides of "Artist - Title"."""
    parts = _DASH.split(text, maxsplit=1)
    if len(parts) != 2 or not all(_key(part) for part in parts):
        return None
    return parts[0].strip(), parts[1].strip()


def name_song(filename: str, title_tag: str = "", artist_tag: str = "") -> tuple[str, str]:
    """The title and artist of a song. Either is empty where nothing says it reliably."""
    named = _split(_clean(PurePosixPath(filename).stem))
    if named and named[0].isdigit():  # a track number
        named = "", named[1]
    title = _clean(title_tag)
    artist = _CHANNEL.sub("", artist_tag).strip()
    if not title:
        return named and (named[1], named[0] or artist) or ("", artist)

    split = _split(title)
    by_file = split and named and _key(named[0]) and _key(named[0]) in _key(split[0])
    if by_file:
        same_artist = _key(named[0]) == _key(split[0])
        same_title = _key(named[1]) == _key(split[1])
        # File names lose signs such as the dots of "H.E.R.", so the tag spells it better.
        return split[1] if same_title else named[1], split[0] if same_artist else named[0]
    if split and _key(artist) and _key(split[0]) == _key(artist):
        return split[1], split[0]
    return title, artist


def _read(source: BinaryIO, filename: str) -> SongDetails:
    texts: dict[str, str] = {}
    try:
        for name, data in _frames(source):
            for field, names in (("title", _TITLE), ("artist", _ARTIST), ("isrc", _ISRC)):
                if name in names:
                    texts.setdefault(field, _text(data))
    except Exception:  # a broken tag must not stop a song being added
        logger.warning("Could not read the tags of %s", filename, exc_info=True)
    title, artist = name_song(filename, texts.get("title", ""), texts.get("artist", ""))
    return SongDetails(title, artist, texts.get("isrc", "")[:32])


def read_details(contents: bytes, filename: str) -> SongDetails:
    """What an uploaded song says about itself."""
    return _read(io.BytesIO(contents), filename)


def read_file_details(path: Path, filename: str) -> SongDetails:
    """The same for a stored song, which has an ID for a file name."""
    with path.open("rb") as source:
        return _read(source, filename)
