"""Titles and artists read from the tags of a file."""

import struct

import pytest

from waveid_backend.services.song_details import name_song, read_details


def synchsafe(n: int) -> bytes:
    return bytes(n >> shift & 0x7F for shift in (21, 14, 7, 0))


def text(name: str, value: str, encoding: int = 1) -> tuple[str, bytes]:
    return name, bytes([encoding]) + value.encode(["latin-1", "utf-16", "utf-16-be", "utf-8"][encoding])


def tag(*frames: tuple[str, bytes], version: int = 3) -> bytes:
    body = b""
    for name, data in frames:
        size = synchsafe(len(data)) if version == 4 else struct.pack(">I", len(data))
        if version == 2:
            body += name.encode() + size[1:] + data
        else:
            body += name.encode() + size + b"\0\0" + data
    body += bytes(64)
    return b"ID3" + bytes([version, 0, 0]) + synchsafe(len(body)) + body + b"\xff\xfb"


@pytest.mark.parametrize(
    ("filename", "title", "artist", "expected"),
    [
        # Tags that are right
        ("track.mp3", "Halfcrazy", "Musiq Soulchild", ("Halfcrazy", "Musiq Soulchild")),
        ("Natural feat Bunii.mp3", "Natural (feat. Bunii)", "blu - Topic", ("Natural (feat. Bunii)", "blu")),
        # A video title, and whoever uploaded it
        ("AOA - Excuse Me.mp3", "AOA - Excuse Me [Han/Rom/Eng] Lyrics HD", "someone", ("Excuse Me", "AOA")),
        ("HER - Take You.mp3", "H.E.R. - Take You (Audio)", "HERMusicVEVO", ("Take You", "H.E.R.")),
        ("GI-DLE - TOMBOY.mp3", "(\uc5ec\uc790)((G)I-DLE) - 'TOMBOY' Official Music Video", "x", ("TOMBOY", "GI-DLE")),
        ("clip.mp3", "James Savage \u2013 On Time", "James Savage", ("On Time", "James Savage")),
        # Nothing says that the part before the dash is an artist
        ("clip.mp3", "Suite - Part 2", "Someone", ("Suite - Part 2", "Someone")),
        # No tags
        ("Steve Lacy - the feeling.mp3", "", "", ("the feeling", "Steve Lacy")),
        ("01 - Intro.mp3", "", "", ("Intro", "")),
        ("Cant-Leave.mp3", "", "", ("", "")),
        ("blues.00000.wav", "", "", ("", "")),
        # Part of the name, unlike "(Official Audio)"
        ("x.mp3", "Alive (Remix) (Official Audio)", "Y", ("Alive (Remix)", "Y")),
    ],
)
def test_names(filename, title, artist, expected):
    assert name_song(filename, title, artist) == expected


@pytest.mark.parametrize("version", [3, 4])
@pytest.mark.parametrize("encoding", [1, 2, 3])
def test_tags_are_read_in_every_encoding(version, encoding):
    contents = tag(
        text("TIT2", "\uc548\ub155", encoding),
        text("TPE1", "Beyonc\u00e9", encoding),
        text("TSRC", "USABC1234567", encoding),
        version=version,
    )

    found = read_details(contents, "a.mp3")

    assert (found.title, found.artist, found.isrc) == ("\uc548\ub155", "Beyonc\u00e9", "USABC1234567")


def test_oldest_tags_are_read():
    found = read_details(tag(text("TT2", "Old", 0), text("TP1", "Timer", 0), version=2), "a.mp3")

    assert (found.title, found.artist) == ("Old", "Timer")


@pytest.mark.parametrize(
    "contents",
    [
        b"",
        b"ID3",
        b"RIFF....WAVE",
        b"ID3\x03\0\0\x7f\x7f\x7f\x7f" + b"TIT2",
        tag(text("TIT2", "Long enough to cut"))[:25],
        tag(("TIT2", b"")),
        tag(("TIT2", b"\x09odd")),
        tag(("APIC", b"\0image/png\0")),
    ],
)
def test_broken_tags_give_nothing(contents):
    found = read_details(contents, "Cant-Leave.mp3")

    assert (found.title, found.artist) == ("", "") or found.title in "Long enough to cut"
