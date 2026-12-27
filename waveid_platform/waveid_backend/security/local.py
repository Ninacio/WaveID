"""
Keeps what can't be undone to the computer the server runs on.
"""

from __future__ import annotations

from ipaddress import ip_address
from urllib.parse import urlsplit

from fastapi import HTTPException, Request

# A proxy or tunnel adds these. It can run on this computer and pass on anybody's request.
_PASSED_ON = ("forwarded", "x-forwarded-for", "x-real-ip", "cf-connecting-ip")


def _is_loopback(host: str | None) -> bool:
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        address = ip_address(host)
    except ValueError:
        return False
    return (getattr(address, "ipv4_mapped", None) or address).is_loopback


def _host_of(url: str) -> str | None:
    try:
        return urlsplit(url).hostname
    except ValueError:
        return None


def is_this_computer(request: Request) -> bool:
    """Whether somebody at this computer asks, from WaveID's own page or a program."""
    headers = request.headers
    if any(name in headers for name in _PASSED_ON):
        return False
    if not _is_loopback(request.client.host if request.client else None):
        return False
    if not _is_loopback(_host_of(f"//{headers.get('host', '')}")):
        return False
    # Another website open in the browser here can send requests to this server too.
    origin = headers.get("origin")
    return origin is None or _is_loopback(_host_of(origin))


def require_this_computer(request: Request) -> None:
    if not is_this_computer(request):
        raise HTTPException(
            status_code=403,
            detail="The whole catalogue can only be cleared on the computer WaveID runs on, "
            "with the app opened at localhost.",
        )
