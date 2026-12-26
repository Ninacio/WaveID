"""
Serve the built React frontend alongside the API.

Some paths (e.g. /catalogue) are both a page and an API endpoint. Browser page
loads send ``Accept: text/html`` and get the app; every other request reaches
the API unchanged. The Vite dev server applies the same rule (vite.config.ts).
"""

from __future__ import annotations

import mimetypes
from pathlib import Path

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.middleware.gzip import GZipMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, Response
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Scope

# Windows can map these to the wrong type in the registry, and browsers refuse
# scripts with the wrong type because we send "nosniff".
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("image/svg+xml", ".svg")

# Paths that never serve the app, even when opened directly in a browser.
_NON_PAGE_PREFIXES = (
    "/assets",
    "/docs",
    "/health",
    "/identify",
    "/openapi.json",
    "/redoc",
)


def _is_page(path: str) -> bool:
    if any(path == p or path.startswith(f"{p}/") for p in _NON_PAGE_PREFIXES):
        return False
    return not (path.startswith("/catalogue/") and path.endswith("/audio"))


class _BuiltFiles(StaticFiles):
    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        if response.status_code in {200, 304}:
            # Their names change with their contents, so a copy never goes out of date.
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


def built_files(folder: Path) -> ASGIApp:
    """The scripts, styles and fonts of the build, compressed on their way out. The rest of
    the app isn't: compression would hold back the lines that a mix scan sends as it goes."""
    return GZipMiddleware(_BuiltFiles(directory=folder), minimum_size=1000)


class FrontendMiddleware(BaseHTTPMiddleware):
    """Answer page loads and root-level files (favicon etc.) from the build."""

    def __init__(self, app: ASGIApp, static_dir: Path) -> None:
        super().__init__(app)
        self._static_dir = static_dir

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        path = request.url.path
        if request.method in {"GET", "HEAD"}:
            root_file = self._root_file(path)
            if root_file is not None:
                return FileResponse(root_file)

            index = self._static_dir / "index.html"
            wants_html = "text/html" in request.headers.get("accept", "")
            if (path == "/" or (wants_html and _is_page(path))) and index.is_file():
                return FileResponse(
                    index, headers={"Cache-Control": "no-store", "Vary": "Accept"}
                )

        response = await call_next(request)
        if path == "/catalogue" or path.startswith("/catalogue/"):
            # Stops browsers reusing cached JSON when navigating to the page.
            response.headers.add_vary_header("Accept")
        return response

    def _root_file(self, path: str) -> Path | None:
        """Match against real directory entries, so no path comes from the client."""
        name = path[1:]
        if not name or "/" in name or name == "index.html" or not self._static_dir.is_dir():
            return None
        for entry in self._static_dir.iterdir():
            if entry.name == name and entry.is_file():
                return entry
        return None
