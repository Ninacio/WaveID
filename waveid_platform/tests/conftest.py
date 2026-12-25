"""Keep every test away from the app's own data folder."""

from pathlib import Path

import pytest

from scripts.isolated_index import isolated_index
from waveid_backend import main
from waveid_backend.config import DATA_DIR
from waveid_backend.services import catalogue


def _snapshot(folder: Path) -> dict[str, tuple[int, int]]:
    """Size and change time of every file and folder under ``folder``."""
    return {
        str(path.relative_to(folder)): (
            (0, 0) if path.is_dir() else (path.stat().st_size, path.stat().st_mtime_ns)
        )
        for path in folder.rglob("*")
    }


@pytest.fixture(scope="session", autouse=True)
def data_folder_is_untouched():
    """Fail the run if anything under data/ was added, removed or rewritten."""
    before = _snapshot(DATA_DIR)
    yield
    after = _snapshot(DATA_DIR)
    changed = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
    assert not changed, f"Tests changed files under {DATA_DIR}: {changed}"


@pytest.fixture(autouse=True)
def temporary_catalogue(tmp_path, monkeypatch):
    """Give each test an empty catalogue and its own audio folders."""
    with isolated_index():
        # main imported these two from config, so isolated_index does not move them.
        monkeypatch.setattr(main, "REFERENCE_DIR", catalogue.REFERENCE_DIR)
        monkeypatch.setattr(main, "QUERY_DIR", tmp_path / "query")
        # Otherwise the tests share one request allowance and can be turned away.
        monkeypatch.setattr(main.limiter, "enabled", False)
        yield
