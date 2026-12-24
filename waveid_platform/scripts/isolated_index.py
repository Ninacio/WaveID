"""Run evaluations on a temporary catalogue, so the app's own one is never touched."""

from __future__ import annotations

import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from waveid_backend.services import catalogue, landmarks, search


@contextmanager
def isolated_index() -> Iterator[None]:
    """Start with an empty catalogue in a temporary folder, deleted afterwards."""
    before = {
        module: {name: getattr(module, name) for name in names}
        for module, names in (
            (catalogue, ("INDEX_DIR", "REFERENCE_DIR", "_CATALOGUE_PATH")),
            (search, ("INDEX_DIR", "_EMBEDDINGS_PATH", "_IDS_PATH")),
            (landmarks, ("_PATH",)),
        )
    }
    with tempfile.TemporaryDirectory(prefix="waveid_eval_") as folder:
        root = Path(folder)
        catalogue.INDEX_DIR = search.INDEX_DIR = root
        catalogue.REFERENCE_DIR = root / "reference"
        catalogue._CATALOGUE_PATH = root / "catalogue.json"
        search._EMBEDDINGS_PATH = root / "embeddings.npy"
        search._IDS_PATH = root / "embedding_ids.json"
        landmarks._PATH = root / "landmarks.npz"
        catalogue.reset_state()
        search.reset_state()
        landmarks.reset_state()
        try:
            yield
        finally:
            for module, values in before.items():
                for name, value in values.items():
                    setattr(module, name, value)
                # Read the app's catalogue from disk again if it is needed.
                module.reset_state()
                module._loaded = False
