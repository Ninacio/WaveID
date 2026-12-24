"""Settings in waveid_platform/.env take effect."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "waveid_backend" / "config.py"


def _read_config(tmp_path, env_file, expression, **environment):
    # A copy of config.py looks for .env next to the copy, so a real .env is never touched.
    package = tmp_path / "waveid_backend"
    package.mkdir()
    shutil.copy(CONFIG, package / "config.py")
    (tmp_path / ".env").write_text(env_file, encoding="utf-8")
    env = {
        k: v for k, v in os.environ.items() if not k.startswith("WAVEID_") and k != "FPCALC"
    }
    # Run from another folder: the file must be found wherever the server starts.
    result = subprocess.run(
        [sys.executable, "-c", f"import os, waveid_backend.config as c; print({expression})"],
        cwd=tmp_path.parent,
        env={**env, "PYTHONPATH": str(tmp_path), **environment},
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def test_keys_in_env_file_take_effect(tmp_path):
    out = _read_config(
        tmp_path,
        "WAVEID_API_KEY=server-key\nWAVEID_ACOUSTID_API_KEY=acoustid-key\n",
        "c.API_KEY, c.API_KEY_CONFIGURED, c.ACOUSTID_API_KEY, c.ACOUSTID_CONFIGURED",
    )
    assert out == "server-key True acoustid-key True"


def test_fpcalc_reaches_the_environment_pyacoustid_reads(tmp_path):
    out = _read_config(tmp_path, "FPCALC=/opt/fpcalc\n", "c.FPCALC_PATH, os.environ['FPCALC']")
    assert out == "/opt/fpcalc /opt/fpcalc"


def test_real_environment_wins(tmp_path):
    out = _read_config(
        tmp_path, "WAVEID_API_KEY=from-file\n", "c.API_KEY", WAVEID_API_KEY="from-environment"
    )
    assert out == "from-environment"


def test_example_file_is_valid(tmp_path):
    example = (CONFIG.parents[1] / ".env.example").read_text(encoding="utf-8")
    assert _read_config(tmp_path, example, "c.API_KEY_CONFIGURED, c.FPCALC_PATH") == "False fpcalc"
