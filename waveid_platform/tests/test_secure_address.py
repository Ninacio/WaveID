"""The certificate WaveID makes itself, and the server that answers at both addresses."""

import json
import os
import socket
import ssl
import subprocess
import sys
import time
import urllib.request
from datetime import timedelta
from ipaddress import IPv4Address

import pytest

from waveid_backend.config import PROJECT_ROOT
from waveid_backend.security import certificate
from waveid_backend.security.certificate import ensure_certificate, own_addresses

HOME = IPv4Address("192.168.1.10")
AWAY = IPv4Address("10.0.0.7")


def test_the_certificate_is_kept_while_it_fits(tmp_path):
    pem, key = ensure_certificate(tmp_path, [HOME, AWAY])
    first = pem.read_bytes()

    # A phone would have to accept a new one.
    assert ensure_certificate(tmp_path, [HOME])[0].read_bytes() == first
    if os.name == "posix":
        assert key.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("change", ["address", "expiry", "key", "broken"])
def test_a_certificate_that_no_longer_fits_is_replaced(tmp_path, monkeypatch, change):
    if change == "expiry":
        monkeypatch.setattr(certificate, "_LASTS", timedelta(days=20))
    pem, key = ensure_certificate(tmp_path, [HOME])
    first = pem.read_bytes()
    monkeypatch.undo()
    if change == "key":
        key.unlink()
    if change == "broken":
        pem.write_text("not a certificate")

    ensure_certificate(tmp_path, [AWAY] if change == "address" else [HOME])

    assert pem.read_bytes() != first
    ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(pem, key)


def test_own_addresses_are_private_ones():
    assert all(a.is_private and not a.is_loopback for a in own_addresses())


def _free_ports(count: int) -> list[int]:
    held = [socket.create_server(("127.0.0.1", 0)) for _ in range(count)]
    ports = [one.getsockname()[1] for one in held]
    for one in held:
        one.close()
    return ports


def test_one_server_answers_at_both_addresses(tmp_path):
    plain, secure = _free_ports(2)
    # Its certificate goes to a temporary folder, not to the app's own data.
    start = (
        "import sys; from pathlib import Path; from waveid_backend import __main__ as run; "
        f"run.CERTIFICATE_DIR = Path({str(tmp_path)!r}); sys.argv[1:] = "
        f"['--host', '127.0.0.1', '--port', '{plain}', '--secure-port', '{secure}']; run.main()"
    )
    env = {**os.environ, "WAVEID_RESET_ON_STARTUP": "false"}
    log = (tmp_path / "log").open("w+")
    server = subprocess.Popen(
        [sys.executable, "-c", start], cwd=PROJECT_ROOT, env=env, stdout=log, stderr=log
    )
    try:
        pem = tmp_path / "certificate.pem"
        until = time.monotonic() + 60
        while True:
            try:
                # Checked against the certificate, name and all.
                trust = ssl.create_default_context(cafile=pem)
                url = f"https://127.0.0.1:{secure}/health"
                with urllib.request.urlopen(url, context=trust, timeout=5) as reply:
                    over_https = json.load(reply)
                break
            except OSError:
                assert server.poll() is None and time.monotonic() < until, (
                    tmp_path / "log"
                ).read_text()
                time.sleep(0.2)
        with urllib.request.urlopen(f"http://127.0.0.1:{plain}/health", timeout=5) as reply:
            assert json.load(reply) == over_https
        assert over_https["secure_port"] == secure
    finally:
        server.terminate()
        server.wait(timeout=20)
        log.close()
