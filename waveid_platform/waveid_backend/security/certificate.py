"""
The certificate behind the secure address.

Browsers only let a page use the microphone over HTTPS, or on the computer the server runs
on. So that phones on the same Wi-Fi can listen too, WaveID makes a certificate of its own.
Nobody vouches for it, so a phone warns the first time it opens the address.
"""

from __future__ import annotations

import os
import socket
from datetime import datetime, timedelta, timezone
from ipaddress import IPv4Address, ip_address
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

# Apple's devices refuse any that last longer.
_LASTS = timedelta(days=825)
_RENEW = timedelta(days=30)


def own_addresses() -> list[IPv4Address]:
    """This computer's addresses on its local networks, the likeliest one first."""
    found: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            # Nothing is sent: it only asks which way messages would leave.
            probe.connect(("10.255.255.255", 1))
            found.append(probe.getsockname()[0])
    except OSError:
        pass  # no network
    try:
        found += [info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)]
    except OSError:
        pass
    addresses = [IPv4Address(address) for address in dict.fromkeys(found)]
    return [a for a in addresses if a.is_private and not (a.is_loopback or a.is_unspecified)]


def _still_good(certificate: Path, key: Path, addresses: list[IPv4Address]) -> bool:
    try:
        made = x509.load_pem_x509_certificate(certificate.read_bytes())
        private = serialization.load_pem_private_key(key.read_bytes(), password=None)
        names = made.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except (OSError, ValueError, TypeError, x509.ExtensionNotFound):
        return False
    return (
        made.public_key() == private.public_key()
        and made.not_valid_after_utc - datetime.now(timezone.utc) > _RENEW
        and set(addresses) <= set(names.get_values_for_type(x509.IPAddress))
    )


def ensure_certificate(folder: Path, addresses: list[IPv4Address]) -> tuple[Path, Path]:
    """The certificate and its key. The same ones are kept as long as they fit, because a
    phone has to accept every new one."""
    certificate, key = folder / "certificate.pem", folder / "key.pem"
    if _still_good(certificate, key, addresses):
        return certificate, key

    private = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "WaveID on this network")])
    names = [x509.DNSName("localhost"), x509.IPAddress(ip_address("127.0.0.1"))]
    names += [x509.IPAddress(address) for address in addresses]
    now = datetime.now(timezone.utc)
    made = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(private.public_key())
        .serial_number(x509.random_serial_number())
        # Clocks of phones can be a little behind.
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now - timedelta(days=1) + _LASTS)
        .add_extension(x509.SubjectAlternativeName(names), critical=False)
        # Even where it is trusted, it can't vouch for other addresses.
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(private, hashes.SHA256())
    )
    folder.mkdir(parents=True, exist_ok=True)
    key.unlink(missing_ok=True)
    # Only its owner may read the key, from the moment it exists.
    with os.fdopen(os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
        out.write(
            private.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
    certificate.write_bytes(made.public_bytes(serialization.Encoding.PEM))
    return certificate, key
