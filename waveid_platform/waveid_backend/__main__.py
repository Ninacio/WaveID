"""
Start WaveID: ``python -m waveid_backend``.

It answers at two addresses, the usual one and a secure one, on which phones can use their
microphone. Both are one server, so they share one catalogue.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import suppress

import uvicorn

from .config import CERTIFICATE_DIR
from .main import app
from .security.certificate import ensure_certificate, own_addresses


async def _serve(plain: uvicorn.Server, secure: uvicorn.Server) -> None:
    # Taken before either starts, so that a port in use is known at once.
    sockets = [plain.config.bind_socket(), secure.config.bind_socket()]
    first = asyncio.create_task(plain.serve([sockets[0]]))
    # The first one also prepares the app.
    while not plain.started and not first.done():
        await asyncio.sleep(0.05)
    if first.done():
        return await first
    tasks = [first, asyncio.create_task(secure.serve([sockets[1]]))]
    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    # They stop together.
    plain.should_exit = secure.should_exit = True
    await asyncio.gather(*tasks)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m waveid_backend", description="Start WaveID.")
    parser.add_argument("--host", default="0.0.0.0", help="127.0.0.1 keeps other devices out")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--secure-port", type=int, default=8443)
    options = parser.parse_args()

    everyone = options.host == "0.0.0.0"
    addresses = own_addresses() if everyone else []
    certificate, key = ensure_certificate(CERTIFICATE_DIR, addresses)
    # The app tells phones that opened the usual address where the secure one is.
    app.state.secure_port = options.secure_port

    plain = uvicorn.Server(uvicorn.Config(app, host=options.host, port=options.port))
    secure = uvicorn.Server(
        uvicorn.Config(
            app,
            host=options.host,
            port=options.secure_port,
            ssl_certfile=certificate,
            ssl_keyfile=key,
            lifespan="off",
        )
    )
    print(f"\n  On this computer:  http://localhost:{options.port}")
    for address in addresses:
        print(f"  On your phone:     https://{address}:{options.secure_port}")
    if addresses:
        print("  Your phone warns you the first time, because WaveID made the certificate itself.")
    print(flush=True)
    with suppress(KeyboardInterrupt):
        asyncio.run(_serve(plain, secure))


if __name__ == "__main__":
    main()
