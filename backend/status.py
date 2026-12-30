"""Report the local lab state without starting any services."""

import os
import subprocess
from http.client import HTTPConnection, HTTPException

from .start import docker_ready, nous_running


def qdrant_status():
    compose = ["docker", "compose", "-f", "compose.yaml"]
    running = subprocess.check_output([*compose, "ps", "-q", "qdrant"], text=True, timeout=5)
    if not running.strip():
        return "stopped"
    address = subprocess.check_output([*compose, "port", "qdrant", "6333"], text=True, timeout=5).strip()
    port = os.environ.get("NOUS_QDRANT_PORT") or "6333"
    if address != f"127.0.0.1:{port}":
        return f"unexpected binding {address}"
    connection = HTTPConnection(address, timeout=3)
    try:
        connection.request("GET", "/readyz")
        if connection.getresponse().status == 200:
            return f"ready at {address}"
    except (OSError, HTTPException):
        pass
    finally:
        connection.close()
    return "running but not ready"


def main():
    try:
        backend = "running at http://127.0.0.1:8000" if nous_running() else "stopped"
    except SystemExit as error:
        backend = str(error)
    print(f"Nous      {backend}")
    try:
        if not docker_ready():
            print("Docker    unavailable")
            print("Qdrant    unknown (Docker unavailable)")
            return
        print("Docker    running")
        print(f"Qdrant    {qdrant_status()}")
    except FileNotFoundError:
        print("Docker    CLI missing")
        print("Qdrant    unknown")
    except (OSError, subprocess.SubprocessError) as error:
        print(f"Qdrant    unable to check ({error})")


if __name__ == "__main__":
    main()
