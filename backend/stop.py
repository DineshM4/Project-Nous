"""Gracefully stop the local Nous backend and its Compose Qdrant service."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .start import locked, nous_running


def pids(*args):
    result = subprocess.run(["lsof", "-nP", "-t", *args], capture_output=True, text=True)
    if result.returncode:
        sys.exit("Could not identify the Nous process. No shutdown attempted.")
    return {int(pid) for pid in result.stdout.split()}


def stop_backend():
    owner = Path("work/library/.owner")
    if not owner.exists():
        print("No local Nous library owner.")
        return
    with owner.open("rb") as library:
        if not locked(library):
            print("Nous backend already stopped.")
            return
        # A CLI import can also hold the library lock. Never signal it or a port owner alone.
        listeners = pids("-iTCP:8000", "-sTCP:LISTEN")
        candidates = listeners & pids(str(owner))
        if len(candidates) != 1 or not nous_running():
            sys.exit("Cannot confirm this checkout's Nous backend. Leaving services alone.")
        pid = candidates.pop()
        print(f"Stopping Nous (PID {pid})…", flush=True)
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + 30
        while locked(library):
            if time.monotonic() >= deadline:
                sys.exit("Nous still owns the library. Leaving Qdrant running.")
            time.sleep(0.2)
        print("Nous released the library.")


def stop_qdrant():
    compose = ["docker", "compose", "-f", "compose.yaml"]
    containers = subprocess.check_output([*compose, "ps", "-q", "qdrant"], text=True).split()
    if not containers:
        print("Qdrant already stopped.")
        return
    port = os.environ.get("NOUS_QDRANT_PORT") or "6333"
    address = subprocess.check_output([*compose, "port", "qdrant", "6333"], text=True).strip()
    if len(containers) != 1 or address != f"127.0.0.1:{port}":
        sys.exit("Unexpected Qdrant configuration. Check COMPOSE_PROJECT_NAME and NOUS_QDRANT_PORT.")
    # Stop only the container selected above, even if Compose changes concurrently.
    subprocess.run(["docker", "stop", containers[0]], check=True, stdout=subprocess.DEVNULL)
    print("Qdrant stopped.")


def main():
    Path("work").mkdir(exist_ok=True)
    with open("work/.start.lock", "a") as launch:
        busy = locked(launch)
        stop_backend()
        if busy:
            deadline = time.monotonic() + 5
            while locked(launch):
                if time.monotonic() >= deadline:
                    sys.exit("Nous is still starting or exiting. Retry ./stop in a moment.")
                time.sleep(0.2)
        stop_qdrant()


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
