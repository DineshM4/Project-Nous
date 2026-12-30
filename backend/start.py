"""Start the local Docker-backed lab from the checkout root."""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from http.client import HTTPConnection, HTTPException

import uvicorn


def docker_ready():
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=10).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def start_qdrant():
    if not docker_ready():
        if sys.platform != "darwin":
            sys.exit("Start the Docker engine and retry ./start.")
        print("Starting Docker Desktop…", flush=True)
        subprocess.run(["open", "-a", "Docker"], check=True)
        deadline = time.monotonic() + 120
        while not docker_ready():
            if time.monotonic() >= deadline:
                sys.exit("Docker is still unavailable. Check Docker Desktop and your Docker context.")
            time.sleep(2)

    port = os.environ.get("NOUS_QDRANT_PORT") or "6333"
    subprocess.run(["docker", "compose", "up", "-d", "qdrant"], check=True)
    address = subprocess.check_output(["docker", "compose", "port", "qdrant", "6333"], text=True).strip()
    if address != f"127.0.0.1:{port}":
        sys.exit(f"Unexpected Qdrant binding {address}. Check NOUS_QDRANT_PORT.")
    subprocess.run(["curl", "--noproxy", "*", "--retry", "30", "--retry-all-errors",
                    "--retry-delay", "1", "--max-time", "3", "-fsS", "-o", os.devnull,
                    f"http://{address}/readyz"], check=True)


def nous_running():
    connection = HTTPConnection("127.0.0.1", 8000, timeout=5)
    try:
        connection.request("GET", "/openapi.json")
        response = connection.getresponse()
        if response.status == 200 and json.load(response)["info"]["title"] == "Nous Retrieval Lab":
            return True
    except ConnectionRefusedError:
        return False
    except (OSError, HTTPException, ValueError, KeyError, TypeError):
        pass
    finally:
        connection.close()
    sys.exit("Port 8000 is busy. Could not confirm a running Nous server.")


def locked(file):
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    return False


def start_background(launch):
    log = Path("work/nous.log").absolute()
    # The child inherits the locked descriptor and keeps it until shutdown.
    with open(log, "ab", opener=lambda path, flags: os.open(path, flags | os.O_NOFOLLOW, 0o600)) as output:
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", "8000"],
            start_new_session=True, pass_fds=(launch.fileno(),),
            stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
        )
    print(f"Starting Nous in the background. Log: {log}", flush=True)
    deadline = time.monotonic() + 120
    while server.poll() is None:
        if nous_running():
            print(f"Nous is running at http://127.0.0.1:8000 (PID {server.pid}).")
            return
        if time.monotonic() >= deadline:
            sys.exit(f"Startup is still pending. Check nous status and {log}.")
        time.sleep(0.25)
    sys.exit(f"Nous exited during startup (code {server.returncode}). Check {log}.")


def configure_gemini():
    """Only load the provider key, and respect an explicit empty shell override."""
    if "GEMINI_API_KEY" in os.environ or not Path(".env").is_file():
        return
    try:
        from dotenv import dotenv_values
    except ImportError:
        return  # Optional provider dependencies are not installed.
    key = dotenv_values(".env", interpolate=False).get("GEMINI_API_KEY")
    if key and key.strip():
        os.environ["GEMINI_API_KEY"] = key.strip()


def main(*, background=False):
    Path("work").mkdir(exist_ok=True)
    # Keep the launch lock until Uvicorn exits, including the pre-listen startup window.
    with open("work/.start.lock", "a") as launch:
        busy = locked(launch)
        if busy and not nous_running():
            print("Another Nous launch is in progress.")
            return
        start_qdrant()
        if nous_running():
            print("Nous is already running at http://127.0.0.1:8000")
            return
        if busy:
            sys.exit("The previous server stopped. Retry ./start.")
        owner = Path("work/library/.owner")
        if owner.exists():
            with owner.open("rb") as library:
                if locked(library):
                    sys.exit("The Nous library is busy. Wait for the current operation to finish.")
        configure_gemini()
        if background:
            start_background(launch)
        else:
            uvicorn.run("backend.app:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    try:
        main(background=sys.argv[1:] == ["--background"])
    except (OSError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
