"""Disposable empty-start browser service, isolated from work/library and provider keys."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn

from backend.app import create_app


if __name__ == "__main__":
    os.environ.pop("GEMINI_API_KEY", None)
    os.environ.pop("GOOGLE_API_KEY", None)
    with TemporaryDirectory() as root:
        uvicorn.run(create_app({}, library_root=Path(root)), host="127.0.0.1", port=8175, access_log=False)
