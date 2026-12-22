"""Use real built-ins for search tests and an empty catalog for private import tests."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn

from backend.app import create_app


if __name__ == "__main__":
    os.environ.pop("GEMINI_API_KEY", None)
    os.environ.pop("GOOGLE_API_KEY", None)
    empty = "--empty" in sys.argv
    with TemporaryDirectory(prefix="nous-browser-") as tmp:
        app = create_app({} if empty else None, library_root=Path(tmp))
        uvicorn.run(app, host="127.0.0.1", port=8175 if empty else 8174, access_log=False)
