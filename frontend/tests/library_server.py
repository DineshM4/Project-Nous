"""Disposable browser services, isolated from work/library and provider keys."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn

from backend.app import create_app


if __name__ == "__main__":
    os.environ.pop("GEMINI_API_KEY", None)
    os.environ.pop("GOOGLE_API_KEY", None)
    with TemporaryDirectory(prefix="nous-browser-") as tmp:
        root = Path(tmp)
        if os.environ.get("NOUS_LEAN") == "1":
            from backend import context
            from tests.synthetic import build_fixture, toy_budget

            # Only this disposable server substitutes the model-free evidence counter.
            budget = toy_budget()
            context.counter = lambda: budget
            app = create_app({"fixture": build_fixture(root)}, library_root=root / "library")
            port = 8174
        else:
            app = create_app({}, library_root=root)
            port = 8175
        uvicorn.run(app, host="127.0.0.1", port=port, access_log=False)
