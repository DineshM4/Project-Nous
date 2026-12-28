"""Use real built-ins for search tests and an empty catalog for private import tests."""

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn

from backend import qdrant_index
from backend.app import create_app
from ingestion.library import catalog
from tests.synthetic import require_test_qdrant


if __name__ == "__main__":
    os.environ.pop("GEMINI_API_KEY", None)
    os.environ.pop("GOOGLE_API_KEY", None)
    empty = "--empty" in sys.argv
    if empty or os.getenv("NOUS_QDRANT_TEST") == "1":
        require_test_qdrant()
    with TemporaryDirectory(prefix="nous-browser-") as tmp:
        app = create_app({} if empty else None, library_root=Path(tmp))
        try:
            uvicorn.run(app, host="127.0.0.1", port=8175 if empty else 8174, access_log=False)
        finally:
            # A private rebuild protects its predecessor. Retire only this test's temporary builds.
            if empty:
                with catalog(Path(tmp)) as lib:
                    for key, bundle, raw in lib.db.execute("SELECT collection_id,bundle_id,manifest FROM build_resources"):
                        meta = json.loads(raw)
                        if ("dense" in meta and meta["bundle_id"] == bundle
                                and meta["source"]["dataset_id"] == "u_" + key):
                            qdrant_index.remove_owned(meta)
