"""Exercise the original protocol tests without registering legacy models in Nous."""

import io
import shutil
import subprocess
import sys
import tarfile

import pytest

from ingestion.contracts import ROOT


REVISION = "27f0a2c8b77f15527155a2d759f44d1c4d1fd39a"


def test_archived_regressions(tmp_path):
    if not shutil.which("git") or subprocess.run(
        ["git", "cat-file", "-e", REVISION], cwd=ROOT, capture_output=True
    ).returncode:
        pytest.skip("Requires the local four-encoder history. See docs/reproduction.md.")
    # Export only tracked source and fixtures. No private work directory or labels.
    tree = subprocess.check_output(["git", "archive", REVISION], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(tree)) as archive:
        archive.extractall(tmp_path, filter="data")
    subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "tests/test_paper_reports.py",
                    "tests/test_evidence_supplement.py", "tests/test_evidence_held_out.py"],
                   cwd=tmp_path, check=True)
