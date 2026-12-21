"""Exercise the original protocol tests without registering legacy models in Nous."""

import io
import shutil
import subprocess
import sys
import tarfile

import pytest

from ingestion.contracts import ROOT


REVISION = "27f0a2c8b77f15527155a2d759f44d1c4d1fd39a"


def test_native_command_redirects_to_phase_7b_source():
    result = subprocess.run([sys.executable, "-B", "-m", "eval.native", "--help"],
                            cwd=ROOT, text=True, capture_output=True)
    assert result.returncode == 1 and "Legacy Phase 7B" in result.stderr
    assert "927c58ba8f2a4d8d35611dc192aa87e251439ec2" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.optional
def test_archived_regressions(tmp_path):
    git = ["git", "--no-replace-objects"]
    if not shutil.which("git") or subprocess.run(
        git + ["cat-file", "-e", REVISION + "^{commit}"], cwd=ROOT, capture_output=True
    ).returncode:
        pytest.skip(f"Requires the private four-encoder archive at Git revision {REVISION}.")
    tree_id = subprocess.check_output(git + ["rev-parse", REVISION + "^{tree}"], cwd=ROOT, text=True)
    assert tree_id.strip() == "903b2f1033ef1be80ca3f917dd9102ca9e4744fc"
    # Export only the pinned tree. No private work directory or labels.
    tree = subprocess.check_output(git + ["archive", REVISION], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(tree)) as archive:
        archive.extractall(tmp_path, filter="data")
    subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "tests/test_paper_reports.py",
                    "tests/test_evidence_supplement.py", "tests/test_evidence_held_out.py"],
                   cwd=tmp_path, check=True)
