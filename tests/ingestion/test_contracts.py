import json
from hashlib import sha256
from pathlib import Path

import pytest
from pydantic import ValidationError

from ingestion.contracts import CorpusManifest


ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "corpus/manifest.json"
FIXTURE = ROOT / "tests/fixtures/corpus/manifest.json"


@pytest.mark.parametrize("path", [CORPUS, FIXTURE])
def test_unpinned_pdf_is_invalid(path):
    data = json.loads(path.read_bytes())
    data["papers"][0]["pdf"]["pin"] = None
    with pytest.raises(ValidationError, match="pin"):
        CorpusManifest.model_validate(data)


def test_manifest_rejects_duplicate_paper_versions():
    data = json.loads(CORPUS.read_bytes())
    data["papers"].append(data["papers"][0])
    with pytest.raises(ValidationError, match="duplicate paper version"):
        CorpusManifest.model_validate(data)


def test_manifest_rejects_revision_mismatch():
    data = json.loads(CORPUS.read_bytes())
    data["papers"][0]["pdf"]["versioned_url"] = "https://arxiv.org/pdf/2112.04426v2"
    with pytest.raises(ValidationError, match="PDF URL does not match the arXiv revision"):
        CorpusManifest.model_validate(data)


def test_fixture_pdf_matches_its_pin():
    fixture = CorpusManifest.model_validate_json(FIXTURE.read_bytes())
    (paper,) = fixture.papers
    pin = paper.pdf.pin
    assert pin is not None
    contents = (ROOT / paper.pdf.path).read_bytes()
    assert pin.size_bytes == len(contents)
    assert pin.sha256 == sha256(contents).hexdigest()
