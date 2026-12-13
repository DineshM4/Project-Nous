import json
from hashlib import sha256
from pathlib import Path

import pytest
from pydantic import ValidationError

from ingestion.contracts import CanonicalBlock, CorpusManifest


ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "corpus/manifest.json"
FIXTURE = ROOT / "tests/fixtures/corpus/manifest.json"


def test_release_manifest_accepts_unacquired_revisions():
    data = json.loads(CORPUS.read_bytes())
    data["papers"][0]["pdf"]["pin"] = None
    manifest = CorpusManifest.model_validate(data)
    assert manifest.kind == "arxiv"
    assert manifest.papers[0].pdf.pin is None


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

    data = json.loads(FIXTURE.read_bytes())
    data["papers"][0]["pdf"]["pin"] = None
    with pytest.raises(ValidationError, match="fixture PDFs must be local and checksummed"):
        CorpusManifest.model_validate(data)


def test_block_checks_content_and_physical_page():
    text = "The fixture retrieves one passage at the start of every query."
    data = {
        "block_id": "a" * 64,
        "paper_version_id": "nous-synthetic-retrieval-v1",
        "text": text,
        "content_sha256": sha256(text.encode()).hexdigest(),
        "ordinal": 0,
        "locator": {"kind": "pdf_page", "value": 1},
        "parser_version": "1.28.2",
        "source_link": "tests/fixtures/corpus/synthetic.pdf#page=1",
        "source_spans": [{"native_block": 2, "start": 0, "end": len(text), "bbox": [72, 150, 290, 175]}],
    }
    assert CanonicalBlock.model_validate(data).locator.value == 1
    with pytest.raises(ValidationError, match="content hash"):
        CanonicalBlock.model_validate({**data, "text": "Changed text."})
    with pytest.raises(ValidationError, match="source link"):
        CanonicalBlock.model_validate({**data, "source_link": data["source_link"].replace("=1", "=7")})
    with pytest.raises(ValidationError, match="greater than 0"):
        CanonicalBlock.model_validate({**data, "locator": {"kind": "pdf_page", "value": 0}})

    oversized = "é" * 1025
    with pytest.raises(ValidationError, match="byte limit"):
        CanonicalBlock.model_validate({**data, "text": oversized, "content_sha256": sha256(oversized.encode()).hexdigest()})
