import io
import json
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pymupdf
import pytest

from ingestion import ingest_papers
from ingestion.contracts import CorpusManifest
from ingestion.ingest_papers import AcquisitionError, acquire_papers


FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/corpus"
REVISION = "2512.19134v2"
URL = f"https://arxiv.org/pdf/{REVISION}"


@pytest.fixture
def source(tmp_path):
    data = json.loads((FIXTURE / "manifest.json").read_bytes())
    data["kind"] = "arxiv"
    paper = data["papers"][0]
    paper["paper_version_id"] = REVISION
    paper["pdf"] = {"path": f"raw/{REVISION}.pdf", "versioned_url": URL, "pin": paper["pdf"]["pin"]}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(data))
    return manifest, tmp_path / paper["pdf"]["path"]


def mock_response(monkeypatch, body, *, url=URL, headers=()):
    response = io.BytesIO(body)
    response.status = 200
    response.geturl = lambda: url
    response.headers = Message()
    for key, value in headers:
        response.headers[key] = value

    def open_pdf(request, timeout):
        assert request.full_url == URL
        assert 0 < timeout < 60
        return response

    monkeypatch.setattr(ingest_papers, "build_opener", lambda *handlers: SimpleNamespace(open=open_pdf))


def forbid_network(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("verification must not open a network connection")

    monkeypatch.setattr(ingest_papers, "build_opener", unexpected)


def run(source, **options):
    manifest, _ = source
    pinned = CorpusManifest.model_validate_json(manifest.read_bytes())
    return acquire_papers(pinned, manifest.parent, **options)


def test_missing_pinned_pdf_can_be_restored(source, monkeypatch):
    manifest, pdf_path = source
    original = manifest.read_bytes()
    with pytest.raises(AcquisitionError, match="missing cached PDF"):
        run(source, offline=True)
    body = (FIXTURE / "synthetic.pdf").read_bytes()
    mock_response(monkeypatch, body)
    assert run(source) == {REVISION: "downloaded"}
    forbid_network(monkeypatch)
    assert run(source, offline=True) == {REVISION: "cached"}
    assert pdf_path.read_bytes() == body
    assert manifest.read_bytes() == original


def test_corrupt_cache_is_not_overwritten(source, monkeypatch):
    _, pdf_path = source
    pdf_path.parent.mkdir()
    pdf_path.write_bytes(b"truncated")
    forbid_network(monkeypatch)
    with pytest.raises(AcquisitionError, match="checksum mismatch"):
        run(source)
    assert pdf_path.read_bytes() == b"truncated"


@pytest.mark.parametrize("failure", ["url", "filename", "not-pdf", "short-read", "too-big", "timeout"])
def test_failed_download_keeps_manifest_and_cleans_temporary_files(source, monkeypatch, failure):
    manifest, pdf_path = source
    original = manifest.read_bytes()
    body = (FIXTURE / "synthetic.pdf").read_bytes()
    options = {}
    if failure == "url":
        options["url"] = URL[:-1] + "1"
    elif failure == "filename":
        options["headers"] = [("Content-Disposition", 'inline; filename="2512.19134v1.pdf"')]
    elif failure == "not-pdf":
        body = b"<!doctype html>"
    elif failure == "short-read":
        options["headers"] = [("Content-Length", str(len(body) + 1))]
    elif failure == "too-big":
        monkeypatch.setattr(ingest_papers, "MAX_PDF_BYTES", len(body) - 1)
    elif failure == "timeout":
        ticks = iter((0, ingest_papers.DOWNLOAD_TIMEOUT_SECONDS + 1))
        monkeypatch.setattr(ingest_papers, "monotonic", lambda: next(ticks))
    mock_response(monkeypatch, body, **options)

    with pytest.raises(AcquisitionError):
        run(source)
    assert manifest.read_bytes() == original
    assert not list(pdf_path.parent.iterdir())


def test_http_error_keeps_manifest_and_cleans_temporary_files(source, monkeypatch):
    manifest, pdf_path = source
    original = manifest.read_bytes()

    def not_found(request, timeout):
        raise HTTPError(request.full_url, 404, "Not found", {}, None)

    monkeypatch.setattr(ingest_papers, "build_opener", lambda *handlers: SimpleNamespace(open=not_found))
    with pytest.raises(AcquisitionError, match="HTTP 404"):
        run(source)
    assert manifest.read_bytes() == original
    assert not list(pdf_path.parent.iterdir())


@pytest.mark.parametrize("text, error", [
    ("", "no extractable text"),
    ("arXiv:2512.19134v1 [cs.CL]", "watermark gives a different revision"),
])
def test_invalid_pdf_contents_are_not_cached(source, monkeypatch, text, error):
    _, pdf_path = source
    with pymupdf.open() as doc:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
        body = doc.tobytes()
    from hashlib import sha256

    manifest, _ = source
    data = json.loads(manifest.read_bytes())
    data["papers"][0]["pdf"]["pin"].update(sha256=sha256(body).hexdigest(), size_bytes=len(body), page_count=1)
    manifest.write_text(json.dumps(data))
    mock_response(monkeypatch, body)
    with pytest.raises(AcquisitionError, match=error):
        run(source)
    assert not list(pdf_path.parent.iterdir())


def test_remote_checksum_drift_leaves_no_cache_file(source, monkeypatch):
    manifest, pdf_path = source
    original = manifest.read_bytes()
    mock_response(monkeypatch, (FIXTURE / "synthetic.pdf").read_bytes() + b"\n")
    with pytest.raises(AcquisitionError, match="checksum mismatch"):
        run(source)
    assert manifest.read_bytes() == original
    assert not list(pdf_path.parent.iterdir())


def test_retry_reuses_only_verified_downloads(source, monkeypatch):
    manifest, first_pdf = source
    data = json.loads(manifest.read_bytes())
    second_revision = "2607.04008v1"
    second_pdf = first_pdf.with_name(f"{second_revision}.pdf")
    data["papers"].append({
        **data["papers"][0],
        "paper_version_id": second_revision,
        "pdf": {
            "path": f"raw/{second_pdf.name}",
            "versioned_url": f"https://arxiv.org/pdf/{second_revision}",
            "pin": data["papers"][0]["pdf"]["pin"],
        },
    })
    manifest.write_text(json.dumps(data))
    original = manifest.read_bytes()
    body = (FIXTURE / "synthetic.pdf").read_bytes()
    downloads = {REVISION: body, second_revision: b"invalid response"}
    monkeypatch.setattr(
        ingest_papers, "stream_pdf", lambda paper, output: output.write(downloads[paper.paper_version_id])
    )

    with pytest.raises(AcquisitionError, match=second_revision):
        run(source)
    assert manifest.read_bytes() == original
    assert first_pdf.read_bytes() == body
    assert not second_pdf.exists()

    downloads[second_revision] = body
    assert run(source) == {REVISION: "cached", second_revision: "downloaded"}
    assert run(source, offline=True) == {REVISION: "cached", second_revision: "cached"}
    assert manifest.read_bytes() == original
