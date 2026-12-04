"""
Regression tests for the original LaTeX-first acquisition path.

No real network calls or Docling model loading — arxiv.Client, requests,
and DocumentConverter are all mocked. Run from the repository root with pytest tests/ingestion/test_legacy_ingest.py.
"""
import io
import tarfile
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from ingestion import ingest_papers


def make_result(pdf_url="https://arxiv.org/pdf/fake.pdf"):
    """Builds a fake arxiv.Result-like object with the attributes fetch_raw reads."""
    return SimpleNamespace(
        title="Fake Paper Title",
        authors=[SimpleNamespace(name="A. Uthor")],
        published=datetime(2024, 1, 1),
        summary="A fake summary.",
        pdf_url=pdf_url,
    )


def make_tar_bytes(files: dict) -> bytes:
    """Builds an in-memory tar.gz containing the given {filename: content} entries."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, content in files.items():
            data = content.encode("utf-8")
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@pytest.fixture
def client():
    return MagicMock()


@pytest.fixture
def converter():
    return MagicMock()


# 1. Paper not found on arXiv
def test_paper_not_found(client, converter, tmp_path):
    client.results.return_value = iter([])  # no results
    out = ingest_papers.fetch_raw(
        "0000.00000", client, converter, dest_dir=str(tmp_path))
    assert out is None


# 2. arxiv.Client.results raises
def test_search_raises(client, converter, tmp_path):
    client.results.side_effect = RuntimeError("network down")
    out = ingest_papers.fetch_raw(
        "0000.00000", client, converter, dest_dir=str(tmp_path))
    assert out is None


# 3. LaTeX fetch returns non-200 -> falls through to PDF path
@patch("ingestion.ingest_papers.download_file")
@patch("ingestion.ingest_papers.requests.get")
def test_latex_non_200_falls_back_to_pdf(mock_get, mock_download, client, converter, tmp_path):
    client.results.return_value = iter([make_result()])
    mock_get.return_value = SimpleNamespace(status_code=404)

    mock_download.return_value = True
    converter.convert.return_value = SimpleNamespace(
        document=SimpleNamespace(export_to_markdown=lambda: "pdf markdown")
    )

    out = ingest_papers.fetch_raw(
        "1111.11111", client, converter, dest_dir=str(tmp_path))

    assert out["source_type"] == "docling_pdf"
    assert out["content"] == "pdf markdown"


# 4. LaTeX 200 but content isn't a valid tar/gzip -> falls through to PDF path
@patch("ingestion.ingest_papers.download_file")
@patch("ingestion.ingest_papers.requests.get")
def test_latex_invalid_tarfile_falls_back_to_pdf(mock_get, mock_download, client, converter, tmp_path):
    client.results.return_value = iter([make_result()])
    mock_get.return_value = SimpleNamespace(
        status_code=200, content=b"not a real gzip file")

    mock_download.return_value = True
    converter.convert.return_value = SimpleNamespace(
        document=SimpleNamespace(export_to_markdown=lambda: "pdf markdown")
    )

    out = ingest_papers.fetch_raw(
        "2222.22222", client, converter, dest_dir=str(tmp_path))

    assert out["source_type"] == "docling_pdf"


# 5. LaTeX extracts fine but archive has no .tex files -> empty content -> falls back to PDF
@patch("ingestion.ingest_papers.download_file")
@patch("ingestion.ingest_papers.requests.get")
def test_latex_no_tex_members_falls_back_to_pdf(mock_get, mock_download, client, converter, tmp_path):
    client.results.return_value = iter([make_result()])
    tar_bytes = make_tar_bytes({"readme.txt": "no tex here"})
    mock_get.return_value = SimpleNamespace(status_code=200, content=tar_bytes)

    mock_download.return_value = True
    converter.convert.return_value = SimpleNamespace(
        document=SimpleNamespace(export_to_markdown=lambda: "pdf markdown")
    )

    out = ingest_papers.fetch_raw(
        "3333.33333", client, converter, dest_dir=str(tmp_path))

    assert out["source_type"] == "docling_pdf"


# 6. PDF download fails (LaTeX also unavailable) -> returns None
@patch("ingestion.ingest_papers.download_file")
@patch("ingestion.ingest_papers.requests.get")
def test_pdf_download_fails_returns_none(mock_get, mock_download, client, converter, tmp_path):
    client.results.return_value = iter([make_result()])
    mock_get.return_value = SimpleNamespace(status_code=404)
    mock_download.return_value = False

    out = ingest_papers.fetch_raw(
        "4444.44444", client, converter, dest_dir=str(tmp_path))

    assert out is None
    converter.convert.assert_not_called()


# 7. PDF downloads but Docling conversion raises -> returns None AND file is cleaned up
@patch("ingestion.ingest_papers.download_file")
@patch("ingestion.ingest_papers.requests.get")
def test_pdf_convert_raises_cleans_up_file(mock_get, mock_download, client, converter, tmp_path):
    client.results.return_value = iter([make_result()])
    mock_get.return_value = SimpleNamespace(status_code=404)

    expected_pdf_path = tmp_path / "5555.55555.pdf"

    def fake_download(url, dest_path, headers=None):
        # Simulate download_file actually writing a file to disk
        open(dest_path, "wb").write(b"%PDF-fake")
        return True

    mock_download.side_effect = fake_download
    converter.convert.side_effect = RuntimeError("docling blew up")

    out = ingest_papers.fetch_raw(
        "5555.55555", client, converter, dest_dir=str(tmp_path))

    assert out is None
    assert not expected_pdf_path.exists()  # regression test for the cleanup bug


# 8. Happy path: LaTeX source fetches and parses successfully
@patch("ingestion.ingest_papers.requests.get")
def test_happy_path_latex(mock_get, client, converter, tmp_path):
    client.results.return_value = iter([make_result()])
    tar_bytes = make_tar_bytes(
        {"main.tex": "\\begin{document}hello\\end{document}"})
    mock_get.return_value = SimpleNamespace(status_code=200, content=tar_bytes)

    out = ingest_papers.fetch_raw(
        "6666.66666", client, converter, dest_dir=str(tmp_path))

    assert out["source_type"] == "latex"
    assert "hello" in out["content"]
    assert out["arxiv_id"] == "6666.66666"
    converter.convert.assert_not_called()  # PDF path should never be reached


# 9. Happy path: PDF fallback succeeds and cleans up the PDF afterward
@patch("ingestion.ingest_papers.download_file")
@patch("ingestion.ingest_papers.requests.get")
def test_happy_path_pdf_cleans_up_after_success(mock_get, mock_download, client, converter, tmp_path):
    client.results.return_value = iter([make_result()])
    mock_get.return_value = SimpleNamespace(status_code=404)

    expected_pdf_path = tmp_path / "7777.77777.pdf"

    def fake_download(url, dest_path, headers=None):
        open(dest_path, "wb").write(b"%PDF-fake")
        return True

    mock_download.side_effect = fake_download
    converter.convert.return_value = SimpleNamespace(
        document=SimpleNamespace(
            export_to_markdown=lambda: "converted markdown")
    )

    out = ingest_papers.fetch_raw(
        "7777.77777", client, converter, dest_dir=str(tmp_path))

    assert out["source_type"] == "docling_pdf"
    assert out["content"] == "converted markdown"
    assert not expected_pdf_path.exists()  # cleaned up even on success
