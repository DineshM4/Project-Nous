"""Acquire and verify the original PDFs in a versioned corpus manifest."""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import re
import ssl
import stat
import sys
import tarfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from typing import TYPE_CHECKING, BinaryIO, Literal
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

import arxiv
import requests

if __package__:
    from .contracts import CorpusManifest, Paper, PdfPin
else:
    from contracts import CorpusManifest, Paper, PdfPin

if TYPE_CHECKING:
    from pymupdf import Document

    from docling.document_converter import DocumentConverter


logger = logging.getLogger(__name__)

MAX_PDF_BYTES = 32 * 1024 * 1024
SOCKET_TIMEOUT_SECONDS = 10
DOWNLOAD_TIMEOUT_SECONDS = 60
ARXIV_WATERMARK = re.compile(r"^arXiv:[ \t]*(\d{4}\.\d{4,5}v[1-9]\d*)\s+\[", re.MULTILINE)


def download_file(url: str, dest_path: str, headers: dict = None) -> bool:
    """Downloads a file safely using requests with custom headers."""
    try:
        response = requests.get(url, stream=True, headers=headers, timeout=30)
        response.raise_for_status()
        with open(dest_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:  # Filter out keep-alive new chunks
                    f.write(chunk)
        return True
    except Exception as e:
        logger.error(f"Failed to download {url}: {e}")
        return False


def fetch_raw(arxiv_id: str, client: arxiv.Client, converter: DocumentConverter, dest_dir: str = "raw") -> dict | None:
    """
    Legacy acquisition for callers that still consume LaTeX or Docling Markdown.
    """
    try:
        search = arxiv.Search(id_list=[arxiv_id])
        result = next(client.results(search), None)
        if result is None:
            logger.error(f"No results found for {arxiv_id}")
            return None
    except Exception as e:
        logger.error(f"Error searching for {arxiv_id}: {e}")
        return None

    dest_path = Path(dest_dir)
    dest_path.mkdir(parents=True, exist_ok=True)

    meta = {
        "arxiv_id": arxiv_id,
        "title": result.title,
        "authors": [a.name for a in result.authors],
        "published": result.published.isoformat(),
        "summary": result.summary
    }

    # Custom headers required by arXiv API to prevent rate-limiting/blocks
    headers = {
        "User-Agent": "MyRAGProject/1.0 (dineshkumar.madasamy@gmail.com)"}

    # 1. Try LaTeX source
    try:
        logger.info(f"Downloading source for {arxiv_id}...")
        source_url = f"https://arxiv.org/e-print/{arxiv_id}"
        response = requests.get(source_url, headers=headers, timeout=30)

        if response.status_code == 200:
            # OPTIMIZATION: Collect text fragments in a list instead of string concatenation (+=)
            tex_fragments = []

            try:
                with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as tar:
                    tex_members = sorted(
                        [m for m in tar.getmembers() if m.name.endswith('.tex')],
                        key=lambda x: x.name
                    )

                    for member in tex_members:
                        try:
                            f = tar.extractfile(member)
                            if f:
                                tex_fragments.append(
                                    f"\n\n% --- File: {member.name} ---\n\n")
                                tex_fragments.append(
                                    f.read().decode('utf-8', errors='ignore'))
                        except Exception as e:
                            logger.warning(
                                f"Could not read {member.name}: {e}")
            except Exception as e:
                logger.warning(
                    f"Tarfile extraction failed for {arxiv_id}: {e}")

            # Merge the fragments highly efficiently only if we found any text
            if tex_fragments:
                tex_content = "".join(tex_fragments)
                logger.info(f"{arxiv_id}: Fetched via LaTeX")
                return {**meta, "source_type": "latex", "content": tex_content}
        else:
            logger.warning(
                f"Failed to fetch LaTeX for {arxiv_id}. HTTP {response.status_code}")

    except Exception as e:
        logger.warning(f"LaTeX fetch failed for {arxiv_id}: {e}")

    # 2. Fallback to PDF via Docling
    pdf_path = dest_path / f"{arxiv_id}.pdf"
    try:
        logger.info(f"Downloading PDF for {arxiv_id}...")
        if download_file(result.pdf_url, str(pdf_path), headers=headers):
            logger.info(f"{arxiv_id}: Converting PDF via Docling...")
            conv_result = converter.convert(str(pdf_path))
            doc_text = conv_result.document.export_to_markdown()
            return {**meta, "source_type": "docling_pdf", "content": doc_text}
    except Exception as e:
        logger.error(f"PDF fetch/conversion failed for {arxiv_id}: {e}")
        return None
    finally:
        # Clean up the PDF whether conversion succeeded or failed
        if pdf_path.exists():
            pdf_path.unlink()


class AcquisitionError(Exception):
    """An input could not be acquired or verified against the manifest."""


@dataclass(frozen=True)
class AcquiredPaper:
    paper_version_id: str
    status: Literal["cached", "downloaded"]
    pin: PdfPin


class RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def pdf_cache_path(root: Path, paper: Paper) -> Path:
    path = root / paper.pdf.path
    if not path.resolve().is_relative_to(root.resolve()):
        raise AcquisitionError("PDF cache path resolves outside the repository")
    return path


@contextmanager
def open_verified_pdf(
    path: Path, paper: Paper, expected: PdfPin | None
) -> Iterator[tuple[Document, PdfPin]]:
    """Open exactly the bytes checked against the pin for parsing."""
    import pymupdf

    with path.open("rb") as file:
        contents = file.read(MAX_PDF_BYTES + 1)
    size = len(contents)
    if size > MAX_PDF_BYTES:
        raise AcquisitionError(f"PDF exceeds {MAX_PDF_BYTES} bytes")
    digest = sha256(contents).hexdigest()
    if expected is not None and digest != expected.sha256:
        raise AcquisitionError(f"PDF checksum mismatch at {path}")
    if expected is not None and size != expected.size_bytes:
        raise AcquisitionError(f"PDF size does not match the manifest at {path}")
    if not contents.startswith(b"%PDF-"):
        raise AcquisitionError("response is not a PDF")

    try:
        document = pymupdf.open(stream=contents, filetype="pdf")
    except (RuntimeError, ValueError) as error:
        raise AcquisitionError("PDF could not be opened or read") from error

    with document:
        try:
            page_count = document.page_count
            if document.needs_pass or document.is_repaired or not page_count:
                raise AcquisitionError("PDF is encrypted, damaged, or has no pages")
            if expected is not None and page_count != expected.page_count:
                raise AcquisitionError("PDF page count does not match the manifest")
            first_page = document[0].get_text()
            watermark = ARXIV_WATERMARK.search(first_page)
            if paper.pdf.versioned_url is not None and watermark:
                if watermark[1] != paper.paper_version_id:
                    raise AcquisitionError(f"PDF watermark gives a different revision: {watermark[1]}")
            if not first_page.strip() and not any(
                document[index].get_text().strip() for index in range(1, page_count)
            ):
                raise AcquisitionError("PDF has no extractable text")
        except (RuntimeError, ValueError) as error:
            raise AcquisitionError("PDF could not be opened or read") from error

        pin = expected or PdfPin(
            sha256=digest,
            acquired_at=datetime.now(UTC),
            size_bytes=size,
            page_count=page_count,
        )
        yield document, pin


def inspect_pdf(path: Path, paper: Paper, expected: PdfPin | None) -> PdfPin:
    """Validate bytes and readable text, returning a pin for this observation."""
    with open_verified_pdf(path, paper, expected) as (_, pin):
        return pin


def stream_pdf(paper: Paper, output: BinaryIO) -> None:
    url = str(paper.pdf.versioned_url)
    request = Request(url, headers={
        "User-Agent": "ProjectNous/1.0",
        "Accept": "application/pdf",
        "Accept-Encoding": "identity",
    })
    trust_paths = ssl.get_default_verify_paths()
    tls = ssl.create_default_context()
    if trust_paths.cafile is None and trust_paths.capath is None:
        tls.load_verify_locations(cafile=requests.certs.where())
    opener = build_opener(RejectRedirects(), HTTPSHandler(context=tls))
    deadline = monotonic() + DOWNLOAD_TIMEOUT_SECONDS

    try:
        with opener.open(request, timeout=SOCKET_TIMEOUT_SECONDS) as response:
            if response.status != 200 or response.geturl() != url:
                raise AcquisitionError("download did not return the exact revision URL with HTTP 200")
            filename = response.headers.get_filename()
            if filename is not None and filename != f"{paper.paper_version_id}.pdf":
                raise AcquisitionError(f"download filename gives a different revision: {filename}")
            if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise AcquisitionError("server returned a content-encoded PDF")

            declared_length = response.headers.get("Content-Length")
            length = None
            if declared_length is not None:
                if not declared_length.isascii() or not declared_length.isdecimal() or len(declared_length) > 12:
                    raise AcquisitionError("invalid PDF Content-Length")
                length = int(declared_length)
                if not 0 < length <= MAX_PDF_BYTES:
                    raise AcquisitionError("declared PDF size is empty or exceeds the download limit")

            received = 0
            while True:
                chunk = response.read1(64 * 1024)
                if monotonic() >= deadline:
                    raise AcquisitionError("PDF download exceeded its time limit")
                if not chunk:
                    break
                received += len(chunk)
                if received > MAX_PDF_BYTES:
                    raise AcquisitionError(f"PDF download exceeds {MAX_PDF_BYTES} bytes")
                output.write(chunk)
            if length is not None and received != length:
                raise AcquisitionError("PDF download length does not match Content-Length")
    except HTTPError as error:
        error.close()
        raise AcquisitionError(f"HTTP {error.code} for {url}") from error
    except (URLError, TimeoutError, HTTPException) as error:
        raise AcquisitionError(f"PDF download failed for {url}: {error}") from error


def download_pdf(paper: Paper, destination: Path) -> AcquiredPaper:
    """Validate a download before adding it to the cache without replacing files."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".part", delete=False
    ) as output:
        temporary = Path(output.name)
        try:
            stream_pdf(paper, output)
            output.flush()
            os.fsync(output.fileno())
            pin = inspect_pdf(temporary, paper, paper.pdf.pin)
            try:
                os.link(temporary, destination)
            except FileExistsError:
                inspect_pdf(destination, paper, pin)
                return AcquiredPaper(paper.paper_version_id, "cached", pin)
            return AcquiredPaper(paper.paper_version_id, "downloaded", pin)
        finally:
            temporary.unlink(missing_ok=True)


def write_pins(path: Path, original: bytes, data: dict) -> None:
    """Publish the complete manifest atomically after all acquisitions pass."""
    contents = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".part", delete=False) as output:
        temporary = Path(output.name)
        try:
            os.fchmod(output.fileno(), stat.S_IMODE(path.stat().st_mode))
            output.write(contents)
            output.flush()
            os.fsync(output.fileno())
            if path.read_bytes() != original:
                raise AcquisitionError("manifest changed during acquisition; rerun with the current file")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def acquire_manifest(
    manifest_path: Path, *, root: Path, offline: bool = False, record_pins: bool = False
) -> list[AcquiredPaper]:
    """Verify cached inputs or acquire them from their exact arXiv URLs."""
    if offline and record_pins:
        raise AcquisitionError("recording first-time pins requires an online acquisition")
    root = root.resolve()
    manifest_path = manifest_path.resolve()
    original = manifest_path.read_bytes()
    data = json.loads(original)
    manifest = CorpusManifest.model_validate(data)

    unpinned = [paper.paper_version_id for paper in manifest.papers if paper.pdf.pin is None]
    if unpinned and not record_pins:
        raise AcquisitionError(f"unrecorded PDF pins for {', '.join(unpinned)}; use --record-pins online")

    results = []
    for paper, entry in zip(manifest.papers, data["papers"], strict=True):
        try:
            destination = pdf_cache_path(root, paper)
            if paper.pdf.pin is not None and destination.exists():
                pin = inspect_pdf(destination, paper, paper.pdf.pin)
                result = AcquiredPaper(paper.paper_version_id, "cached", pin)
            elif offline or paper.pdf.versioned_url is None:
                raise AcquisitionError(f"missing cached PDF at {destination}")
            else:
                result = download_pdf(paper, destination)
            if paper.pdf.pin is None:
                entry["pdf"]["pin"] = result.pin.model_dump(mode="json")
            results.append(result)
        except (AcquisitionError, OSError) as error:
            raise AcquisitionError(f"{paper.paper_version_id}: {error}") from error

    if unpinned:
        write_pins(manifest_path, original, data)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--offline", action="store_true", help="verify cached inputs without network access")
    modes.add_argument("--record-pins", action="store_true", help="record missing pins from verified arXiv downloads")
    args = parser.parse_args()
    try:
        results = acquire_manifest(
            args.manifest, root=Path.cwd(), offline=args.offline, record_pins=args.record_pins
        )
    except (AcquisitionError, OSError, ValueError) as error:
        print(f"Acquisition failed: {error}", file=sys.stderr)
        return 1
    for result in results:
        pin = result.pin
        print(f"{result.paper_version_id} {result.status}: {pin.page_count} pages, {pin.size_bytes} bytes, {pin.sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
