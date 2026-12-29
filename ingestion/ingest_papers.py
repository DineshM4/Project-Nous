"""Acquire and verify the original PDFs in a versioned corpus manifest."""

from __future__ import annotations

import os
import re
import ssl
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from typing import TYPE_CHECKING, BinaryIO
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

from .contracts import ROOT, CorpusManifest, Paper, PdfPin

if TYPE_CHECKING:
    from pymupdf import Document
    from .library import Library


FIXTURE = "nous-fixture"
PAPERS = "nous-approved-papers"
# The demo and the test suite share the same pinned documents and public URLs.
DEMO_ROOT = "tests/fixtures"
_MANIFEST_PATHS = {
    FIXTURE: f"{DEMO_ROOT}/search/manifest.json",
    PAPERS: "corpus/manifest.json",
}
MAX_PDF_BYTES = 32 * 1024 * 1024
SOCKET_TIMEOUT_SECONDS = 10
DOWNLOAD_TIMEOUT_SECONDS = 60
ARXIV_WATERMARK = re.compile(r"^arXiv:[ \t]*(\d{4}\.\d{4,5}v[1-9]\d*)\s+\[", re.MULTILINE)


class AcquisitionError(Exception):
    """An input could not be acquired or verified against the manifest."""


class DownloadFailed(AcquisitionError):
    """The requested document could not be downloaded."""


class DocumentTooLarge(AcquisitionError):
    """The download exceeds the import limit."""


class RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def pdf_manifest(dataset: str) -> CorpusManifest:
    """Only the two curated manifests may supply PDF records."""
    manifest = CorpusManifest.model_validate_json((ROOT / _MANIFEST_PATHS[dataset]).read_bytes())
    if dataset == FIXTURE:
        if manifest.kind != "fixture":
            raise ValueError("expected a synthetic fixture manifest")
        return manifest
    if manifest.kind != "arxiv" or len(manifest.papers) != 8:
        raise ValueError("expected 8 arXiv papers")
    for paper in manifest.papers:
        reuse = paper.public_reuse
        if reuse.bundle_text != "allowed" or reuse.displayed_excerpts != "allowed":
            raise ValueError(f"{paper.paper_version_id}: public text and excerpt reuse must both be allowed")
        if not paper.license.terms_url or not paper.license.evidence_url:
            raise ValueError(f"{paper.paper_version_id}: missing license terms or version-specific evidence")
        if not reuse.approved_blocks:
            raise ValueError(f"{paper.paper_version_id}: no approved blocks for public use")
    return manifest


def pdf_metadata(dataset, manifest):
    source = {"dataset_id": dataset, "transform": "canonical-pdf-block-v1",
              "parser": manifest.parser.model_dump(mode="json"),
              "input_sha256": {"manifest.json": sha256(manifest.snapshot_bytes()).hexdigest()}}
    documents = {p.paper_version_id: {"attribution": p.attribution.model_dump(mode="json"),
                                     "license": p.license.model_dump(mode="json"),
                                     "reuse": p.public_reuse.note} for p in manifest.papers}
    return source, documents


def pdf_cache_path(root: Path, paper: Paper) -> Path:
    path = root / paper.pdf.path
    if not path.resolve().is_relative_to(root.resolve()):
        raise AcquisitionError("PDF cache path resolves outside the repository")
    return path


@contextmanager
def open_verified_pdf(path: Path, paper: Paper) -> Iterator[Document]:
    """Open exactly the bytes checked against the pin for parsing."""
    import pymupdf

    with path.open("rb") as file:
        contents = file.read(MAX_PDF_BYTES + 1)
    size = len(contents)
    if size > MAX_PDF_BYTES:
        raise AcquisitionError(f"PDF exceeds {MAX_PDF_BYTES} bytes")
    expected = paper.pdf.pin
    if sha256(contents).hexdigest() != expected.sha256:
        raise AcquisitionError(f"PDF checksum mismatch at {path}")
    if size != expected.size_bytes:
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
            if page_count != expected.page_count:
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

        yield document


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
        import certifi
        tls.load_verify_locations(cafile=certifi.where())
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


def download_pdf(paper: Paper, destination: Path) -> None:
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
            with open_verified_pdf(temporary, paper):
                os.link(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)


def acquire_papers(manifest: CorpusManifest, root: Path, *, offline: bool = False) -> dict[str, str]:
    """Fetch missing pinned revisions only. Never replace a PDF or modify the manifest."""
    results = {}
    for paper in manifest.papers:
        try:
            destination = pdf_cache_path(root, paper)
            if destination.exists():
                with open_verified_pdf(destination, paper):
                    results[paper.paper_version_id] = "cached"
            elif offline or paper.pdf.versioned_url is None:
                raise AcquisitionError(f"missing cached PDF at {destination}")
            else:
                download_pdf(paper, destination)
                results[paper.paper_version_id] = "downloaded"
        except (AcquisitionError, OSError) as error:
            raise AcquisitionError(f"{paper.paper_version_id}: {error}") from error
    return results


# General-purpose originals are private. Only the curated path above uses native blocks.
MAX_PAGES = 100
USER_WATERMARK = re.compile(
    r"^arXiv:[ \t]*((?:[0-9]{4}\.[0-9]{4,5}|[a-z-]+(?:\.[A-Z]{2})?/[0-9]{7})v[1-9][0-9]*)\s",
    re.MULTILINE,
)


def _check_pdf(path: Path) -> tuple[int, str | None]:
    """Use Docling's lightweight PDFium dependency for preflight, never for indexing."""
    import pypdfium2 as pdf

    with path.open("rb") as stream:
        if stream.read(5) != b"%PDF-":
            raise AcquisitionError("invalid PDF signature")
    try:
        with pdf.PdfDocument(path) as doc:
            if pdf.raw.FPDF_GetSecurityHandlerRevision(doc) != -1:
                raise AcquisitionError("encrypted PDF")
            if not pdf.raw.FPDF_DocumentHasValidCrossReferenceTable(doc):
                raise AcquisitionError("damaged PDF")
            if not 0 < len(doc) <= MAX_PAGES:
                raise AcquisitionError(f"expected 1 to {MAX_PAGES} pages")
            for number in range(len(doc)):
                with closing(doc[number]) as page, closing(page.get_textpage()) as text_page:
                    text = text_page.get_text_bounded()
                if text.strip():
                    watermark = USER_WATERMARK.search(text) if number == 0 else None
                    return len(doc), watermark[1] if watermark else None
    except (pdf.PdfiumError, ValueError) as error:
        raise AcquisitionError("unreadable or encrypted PDF") from error
    raise AcquisitionError("unsupported PDF without extractable text (OCR disabled)")


def import_pdf(library: Library, key: str, name: str, stream: BinaryIO):
    """A display name never becomes a filesystem path."""
    if (not name.strip() or len(name) > 255 or not name.isprintable() or name in (".", "..")
            or any(char in name for char in "/\\:")):
        raise AcquisitionError("invalid PDF display name")
    return _receive(library, key, name, iter(lambda: stream.read(65536), b""), "application/pdf", None)


def _receive(library, key, reference, chunks, media_type, length, resolved_url=None, identifier=None):
    library.collection(key)
    if media_type.partition(";")[0].strip().lower() != "application/pdf":
        raise AcquisitionError("expected application/pdf")
    if length is not None and (type(length) is not int or not 0 < length <= MAX_PDF_BYTES):
        raise DocumentTooLarge("invalid or excessive declared PDF length")

    with NamedTemporaryFile(dir=library.staging, prefix=".intake-", suffix=".part") as output:
        hashed = sha256()
        size = 0
        for chunk in chunks:
            size += len(chunk)
            if size > MAX_PDF_BYTES:
                raise DocumentTooLarge("PDF exceeds size limit")
            hashed.update(chunk)
            output.write(chunk)
        if not size or length is not None and size != length:
            raise AcquisitionError("empty PDF or incorrect content length")
        output.flush()
        os.fsync(output.fileno())
        path = Path(output.name)
        count, watermark = _check_pdf(path)
        if identifier and watermark and identifier not in (watermark, watermark.rsplit("v", 1)[0]):
            raise AcquisitionError("arXiv watermark does not match requested paper")
        pin = PdfPin(sha256=hashed.hexdigest(), acquired_at=datetime.now(UTC), size_bytes=size, page_count=count)
        return library.add(key, path, pin, reference, resolved_url, watermark if identifier else None)


# https://info.arxiv.org/help/arxiv_identifier.html
_ARCHIVES = set("""
acc-phys adap-org alg-geom ao-sci astro-ph atom-ph bayes-an chao-dyn chem-ph
cmp-lg comp-gas cond-mat cs dg-ga funct-an gr-qc hep-ex hep-lat hep-ph hep-th
math math-ph mtrl-th nlin nucl-ex nucl-th patt-sol physics plasm-ph q-alg
q-bio quant-ph solv-int supr-con
""".split())
_ARXIV_LINK = re.compile(
    r"https://arxiv\.org/(?:abs|pdf)/"
    r"(?P<id>(?:(?P<archive>[a-z]+(?:-[a-z]+)?)(?:\.[A-Z]{2})?/)?"
    r"(?P<date>[0-9]{4})(?P<number>\.?[0-9]{3,5})(?:v[1-9][0-9]*)?)"
    r"(?:\.pdf)?(?:#page=[1-9][0-9]*)?"
)


def arxiv_id(reference: str) -> str:
    """Parse the entire submitted reference before constructing a new fixed-host URL."""
    match = _ARXIV_LINK.fullmatch(reference)
    if not match or len(reference) > 256:
        raise AcquisitionError("expected an HTTPS arXiv paper link")
    date, number, archive = match["date"], match["number"], match["archive"]
    if archive:
        valid = (archive in _ARCHIVES and (date >= "9107" or date <= "0703")
                 and len(number) == 3 and number.isdecimal())
    else:
        valid = date >= "0704" and number.startswith(".") and len(number) == (5 if date < "1501" else 6)
    if not valid or not 1 <= int(date[2:]) <= 12 or not int(number.strip(".")):
        raise AcquisitionError("invalid arXiv identifier")
    return match["id"]


def import_arxiv(library: Library, key: str, reference: str, *, transport=None):
    import httpx

    identifier = arxiv_id(reference)
    library.collection(key)
    url = f"https://arxiv.org/pdf/{identifier}"
    headers = {"User-Agent": "ProjectNous/1.0 (single paper import)",
               "Accept": "application/pdf", "Accept-Encoding": "identity"}
    deadline = monotonic() + DOWNLOAD_TIMEOUT_SECONDS

    def bounded(response):
        for chunk in response.iter_bytes():
            if monotonic() >= deadline:
                raise DownloadFailed("PDF download timed out")
            yield chunk
        if monotonic() >= deadline:
            raise DownloadFailed("PDF download timed out")

    try:
        with httpx.Client(timeout=SOCKET_TIMEOUT_SECONDS, trust_env=False, follow_redirects=False,
                          transport=transport) as client, client.stream("GET", url, headers=headers) as response:
            if response.status_code != 200 or str(response.url) != url:
                raise DownloadFailed(f"arXiv download rejected (HTTP {response.status_code})")
            if response.headers.get("content-encoding", "identity").lower() != "identity":
                raise AcquisitionError("encoded PDF response")
            declared = response.headers.get("content-length")
            if declared is not None and not re.fullmatch("[0-9]{1,12}", declared):
                raise AcquisitionError("invalid content length")
            return _receive(library, key, reference, bounded(response), response.headers.get("content-type", ""),
                            int(declared) if declared is not None else None, url, identifier)
    except httpx.HTTPError as error:
        raise DownloadFailed("arXiv download failed") from error
