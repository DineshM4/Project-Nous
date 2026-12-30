"""Mark a verified passage in memory, preserving the original PDF and its pagination."""

import json
import sqlite3
from itertools import groupby
from threading import Lock
from unicodedata import normalize

from fastapi import APIRouter, Query, Request, Response

from ingestion import ingest_papers
from ingestion.contracts import ROOT
from ..indexing import read_database
from ..registry import BundleRegistry
from .collections import pdf_response
from .errors import error

# PyMuPDF objects must never be used concurrently across request workers.
_pdf_lock = Lock()


def compact(text):
    return "".join(normalize("NFKC", text).replace("\u00ad", "").split())


def rectangles(page, spans):
    """Map normalized text back to glyphs, limited to the recorded blocks or Docling boxes."""
    import pymupdf as pdf

    blocks = page.get_text("rawdict", flags=pdf.TEXTFLAGS_BLOCKS)["blocks"]
    lines = {}
    for text, locations in spans:
        candidates = []
        for location in locations:
            box = location.get("bbox")
            if box and location.get("origin") == "BOTTOMLEFT":
                x0, top, x1, bottom = box
                height = page.cropbox.height
                box = (x0, height - top, x1, height - bottom)
            clip = pdf.Rect(box) + (-2, -2, 2, 2) if box else None
            for block in blocks:
                if block["number"] != location.get("native_block", block["number"]):
                    continue
                for i, line in enumerate(block.get("lines", [])):
                    for span in line["spans"]:
                        for char in span["chars"]:
                            rect = pdf.Rect(char["bbox"])
                            if clip and not clip.contains((rect.tl + rect.br) / 2):
                                continue
                            for c in compact(char["c"]):
                                candidates.append((c, (block["number"], i), rect))
        # Never guess between repeated occurrences or highlight a whole column on a miss.
        needle = compact(text)
        stream = "".join(c for c, _, _ in candidates)
        start = stream.find(needle)
        if not needle or start < 0 or stream.find(needle, start + 1) >= 0:
            continue
        for _, key, rect in candidates[start:start + len(needle)]:
            if not rect.is_empty:
                lines.setdefault(key, pdf.Rect()).include_rect(rect)
    return list(lines.values())


def passage(db, key, number, start, end):
    # Only accept offsets within the indexed text. The UI joins slices with
    # one newline and counts Unicode code points, just like the chunker.
    row = db.execute("SELECT document_id,text FROM chunks WHERE passage_id=?", (key,)).fetchone()
    if not row:
        return None
    doc, text = row
    if end is None:
        end = len(text)
    if not 0 <= start < end <= len(text):
        return None
    rows = db.execute("""
        SELECT s.position, s.end - s.start, l.location
        FROM chunk_spans s JOIN locations l USING(element_id)
        WHERE s.passage_id=? ORDER BY s.position,l.position""", (key,))
    spans = []
    offset = 0
    for _, group in groupby(rows, key=lambda row: row[0]):
        elements = list(group)
        stop = offset + elements[0][1]
        locations = []
        for _, _, raw in elements:
            loc = json.loads(raw)
            if loc.get("kind") == "pdf_page" and loc["value"] == number:
                locations.extend(loc["source_spans"])
            elif loc.get("page") == number:
                locations.append(loc)
        if locations and offset < end and stop > start:
            spans.append((text[max(start, offset):min(end, stop)], locations))
        offset = stop + 1
    if spans:
        return doc, spans
    return None


def marked_pdf(document, number, spans):
    page = document[number - 1]
    boxes = rectangles(page, spans)
    if boxes:
        page.add_highlight_annot(boxes)
    response = pdf_response(document.tobytes())
    response.headers["Content-Disposition"] = f'inline; filename="Nous-page-{number}.pdf"'
    return response


def passage_router(registry: BundleRegistry) -> APIRouter:
    api = APIRouter()

    @api.get("/search/pdf/{alias}/{build}/{key}/{page}", response_class=Response)
    def show(alias: str, build: str, key: str, page: int, request: Request,
             start: int = Query(0, ge=0), end: int | None = Query(None, gt=0), original: bool = False):
        with registry.read(alias) as entry:
            if not entry or entry.manifest["bundle_id"] != build or not entry.ready():
                return error(request, "stale_bundle", 409, "This collection changed. Search again.")
            try:
                with read_database(entry.directory) as db:
                    match = passage(db, key, page, start, end)
                if not match:
                    return error(request, "not_found", 404, "No PDF passage on this page.")
                doc, spans = match
                dataset = entry.manifest["source"]["dataset_id"]
                if dataset in (ingest_papers.FIXTURE, ingest_papers.PAPERS):
                    manifest = ingest_papers.pdf_manifest(dataset)
                    paper = next(p for p in manifest.papers if p.paper_version_id == doc)
                    path = ingest_papers.pdf_cache_path(ROOT, paper)
                    with _pdf_lock, ingest_papers.open_verified_pdf(path, paper) as pdf:
                        return pdf_response(pdf.stream) if original else marked_pdf(pdf, page, spans)
                if alias.startswith("u_") and registry.library:
                    import pymupdf
                    with registry.writer:
                        data = registry.library.read_original(alias[2:], doc)
                    with _pdf_lock, pymupdf.open(stream=data, filetype="pdf") as pdf:
                        return pdf_response(pdf.stream) if original else marked_pdf(pdf, page, spans)
            except (ingest_papers.AcquisitionError, OSError, sqlite3.Error, ValueError, RuntimeError, IndexError, StopIteration):
                return error(request, "source_unavailable", 503, "Cannot verify or display this PDF.")
            return error(request, "not_found", 404, "No PDF for this record.")

    return api
