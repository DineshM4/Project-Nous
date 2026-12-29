"""The single SQLite representation for native records and inspected private documents."""

import json
from collections import defaultdict
from hashlib import sha256

from ingestion.errors import InvalidSnapshot
from ingestion.contracts import ElementLocation, Inspection, digest


SCHEMA = """
CREATE TABLE documents(document_id TEXT PRIMARY KEY, metadata TEXT NOT NULL, inspection TEXT);
CREATE TABLE sections(section_id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents,
    ordinal INTEGER NOT NULL, parent_id TEXT REFERENCES sections, heading_id TEXT, level INTEGER,
    UNIQUE(document_id,ordinal));
CREATE TABLE elements(element_id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents,
    ordinal INTEGER NOT NULL, section_id TEXT NOT NULL REFERENCES sections, kind TEXT NOT NULL,
    text TEXT NOT NULL, details TEXT NOT NULL, UNIQUE(document_id,ordinal));
CREATE TABLE locations(element_id TEXT NOT NULL REFERENCES elements, position INTEGER NOT NULL,
    location TEXT NOT NULL, PRIMARY KEY(element_id,position));
CREATE TABLE parents(parent_id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents,
    section_id TEXT REFERENCES sections, kind TEXT NOT NULL, first_ordinal INTEGER NOT NULL,
    last_ordinal INTEGER NOT NULL, token_count INTEGER);
CREATE TABLE chunks(rowid INTEGER PRIMARY KEY, passage_id TEXT UNIQUE NOT NULL,
    document_id TEXT NOT NULL REFERENCES documents, ordinal INTEGER NOT NULL,
    parent_id TEXT NOT NULL REFERENCES parents, token_count INTEGER, content_sha256 TEXT NOT NULL,
    text TEXT NOT NULL, UNIQUE(document_id,ordinal));
CREATE TABLE chunk_spans(passage_id TEXT NOT NULL REFERENCES chunks(passage_id), position INTEGER NOT NULL,
    element_id TEXT NOT NULL REFERENCES elements, start INTEGER NOT NULL, end INTEGER NOT NULL,
    PRIMARY KEY(passage_id,position));
CREATE VIRTUAL TABLE chunks_fts USING fts5(text, content='chunks', content_rowid='rowid');
"""


def pack(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def tables():
    return {name: [] for name in ("documents", "sections", "elements", "locations", "parents", "chunks", "chunk_spans")}


def native(documents, passages, budget=None):
    """Keep the original ID and locator on the whole approved element, even after slicing."""
    rows = tables()
    sections = {}
    for doc, metadata in sorted(documents.items()):
        rows["documents"].append((doc, pack(metadata), None))
        sections[doc] = digest(["native", doc])
        rows["sections"].append((sections[doc], doc, 0, None, None, None))
    ordinal = defaultdict(int)
    element_ord = defaultdict(int)
    for p in passages:
        doc, key, text = p["document_id"], p["passage_id"], p["text"]
        section = sections[doc]
        rows["elements"].append((key, doc, element_ord[doc], section, "native", text, "{}"))
        element_ord[doc] += 1
        rows["locations"].append((key, 0, pack(p["locator"])))
        intervals = budget.windows(text) if budget else [(0, len(text))]
        for start, end in intervals:
            part = text[start:end]
            child = key if part == text else digest([key, start, end, budget.identity, budget.limit])
            count = budget.count(part) if budget else None
            index = ordinal[doc]
            rows["parents"].append((child, doc, section, "native", index, index, count))
            rows["chunks"].append((child, doc, index, child, count, sha256(part.encode()).hexdigest(), part))
            rows["chunk_spans"].append((child, 0, key, start, end))
            ordinal[doc] += 1
    return rows


def private(records):
    rows = tables()
    for inspection, chunks, metadata in records:
        doc = inspection.document_id
        if not chunks.children or chunks.document_id != doc or chunks.extraction_id != inspection.extraction_id:
            raise ValueError("empty or inconsistent private document")
        header = inspection.model_dump(exclude={"sections", "elements"})
        rows["documents"].append((doc, pack(metadata), pack(header)))
        for s in inspection.sections:
            rows["sections"].append((s.section_id, doc, s.ordinal, s.parent_id, s.heading_id, s.level))
        for e in inspection.elements:
            details = e.model_dump(exclude={"element_id", "ordinal", "section_id", "kind", "text", "locations"})
            rows["elements"].append((e.element_id, doc, e.ordinal, e.section_id, e.kind, e.text, pack(details)))
            for i, location in enumerate(e.locations):
                rows["locations"].append((e.element_id, i, pack(location.model_dump())))
        for p in chunks.parents:
            rows["parents"].append((p.parent_id, doc, p.section_id, p.kind, p.first_ordinal, p.last_ordinal, p.token_count))
        for c in chunks.children:
            rows["chunks"].append((c.passage_id, doc, c.ordinal, c.parent_id, c.token_count, c.text_sha256, c.text))
            for i, s in enumerate(c.spans):
                rows["chunk_spans"].append((c.passage_id, i, s.element_id, s.start, s.end))
    return rows


def write_database_rows(db, rows):
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(SCHEMA)
    for table, values in rows.items():
        if values:
            placeholders = ",".join("?" for _ in values[0])
            db.executemany(f"INSERT INTO {table} VALUES ({placeholders})", values)
    db.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")


def finalize(rows):
    # Keep source ordinals independent of the deterministic dense row order.
    rows["chunks"] = [(i, *row) for i, row in enumerate(sorted(rows["chunks"]), 1)]
    return digest(rows)


def read_rows(db):
    rows = tables()
    for table in rows:
        rows[table] = db.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
    return rows


def inspection(db, doc):
    """Rehydrate a verified document for re-chunking. No parser/model required."""
    header, = db.execute("SELECT inspection FROM documents WHERE document_id=?", (doc,)).fetchone()
    sections = [dict(section_id=s, ordinal=i, parent_id=p, heading_id=h, level=l)
                for s, _, i, p, h, l in db.execute("SELECT * FROM sections WHERE document_id=? ORDER BY ordinal", (doc,))]
    elements = []
    for key, _, i, section, kind, text, details in db.execute(
            "SELECT * FROM elements WHERE document_id=? ORDER BY ordinal", (doc,)):
        locations = [json.loads(loc) for loc, in db.execute(
            "SELECT location FROM locations WHERE element_id=? ORDER BY position", (key,))]
        elements.append(dict(element_id=key, ordinal=i, section_id=section, kind=kind,
                             text=text, locations=locations, **json.loads(details)))
    return Inspection(**json.loads(header), sections=sections, elements=elements)


def verify(rows, source, windows=None):
    """Check all source intervals in document order and reconstruct each derived string."""
    private = source.get("transform") == "private-pdf-v1"
    parent_limit = 768
    bounds = source.get("boundaries", {})
    if windows or bounds.get("version") == 2:
        from . import dense
        from .token_windows import CHUNK_PROFILES, tokenizer_identity

        settings = windows or bounds
        tokenizer = settings["tokenizer"]
        if not isinstance(tokenizer, dict):
            raise InvalidSnapshot("incompatible tokenizer profile")
        spec = next((s for s in dense.PROFILES.values() if tokenizer_identity(s).items() <= tokenizer.items()), None)
        if not spec or not 0 < settings["limit"] <= spec["max_wordpieces"]:
            raise InvalidSnapshot("incompatible tokenizer profile")
        profile = spec["key"]
        if windows:
            if private or windows["limit"] != CHUNK_PROFILES[profile].limit:
                raise InvalidSnapshot("incompatible native windows")
        else:
            parent_limit = bounds["parent_limit"]
            if bounds["profile"] != profile or not 0 < parent_limit <= 8192:
                raise InvalidSnapshot("invalid chunk profile or parent limit")
            if bounds["preset"] == "semantic":
                dense.profile(bounds["boundary_model"])
    docs = {doc: json.loads(data) for doc, data, _ in rows["documents"]}
    sections, elements, parents = {}, {}, {}
    positions = defaultdict(int)
    for key, doc, ordinal, parent, heading, level in rows["sections"]:
        if ordinal != positions[doc] or parent is not None and sections.get(parent) != doc:
            raise InvalidSnapshot("invalid section order, cycle or foreign parent")
        sections[key] = doc
        positions[doc] += 1
    positions.clear()
    locations = defaultdict(list)
    for key, i, loc in rows["locations"]:
        if i != len(locations[key]):
            raise InvalidSnapshot("invalid location order")
        locations[key].append(json.loads(loc))
    originals = []
    headers = {doc: json.loads(h) for doc, _, h in rows["documents"]} if private else {}
    for key, doc, i, section, kind, text, details in rows["elements"]:
        if i != positions[doc] or sections[section] != doc or not locations[key]:
            raise InvalidSnapshot("invalid element order, section or location")
        positions[doc] += 1
        data = json.loads(details)
        elements[key] = (doc, i, section, text, data)
        if private:
            header = headers[doc]
            if key != digest([header["extraction_id"], doc, i, kind, digest(text)]):
                raise InvalidSnapshot("element identity mismatch")
            first, last = data["page_range"]
            if not 1 <= first <= last <= header["page_count"]:
                raise InvalidSnapshot("invalid element page range")
            for location in locations[key]:
                loc = ElementLocation.model_validate(location)
                if loc.page is not None and not first <= loc.page <= last:
                    raise InvalidSnapshot("location outside page range")
                if loc.normalized_span and not 0 <= loc.normalized_span[0] < loc.normalized_span[1] <= len(text):
                    raise InvalidSnapshot("location outside element")
        else:
            if len(locations[key]) != 1:
                raise InvalidSnapshot("expected one native locator")
            originals.append(dict(passage_id=key, document_id=doc, text=text,
                                  content_sha256=sha256(text.encode()).hexdigest(), locator=locations[key][0]))
    if private:
        for key, doc, _, _, heading, _ in rows["sections"]:
            if heading and (elements[heading][0] != doc or elements[heading][2] != key):
                raise InvalidSnapshot("foreign heading")
        for doc, _, _, _, data in elements.values():
            if any(elements[ref][0] != doc for ref in data["caption_ids"]):
                raise InvalidSnapshot("foreign caption")
        for doc, h in headers.items():
            if h["document_id"] != doc or source["members"].get(doc) != h["sha256"]:
                raise InvalidSnapshot("private document revision mismatch")
        if set(source["members"]) != set(docs):
            raise InvalidSnapshot("incomplete collection")
    for pid, doc, section, kind, first, last, count in rows["parents"]:
        if not 0 <= first <= last < first + 4 or section and sections[section] != doc:
            raise InvalidSnapshot("invalid parent extent")
        if private and (not 0 < count <= parent_limit or section is None and first != last):
            raise InvalidSnapshot("invalid parent bound")
        parents[pid] = (doc, section, first, last)
    spans = defaultdict(list)
    for key, pos, eid, a, b in rows["chunk_spans"]:
        if pos != len(spans[key]):
            raise InvalidSnapshot("unordered chunk spans")
        spans[key].append((eid, a, b))
    coverage = defaultdict(int)
    families = defaultdict(list)
    family_ids = defaultdict(list)
    previous_end = {}
    positions.clear()
    boundary = digest(source.get("boundaries"))
    for _, key, doc, ordinal, pid, count, sha, text in sorted(rows["chunks"], key=lambda r: (r[2], r[3])):
        owner, section, first, last = parents[pid]
        if owner != doc or ordinal != positions[doc] or not first <= ordinal <= last:
            raise InvalidSnapshot("invalid chunk order or containment")
        positions[doc] += 1
        families[pid].append(ordinal)
        family_ids[pid].append(key)
        if not private and (len(spans[key]) != 1 or pid != key or first != last):
            raise InvalidSnapshot("expected a single native source")
        if not spans[key]:
            raise InvalidSnapshot("missing source extent")
        last_id, _, end = spans[key][-1]
        cursor = (elements[last_id][1], end)
        if doc in previous_end and cursor <= previous_end[doc]:
            raise InvalidSnapshot("non-progressing chunk extent")
        previous_end[doc] = cursor
        parts = []
        previous = None
        for eid, a, b in spans[key]:
            parent, i, sid, raw, data = elements[eid]
            if (parent != doc or not data.get("eligible", True) or section and sid != section
                    or not 0 <= a < b <= len(raw) or a > coverage[eid]
                    or previous is not None and (previous != i - 1 or a or not complete
                                                 or page_range != data.get("page_range"))):
                raise InvalidSnapshot("invalid chunk source extent")
            coverage[eid] = max(b, coverage[eid])
            previous, complete, page_range = i, b == len(raw), data.get("page_range")
            parts.append(raw[a:b])
        if not text.strip() or "\n".join(parts) != text or sha256(text.encode()).hexdigest() != sha:
            raise InvalidSnapshot("chunk reconstruction failed")
        if windows:
            expected = eid if text == raw else digest([eid, a, b, windows["tokenizer"], windows["limit"]])
            if key != expected or not 0 < count <= windows["limit"]:
                raise InvalidSnapshot("native window identity or count mismatch")
        if private and (key != digest([doc, boundary, spans[key]]) or not 0 < count <= source["boundaries"]["limit"]):
            raise InvalidSnapshot("chunk identity or token count mismatch")
    if private and any(k != digest(["parent-v1", doc, family_ids[k]]) for k, (doc, *_) in parents.items()):
        raise InvalidSnapshot("parent identity mismatch")
    if any(families[k] != list(range(a, b + 1)) for k, (_, _, a, b) in parents.items()):
        raise InvalidSnapshot("incomplete parent")
    if any(data.get("eligible", True) and coverage[k] != len(text) for k, (_, _, _, text, data) in elements.items()):
        raise InvalidSnapshot("incomplete source coverage")
    return docs, originals
