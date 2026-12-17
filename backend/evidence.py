"""Resolve a bounded neighborhood of verified v3 source slices, in document order."""

import json
from dataclasses import dataclass

from ingestion.contracts import digest
from .chunking import Slice, render


@dataclass(frozen=True)
class Source:
    document: str
    ordinal: int
    section: str
    text: str
    eligible: bool
    pages: list[int] | None


@dataclass(frozen=True)
class Child:
    ordinal: int
    parent: str | None
    spans: tuple[Slice, ...]


@dataclass(frozen=True)
class Block:
    spans: tuple[Slice, ...]
    matches: tuple[str, ...]


class Sources:
    """Read only anchors, their siblings and immediate neighbors from the open snapshot."""

    def __init__(self, index, keys, expansion):
        self.db = index.db
        self.elements = {}
        self.children = {}
        self.by_position = {}
        self.identities = {}
        if not keys:
            return
        marks = ",".join("?" for _ in keys)
        nearby = "c.passage_id=a.passage_id"
        if expansion != "flat":
            nearby = "c.ordinal BETWEEN a.ordinal-1 AND a.ordinal+1"
            if expansion == "parent":
                nearby += " OR c.ordinal BETWEEN p.first_ordinal AND p.last_ordinal"
        rows = self.db.execute(f"""
            WITH wanted AS (
                SELECT DISTINCT c.passage_id,c.document_id,c.ordinal,c.parent_id
                FROM chunks a LEFT JOIN parents p ON p.parent_id=a.parent_id
                JOIN chunks c ON c.document_id=a.document_id AND ({nearby})
                WHERE a.passage_id IN ({marks}))
            SELECT w.*, s.element_id,s.start,s.end,e.ordinal,e.section_id,e.text,e.details
            FROM wanted w JOIN chunk_spans s USING(passage_id)
            JOIN elements e ON e.element_id=s.element_id AND e.document_id=w.document_id
            ORDER BY w.passage_id,s.position
        """, keys)
        for key, doc, pos, parent, eid, start, end, ordinal, section, text, details in rows:
            if eid not in self.elements:
                data = json.loads(details)
                self.elements[eid] = Source(doc, ordinal, section, text, data.get("eligible", True),
                                            data.get("page_range"))
            self.by_position[doc, pos] = key
            previous = self.children[key].spans if key in self.children else ()
            self.children[key] = Child(pos, parent, previous + (Slice(eid, start, end),))
        source = index.manifest["source"]
        for doc, header in self.db.execute(f"""
                SELECT DISTINCT d.document_id,d.inspection FROM documents d JOIN chunks c USING(document_id)
                WHERE c.passage_id IN ({marks})""", keys):
            info = json.loads(header) if header else {}
            revision = info.get("sha256") or source.get("archive_sha256") or doc
            self.identities[doc] = (revision, info.get("extraction_id") or digest(source))

    def document(self, spans):
        return self.elements[spans[0].element_id].document

    def project(self, spans):
        text = render(self.elements, spans)
        doc = self.document(spans)
        revision, extraction = self.identities[doc]
        key = digest(["newline-v1", doc, revision, extraction,
                      [(s.element_id, s.start, s.end) for s in spans], digest(text)])
        return {"id": key, "text": text}

    def section_paths(self, spans):
        """Resolve private headings without copying them into the model input."""
        headings = dict.fromkeys(self.elements[s.element_id].section for s in spans
                                 if self.elements[s.element_id].pages is not None)
        paths = []
        for section in headings:
            path = []
            while section:
                section, heading = self.db.execute("""
                    SELECT s.parent_id,e.text FROM sections s LEFT JOIN elements e ON e.element_id=s.heading_id
                    WHERE s.section_id=?""", (section,)).fetchone()
                if heading:
                    path.append(heading)
            if path:
                paths.append(path[::-1])
        return paths

    def locator(self, spans):
        doc = self.document(spans)
        revision, _ = self.identities[doc]
        located = []
        for s in spans:
            locs = [json.loads(loc) for loc, in self.db.execute(
                "SELECT location FROM locations WHERE element_id=? ORDER BY position", (s.element_id,))]
            if self.elements[s.element_id].pages is None:
                loc, = locs
                return dict(loc, element_id=s.element_id, element_range=[s.start, s.end])
            located.append(dict(element_id=s.element_id, start=s.start, end=s.end, locations=locs))
        return dict(kind="pdf_slices", revision=revision, spans=located)

    def union(self, left, right):
        """Join connected intervals only. A pre-existing multi-section match stays intact."""
        if self.document(left) != self.document(right):
            return None
        ordered = sorted(left + right, key=lambda s: (self.elements[s.element_id].ordinal, s.start))
        # Fixed windows can already span a heading. Only retain an existing seam in that case.
        seams = {(a.element_id, b.element_id) for group in (left, right) for a, b in zip(group, group[1:])}
        merged = [ordered[0]]
        for s in ordered[1:]:
            prev = merged[-1]
            a, b = self.elements[prev.element_id], self.elements[s.element_id]
            if s.element_id == prev.element_id:
                if s.start > prev.end:
                    return None
                merged[-1] = Slice(s.element_id, prev.start, max(prev.end, s.end))
            elif (a.ordinal + 1 == b.ordinal and prev.end == len(a.text) and s.start == 0
                  and a.pages is not None and a.pages == b.pages and
                  (a.section == b.section or (prev.element_id, s.element_id) in seams)):
                merged.append(s)
            else:
                return None
        return tuple(merged)

    def include(self, selected, proposal):
        """A new interval may bridge several blocks. Keep the earliest anchor's position."""
        trial = []
        position = None
        for block in selected:
            joined = self.union(block.spans, proposal.spans)
            if joined is None:
                trial.append(block)
            else:
                if position is None:
                    position = len(trial)
                proposal = Block(joined, block.matches + proposal.matches)
        trial.insert(len(trial) if position is None else position, proposal)
        return trial

    def proposals(self, key, mode):
        anchor = self.children[key]
        doc = self.document(anchor.spans)
        sections = {self.elements[s.element_id].section for s in anchor.spans}

        def extend(others):
            spans = anchor.spans
            for child in others:
                if len(sections) != 1 or any(self.elements[s.element_id].section not in sections for s in child.spans):
                    return None
                spans = self.union(spans, child.spans)
                if spans is None:
                    return None
            return spans

        if mode == "parent":
            siblings = [c for c in self.children.values() if anchor.parent and c.parent == anchor.parent and c != anchor]
            siblings.sort(key=lambda c: abs(c.ordinal - anchor.ordinal))
            yield "parent", extend(siblings) if siblings else None
        neighbors = []
        for offset in (-1, 1):
            neighbor = self.by_position.get((doc, anchor.ordinal + offset))
            neighbors.append(self.children.get(neighbor))
        if all(neighbors):
            yield "neighbors", extend(neighbors)
        for side, child in zip(("previous", "next"), neighbors):
            yield side, extend([child]) if child else None


def difference(spans, cores):
    """Subtract the matched source intervals, retaining only context added by expansion."""
    for s in spans:
        cursor = s.start
        for core in sorted((c for c in cores if c.element_id == s.element_id), key=lambda c: c.start):
            if core.start >= s.end:
                break
            if core.start > cursor:
                yield Slice(s.element_id, cursor, core.start)
            cursor = max(cursor, core.end)
        if cursor < s.end:
            yield Slice(s.element_id, cursor, s.end)
