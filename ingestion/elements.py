"""Turn ordered Docling body references into source-linked, in-memory records."""

from math import isfinite
from unicodedata import normalize

from .errors import ExtractionFailed
from .contracts import Element, ElementLocation, Inspection, Section, digest


def _body(document):
    """Depth-first in supplied order, once per reference, including caption-only links."""
    pending = [(link["$ref"], False) for link in reversed(document["body"]["children"])]
    seen = set()
    while pending:
        ref, embedded = pending.pop()
        if ref in seen:
            continue
        seen.add(ref)
        _, group, number = ref.split("/")
        item = document[group][int(number)]
        if item["self_ref"] != ref:
            raise ExtractionFailed("inconsistent Docling item reference")
        if group != "groups":
            yield item, embedded
        embedded = embedded or item["label"] in ("picture", "table")
        pending.extend((link["$ref"], embedded)
                       for link in reversed(item.get("children", []) + item.get("captions", [])))


def _locations(item, text, pages, warnings):
    """Linear in supplied provenance. Never clamp or infer offsets from a different string."""
    locations = []
    original = item.get("orig")
    for prov in item.get("prov", []):
        page = prov["page_no"]
        if page not in pages:
            raise ExtractionFailed("provenance outside reported physical pages")
        box = prov.get("bbox")
        bbox = origin = None
        if box:
            left, top, right, bottom = (box[k] for k in "ltrb")
            size = pages[page]["size"]
            if (all(isfinite(x) for x in (left, top, right, bottom))
                    and 0 <= left < right <= size["width"] and 0 <= min(top, bottom)
                    and max(top, bottom) <= size["height"] and top != bottom
                    and box["coord_origin"] == ("TOPLEFT" if top < bottom else "BOTTOMLEFT")):
                bbox = (left, top, right, bottom)
                origin = box["coord_origin"]
            else:
                warnings.append("invalid_box")
        span = prov.get("charspan")
        valid = bool(span and original and 0 <= span[0] < span[1] <= len(original))
        exact = valid and original == item.get("text") == text and span == [0, len(text)] and len(item["prov"]) == 1
        if not valid:
            warnings.append("invalid_parser_span")
        elif not exact:
            warnings.append("unverified_alignment")
        locations.append(ElementLocation(
            page=page, bbox=bbox, origin=origin, parser_span=span, basis="orig" if valid else "unknown",
            normalized_span=(0, len(text)) if exact else None,
            precision="span" if exact else "element" if bbox else "page",
        ))
    if len(locations) > 1:
        warnings.append("check_reading_order")
    if not locations:
        warnings.append("missing_provenance")
        locations.append(ElementLocation(page=None, precision="document"))
    return locations


def _content(item, embedded, warnings):
    kind = item["label"]
    text = item.get("text", "")
    if kind == "table":
        warnings.append("check_table_structure")
        rows = {}
        for cell in item["data"]["table_cells"]:
            rows.setdefault(cell["start_row_offset_idx"], []).append((cell["start_col_offset_idx"], cell["text"]))
        text = "\n".join("\t".join(value for _, value in sorted(rows[row])) for row in sorted(rows))
    elif kind == "picture":
        warnings.extend(["figure_not_transcribed", "check_reading_order"])
    elif kind == "formula":
        warnings.append("check_formula")
    elif kind != "code":
        text = " ".join(text.split())
    text = normalize("NFC", text)
    if not text.strip():
        text = ""
    eligible = bool(text) and kind in {"text", "paragraph", "title", "section_header", "list_item",
                                       "caption", "table", "footnote", "code", "formula"}
    if embedded and kind not in ("caption", "footnote"):
        eligible = False
        warnings.append("embedded_content")
    if item.get("content_layer") == "furniture" or kind in ("page_header", "page_footer"):
        eligible = False
        warnings.append("page_furniture")
    if not eligible and not warnings:
        warnings.append("empty_or_unsupported")
    return text, eligible


def normalize_document(member, ranges, config):
    """Preserve range order and global ordinals. Cost is linear plus per-table cell sorting."""
    identity = digest([member["sha256"], config, [(a, b) for a, b, _, _ in ranges], "nfc-prose-v1"])
    root = Section(section_id=digest([identity, "root"]), ordinal=0, parent_id=None, heading_id=None, level=None)
    sections = [root]
    elements = []
    warnings = []
    expected = 1
    for first, last, document, partial in ranges:
        if first != expected or not first <= last <= member["page_count"]:
            raise ExtractionFailed("non-contiguous page ranges")
        expected = last + 1
        pages = {int(k): page for k, page in document["pages"].items()}
        if any(k != page["page_no"] or not first <= k <= last for k, page in pages.items()):
            raise ExtractionFailed("incorrect Docling physical page numbering")
        if partial:
            warnings.append(f"partial_extraction:{first}-{last}")
        stack = [root]
        start = len(elements)
        captions = []
        references = {}
        covered = set()
        figure_pages = set()
        for item, embedded in _body(document):
            flags = []
            kind = item["label"]
            text, eligible = _content(item, embedded, flags)
            locations = _locations(item, text, pages, flags)
            if kind == "picture":
                figure_pages.update(loc.page for loc in locations)
            if eligible:
                covered.update(loc.page for loc in locations)
            ordinal = len(elements)
            eid = digest([identity, member["document_id"], ordinal, kind, digest(text)])
            if kind == "section_header" and eligible:
                level = item.get("level")
                while len(stack) > 1 and (not level or not stack[-1].level or stack[-1].level >= level):
                    stack.pop()
                if not level or level != (stack[-1].level or 0) + 1:
                    flags.append("uncertain_heading_level")
                    stack = [root]
                section = Section(section_id=digest([eid, "section"]), ordinal=len(sections),
                                  parent_id=stack[-1].section_id, heading_id=eid, level=level or None)
                sections.append(section)
                stack.append(section)
            element = Element(element_id=eid, ordinal=ordinal, section_id=stack[-1].section_id, kind=kind,
                              text=text, page_range=(first, last), parser_ref=item["self_ref"], locations=locations,
                              eligible=eligible, warnings=list(dict.fromkeys(flags)))
            elements.append(element)
            references[element.parser_ref] = element
            for caption in item.get("captions", []):
                captions.append((element, caption["$ref"]))
        for element, ref in captions:
            caption = references.get(ref)
            if caption is None or caption.kind != "caption":
                element.warnings.append("missing_caption")
            elif caption.element_id not in element.caption_ids:
                element.caption_ids.append(caption.element_id)
        if first > 1:
            warnings.append(f"range_seam:{first}")
            if len(elements) > start:
                elements[start].warnings.append("range_seam")
        for page in range(first, last + 1):
            if page in figure_pages:
                warnings.append(f"check_figure_reading_order:{page}")
            if page not in covered:
                warnings.append(f"no_eligible_text:{page}")
    if expected != member["page_count"] + 1:
        raise ExtractionFailed("incomplete page ranges")
    if not any(element.eligible for element in elements):
        raise ExtractionFailed("unsupported extraction without usable text")
    if len(sections) == 1:
        warnings.append("no_headings")
    return Inspection(document_id=member["document_id"], sha256=member["sha256"], page_count=member["page_count"],
                      extraction_id=identity, title=next((e.text for e in elements if e.kind == "title" and e.eligible), None),
                      sections=sections, elements=elements, excluded_count=sum(not e.eligible for e in elements),
                      warnings=warnings)
