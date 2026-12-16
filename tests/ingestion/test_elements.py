from copy import deepcopy

import pytest

from ingestion.elements import normalize_document


MEMBER = {"document_id": "a" * 64, "sha256": "b" * 64, "page_count": 2}


def link(ref):
    return {"$ref": ref}


def item(i, text, page=1, label="text", **extra):
    return dict(self_ref=f"#/texts/{i}", orig=text, text=text, label=label, children=[],
                prov=[{"page_no": page, "charspan": [0, len(text)],
                       "bbox": dict(l=10, t=20, r=40, b=10, coord_origin="BOTTOMLEFT")}], **extra)


def document(*items, pages=(1, 2)):
    return {"pages": {str(p): dict(page_no=p, size=dict(width=100, height=100)) for p in pages},
            "body": {"children": [link(x["self_ref"]) for x in items]}, "texts": list(items)}


def inspect(doc, config=None):
    return normalize_document(MEMBER, [(1, 2, doc, False)], config or {})


def test_order_identity_and_offsets():
    doc = document(item(0, "Cafe\u0301  text"), item(1, "Introduction", label="section_header", level=1),
                   item(2, "left then right"), item(3, "footnote", 2, "footnote"))
    doc["body"]["children"][:2] = [link("#/texts/1"), link("#/texts/0")]
    doc["texts"][2]["prov"][0]["charspan"] = [0, 4]
    doc["texts"][2]["prov"].append(dict(doc["texts"][2]["prov"][0], page_no=2, charspan=[5, 15]))
    result = inspect(doc)
    assert inspect(deepcopy(doc)) == result
    assert inspect(doc, {"mode": "different"}).elements[0].element_id != result.elements[0].element_id
    heading, prose, crossing, footnote = result.elements
    assert heading.element_id == result.sections[1].heading_id
    assert heading.locations[0].normalized_span == (0, 12)
    assert prose.section_id == result.sections[1].section_id and prose.text == "Café text"
    assert prose.locations[0].normalized_span is None and prose.locations[0].parser_span == (0, 11)
    assert [loc.page for loc in crossing.locations] == [1, 2]
    assert all(loc.origin == "BOTTOMLEFT" and loc.precision == "element" for loc in crossing.locations)
    assert "check_reading_order" in crossing.warnings and footnote.kind == "footnote"


def test_range_boundaries_and_missing_pages():
    first = document(item(0, "heading", label="section_header", level=1), pages=(1,))
    second = document(item(0, "next", 2), pages=(2,))
    ranges = [(1, 1, first, False), (2, 2, second, True)]
    result = normalize_document(MEMBER, ranges, {})
    a, b = result.elements
    assert a.parser_ref == b.parser_ref and a.element_id != b.element_id
    assert b.section_id == result.sections[0].section_id and "range_seam" in b.warnings
    assert "partial_extraction:2-2" in result.warnings
    assert "no_eligible_text:2" in inspect(first).warnings
    with pytest.raises(ValueError, match="incomplete"):
        normalize_document(MEMBER, ranges[:1], {})
    second["pages"]["2"]["page_no"] = 1
    with pytest.raises(ValueError, match="numbering"):
        normalize_document(MEMBER, ranges, {})


def test_table_caption_and_zero_length_span():
    caption = item(0, "table caption", 2, "caption")
    doc = document(caption)
    table = item(0, "", 2, "table", captions=[link(caption["self_ref"])])
    table.update(self_ref="#/tables/0", children=table["captions"],
                 data={"table_cells": [dict(start_row_offset_idx=0, start_col_offset_idx=i, text=t)
                                       for i, t in [(1, "B"), (0, "A")]]})
    doc["tables"] = [table]
    doc["body"]["children"].insert(0, link(table["self_ref"]))
    result = inspect(doc)
    table, caption = result.elements
    assert table.caption_ids == [caption.element_id] and table.text == "A\tB"
    assert table.locations[0].parser_span == (0, 0) and table.locations[0].normalized_span is None
    assert "invalid_parser_span" in table.warnings and "no_headings" in result.warnings


def test_location_downgrades_and_exclusions():
    doc = document(item(0, "header", label="page_header"), item(1, "uncertain"), item(2, "missing"))
    prov = doc["texts"][1]["prov"][0]
    prov.update(charspan=[0, 555], bbox=dict(prov["bbox"], t=101))
    doc["texts"][2]["prov"] = []
    result = inspect(doc)
    assert result.excluded_count == 1 and not result.elements[0].eligible
    loc = result.elements[1].locations[0]
    assert loc.precision == "page" and loc.parser_span == (0, 555)
    assert not loc.bbox and loc.normalized_span is None
    assert result.elements[2].locations[0].precision == "document"
    prov["page_no"] = 3
    with pytest.raises(ValueError, match="outside"):
        inspect(doc)
    with pytest.raises(ValueError, match="unsupported"):
        inspect(document(item(0, "", label="picture")))


def test_figure_interrupts_list_without_guessing_continuation():
    doc = document(item(0, "Self-RAG", label="list_item"), item(1, "", label="picture"),
                   item(2, "trains the LLM"))
    result = inspect(doc)
    assert [e.text for e in result.elements] == ["Self-RAG", "", "trains the LLM"]
    assert "check_figure_reading_order:1" in result.warnings
    assert not result.elements[1].eligible


def test_pinned_asset_files(tmp_path, monkeypatch):
    from hashlib import sha256
    from ingestion import docling_parser

    files = {"config.json": sha256(b"expected").hexdigest()}
    monkeypatch.setattr(docling_parser, "ASSETS", [("sample", "pinned", files)])
    source = tmp_path / "models--docling-project--sample/snapshots/pinned/config.json"
    destination = tmp_path / "assets"
    with pytest.raises(ValueError, match="missing"):
        docling_parser.prepare_assets(tmp_path, destination)
    source.parent.mkdir(parents=True)
    source.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="incorrect"):
        docling_parser.prepare_assets(tmp_path, destination)
    source.write_bytes(b"expected")
    docling_parser.prepare_assets(tmp_path, destination)
    assert (destination / "docling-project--sample/config.json").read_bytes() == b"expected"
