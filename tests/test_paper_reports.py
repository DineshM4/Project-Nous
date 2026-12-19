"""Synthetic paper rows only. No real questions, extraction caches or model downloads."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from backend import dense, indexing, reranker, token_windows
from backend.chunking import Slice
from eval import check_papers, native, pilot
from ingestion.contracts import Element, ElementLocation, Inspection, Section, digest


def test_measure_export_and_verified_index_reuse(monkeypatch, tmp_path, toy_counter):
    def encode(texts, *, query, contract=dense.MINILM):
        vectors = np.zeros((len(texts), contract["width"]), dtype=np.float32)
        vectors[:, 0] = 1
        return vectors, 0

    monkeypatch.setattr(pilot, "version", lambda name: "synthetic-test")
    monkeypatch.setattr(dense, "encode", encode)
    monkeypatch.setattr(reranker, "score", lambda q, texts: list(range(len(texts))))
    monkeypatch.setattr(token_windows, "minilm_tokenizer", lambda: toy_counter)
    papers, questions = {}, []
    for i in range(6):
        section = Section(section_id=digest(["section", i]), ordinal=0, parent_id=None, heading_id=None, level=None)
        text = f"Private sentence {i}."
        element = Element(element_id=digest([digest([i]), digest(i), 0, "text", digest(text)]), ordinal=0, text=text,
                          parser_ref="#/text/0", kind="text", section_id=section.section_id, eligible=True,
                          locations=[ElementLocation(page=1, precision="page")], page_range=(1, 1), warnings=[])
        doc = Inspection(document_id=digest(i), sha256=digest(element.text), extraction_id=digest([i]),
                         page_count=1, title=None, sections=[section], elements=[element], excluded_count=0, warnings=[])
        papers[str(i)] = doc
        if i < 4:
            group = SimpleNamespace(alternatives=[[Slice(element.element_id, 0, 7)]])
            questions.append(SimpleNamespace(id=f"id-{i}", question=f"Private question {i}",
                                              relevant_document_ids=[doc.document_id], required_groups=[group]))
    monkeypatch.setattr(pilot, "inputs", lambda *args: (papers, questions, {q.id: [] for q in questions}))
    original, repeat = tmp_path / "original", tmp_path / "repeat"
    report = pilot.run(None, tmp_path, original, six=True)
    assert report["status"] == "complete", report["errors"]
    assert len(report["builds"]) == 4 and len(report["variants"]) == 5
    assert all(all(v == [True] for v in mapped.values()) for mapped in report["mappings"].values())
    checked = check_papers.verify(original, tmp_path)
    assert checked["provisional"] and checked["papers"] == 6 and len(checked["variants"]) == 20
    assert "Private" not in json.dumps(checked) and "id-0" not in json.dumps(checked)
    for variant in checked["variants"]:
        for row in variant["trace"]:
            assert [bool(rank) for rank in row["branches"]["final"]] == row["before"]["groups"]
    data = json.loads((original / "structure-minilm.json").read_bytes())
    row = data["results"]["hybrid/flat"]["rows"][0]
    with pytest.raises(ValueError, match="cutoff"):
        check_papers.check_order(report["config"], "hybrid", dict(row, ranks=row["ranks"][1:]), row)
    reranked = data["results"]["rerank/flat"]["rows"][0]
    reranked["reranker"]["movements"][0]["displacement"] += 1
    with pytest.raises(ValueError, match="movements"):
        check_papers.check_order(report["config"], "rerank", reranked, row)
    # The native runner uses the same scorer and traces. Repack both caps from one ranking.
    monkeypatch.setattr(token_windows, "bge_tokenizer", lambda: toy_counter)
    monkeypatch.setattr(native, "version", lambda name: "synthetic-test")
    import sys
    process = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=0))
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(Process=lambda: process))
    path = tmp_path / "native"
    native.run(path, tmp_path, None, "development")
    manifest = json.loads((path / "development/manifest.json").read_bytes())
    results = manifest["variants"]
    control = results[native.SHARED + "/minilm"]
    assert control["chunks_sha256"] == results[native.SHARED + "/bge-m3"]["chunks_sha256"]
    assert control["chunks_sha256"] != results[native.PRIMARY + "/bge-m3"]["chunks_sha256"]
    assert len(results) == 9 and len(control["results"]) == 8
    assert manifest["builds"]["bge-semantic-512-t70"]["inference_ms"] == 0
    native.freeze(path)
    with pytest.raises(FileExistsError):
        native.freeze(path)
    with pytest.raises(ValueError, match="overlap"):
        native.run(path, tmp_path, None, "reserved")
    (path / "development/mini-structure-224-minilm.json").write_text("{}")
    with pytest.raises(ValueError, match="changed development"):
        native.frozen(path)
    monkeypatch.setattr(indexing, "add_dense", lambda *args: pytest.fail("rebuilt a verified index"))
    replay = pilot.run(None, tmp_path, repeat, six=True, reuse=original)
    assert replay["status"] == "complete" and replay["comparisons"] == report["comparisons"]
    again = check_papers.verify(repeat, tmp_path, reuse=original)
    assert [v["trace"] for v in checked["variants"]] == [v["trace"] for v in again["variants"]]
    with pytest.raises(FileExistsError):
        pilot.run(None, tmp_path, original, six=True)
    (original / "structure-minilm.json").write_text("{}")
    with pytest.raises(ValueError, match="artifact changed"):
        check_papers.verify(original, tmp_path)
