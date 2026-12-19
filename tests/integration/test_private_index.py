"""Explicit offline smoke test for both pinned model snapshots and the optional local service."""

import os
from pathlib import Path

import pytest

from backend import collections, context, dense, indexing, qdrant_index, retrieval, token_windows
from eval.qdrant_benchmark import fidelity
from ingestion.ingest_papers import import_pdf
from ingestion.library import catalog


@pytest.mark.skipif(os.getenv("NOUS_PRIVATE_TEST") != "1", reason="requires cached Docling, MiniLM and BGE-M3")
def test_private_round_trip(tmp_path):
    root = tmp_path / "library"
    with catalog(root) as lib:
        key = lib.create("Private synthetic fixture")["id"]
        with Path("tests/fixtures/corpus/synthetic.pdf").open("rb") as stream:
            doc = import_pdf(lib, key, "synthetic.pdf", stream)["member"]["document_id"]
    expected = None
    for model, spec in dense.PROFILES.items():
        with catalog(root) as lib:
            meta = collections.build(lib, key, model=model)
            assert meta["dense"]["truncated_documents"] == 0
            # Trailing spaces and Unicode exercise the XLM-R tokenizer conversion.
            budget = token_windows.TokenBudget.for_model(model)
            texts = ["test  ", "Σ 😀\n\t １", "word " * 600]
            runtime = dense._load(spec).tokenizer(texts, truncation=False, verbose=False)["input_ids"]
            assert [budget.tokenizer.encode(t).ids for t in texts] == runtime
        with catalog(root) as lib, indexing.open_index(collections.active_path(lib, key)) as index:
            collections.verify_active(lib, key, index.manifest)
            rows = index.dense
            assert rows.vectors.shape == (meta["passage_count"], spec["width"])
            assert meta["source"]["boundaries"]["profile"] == model
            assert expected is None or set(expected).isdisjoint(rows.ids)
            expected = rows.ids
            for mode in retrieval.MODES:
                result = retrieval.search(index, "retrieval timing", mode=mode, document_ids=[doc])
                assert result["results"] and not result["query_truncated"]
            packed = context.search_with_context(index, "retrieval timing", mode="hybrid",
                                                 expansion="parent", mmr_lambda=.7)["context"]
            assert packed.evidence and packed.counter_revision == dense.MINILM["revision"]
            for block in packed.evidence:
                assert block.document_id == doc and block.locator.revision == meta["source"]["members"][doc]
                parts = []
                for span in block.spans:
                    raw, = index.db.execute("SELECT text FROM elements WHERE element_id=?", (span.element_id,)).fetchone()
                    parts.append(raw[span.start:span.end])
                assert block.text == "\n".join(parts)
            if os.getenv("NOUS_QDRANT_TEST") == "1":
                name = qdrant_index.collection(meta)
                assert not qdrant_index.client().collection_exists(name)
                try:
                    projection = collections.project(lib, key)
                    assert projection["points"] == len(rows.ids)
                    qdrant_index.verify(index)
                    vector = rows.vectors[:1]
                    reference = rows.nearest(vector, len(rows.ids))
                    for ef in (None, qdrant_index.SEARCH_EF):
                        hits = qdrant_index.query(index, vector, 3, [doc], ef=ef)
                        assert fidelity(reference, hits, 3, exact=True)["adjusted"] == 1
                finally:
                    qdrant_index.remove_owned(meta)
                assert not qdrant_index.client().collection_exists(name)
