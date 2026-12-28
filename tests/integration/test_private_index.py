"""Explicit offline smoke test for the pinned model snapshots and the optional local service."""

import os
from pathlib import Path

import numpy as np
import pytest

from backend import collections, context, dense, indexing, qdrant_index, retrieval, token_windows
from ingestion.ingest_papers import import_pdf
from ingestion.library import catalog
from tests.synthetic import assert_exact_hits, require_test_qdrant


def _check_encoder(spec):
    import torch

    model = dense._load(spec["key"])
    assert model.device.type == "cpu"
    budget = token_windows.TokenBudget.for_model(spec["key"])
    texts = ["test  ", "Σ 😀\n\t １", "word " * 600]
    runtime = model.tokenizer(texts, truncation=False, verbose=False)["input_ids"]
    assert [budget.tokenizer.encode(t).ids for t in texts] == runtime
    # Independently pool a padded batch to catch changed defaults and missing or duplicate instructions.
    texts = ["p53", "DNA damage triggers the cellular stress response."]
    for query in (True, False):
        prefix = spec["query_prompt"] if query else ""
        batch = model.tokenizer([prefix + t for t in texts], padding=True, return_tensors="pt")
        with torch.inference_mode():
            hidden = model[0].model(**batch).last_hidden_state
            if spec is dense.MINILM:
                mask = batch.attention_mask.unsqueeze(-1)
                pooled = (hidden * mask).sum(1) / mask.sum(1)
            else:
                pooled = hidden[:, 0]
            expected = torch.nn.functional.normalize(pooled, dim=1)
        vectors, truncated = dense.encode(texts, query=query, contract=spec)
        assert not truncated
        torch.testing.assert_close(torch.from_numpy(vectors), expected, atol=1e-5, rtol=0)

    text = "Title: Study of β cells\n" + "word " * 1100
    parts = [text[a:b] for a, b in budget.windows(text)]
    assert "".join(parts) == text
    assert all(t.strip() and budget.count(t) <= budget.limit for t in parts)
    length = spec["max_wordpieces"]
    if spec["query_prompt"]:
        # The raw text fits exactly. Only the instruction takes it over the limit.
        length -= budget.count("")
        assert budget.count(" word" * length) == spec["max_wordpieces"]
    with pytest.raises(dense.InputTooLong):
        dense.encode([" word" * length], query=True, contract=spec)


@pytest.mark.skipif(os.getenv("NOUS_PRIVATE_TEST") != "1", reason="requires cached Docling and both embedding models")
@pytest.mark.optional
def test_private_round_trip(tmp_path, request):
    if os.getenv("NOUS_QDRANT_TEST") != "1":
        request.getfixturevalue("service")
    else:
        require_test_qdrant()
    created = []
    root = tmp_path / "library"
    with catalog(root) as lib:
        key = lib.create("Private synthetic fixture")["id"]
        with Path("tests/fixtures/corpus/synthetic.pdf").open("rb") as stream:
            doc = import_pdf(lib, key, "synthetic.pdf", stream)["member"]["document_id"]
    expected = None
    for model, profile in [("minilm", "minilm"), ("bge-base", "minilm"), ("bge-base", "bge-base")]:
        spec = dense.PROFILES[model]
        with catalog(root) as lib:
            meta = collections.build(lib, key, model=model, chunk_profile=profile if profile == "bge-base" else None)
            created.append(meta)
            assert meta["version"] == 4 and not list(root.rglob("*.npy"))
            if model == profile:
                _check_encoder(spec)
        with catalog(root) as lib, indexing.open_index(collections.active_path(lib, key)) as index:
            collections.verify_active(lib, key, index.manifest)
            rows = index.dense
            assert len(rows.ids) == meta["passage_count"]
            assert qdrant_index.verify(index)["points"] == len(rows.ids)
            texts = [r[0] for r in index.db.execute("SELECT text FROM chunks ORDER BY rowid")]
            matrix, truncated = dense.encode(texts, query=False, contract=spec)
            assert not truncated and matrix.shape == (meta["passage_count"], spec["width"])
            hits = [dict(passage_id=k, document_id=doc) for k in rows.ids]
            np.testing.assert_allclose(qdrant_index.candidates(index, hits), matrix, atol=1e-5, rtol=0)
            assert meta["source"]["boundaries"]["profile"] == profile
            if expected is not None:
                if profile == "minilm":
                    assert expected == rows.ids
                else:
                    assert set(expected).isdisjoint(rows.ids)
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
            reference = sorted(zip(rows.ids, (matrix @ matrix[0]).tolist(), strict=True), key=lambda x: (-x[1], x[0]))
            for ef in (None, qdrant_index.SEARCH_EF):
                hits = qdrant_index.query(index, matrix[:1], 3, [doc], ef=ef)
                assert_exact_hits(reference, hits, 3)
    with catalog(root) as lib:
        lib.remove(key)
        collections.cleanup(lib)
        assert not qdrant_index.client().collection_exists(qdrant_index.collection(created[-1]))
    # Only this test's isolated, now-unregistered synthetic rollback resources.
    for meta in created[:-1]:
        qdrant_index.remove_owned(meta)
