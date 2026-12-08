import json
import sqlite3

import numpy as np
import pytest

from backend import embeddings, indexing
from ingestion.cli import build_bundle


@pytest.fixture
def source(tmp_path):
    root = indexing.ROOT
    folder = tmp_path / "source"
    build_bundle(root / "tests/fixtures/corpus/manifest.json", folder, root=root)
    return folder / "blocks.jsonl"


@pytest.fixture
def bundle(source, tmp_path):
    output = tmp_path / "index"
    indexing.build_index(source, output, "fixture")
    return output


def test_fixture_reopens_and_rebuilds_without_drift(source, bundle, tmp_path, monkeypatch):
    second = tmp_path / "second"
    indexing.build_index(source, second, "fixture")
    assert {p.name: p.read_bytes() for p in bundle.iterdir()} == {
        p.name: p.read_bytes() for p in second.iterdir()
    }
    monkeypatch.setattr(indexing, "offline_encoder", lambda *args: pytest.fail("unexpected embedding"))
    indexing.build_index(source, bundle, "fixture")
    with indexing.open_index(bundle) as index:
        expected = [json.loads(line) for line in source.read_text().splitlines()]
        restored = [json.loads(r[0]) for r in index.db.execute("SELECT canonical FROM blocks ORDER BY rowid")]
        assert restored == expected
        assert index.block_ids == tuple(b["block_id"] for b in expected)
        assert index.documents.shape == (10, 64)
        assert not index.documents.flags.writeable
        assert list(index.queries) == list(embeddings.QUERIES)
        for text, vector in zip(embeddings.QUERIES.values(), index.queries.values(), strict=True):
            raw = embeddings.fixture_vectors([text], embeddings.QUERY)
            np.testing.assert_allclose(vector, raw[0] / np.linalg.norm(raw))
        term = indexing.lexical_query('retrieval") OR (*)')
        hits = index.db.execute("SELECT rowid FROM blocks_fts WHERE blocks_fts MATCH ?", (term,)).fetchall()
        assert hits
        assert indexing.lexical_query('!?:*') == ""
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            index.db.execute("DELETE FROM blocks")
    with pytest.raises(ValueError, match="incompatible"):
        with indexing.open_index(bundle, expected_encoder="gemini"):
            pass


@pytest.mark.parametrize("damage", ["checksum", "shape", "zero", "row_map", "stale_query", "missing_query", "model", "query_order"])
def test_rejects_invalid_bundle(bundle, damage):
    path = bundle / "bundle.json"
    meta = json.loads(path.read_bytes())
    if damage in {"shape", "zero", "checksum"}:
        queries = bundle / "queries.npy"
        shape = (3, 64) if damage == "shape" else (4, 64)
        np.save(queries, np.zeros(shape, dtype=np.float32))
        if damage != "checksum":
            meta["sha256"][queries.name] = indexing.checksum(queries)
    elif damage == "query_order":
        queries = bundle / "queries.npy"
        np.save(queries, np.load(queries)[::-1])
        meta["sha256"][queries.name] = indexing.checksum(queries)
    elif damage == "row_map":
        meta["block_ids"].reverse()
    elif damage == "stale_query":
        meta["embedding"]["queries"][0]["text"] += " again"
    elif damage == "missing_query":
        meta["embedding"]["queries"].pop()
    elif damage == "model":
        meta["embedding"]["model"] = "unrelated-model"
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        with indexing.open_index(bundle):
            pass


def test_source_mismatch_preserves_output(source, bundle):
    previous = {p.name: p.read_bytes() for p in bundle.iterdir()}
    source.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Phase 1 bundle verification failed"):
        indexing.build_index(source, bundle, "fixture")
    assert {p.name: p.read_bytes() for p in bundle.iterdir()} == previous


def test_gemini_build_and_failure(source, tmp_path, monkeypatch):
    from google import genai
    from unittest.mock import MagicMock

    output = tmp_path / "index"
    client = MagicMock()
    monkeypatch.setattr(genai, "Client", lambda **kwargs: client)
    monkeypatch.setattr(embeddings.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(embeddings.getpass, "getpass", lambda _: "fixture-only")
    calls = []
    def embed(*, model, contents, config):
        calls.append((model, config.task_type, config.output_dimensionality, len(contents)))
        response = MagicMock()
        response.embeddings = [MagicMock(values=[1.0] * 768) for _ in contents]
        return response
    endpoint = client.__enter__.return_value.models.embed_content
    endpoint.side_effect = embed
    indexing.build_index(source, output, "gemini")
    assert calls == [
        ("gemini-embedding-001", embeddings.DOCUMENT, 768, 10),
        ("gemini-embedding-001", embeddings.QUERY, 768, 4),
    ]
    endpoint.side_effect = ValueError("secret test sentinel")
    broken = tmp_path / "failed"
    with pytest.raises(ValueError, match=r"^Gemini embedding request failed \(ValueError\)$"):
        indexing.build_index(source, broken, "gemini")
    assert not broken.exists()
    with indexing.open_index(output, expected_encoder="gemini") as index:
        assert index.documents.shape == (10, 768)


def test_concurrent_build_reuses_verified_winner(source, tmp_path, monkeypatch):
    from pathlib import Path

    output = tmp_path / "index"
    winner = tmp_path / "concurrent"
    indexing.build_index(source, winner, "fixture")
    rename = Path.rename

    def publish_after_winner(stage, target):
        rename(winner, target)
        return rename(stage, target)

    monkeypatch.setattr(Path, "rename", publish_after_winner)
    indexing.build_index(source, output, "fixture")
    with indexing.open_index(output, expected_encoder="fixture") as index:
        assert index.metadata["block_count"] == 10


def test_fixture_manifest_cannot_override_release_verification(source, tmp_path):
    manifest = source.parent / "manifest.json"
    snapshot = json.loads(manifest.read_bytes())
    snapshot["kind"] = "arxiv"
    manifest.write_text(json.dumps(snapshot))
    with pytest.raises(ValueError, match="release verification uses the repository corpus manifest"):
        indexing.build_index(source, tmp_path / "index", "fixture",
                             fixture_manifest=indexing.ROOT / "tests/fixtures/comparisons/sources/manifest.json")
    assert not (tmp_path / "index").exists()
