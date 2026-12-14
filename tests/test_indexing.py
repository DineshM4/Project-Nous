import json
import sqlite3

import numpy as np
import pytest

from backend import embeddings, indexing
from ingestion.cli import build_bundle
from ingestion.contracts import digest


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


@pytest.mark.parametrize("kind", ["corpus", "v1", "lexical", "dense"])
def test_concurrent_build_preserves_winner_and_allows_retry(source, tmp_path, monkeypatch, kind):
    import errno
    from pathlib import Path

    from backend import dense
    from backend.lexical_index import add_dense, build_pdf_lexical

    def unit_vectors(texts, *, query):
        vectors = np.zeros((len(texts), dense.WIDTH), dtype=np.float32)
        vectors[:, 0] = 1
        return vectors, 0

    monkeypatch.setattr(dense, "encode", unit_vectors)
    base = tmp_path / "base"
    if kind == "dense":
        build_pdf_lexical(source.parent, base)

    def build(path):
        if kind == "corpus":
            build_bundle(indexing.ROOT / "tests/fixtures/corpus/manifest.json", path, root=indexing.ROOT)
        elif kind == "v1":
            indexing.build_index(source, path, "fixture")
        elif kind == "lexical":
            build_pdf_lexical(source.parent, path)
        else:
            add_dense(base, path)

    output = tmp_path / "index"
    winner = tmp_path / "concurrent"
    build(winner)
    expected = {p.name: p.read_bytes() for p in winner.iterdir()}
    rename = Path.rename

    def publish_after_winner(stage, target):
        rename(winner, target)
        return rename(stage, target)

    monkeypatch.setattr(Path, "rename", publish_after_winner)
    with pytest.raises(OSError) as collision:
        build(output)
    assert collision.value.errno in (errno.EEXIST, errno.ENOTEMPTY)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == expected
    build(output)
    if kind == "v1":
        with indexing.open_index(output, expected_encoder="fixture") as index:
            assert index.metadata["block_count"] == 10


def test_staged_lexical_build_checks_postings_before_publication(source, tmp_path, monkeypatch):
    from backend import lexical_index

    write = lexical_index.write_database_rows

    def omit_postings(db, *args):
        write(db, *args)
        db.execute("INSERT INTO blocks_fts(blocks_fts) VALUES ('delete-all')")

    monkeypatch.setattr(lexical_index, "write_database_rows", omit_postings)
    output = tmp_path / "broken"
    with pytest.raises(ValueError, match="FTS5"):
        lexical_index.build_pdf_lexical(source.parent, output)
    assert not output.exists()


def test_fixture_manifest_cannot_override_release_verification(source, tmp_path):
    manifest = source.parent / "manifest.json"
    snapshot = json.loads(manifest.read_bytes())
    snapshot["kind"] = "arxiv"
    manifest.write_text(json.dumps(snapshot))
    with pytest.raises(ValueError, match="release verification uses the repository corpus manifest"):
        indexing.build_index(source, tmp_path / "index", "fixture",
                             fixture_manifest=indexing.ROOT / "tests/fixtures/comparisons/sources/manifest.json")
    assert not (tmp_path / "index").exists()


def test_pdf_lexical_snapshot_and_rebuild(source, tmp_path):
    from backend.lexical_index import build_pdf_lexical, open_lexical

    first = tmp_path / "lexical"
    meta = build_pdf_lexical(source.parent, first)
    assert build_pdf_lexical(source.parent, first) == meta
    assert build_pdf_lexical(source.parent, tmp_path / "rebuilt") == meta
    original = {b["block_id"]: b for b in map(json.loads, source.read_text().splitlines())}
    with open_lexical(first) as index:
        assert index.manifest["document_count"] == 1
        for key, canonical in index.db.execute("SELECT block_id, canonical FROM blocks ORDER BY rowid"):
            record = json.loads(canonical)
            assert record["passage_id"] == key
            assert record["content_sha256"] == original[key]["content_sha256"]
            assert record["locator"]["source_spans"] == original[key]["source_spans"]
            assert record["locator"]["value"] == original[key]["locator"]["value"]
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            index.db.execute("DELETE FROM blocks")


@pytest.mark.parametrize("damage", ["sqlite", "row_map", "version", "missing"])
def test_lexical_bundle_rejects_damage(source, tmp_path, damage):
    from backend.lexical_index import build_pdf_lexical, open_lexical

    target = tmp_path / "lexical"
    meta = build_pdf_lexical(source.parent, target)
    if damage == "missing":
        (target / "index.sqlite").unlink()
    elif damage == "sqlite":
        with (target / "index.sqlite").open("ab") as f:
            f.write(b"stale")
    else:
        if damage == "version":
            meta["version"] = 3
        else:
            meta["row_map_sha256"] = digest(["wrong row"])
        del meta["bundle_id"]
        meta["bundle_id"] = digest(meta)
        (target / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        with open_lexical(target):
            pass


def test_scifact_rejects_unpinned_inputs(tmp_path):
    from ingestion.scifact import INPUT_SHA256, read_inputs

    (tmp_path / "qrels").mkdir()
    for name in INPUT_SHA256:
        (tmp_path / name).write_bytes(b"unverified")
    with pytest.raises(ValueError, match="corpus.jsonl"):
        read_inputs(tmp_path)
    with pytest.raises(ValueError, match="archive checksum"):
        read_inputs(tmp_path / "corpus.jsonl")


def test_scifact_duplicate_ids_and_qrel_references():
    from ingestion.scifact import records, split_counts

    with pytest.raises(ValueError, match="duplicate record"):
        list(records(b'{"_id":"a"}\n{"_id":"a"}', "corpus"))
    header = b"query-id\tcorpus-id\tscore\n"
    files = {"queries.jsonl": b'{"_id":"a","text":"x"}\n{"_id":"b","text":"y"}',
             "qrels/train.tsv": header + b"a\tp\t1\n", "qrels/test.tsv": header + b"b\tq\t1\n"}
    assert split_counts(files, {"p", "q"})["test"]["positive_pairs"] == 1
    for rows, reason in [(b"a\tq\t1\n", "overlapping"), (b"b\tz\t1\n", "orphan"),
                         (b"b\tq\t1\nb\tq\t1\n", "duplicate judgment"), (b"", "split IDs")]:
        with pytest.raises(ValueError, match=reason):
            split_counts({**files, "qrels/test.tsv": header + rows}, {"p", "q"})


def test_dataset_passage_preserves_native_fields_and_identity():
    import hashlib
    from ingestion.scifact import corpus_records

    source = {"_id": "0042", "title": "Café", "text": " First abstract sentence."}
    documents, passages = corpus_records(json.dumps(source).encode())
    passage, = passages
    assert passage["document_id"] == "0042"
    assert documents["0042"]["license"]["abstract_database"] == "ODC-By-1.0"
    assert passage["locator"]["record_id"] == "0042"
    for field, (start, end) in passage["locator"]["fields"].items():
        assert passage["text"][start:end] == source[field]
    assert passage["content_sha256"] == hashlib.sha256(passage["text"].encode()).hexdigest()
    assert corpus_records(json.dumps(source).encode())[1] == passages


@pytest.mark.parametrize("damage", ["rights", "parent", "text", "locator", "record_id", "passage_id", "dataset_id"])
def test_bad_passage_never_publishes(tmp_path, damage):
    from backend.lexical_index import build_lexical
    from ingestion.scifact import corpus_records

    documents, passages = corpus_records(b'{"_id":"1","title":"A","text":"An abstract."}')
    source = {"dataset_id": "example"}
    if damage == "rights":
        del documents["1"]["license"]
    elif damage == "parent":
        passages[0]["document_id"] = "missing"
    elif damage == "locator":
        del passages[0]["locator"]
    elif damage == "record_id":
        passages[0]["locator"]["record_id"] = "another"
    elif damage == "passage_id":
        passages[0]["passage_id"] = ""
    elif damage == "dataset_id":
        source.clear()
    else:
        passages[0]["text"] = "wrong text"
    output = tmp_path / "bad"
    with pytest.raises(ValueError):
        build_lexical(output, source, documents, passages)
    assert not output.exists()


@pytest.mark.parametrize("damage", [
    "UPDATE blocks SET canonical = (SELECT canonical FROM blocks WHERE rowid = 1) WHERE rowid = 2",
    "UPDATE blocks SET paper_version_id = 'wrong-parent' WHERE rowid = 1",
    "UPDATE blocks SET text = 'unrelated' WHERE rowid = 1",
    "UPDATE papers SET metadata = '{}'",
    "DROP TABLE blocks_fts",
    "INSERT INTO blocks_fts(blocks_fts) VALUES ('delete-all')",
])
def test_lexical_verification_checks_database_contents(source, tmp_path, damage):
    from contextlib import closing

    from backend.lexical_index import build_pdf_lexical, open_lexical

    target = tmp_path / "lexical"
    meta = build_pdf_lexical(source.parent, target)
    path = target / "index.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(damage)
    # Simulate a faulty build that checksummed its output after the mistake.
    meta["sqlite_sha256"] = indexing.checksum(path)
    del meta["bundle_id"]
    meta["bundle_id"] = digest(meta)
    (target / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        with open_lexical(target):
            pass


def test_scifact_warns_about_duplicate_query_text_across_distinct_ids():
    from ingestion.scifact import split_counts

    header = b"query-id\tcorpus-id\tscore\n"
    files = {
        "queries.jsonl": b'{"_id":"a","text":"same"}\n{"_id":"b","text":"same"}',
        "qrels/train.tsv": header + b"a\tp\t1\n",
        "qrels/test.tsv": header + b"b\tp\t1\n",
    }
    with pytest.warns(UserWarning, match="exclude train IDs from tuning: a"):
        counts = split_counts(files, {"p"})
    assert counts["train"]["queries"] == counts["test"]["queries"] == 1


@pytest.mark.parametrize("fault", ["release", "offsets"])
def test_scifact_locator_must_match_source_and_text(tmp_path, fault):
    from backend.lexical_index import build_lexical
    from ingestion import scifact

    docs, passages = scifact.corpus_records(b'{"_id":"a","title":"ABC","text":"body"}')
    locator = passages[0]["locator"]
    if fault == "release":
        locator["release"] = "wrong"
    else:
        locator["fields"]["text"][0] -= 1
    source = {"dataset_id": scifact.DATASET, "archive_sha256": scifact.ARCHIVE_SHA256}
    with pytest.raises(ValueError, match="SciFact"):
        build_lexical(tmp_path / "bundle", source, docs, passages)
    assert not (tmp_path / "bundle").exists()
