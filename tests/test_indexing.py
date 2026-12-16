import json
import sqlite3

import numpy as np
import pytest

from backend import indexing
from backend.indexing import build_lexical, open_index
from ingestion.ingest_papers import FIXTURE
from ingestion.normalize import pdf_records
from ingestion.contracts import digest


@pytest.fixture
def source():
    return pdf_records(FIXTURE)


@pytest.mark.parametrize("kind", ["lexical", "dense"])
def test_concurrent_build_preserves_winner_and_allows_retry(source, tmp_path, monkeypatch, kind):
    import errno
    from pathlib import Path

    from backend import dense
    from backend.indexing import add_dense

    def unit_vectors(texts, *, query, contract=None):
        vectors = np.zeros((len(texts), dense.MINILM["width"]), dtype=np.float32)
        vectors[:, 0] = 1
        return vectors, 0

    monkeypatch.setattr(dense, "encode", unit_vectors)
    base = tmp_path / "base"
    if kind == "dense":
        build_lexical(base, *source)

    def build(path):
        if kind == "lexical":
            build_lexical(path, *source)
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


def test_dense_publication_rechecks_pdf_manifest(lexical_bundle, tmp_path, monkeypatch):
    from backend import dense
    from ingestion import ingest_papers

    def change_during_encoding(texts, *, query, contract=None):
        manifest = ingest_papers.pdf_manifest(FIXTURE)
        manifest.papers[0].attribution.title = "Revised"
        monkeypatch.setattr(ingest_papers, "pdf_manifest", lambda dataset: manifest)
        matrix = np.zeros((len(texts), dense.MINILM["width"]), dtype=np.float32)
        matrix[:, 0] = 1
        return matrix, 0

    monkeypatch.setattr(dense, "encode", change_during_encoding)
    with pytest.raises(ValueError, match="manifest changed during encoding"):
        indexing.add_dense(lexical_bundle, tmp_path / "dense")
    assert not (tmp_path / "dense").exists()


def test_staged_lexical_build_checks_postings_before_publication(source, tmp_path, monkeypatch):
    write = indexing.write_database_rows

    def omit_postings(db, *args):
        write(db, *args)
        db.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('delete-all')")

    monkeypatch.setattr(indexing, "write_database_rows", omit_postings)
    output = tmp_path / "broken"
    with pytest.raises(ValueError, match="FTS5"):
        build_lexical(output, *source)
    assert not output.exists()


def test_pdf_lexical_snapshot_and_rebuild(source, tmp_path):
    first = tmp_path / "lexical"
    meta = build_lexical(first, *source)
    assert build_lexical(first, *source) == meta
    assert build_lexical(tmp_path / "rebuilt", *pdf_records(FIXTURE)) == meta
    assert meta["document_count"] == 3 and meta["passage_count"] == 20
    # Frozen pre-consolidation digest covers the text, titles, links, pages and native spans.
    assert meta["records_sha256"] == "a91a738f0bf9b354e98733850c5c621a5dab3196f5cd35ed1428269c73f38e57"
    with open_index(first) as index:
        _, rows = indexing.snapshot.verify(indexing.snapshot.read_rows(index.db), meta["source"])
        rows.sort(key=lambda r: r["passage_id"])
        assert rows == sorted(source[2], key=lambda p: p["passage_id"])
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            index.db.execute("DELETE FROM chunks")


@pytest.mark.parametrize("damage", ["sqlite", "row_map", "version", "missing"])
def test_lexical_bundle_rejects_damage(source, tmp_path, damage):
    target = tmp_path / "lexical"
    meta = build_lexical(target, *source)
    if damage == "missing":
        (target / "index.sqlite").unlink()
    elif damage == "sqlite":
        with (target / "index.sqlite").open("ab") as f:
            f.write(b"stale")
    else:
        if damage == "version":
            meta["version"] = 2
        else:
            meta["row_map_sha256"] = digest(["wrong row"])
        del meta["bundle_id"]
        meta["bundle_id"] = digest(meta)
        (target / "bundle.json").write_text(json.dumps(meta))
    message = "rebuild.*schema v3" if damage == "version" else None
    with pytest.raises(ValueError, match=message):
        with open_index(target):
            pass


@pytest.mark.parametrize("damage", ["hash", "link", "page", "oversize", "span"])
def test_bad_pdf_passage_never_publishes(tmp_path, source, damage):
    from hashlib import sha256

    row = source[2][0]
    loc = row["locator"]
    if damage == "hash":
        row["text"] += "changed"
    elif damage == "page":
        loc["value"] = 999
        loc["source_link"] = loc["source_link"].split("#")[0] + "#page=999"
    elif damage == "link":
        loc["source_link"] = "other.pdf#page=1"
    elif damage == "span":
        loc["source_spans"][0]["end"] = 0
    else:
        row["text"] = "é" * 1025
        row["content_sha256"] = sha256(row["text"].encode()).hexdigest()
    with pytest.raises(ValueError):
        build_lexical(tmp_path / "bad", *source)
    assert not (tmp_path / "bad").exists()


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
    "UPDATE chunk_spans SET end = end - 1 WHERE rowid = 2",
    "UPDATE chunks SET document_id = 'wrong-parent' WHERE rowid = 1",
    "UPDATE chunks SET text = 'unrelated' WHERE rowid = 1",
    "UPDATE documents SET metadata = '{}'",
    "DROP TABLE chunks_fts",
    "INSERT INTO chunks_fts(chunks_fts) VALUES ('delete-all')",
])
def test_lexical_verification_checks_database_contents(source, tmp_path, damage):
    from contextlib import closing

    target = tmp_path / "lexical"
    meta = build_lexical(target, *source)
    path = target / "index.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(damage)
    # Simulate a faulty build that checksummed its output after the mistake.
    meta["sqlite_sha256"] = indexing.checksum(path)
    del meta["bundle_id"]
    meta["bundle_id"] = digest(meta)
    (target / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        with open_index(target):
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
