"""Private activation tests run with no model downloads, Docling or service."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from tokenizers import Tokenizer, models, pre_tokenizers

from backend import cli, collections, dense, indexing, qdrant_index, search, token_windows
from backend.app import create_app
from ingestion import docling_parser
from ingestion.contracts import Element, ElementLocation, Inspection, Section, checksum, digest
from ingestion.ingest_papers import import_pdf
from ingestion.library import catalog


@pytest.fixture
def private(tmp_path, monkeypatch):
    root = tmp_path / "library"
    with catalog(root) as lib:
        key = lib.create("Reading", model="lexical", preset="fixed")["id"]
        with Path("tests/fixtures/corpus/synthetic.pdf").open("rb") as stream:
            member = import_pdf(lib, key, "test.pdf", stream)["member"]
    doc = member["document_id"]
    section = digest(doc)
    text = "retrieval " * 230 + "timing"
    eid = digest([digest([doc]), doc, 0, "text", digest(text)])
    element = Element(element_id=eid, ordinal=0, section_id=section, kind="text",
                      text=text, parser_ref="item/1", eligible=True,
                      page_range=(1, 1), locations=[ElementLocation(page=1, precision="page")], warnings=[])
    inspection = Inspection(document_id=doc, sha256=member["sha256"], page_count=member["page_count"],
                            extraction_id=digest([doc]), title="Synthetic", elements=[element], warnings=[],
                            sections=[Section(section_id=section, ordinal=0, heading_id=None, parent_id=None,
                                              level=None)], excluded_count=0)
    tok = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    monkeypatch.setattr(token_windows, "minilm_tokenizer", lambda: tok)
    monkeypatch.setattr(docling_parser, "parser_identity", lambda: "pinned")
    monkeypatch.setattr(docling_parser, "inspect_document", lambda *args: inspection)
    monkeypatch.setattr(dense, "available", lambda spec: True)
    monkeypatch.setattr(dense, "encode", lambda texts, *, query, contract:
                        (np.eye(len(texts), contract["width"], dtype=np.float32), 0))

    def offline(*args, **kwargs):
        raise qdrant_index.Unavailable("offline")

    monkeypatch.setattr(qdrant_index, "client", offline)
    return root, key, doc


def query(key, **kwargs):
    return dict(bundle_alias="u_" + key, query="retrieval", **kwargs)


def test_activate_restart_rechunk_remove(private, monkeypatch):
    root, key, doc = private
    path = "/collections/" + key
    source = path + "/documents/" + doc
    with TestClient(create_app({}, library_root=root)) as api:
        with pytest.raises(ValueError, match="busy"), catalog(root):
            pass
        assert api.get("/search/catalog").json() == []
        first = api.post(path + "/build", json={}).json()
        assert first["bundle_alias"] == "u_" + key
        hits = api.post("/search", json=query(key)).json()["results"]
        assert len(hits) == 2 and hits[0]["locator"]["kind"] == "pdf_slices"
        assert api.get(source + "/source").content.startswith(b"%PDF")
        assert api.post(path + "/build", headers={"Origin": "https://other.invalid"}, json={}).status_code == 403

    monkeypatch.setattr(docling_parser, "inspect_document", lambda *a: pytest.fail("expected stored elements"))
    with TestClient(create_app({}, library_root=root)) as api:
        assert api.get("/search/catalog").json()[0]["bundle_id"] == first["bundle_id"]
        ids = []
        for model in ("minilm", "bge-m3"):
            data = api.post(path + "/build", json=dict(model=model)).json()
            assert data["bundle_id"] != first["bundle_id"]
            assert api.post("/search", json=query(key, expected_bundle_id=first["bundle_id"])).status_code == 409
            result = api.post("/search", json=query(key, mode="hybrid")).json()
            assert result["encoder"]["key"] == model
            ids.append({h["passage_id"] for h in result["results"]})
        assert ids[0] == ids[1] == {h["passage_id"] for h in hits}
        assert api.post(path + "/projection", json={}).status_code == 503
        assert api.get("/search/catalog").json()[0]["dense_backends"] == ["numpy"]
        assert api.post("/search", json=query(key, mode="dense")).status_code == 200
        rebuilt = api.post(path + "/build", json=dict(preset="sliding", model="lexical")).json()
        assert rebuilt["bundle_id"] != data["bundle_id"]
        assert ids[0].isdisjoint(h["passage_id"] for h in api.post("/search", json=query(key)).json()["results"])
        assert api.delete(source).status_code == 200
        assert api.get(source + "/source").status_code == 404
        assert api.post("/search", json=query(key)).status_code == 409
        assert api.post(path + "/build", json={}).status_code == 422
        assert api.delete(path).status_code == 200
    with catalog(root) as lib:
        assert not lib.collections() and not list(root.rglob("*.pdf")) and not list(root.rglob("bundle.json"))


def test_cli_and_changed_original(private):
    root, key, doc = private

    def run(*args):
        return cli.run(cli.parse_args(["library", "--root", str(root), *args]))

    build = run("build", key)
    assert run("inspect", key, doc)["title"] == "Synthetic"
    assert run("search", key, "--query", "timing")["results"][0]["document_id"] == doc
    path = root / "builds" / key / build["bundle_id"]
    with pytest.raises(ValueError, match="active"):
        cli.run(cli.parse_args(["search", "--bundle", str(path), "--query", "timing"]))
    with TestClient(create_app({"fixture": path}, library_root=root)) as api:
        assert len(api.get("/search/catalog").json()) == 1
        next(root.rglob("*.pdf")).write_bytes(b"changed")
        assert api.post("/search", json=query(key)).status_code == 503
        assert api.get("/search/catalog").json() == []
    with TestClient(create_app({}, library_root=root)) as api:
        assert api.post("/search", json=query(key)).status_code == 409


def test_failed_interrupted_and_corrupt_build_retry(private, monkeypatch):
    root, key, _ = private
    with catalog(root) as lib:
        collections.build(lib, key)
        with monkeypatch.context() as m:
            def interrupted(*args):
                raise ValueError("private details")

            m.setattr(indexing, "build_rows", interrupted)
            with pytest.raises(ValueError, match="private details"):
                collections.build(lib, key, preset="structure")
        state = lib.collection(key)
        assert state["status"] == "failed" and state["active_digest"] is None
        assert "private details" not in state["last_error"]
        with lib.db:
            lib.db.execute("UPDATE collections SET status='building' WHERE id=?", (key,))
        (lib.staging / ".build-test").mkdir()

    with catalog(root) as lib:
        assert lib.collection(key)["status"] == "failed" and not list(lib.staging.iterdir())
        meta = collections.build(lib, key)
        path = collections.active_path(lib, key)
        (path / "index.sqlite").write_bytes(b"corrupt")
    with TestClient(create_app({}, library_root=root)) as api:
        assert api.get("/search/catalog").json() == []
        assert api.post("/collections/" + key + "/build", json={}).json()["bundle_id"] == meta["bundle_id"]


def test_cannot_retire_in_use_snapshot(private, monkeypatch):
    root, key, _ = private
    reading, finish = Event(), Event()
    real_search = search.search_with_context

    def hold(*args, **kwargs):
        reading.set()
        assert finish.wait(10)
        return real_search(*args, **kwargs)

    monkeypatch.setattr(search, "search_with_context", hold)
    with TestClient(create_app({}, library_root=root)) as api, ThreadPoolExecutor(1) as pool:
        path = "/collections/" + key
        assert api.post(path + "/build", json={}).status_code == 200
        response = pool.submit(api.post, "/search", json=query(key))
        try:
            assert reading.wait(5)
            assert api.delete(path).status_code == 409
            assert api.post(path + "/build", json={}).status_code == 409
        finally:
            finish.set()
        assert response.result().status_code == 200
        assert api.delete(path).status_code == 200


@pytest.mark.parametrize("damage", ["revision", "tokenizer_revision", "width", "swap", "nan", "norm"])
def test_bad_matrix_or_profile_cannot_activate(private, damage):
    root, key, _ = private
    with catalog(root) as lib:
        meta = collections.build(lib, key, model="bge-m3")
        path = collections.active_path(lib, key)
    info = meta["dense"]
    matrix = path / "documents.npy"
    values = np.load(matrix)
    assert values.shape == (2, 1024)
    if damage in info["encoder"]:
        info["encoder"][damage] = 384 if damage == "width" else "changed"
    else:
        if damage == "swap":
            values = values[::-1]
        else:
            values[0, 0] = np.nan if damage == "nan" else 0.5
        np.save(matrix, values)
        info["matrix_sha256"] = checksum(matrix)
    del meta["bundle_id"]
    meta["bundle_id"] = digest(meta)
    (path / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="encoder contract|unit vectors|alignment"), indexing.open_index(path):
        pass


@pytest.mark.parametrize("spec", [dense.MINILM, dense.BGE])
def test_input_guards_and_width(monkeypatch, spec):
    limit = spec["max_wordpieces"]
    model = SimpleNamespace(tokenizer=lambda *a, **kw: {"input_ids": [[0] * (limit + 1)]})
    monkeypatch.setattr(dense, "_load", lambda contract: model)
    for query_input in (True, False):
        with pytest.raises(dense.InputTooLong, match=str(limit)):
            dense.encode(["long"], query=query_input, contract=spec)
        with pytest.raises(ValueError, match="empty"):
            dense.encode([" "], query=query_input, contract=spec)
    config = qdrant_index.configuration(dict(dense=dict(encoder=spec)))
    assert config["size"] == spec["width"]
    assert config["hnsw"]["full_scan_threshold"] * 1024 == spec["width"] * 4 * qdrant_index.SCAN_ROWS


def test_pending_projection_cleanup_checks_exact_owner(private, monkeypatch):
    root, key, _ = private
    with catalog(root) as lib:
        meta = collections.build(lib, key, model="minilm")
        with pytest.raises(qdrant_index.Unavailable):
            collections.project(lib, key)
        lib.remove(key)
        assert collections.retire(lib)
        assert [tuple(row) for row in lib.retired()] == [(key, meta["bundle_id"], "minilm")]
        deleted = []
        cfg = SimpleNamespace(metadata={"bundle_id": "foreign"})
        service = SimpleNamespace(collection_exists=lambda name: True,
                                  info=lambda: SimpleNamespace(version=qdrant_index.CONFIG["server"]),
                                  get_collection=lambda name: SimpleNamespace(config=cfg),
                                  delete_collection=lambda name: deleted.append(name) or True)
        monkeypatch.setattr(qdrant_index, "client", lambda: service)
        assert collections.retire(lib) and not deleted
        cfg.metadata = qdrant_index.ownership(meta)
        assert not collections.retire(lib)
        assert deleted == [qdrant_index.collection(meta)] and not lib.retired()


def test_changed_inputs_prevent_activation(private, monkeypatch):
    root, key, _ = private
    publish = indexing.build_rows
    with catalog(root) as lib:
        def change_after_stage(*args):
            meta = publish(*args)
            with lib.db:
                lib.db.execute("UPDATE collections SET preset='sliding' WHERE id=?", (key,))
                lib._invalidate(key)
            return meta

        monkeypatch.setattr(indexing, "build_rows", change_after_stage)
        with pytest.raises(ValueError, match="inputs changed"):
            collections.build(lib, key)
        assert lib.collection(key)["active_digest"] is None
        assert lib.collection(key)["status"] == "failed"
        collections.cleanup(lib)
        assert not list(root.rglob("bundle.json"))


@pytest.mark.parametrize("damage", ["cycle", "location", "span", "parent"])
def test_invalid_source_graph_rejected_even_before_checksums(private, damage):
    root, key, _ = private
    with catalog(root) as lib:
        meta = collections.build(lib, key)
        with indexing.open_index(collections.active_path(lib, key)) as index:
            rows = indexing.snapshot.read_rows(index.db)
    if damage == "cycle":
        section, doc, i, _, heading, level = rows["sections"][0]
        rows["sections"][0] = section, doc, i, section, heading, level
    elif damage == "location":
        eid, i, loc = rows["locations"][0]
        rows["locations"][0] = eid, i, json.dumps(dict(json.loads(loc), page=100))
    elif damage == "span":
        first = rows["chunk_spans"][0]
        rows["chunk_spans"][0] = (*first[:-2], 1, first[-1])
    else:
        family = rows["parents"][0]
        rows["parents"][0] = (*family[:-1], 769)
    with pytest.raises(ValueError):
        indexing.snapshot.verify(rows, meta["source"])
