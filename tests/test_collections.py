"""Private activation tests run with no model downloads, Docling or service."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from tests.synthetic import local_client
from tokenizers import Tokenizer, models, pre_tokenizers

from backend import cli, collections, dense, indexing, qdrant_index, search, token_windows
from backend.app import create_app
from ingestion import docling_parser
from ingestion.contracts import Element, ElementLocation, Inspection, Section, checksum, digest
from ingestion.ingest_papers import import_pdf
from ingestion.library import Library, catalog, fingerprint as collection_fingerprint


def _inspection(member, *texts):
    doc = member["document_id"]
    section = digest(doc)
    elements = []
    for i, text in enumerate(texts):
        eid = digest([digest([doc]), doc, i, "text", digest(text)])
        elements.append(Element(element_id=eid, ordinal=i, section_id=section, kind="text",
                                text=text, parser_ref=f"item/{i+1}", eligible=True,
                                page_range=(1, member["page_count"]),
                                locations=[ElementLocation(page=1, precision="page")], warnings=[]))
    return Inspection(document_id=doc, sha256=member["sha256"], page_count=member["page_count"],
                      extraction_id=digest([doc]), title="Synthetic", elements=elements, warnings=[],
                      sections=[Section(section_id=section, ordinal=0, heading_id=None, parent_id=None,
                                        level=None)], excluded_count=0)


@pytest.fixture
def private(tmp_path, monkeypatch, toy_counter):
    root = tmp_path / "library"
    with catalog(root) as lib:
        key = lib.create("Reading", model="lexical", preset="fixed")["id"]
        with Path("tests/fixtures/corpus/synthetic.pdf").open("rb") as stream:
            member = import_pdf(lib, key, "test.pdf", stream)["member"]
    doc = member["document_id"]
    inspection = _inspection(member, "retrieval " * 230 + "timing")
    tok = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    monkeypatch.setattr(token_windows, "_file_tokenizer", lambda *args: tok)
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
    with local_client(create_app({}, library_root=root)) as api:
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
    with local_client(create_app({}, library_root=root)) as api:
        assert api.get("/search/catalog").json()[0]["bundle_id"] == first["bundle_id"]
        ids = []
        for model in dense.PROFILES:
            data = api.post(path + "/build", json=dict(model=model)).json()
            assert data["bundle_id"] != first["bundle_id"]
            assert api.post("/search", json=query(key, expected_bundle_id=first["bundle_id"])).status_code == 409
            result = api.post("/search", json=query(key, mode="hybrid")).json()
            assert result["encoder"]["key"] == model
            ids.append({h["passage_id"] for h in result["results"]})
        assert ids[0] == {h["passage_id"] for h in hits}
        assert len(set.union(*ids)) == sum(map(len, ids))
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
    assert build["model"] == "lexical" and build["chunking"]["limit"] == 224
    assert run("inspect", key, doc)["title"] == "Synthetic"
    assert run("search", key, "--query", "timing")["results"][0]["document_id"] == doc
    path = root / "builds" / key / build["bundle_id"]
    with pytest.raises(ValueError, match="active"):
        cli.run(cli.parse_args(["search", "--bundle", str(path), "--query", "timing"]))
    with local_client(create_app({"fixture": path}, library_root=root)) as api:
        assert len(api.get("/search/catalog").json()) == 1
        next(root.rglob("*.pdf")).write_bytes(b"changed")
        assert api.post("/search", json=query(key)).status_code == 503
        assert api.get("/search/catalog").json() == []
    with local_client(create_app({}, library_root=root)) as api:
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
    with local_client(create_app({}, library_root=root)) as api:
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
    with local_client(create_app({}, library_root=root)) as api, ThreadPoolExecutor(1) as pool:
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


@pytest.mark.parametrize("damage", ["revision", "tokenizer_revision", "width", "pooling", "query_prompt", "same-width", "swap", "nan", "norm"])
def test_bad_matrix_or_profile_cannot_activate(private, damage, monkeypatch):
    root, key, _ = private
    with catalog(root) as lib:
        inspection = _inspection(lib.members(key)[0], "retrieval " * 530 + "timing")
        monkeypatch.setattr(docling_parser, "inspect_document", lambda *args: inspection)
        meta = collections.build(lib, key, model="bge-base")
        path = collections.active_path(lib, key)
    info = meta["dense"]
    matrix = path / "documents.npy"
    values = np.load(matrix)
    assert values.shape == (2, 768)
    if damage == "same-width":
        info["encoder"] = dict(dense.MINILM, width=768)
    elif damage in info["encoder"]:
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


@pytest.mark.parametrize("spec", dense.PROFILES.values(), ids=dense.PROFILES)
def test_input_guards_and_width(monkeypatch, spec):
    limit = spec["max_wordpieces"]
    model = SimpleNamespace(tokenizer=lambda *a, **kw: {"input_ids": [[0] * (limit + 1)]})
    monkeypatch.setattr(dense, "_load", lambda key: model)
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


@pytest.mark.parametrize("failure", ["original", "parser", "cleanup", "encoder"])
def test_failed_rebuild_persists_requested_settings_across_restart(private, monkeypatch, failure):
    root, key, doc = private
    endpoint = f"/collections/{key}/build"
    desired = dict(preset="sliding", model="bge-base")
    fingerprint = collection_fingerprint("sliding", "bge-base", "bge-base", [doc])

    def fail(*args, **kwargs):
        raise ValueError("private failure detail")

    with local_client(create_app({}, library_root=root)) as api:
        old = api.post(endpoint, json={}).json()["bundle_id"]
        with monkeypatch.context() as patch:
            if failure == "original":
                patch.setattr(Library, "read_original", fail)
            elif failure == "cleanup":
                patch.setattr(Library, "cleanup", fail)
            elif failure == "parser":
                patch.setattr(docling_parser, "parser_identity", fail)
            else:
                patch.setattr(dense, "encode", fail)
            response = api.post(endpoint, json=desired)
        assert response.status_code == 503 and "private failure detail" not in response.text
        assert api.get("/search/catalog").json() == []
        assert api.post("/search", json=query(key, expected_bundle_id=old)).status_code == 409

    with catalog(root) as lib:
        state = lib.collection(key)
        assert state["status"] == "failed" and state["active_digest"] is None
        assert state["fingerprint"] == fingerprint and "private failure detail" not in state["last_error"]
        for invalid in (dict(preset="unknown"), dict(preset="fixed", model="unknown")):
            with pytest.raises(ValueError):
                collections.build(lib, key, **invalid)
            assert lib.collection(key) == state

    with local_client(create_app({}, library_root=root)) as api:
        ready = api.post(endpoint, json={}).json()
        assert ready["bundle_id"] != old
        assert api.get("/search/catalog").json()[0]["encoder"] == "bge-base"
        assert api.post("/search", json=query(key, expected_bundle_id=old)).status_code == 409
    with catalog(root) as lib, indexing.open_index(collections.active_path(lib, key)) as index:
        assert index.manifest["source"]["boundaries"]["preset"] == "sliding"
        assert index.manifest["source"]["fingerprint"] == fingerprint
        assert not lib.build_path(key, old).exists() and not lib.retired()


def test_rebuild_commits_desired_state_before_preflight(private, monkeypatch):
    root, key, doc = private
    with catalog(root) as lib:
        old = collections.build(lib, key)
        path = collections.active_path(lib, key)
        checksum_before = checksum(path / "index.sqlite")
        with monkeypatch.context() as patch:
            def stop():
                assert not lib.db.in_transaction
                state = lib.collection(key)
                assert state["status"] == "building" and state["active_digest"] is None
                assert state["fingerprint"] == collection_fingerprint("structure", "lexical", "minilm", [doc])
                raise KeyboardInterrupt

            patch.setattr(docling_parser, "parser_identity", stop)
            with pytest.raises(KeyboardInterrupt):
                collections.build(lib, key, preset="structure")
        assert checksum(path / "index.sqlite") == checksum_before
        assert lib.collection(key)["status"] == "failed"
        assert [r["bundle_id"] for r in lib.retired()] == [old["bundle_id"]]
        assert collections.build(lib, key)["source"]["boundaries"]["preset"] == "structure"


def test_identical_rebuild_verifies_and_reuses_owned_files(private, monkeypatch):
    root, key, _ = private
    with catalog(root) as lib:
        first = collections.build(lib, key)
        path = collections.active_path(lib, key)
        stamps = search.fingerprint(path)
        monkeypatch.setattr(docling_parser, "inspect_document", lambda *a: pytest.fail("unnecessary reparse"))
        assert collections.build(lib, key) == first
        assert search.fingerprint(path) == stamps
        assert not lib.retired()


def test_rebuild_suspends_only_its_alias_and_rejects_competing_writes(private, lexical_bundle, monkeypatch):
    root, key, _ = private
    endpoint = f"/collections/{key}/build"
    started, finish = Event(), Event()

    def hold():
        started.set()
        assert finish.wait(10)
        return "pinned"

    with local_client(create_app({"fixture": lexical_bundle}, library_root=root)) as api, ThreadPoolExecutor(1) as pool:
        old = api.post(endpoint, json={}).json()["bundle_id"]
        monkeypatch.setattr(docling_parser, "parser_identity", hold)
        pending = pool.submit(api.post, endpoint, json={"preset": "sliding"})
        try:
            assert started.wait(5)
            assert [item["bundle_alias"] for item in api.get("/search/catalog").json()] == ["fixture"]
            assert api.post("/search", json={"bundle_alias": "fixture", "query": "training"}).status_code == 200
            assert api.post("/search", json=query(key, expected_bundle_id=old)).status_code == 409
            assert api.post(endpoint, json={"model": "minilm"}).status_code == 409
        finally:
            finish.set()
        new = pending.result().json()["bundle_id"]
        assert new != old
        assert api.get("/search/healthz").json()["bundles"]["u_" + key] == new
        assert api.post("/search", json=query(key, expected_bundle_id=new)).status_code == 200


def test_private_filtered_hybrid_cli_and_api_preserve_ordered_sources(private, monkeypatch):
    root, key, doc = private
    with catalog(root) as lib:
        with Path("tests/fixtures/search/synthetic-alpha-v1.pdf").open("rb") as stream:
            other = import_pdf(lib, key, "other.pdf", stream)["member"]
        selected = _inspection(lib.member(key, doc), "Café retrieval", "β across pages")
        selected.elements[1].locations.append(ElementLocation(page=2, precision="page"))
        docs = {doc: selected, other["document_id"]: _inspection(other, "retrieval retrieval")}
        monkeypatch.setattr(docling_parser, "inspect_document", lambda _lib, _key, document_id: docs[document_id])
        meta = collections.build(lib, key, model="bge-base")

    args = cli.parse_args(["library", "--root", str(root), "search", key, "--query", "retrieval",
                           "--document-id", doc, "--mode", "hybrid", "--top-k", "1",
                           "--component-depth", "2", "--rrf-constant", "3"])
    run = cli.run(args)
    assert run["document_ids"] == [doc] and run["component_depth"] == 2 and run["rrf_constant"] == 3
    hit, = run["results"]
    assert hit["document_id"] == doc and hit["text"] == "Café retrieval\nβ across pages"
    assert hit["score"] == 1/4 + 1/4
    assert all([h["passage_id"] for h in branch] == [hit["passage_id"]] for branch in run["branches"].values())
    assert hit["locator"] == dict(kind="pdf_slices", revision=selected.sha256, spans=[
        dict(element_id=e.element_id, start=0, end=len(e.text),
             locations=[loc.model_dump(mode="json") for loc in e.locations]) for e in selected.elements
    ])
    with local_client(create_app({}, library_root=root)) as api:
        body = query(key, mode="hybrid", document_ids=[doc], k=1, component_depth=2,
                     rrf_constant=3, expected_bundle_id=meta["bundle_id"])
        response = api.post("/search", json=body)
        assert response.status_code == 200
        trace = response.json()
        assert trace["results"] == run["results"] and trace["branches"] == run["branches"]
        assert set(trace["timings_ms"]) == {"lexical", "encoding", "dense", "fusion", "fetch"}
        assert 0 <= sum(trace["timings_ms"].values()) <= trace["retrieval_ms"]


def test_private_parent_reconstructs_verified_ranges(private, toy_counter):
    root, key, doc = private
    with catalog(root) as lib:
        collections.build(lib, key, model="lexical")
    with local_client(create_app({}, library_root=root)) as api:
        body = {**query(key, k=1, expansion="parent"), "query": "timing"}
        result = api.post("/search", json=body).json()
        item, = result["context"]["evidence"]
        assert item["document_id"] == doc and item["text"] == "retrieval " * 230 + "timing"
        assert item["locator"]["kind"] == "pdf_slices"
        assert item["context_only"] and item["text"].endswith(result["results"][0]["text"])
        assert item["match_ids"] == [result["results"][0]["passage_id"]]
        assert result["context"]["decisions"][0]["attempts"][1]["reason"] == "expanded"


def test_browser_intake_and_inspection(private, lexical_bundle):
    root, key, doc = private
    pdf = Path("tests/fixtures/corpus/synthetic.pdf").read_bytes()
    headers = {"Content-Type": "application/pdf", "X-Filename": "My%20paper.pdf"}
    with local_client(create_app({"fixture": lexical_bundle}, library_root=root)) as api:
        cards = api.get("/collections").json()
        assert [card["read_only"] for card in cards] == [False, True]
        assert api.get("/collections/fixture").json()["member_count"] == 3
        for target in ("fixture", "papers", "scifact", "u_" + key):
            path = "/collections/" + target
            assert api.delete(path).status_code == 404
            assert api.post(path + "/build", json={}).status_code == 404
            assert api.post(path + "/documents", content=pdf, headers=headers).status_code == 404
        assert api.post("/collections", json={"name": " "}).status_code == 422
        for host in ("bad.example", "testserver"):
            assert api.post("/collections", json={"name": "A"}, headers={"host": host}).status_code == 403
        card = api.post("/collections", json=dict(name=" B ", model="lexical")).json()
        assert card["name"] == "B" and card["status"] == "empty"
        path = "/collections/" + card["id"]
        upload = path + "/documents"
        assert api.get(upload + "/" + doc + "/source").status_code == 404
        member = api.post(upload, content=pdf, headers=headers).json()
        assert not member["duplicate"] and member["member"]["reference"] == "My paper.pdf"
        assert api.get(path).json()["status"] == "dirty"
        detail = upload + "/" + doc
        assert api.get(detail + "/source").content == pdf
        assert api.get(detail).json()["children"] == []
        built = api.post(path + "/build", json={}).json()
        assert built["member_count"] == 1 and built["passage_count"] and built["modes"] == ["lexical"]
        assert api.post(upload, content=pdf, headers=headers).json()["duplicate"]
        assert api.post(upload, content=b"fake", headers=headers).status_code == 422
        assert api.get(path).json()["active_digest"] == built["bundle_id"]
        inspected = api.get(detail).json()
        hit = api.post("/search", json=query(card["id"])).json()["results"][0]
        assert inspected["bundle_id"] == built["bundle_id"]
        assert inspected["children"][0]["passage_id"] == hit["passage_id"]
        assert inspected["children"][0]["spans"][0]["element_id"] == inspected["inspection"]["elements"][0]["element_id"]
        second = Path("tests/fixtures/search/synthetic-alpha-v1.pdf").read_bytes()
        assert not api.post(upload, content=second, headers=headers).json()["duplicate"]
        assert api.get(path).json()["status"] == "dirty"
        assert api.post("/search", json=query(card["id"], expected_bundle_id=built["bundle_id"])).status_code == 409
        assert api.delete(path).is_success
        assert api.get(detail + "/source").status_code == 404
        assert api.get("/search/catalog").json()[0]["bundle_alias"] == "fixture"


def test_empty_library_stream_limits_and_arxiv(tmp_path, monkeypatch):
    from ingestion import ingest_papers

    with local_client(create_app({}, library_root=tmp_path)) as api:
        assert api.get("/collections").json() == []
        assert api.get("/search/healthz").status_code == 503
        key = api.post("/collections", json={"name": "New"}).json()["id"]
        path = "/collections/" + key + "/documents"
        headers = {"Content-Type": "application/pdf"}
        with monkeypatch.context() as patch:
            patch.setattr(ingest_papers, "MAX_PDF_BYTES", 6)
            for body in (b"x" * 7, iter([b"x" * 5, b"xx"])):
                assert api.post(path, content=body, headers=headers).status_code == 413
        assert api.post(path, content=b"html").status_code == 415
        assert api.post(path, content=b"pdf", headers={**headers, "X-Filename": "..%2Fx"}).status_code == 422
        bad = api.post(path, json={"arxiv": "https://localhost/secret"})
        assert bad.status_code == 422 and "secret" not in bad.text
        assert bad.json()["error"]["request_id"] == bad.headers["X-Request-ID"]
        assert api.post(path, json={"arxiv": "a", "url": "b"}).status_code == 422
        import httpx
        original = ingest_papers.import_arxiv
        pdf = Path("tests/fixtures/corpus/synthetic.pdf").read_bytes()
        transport = httpx.MockTransport(lambda req: httpx.Response(200, content=pdf, headers=headers))
        monkeypatch.setattr(ingest_papers, "import_arxiv", lambda *a: original(*a, transport=transport))
        imported = api.post(path, json={"arxiv": "https://arxiv.org/abs/2401.01234v1"}).json()
        assert imported["member"]["resolved_url"] == "https://arxiv.org/pdf/2401.01234v1"
        assert not list((tmp_path / ".staging").iterdir())


def test_shared_passages_preserve_ids_across_encoders(private, tmp_path):
    root, key, _ = private
    with catalog(root) as lib:
        source = collections.build(lib, key, model="lexical")
        original = collections.active_path(lib, key)
        for model in dense.PROFILES:
            meta = indexing.add_dense(original, tmp_path / model, model)
            assert meta["chunks_sha256"] == source["chunks_sha256"]
            assert meta["row_map_sha256"] == source["row_map_sha256"]
            assert meta["dense"]["encoder"] == dense.PROFILES[model]


def test_active_encoder_choices_and_default(tmp_path):
    assert dense.PROFILES.keys() == token_windows.CHUNK_PROFILES.keys() == {"minilm", "bge-base"}
    assert cli.parse_args(["library", "create", "New"]).model == "minilm"
    assert search.CreateRequest(name="New").model == "minilm"
    with catalog(tmp_path / "library") as lib:
        original = lib.create("Balanced", model="bge-base")
        assert lib.create("New")["model"] == "minilm"
        assert lib.collection(original["id"])["model"] == "bge-base"


def test_bge_failure_never_substitutes_minilm(private, monkeypatch):
    root, key, _ = private

    def missing(*args):
        raise ValueError("missing BGE assets")

    with catalog(root) as lib:
        collections.build(lib, key, model="minilm")
        with monkeypatch.context() as mock:
            mock.setattr(token_windows, "_file_tokenizer", missing)
            with pytest.raises(ValueError, match="missing BGE"):
                collections.build(lib, key, model="bge-base")
        assert lib.collection(key)["model"] == "bge-base"
        assert lib.collection(key)["status"] == "failed"
        meta = collections.build(lib, key)
        assert collections.chunk_settings(meta)["profile"] == "bge-base"
        assert collections.chunk_settings(meta)["limit"] == 384
        assert meta["dense"]["encoder"] == dense.BGE_BASE


@pytest.mark.parametrize("key,width,limit,pooling,prompt", [
    ("minilm", 384, 256, "mean", ""),
    ("bge-base", 768, 512, "cls", "Represent this sentence for searching relevant passages: "),
])
def test_encoder_inputs(monkeypatch, key, width, limit, pooling, prompt):
    spec = dense.PROFILES[key]
    assert (spec["width"], spec["max_wordpieces"], spec["pooling"]) == (width, limit, pooling)
    assert cli.parse_args(["library", "build", "id", "--model", key]).model == key
    assert search.CreateRequest(name="test", model=key).model == key
    calls = []

    def tokenize(texts, **options):
        assert options["add_special_tokens"] and not options["truncation"] and not options["padding"]
        calls.append(texts)
        return {"input_ids": [[0] * (len(t) + 2) for t in texts]}

    def encode(texts, **options):
        assert options["normalize_embeddings"] and options["convert_to_numpy"]
        assert calls[-1] == [options["prompt"] + t for t in texts]
        return np.eye(len(texts), width, dtype=np.float32)

    model = SimpleNamespace(tokenizer=tokenize, encode_query=encode, encode_document=encode)
    monkeypatch.setattr(dense, "_load", lambda key: model)
    for query, instruction in [(True, prompt), (False, "")]:
        text = "x" * (limit - 2 - len(instruction))
        matrix, truncated = dense.encode([text], query=query, contract=spec)
        assert calls[-1] == [instruction + text]
        assert matrix.shape == (1, width) and truncated == 0
        with pytest.raises(dense.InputTooLong):
            dense.encode([text, text + "x"], query=query, contract=spec)

@pytest.mark.parametrize("retired", ["bge-m3", "qwen3"])
def test_retired_collection_is_readable_and_never_reactivated_or_cleaned(private, retired):
    root, key, doc = private
    base = "/collections/" + key
    with catalog(root) as lib:
        meta = collections.build(lib, key, model="minilm")
        path = collections.active_path(lib, key)
        # Simulate a pre-profile catalog and an owned legacy projection.
        with lib.db:
            lib.db.execute("ALTER TABLE collections DROP COLUMN chunk_profile")
            lib.db.execute("UPDATE collections SET model=? WHERE id=?", (retired, key))
            lib.db.execute("UPDATE owned_builds SET projection_model=?", (retired,))
        before = lib.collection(key)
        original = lib.read_original(key, doc)
        hashes = {f: checksum(f) for f in path.iterdir()}
    listed, = cli.run(cli.parse_args(["library", "--root", str(root), "list"]))
    assert listed["status"] == "retired" and "new collection" in listed["last_error"]
    for _ in range(2):
        with local_client(create_app({}, library_root=root)) as api:
            item = api.get(base).json()
            assert item["status"] == "retired" and item["model"] == retired and not item["modes"]
            assert item["read_only"] and api.get("/collections").json()[0]["read_only"]
            assert "new collection" in item["last_error"] and item["active_digest"] == meta["bundle_id"]
            assert api.get("/search/catalog").json() == []
            assert api.get(f"{base}/documents/{doc}/source").content == original
            assert api.post("/collections", json=dict(name="Old", model=retired)).status_code == 422
            assert api.post(base+"/build", json=dict(model=retired)).status_code == 422
            for response in (api.post("/search", json=query(key)), api.post(base+"/build", json={}),
                             api.post(base+"/build", json=dict(model="minilm")),
                             api.post(base+"/projection", json={}), api.delete(base)):
                assert response.status_code == 409 and response.json()["error"]["code"] == "retired_encoder"
    with catalog(root) as lib:
        with pytest.raises(ValueError, match="Retired encoder"):
            collections.build(lib, key, model="bge-base")
        collections.cleanup(lib)
        assert lib.collection(key) == dict(before, chunk_profile=None)
        assert lib.read_original(key, doc) == original
        assert hashes == {f: checksum(f) for f in path.iterdir()}
    with pytest.raises(ValueError, match="Retired encoder"):
        dense.profile({"key": retired})
    with pytest.raises(SystemExit):
        cli.parse_args(["library", "create", "old", "--model", retired])


@pytest.mark.parametrize("field", ["model", "revision", "file_sha256", "prompt"])
def test_shared_tokenizer_mismatch_rejected(private, field):
    root, key, _ = private
    with catalog(root) as lib:
        meta = collections.build(lib, key, preset="structure", model="bge-base")
        path = collections.active_path(lib, key)
    tokenizer = meta["source"]["boundaries"]["tokenizer"]
    assert tokenizer["model"] == dense.MINILM["model"]
    assert meta["dense"]["encoder"] == dense.BGE_BASE
    tokenizer[field] = "changed"
    del meta["bundle_id"]
    meta["bundle_id"] = digest(meta)
    (path / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="incompatible tokenizer profile"), indexing.open_index(path):
        pass


def test_shared_and_native_profile_identity_and_rebuild(private):
    root, key, _ = private
    with catalog(root) as lib:
        shared = collections.build(lib, key, preset="structure", model="bge-base")
        assert collections.chunk_settings(shared)["limit"] == 224
        native = collections.build(lib, key, chunk_profile="bge-base")
        assert collections.chunk_settings(native)["limit"] == 384
        assert shared["source"]["fingerprint"] != native["source"]["fingerprint"]
        assert shared["bundle_id"] != native["bundle_id"]
        assert shared["dense"]["encoder"] == native["dense"]["encoder"] == dense.BGE_BASE
    with local_client(create_app({}, library_root=root)) as api:
        url = "/collections/" + key + "/build"
        assert api.post(url, json={}).json()["bundle_id"] == native["bundle_id"]
        assert api.post(url, json=dict(model="minilm", chunk_profile="bge-base")).status_code == 422
        assert api.post("/search", json=query(key, expected_bundle_id=native["bundle_id"])).status_code == 200
        assert api.post(url, json=dict(chunk_profile="minilm")).json()["bundle_id"] == shared["bundle_id"]


def test_legacy_balanced_catalog_retains_native_profile(private):
    root, key, doc = private
    with catalog(root) as lib:
        with lib.db:
            lib.db.execute("""UPDATE collections SET preset='structure',model='bge-base',
                              chunk_profile=NULL,fingerprint=? WHERE id=?""",
                           (digest(["structure", "bge-base", [doc]]), key))
        meta = collections.build(lib, key)
        assert collections.chunk_settings(meta)["profile"] == "bge-base"
        assert meta["dense"]["encoder"] == dense.BGE_BASE

@pytest.mark.parametrize("key", ["bge-m3", "qwen3"])
def test_retired_bundle_is_rejected_without_lexical_fallback(private, key):
    root, cid, _ = private
    with catalog(root) as lib:
        meta = collections.build(lib, cid, model="minilm")
        path = collections.active_path(lib, cid)
    meta["dense"]["encoder"]["key"] = key
    del meta["bundle_id"]
    meta["bundle_id"] = digest(meta)
    (path / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(dense.RetiredEncoder), indexing.open_index(path):
        pass
    with local_client(create_app({"legacy": path})) as api:
        assert api.get("/search/catalog").json() == []
        response = api.post("/search", json=dict(bundle_alias="legacy", mode="hybrid", query="retrieval"))
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "retired_encoder"


@pytest.mark.parametrize("model,profile,expected", [
    ("minilm", "minilm", "a6a802b7b7a83cbb831afba8e6772a0caf0b002c544bb5066f7ce0e8de5554ce"),
    ("bge-base", "minilm", "d884ac432a97dc324c6bd8751ee1786c75cf5ff3ef352168af7809b3623a8654"),
    ("bge-base", "bge-base", "8fcd92c80191f6835568f176aa8c31735f8cd969cdff3133f7b8ac4560e0d068"),
])
def test_phase_three_catalog_identity(model, profile, expected):
    # Captured from empty structural collections before cleanup, independent of the new code.
    assert collection_fingerprint("structure", model, profile, []) == expected


def test_collection_fingerprint_pins_full_encoder(monkeypatch):
    original = collection_fingerprint("structure", "bge-base", "minilm", [])
    for field in ["revision", "tokenizer_revision", "width", "query_prompt", "document_prompt", "pooling"]:
        with monkeypatch.context() as patch:
            patch.setitem(dense.PROFILES, "bge-base", dict(dense.BGE_BASE, **{field: "changed"}))
            assert original != collection_fingerprint("structure", "bge-base", "minilm", [])


@pytest.mark.parametrize("failure,code", [
    (ValueError("missing offline model SECRET"), "assets_unavailable"),
    (ValueError("Missing pinned SECRET tokenizer.json"), "assets_unavailable"),
    (dense.EncoderUnavailable("SECRET"), "encoder_unavailable"),
    (ValueError("Docling memory limit on pages SECRET"), "memory_limit"),
    (ValueError("Docling timed out on pages SECRET"), "parser_timeout"),
    (ValueError("Docling failed on pages SECRET"), "parser_failed"),
    (ValueError("partial extraction, retry before indexing"), "parser_failed"),
])
def test_build_diagnosis_and_retry(private, monkeypatch, failure, code):
    root, key, doc = private
    path = "/collections/" + key

    def fail(*args):
        raise failure

    with local_client(create_app({}, library_root=root)) as api:
        assert api.get(path).json()["status"] == "dirty"
        assert api.post(path + "/projection", json={}).status_code == 422
        with monkeypatch.context() as patch:
            patch.setattr(docling_parser, "inspect_document", fail)
            response = api.post(path + "/build", json={})
            assert response.status_code == 503 and "SECRET" not in response.text
            problem = response.json()["error"]
            assert problem["code"] == code
            failed = api.get(path).json()
            assert failed["status"] == "failed" and not failed["modes"]
            assert failed["last_error"] == problem["message"]
            assert api.post(path + "/projection", json={}).status_code == 422
            assert api.get(path + "/documents/" + doc).json()["error"]["code"] == code
        assert api.post(path + "/build", json={}).json()["status"] == "ready"


def test_parser_change_failure_preserves_previous_files(private, monkeypatch):
    root, key, doc = private
    with catalog(root) as lib:
        collections.build(lib, key)
        original = lib.read_original(key, doc)
        directory = collections.active_path(lib, key)
        before = {p.name: checksum(p) for p in directory.iterdir()}
        monkeypatch.setattr(docling_parser, "parser_identity", lambda: "changed")

        def fail(*args):
            raise MemoryError("SECRET")

        monkeypatch.setattr(docling_parser, "inspect_document", fail)
        with pytest.raises(MemoryError):
            collections.build(lib, key)
        assert lib.collection(key)["active_digest"] is None
        assert lib.read_original(key, doc) == original
        assert {p.name: checksum(p) for p in directory.iterdir()} == before


def test_search_rechecks_snapshot_before_and_after_generation(private, monkeypatch):
    root, key, _ = private
    with catalog(root) as lib:
        collections.build(lib, key)
        marker = collections.active_path(lib, key) / "changed"
    original = search.search_with_context

    def change(*args, **kwargs):
        result = original(*args, **kwargs)
        marker.touch()
        return result

    def generate(*args):
        marker.touch()
        return search.answers.Answer(status="missing_key")

    body = query(key, generate=True)
    with local_client(create_app({}, library_root=root)) as api:
        with monkeypatch.context() as patch:
            patch.setattr(search, "search_with_context", change)
            patch.setattr(search.answers, "generate", lambda *a: pytest.fail("stale evidence sent"))
            assert api.post("/search", json=body).status_code == 409
        marker.unlink()
        monkeypatch.setattr(search.answers, "generate", generate)
        response = api.post("/search", json=body)
        assert response.status_code == 409 and response.json()["error"]["code"] == "stale_bundle"


def test_evidence_failure_is_not_an_invalid_query(private, monkeypatch):
    root, key, _ = private

    def damaged(*args, **kwargs):
        raise ValueError("ranked text differs from verified source")

    with local_client(create_app({}, library_root=root)) as api:
        api.post("/collections/" + key + "/build", json={}).raise_for_status()
        monkeypatch.setattr(search, "search_with_context", damaged)
        response = api.post("/search", json=query(key))
        assert response.status_code == 503 and response.json()["error"]["code"] == "evidence_unavailable"


def test_projection_outage_retry_and_restart(private, monkeypatch):
    root, key, _ = private
    path = "/collections/" + key
    with local_client(create_app({}, library_root=root)) as api:
        response = api.post(path + "/build", json={"model": "minilm", "project": True})
        assert response.status_code == 503 and response.json()["error"]["code"] == "projection_unavailable"
        first = api.get(path).json()
        assert first["status"] == "ready" and first["dense_backends"] == ["numpy"]
        assert api.post("/search", json=query(key, mode="dense", dense_backend="qdrant")).status_code == 503
        assert api.post("/search", json=query(key, mode="dense")).status_code == 200

        def verified(index):
            index.qdrant_collection = qdrant_index.collection(index.manifest)

        with monkeypatch.context() as patch:
            patch.setattr(qdrant_index, "build", lambda index, rebuild: verified(index))
            patch.setattr(qdrant_index, "verify", verified)
            retried = api.post(path + "/projection", json={}).json()
            assert "qdrant" in retried["dense_backends"] and retried["bundle_id"] == first["active_digest"]
    with local_client(create_app({}, library_root=root)) as api:
        assert api.get(path).json()["dense_backends"] == ["numpy"]
        assert api.post("/search", json=query(key, mode="dense")).json()["bundle_id"] == first["active_digest"]


def test_rejected_writes_keep_unchanged_alias(private, monkeypatch):
    root, key, doc = private
    path = "/collections/" + key

    def denied(*args):
        raise PermissionError("SECRET")

    with local_client(create_app({}, library_root=root)) as api:
        original = api.post(path + "/build", json={}).json()["bundle_id"]
        bad = api.post(path + "/documents", content=b"SECRET", headers={"Content-Type": "application/pdf"})
        assert bad.status_code == 422 and "SECRET" not in bad.text
        monkeypatch.setattr(Library, "remove", denied)
        response = api.delete(path + "/documents/" + doc)
        assert response.status_code == 503 and "SECRET" not in response.text
        assert api.post("/search", json=query(key)).json()["bundle_id"] == original


def test_private_cli_redacts_unknown_errors(private, monkeypatch):
    root, key, _ = private

    def denied(*args):
        raise PermissionError("SECRET")

    monkeypatch.setattr(docling_parser, "inspect_document", denied)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["library", "--root", str(root), "build", key])
    assert "SECRET" not in str(exit_info.value) and "retry" in str(exit_info.value)


def test_changed_index_blocks_projection_and_recovers_in_one_build(private):
    root, key, _ = private
    path = "/collections/" + key
    with local_client(create_app({}, library_root=root)) as api:
        first = api.post(path + "/build", json={"model": "minilm"}).json()["bundle_id"]
        (root / "builds" / key / first / "documents.npy").write_bytes(b"damaged")
        assert api.post(path + "/projection", json={}).status_code == 409
        assert api.get(path).json()["status"] == "failed"
        assert api.post(path + "/build", json={}).json()["bundle_id"] == first
        assert api.post("/search", json=query(key, mode="dense")).status_code == 200


def test_missing_encoder_preserves_verified_lexical_access(private, monkeypatch):
    root, key, _ = private
    with catalog(root) as lib:
        collections.build(lib, key, model="minilm")
    monkeypatch.setattr(dense, "available", lambda spec: False)
    with local_client(create_app({}, library_root=root)) as api:
        card = api.get("/collections/" + key).json()
        assert card["modes"] == ["lexical"] and "encoder" in card["last_error"]
        assert api.post("/search", json=query(key)).status_code == 200
        response = api.post("/search", json=query(key, mode="dense"))
        assert response.status_code == 503 and response.json()["error"]["code"] == "encoder_unavailable"
