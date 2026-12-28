"""Synthetic v3 imports, interrupted publication and rollback. No service or model required."""

import json
import shutil
from hashlib import sha256

import numpy as np
import pytest

from backend import cli, dense, indexing, migration, qdrant_index as qdrant
from ingestion.contracts import checksum, digest


def legacy_files(lexical, directory, spec=dense.MINILM, *, source=None):
    """Produce the old format independently of the importer."""
    with indexing.open_index(lexical) as index:
        meta = dict(index.manifest)
        if source is not None:
            meta["source"] = source
        ids = [row[0] for row in index.db.execute("SELECT passage_id FROM chunks ORDER BY rowid")]
    base = meta.pop("bundle_id")
    if source is not None:
        base = digest(meta)
    directory.mkdir()
    shutil.copyfile(lexical / "index.sqlite", directory / "index.sqlite")
    matrix = np.eye(len(ids), spec["width"], dtype=np.float32)
    path = directory / "documents.npy"
    np.save(path, matrix, allow_pickle=False)
    aligned = digest([(pid, sha256(row).hexdigest()) for pid, row in zip(ids, matrix, strict=True)])
    meta["dense"] = dict(encoder=spec, base=base, matrix_sha256=checksum(path), truncated_documents=0,
                         alignment_sha256=aligned if spec == dense.MINILM else digest([spec, aligned]),
                         **{k: meta[k] for k in ("records_sha256", "row_map_sha256", "chunks_sha256")})
    meta["bundle_id"] = digest(meta)
    (directory / "bundle.json").write_text(json.dumps(meta))
    return meta


@pytest.fixture
def old(lexical_bundle, tmp_path, monkeypatch):
    monkeypatch.setattr(dense, "encode", lambda *a, **kw: pytest.fail("import must never re-embed"))
    source = tmp_path / "legacy"
    legacy_files(lexical_bundle, source)
    return source, tmp_path / "v4"


def test_dry_run_import_repeat_and_file_independence(old, service, monkeypatch):
    source, out = old
    before = {p: checksum(p) for p in source.iterdir()}
    command = ["migrate", "--bundle", str(source), "--out", str(out)]
    plan = cli.run(cli.parse_args([*command, "--dry-run"]))
    assert plan["status"] == "ready" and not out.exists() and not service.points
    report = cli.run(cli.parse_args(command))
    assert report["bundle_id"] == plan["bundle_id"]
    assert report["owner"] == plan["owner"] and report["status"] == "imported"
    assert set(service.points) == {report["collection"]}
    assert {p.name for p in out.iterdir()} == {"index.sqlite", "bundle.json"}
    assert checksum(source / "index.sqlite") == checksum(out / "index.sqlite")
    monkeypatch.setattr(service, "upsert", lambda *a, **kw: pytest.fail("unnecessary reupload"))
    assert cli.run(cli.parse_args(command)) == dict(report, status="verified")
    assert before == {p: checksum(p) for p in source.iterdir()}
    monkeypatch.setattr(np, "load", lambda *a, **kw: pytest.fail("production read a legacy matrix"))
    with indexing.open_index(source) as legacy, indexing.open_index(out) as active:
        assert legacy.dense is None and qdrant.verify(active)["points"] == report["points"]
        assert active.manifest["row_map_sha256"] == legacy.manifest["row_map_sha256"]


@pytest.mark.parametrize("fault", ["zero", "norm", "nan", "short", "dtype", "swap", "checksum", "row_map",
                                    "encoder", "retired", "truncated", "sqlite", "base", "boundaries"])
def test_reject_legacy_corruption_before_writing(old, service, fault):
    source, out = old
    manifest = source / "bundle.json"
    meta = json.loads(manifest.read_bytes())
    info = meta["dense"]
    path = source / "documents.npy"
    matrix = np.load(path, allow_pickle=False)
    if fault == "sqlite":
        (source / "index.sqlite").write_bytes(b"truncated")
    elif fault == "base":
        info["base"] = digest("other snapshot")
    elif fault == "boundaries":
        meta["source"]["boundaries"] = []
    elif fault == "row_map":
        info["row_map_sha256"] = digest("wrong order")
    elif fault == "encoder":
        info["encoder"]["revision"] = "untrusted"
    elif fault == "retired":
        info["encoder"]["key"] = "bge-m3"
    elif fault == "truncated":
        info["truncated_documents"] = True
    else:
        if fault == "short":
            matrix = matrix[:-1]
        elif fault == "dtype":
            matrix = matrix.astype(np.float64)
        elif fault == "swap":
            matrix = matrix[::-1]
        else:
            matrix[0, 0] = {"zero": 0., "norm": 2., "nan": np.nan, "checksum": -1.}[fault]
        np.save(path, matrix, allow_pickle=False)
        if fault != "checksum":
            info["matrix_sha256"] = checksum(path)
    del meta["bundle_id"]
    meta["bundle_id"] = digest(meta)
    manifest.write_text(json.dumps(meta))
    for dry in (True, False):
        with pytest.raises(ValueError):
            migration.migrate(source, out, dry_run=dry)
    assert not service.points and not out.exists()


def test_resume_rejects_foreign_owner_and_preserves_legacy(old, service, monkeypatch):
    source, out = old
    plan = migration.migrate(source, out, dry_run=True)
    with monkeypatch.context() as patch:
        def stop(*a, **kw):
            raise KeyboardInterrupt
        patch.setattr(service, "retrieve", stop)
        with pytest.raises(KeyboardInterrupt):
            migration.migrate(source, out, dry_run=False)
    assert not out.exists()
    assert migration.migrate(source, out, dry_run=True)["status"] == "resume"
    config = service.configs[plan["collection"]]
    config.metadata = {"owner": "other"}
    for dry in (True, False):
        with pytest.raises(qdrant.Stale):
            migration.migrate(source, out, dry_run=dry)
    assert config.metadata == {"owner": "other"} and len(service.points) == 1
    config.metadata = plan["owner"]
    assert migration.migrate(source, out, dry_run=False)["bundle_id"] == plan["bundle_id"]
    assert len(service.points) == 1 and (source / "documents.npy").is_file()


def test_import_rechecks_legacy_even_if_altered_target_has_a_matching_manifest(old, service):
    source, out = old
    report = migration.migrate(source, out, dry_run=False)
    points = service.points[report["collection"]]
    points[0].vector, points[1].vector = points[1].vector, points[0].vector
    path = out / "bundle.json"
    meta = json.loads(path.read_bytes())
    del meta["manifest_sha256"]
    meta["vectors_sha256"] = sha256(b"".join(
        sha256(p.payload["passage_id"].encode() + np.array(p.vector, dtype=np.float32).tobytes()).digest()
        for p in points.values())).hexdigest()
    meta["manifest_sha256"] = digest(meta)
    path.write_text(json.dumps(meta))
    with pytest.raises(qdrant.Stale, match="differ from the legacy source"):
        migration.migrate(source, out, dry_run=False)


@pytest.mark.parametrize("fault", ["owner", "count", "source"])
def test_import_rechecks_both_stores_after_last_page(old, service, monkeypatch, fault):
    source, out = old
    scroll = service.scroll

    def change(name, **kwargs):
        points, cursor = scroll(name, **kwargs)
        if cursor is None:
            if fault == "owner":
                service.configs[name].metadata = {"owner": "foreign"}
            elif fault == "count":
                service.points[name][len(service.points[name])] = points[0]
            else:
                with (source / "documents.npy").open("ab") as stream:
                    stream.write(b"changed")
        return points, cursor

    monkeypatch.setattr(service, "scroll", change)
    error = ValueError if fault == "source" else qdrant.Stale
    with pytest.raises(error):
        migration.migrate(source, out, dry_run=False)
    assert not out.exists() and len(service.points) == 1
    if fault == "owner":
        with pytest.raises(qdrant.Stale):
            migration.migrate(source, out, dry_run=False)
        assert len(service.points) == 1
