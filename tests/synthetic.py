"""Shared client, legacy index fixtures and vector checks for synthetic tests."""

import json
import os
import shutil
from functools import partial
from hashlib import sha256
from math import isclose
from types import SimpleNamespace as Object

import numpy as np
from fastapi.testclient import TestClient

from backend import dense, indexing
from backend.qdrant_index import TOL
from ingestion.contracts import checksum, digest


local_client = partial(TestClient, base_url="http://127.0.0.1")


def require_test_qdrant():
    """Never let a live fault or private browser test default to the local app's service."""
    port = os.getenv("NOUS_QDRANT_PORT", "")
    if (os.getenv("NOUS_QDRANT_TEST") != "1" or not port.isdecimal()
            or not 0 < int(port) < 65536 or int(port) == 6333):
        raise RuntimeError("Set NOUS_QDRANT_TEST=1 and NOUS_QDRANT_PORT to a dedicated test port other than 6333.")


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


def unit_vectors(texts, *, query, contract):
    """Stand in for encoding when only publication or loading matters."""
    matrix = np.zeros((len(texts), contract["width"]), dtype=np.float32)
    matrix[:, 0] = 1
    return matrix, 0


def assert_exact_hits(reference, hits, k):
    """Check Qdrant against NumPy, allowing interchangeable IDs tied at the cutoff."""
    top = reference[:k]
    ids = {key for key, _ in hits}
    assert len(ids) == len(hits) == len(top)
    if top:
        cutoff = top[-1][1]
        assert {key for key, score in top if score > cutoff + TOL} <= ids
    scores = dict(reference)
    for (key, score), (_, ranked) in zip(hits, top, strict=True):
        assert isclose(score, scores[key], abs_tol=TOL, rel_tol=0)
        assert isclose(score, ranked, abs_tol=TOL, rel_tol=0)


class PointService:
    """Small offline reference. Return out-of-order reads and reversed score ties."""

    def __init__(self):
        self.points = {}
        self.configs = {}
        self.reads = []

    def info(self):
        return Object(version="1.18.2")

    def collection_exists(self, name):
        return name in self.points

    def create_collection(self, name, *, vectors_config, hnsw_config, optimizers_config, metadata, shard_number):
        assert name not in self.points
        self.points[name] = {}
        self.configs[name] = Object(params=Object(vectors=vectors_config, shard_number=shard_number),
                                    hnsw_config=hnsw_config, optimizer_config=optimizers_config, metadata=metadata)
        return True

    def delete_collection(self, name):
        del self.configs[name], self.points[name]
        return True

    def create_payload_index(self, name, field, *, field_schema, wait):
        assert field == "document_id" and field_schema == "keyword" and wait
        return Object(status="completed")

    def upsert(self, name, *, points, wait):
        assert wait
        self.points[name].update({p.id: p for p in points})
        return Object(status="completed")

    def update_collection(self, name, *, optimizers_config):
        self.configs[name].optimizer_config = optimizers_config
        return True

    def get_collection(self, name):
        if name not in self.configs:
            error = RuntimeError()
            error.status_code = 404
            raise error
        return Object(status="green", optimizer_status="ok", config=self.configs[name],
                      payload_schema={"document_id": Object(data_type="keyword")},
                      indexed_vectors_count=len(self.points[name]), segments_count=1)

    def count(self, name, *, exact):
        assert exact
        return Object(count=len(self.points[name]))

    def scroll(self, name, *, offset, limit, with_payload, with_vectors):
        start = offset or 0
        keys = sorted(self.points[name])
        end = start + limit
        return [self.points[name][k] for k in keys[start:end]], end if end < len(keys) else None

    def retrieve(self, name, *, ids, with_vectors, with_payload):
        self.reads.append(list(ids))
        return [self.points[name][k] for k in reversed(ids) if k in self.points[name]]

    def query_points(self, name, *, query, limit, query_filter, search_params, with_payload, with_vectors, offset=0):
        docs = query_filter.must[0].match.any if query_filter and query_filter.must else None
        excluded = query_filter.must_not[0].has_id if getattr(query_filter, "must_not", None) else []
        points = [p for p in self.points[name].values() if p.id not in excluded
                  and (docs is None or p.payload["document_id"] in docs)]
        scores = np.asarray([p.vector for p in points], dtype=np.float32) @ np.asarray(query, dtype=np.float32) if points else []
        ranked = [Object(id=p.id, vector=p.vector, payload=p.payload, score=float(score))
                  for p, score in zip(points, scores, strict=True)]
        ranked.sort(key=lambda point: (-point.score, -point.id))
        return Object(points=ranked[offset:offset + limit])
