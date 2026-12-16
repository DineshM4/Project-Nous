"""One dedicated local projection per dense bundle. Stop the app before rebuilding."""

from functools import cache
from importlib.metadata import version
from math import isfinite
from time import monotonic, sleep

import numpy as np

from ingestion.contracts import digest

from .dense import profile, check_vectors


URL = "http://127.0.0.1:6333"
TOL = 1e-5
HNSW = {"m": 16, "ef_construct": 100}
SCAN_ROWS = 256
OPTIMIZER = {"indexing_threshold": 64, "default_segment_number": 1}
CONFIG = {"version": 2, "server": "1.18.2", "client": "1.18.0", "distance": "Cosine",
          "hnsw": HNSW, "optimizer": OPTIMIZER, "payload": {"document_id": "keyword"}}
SEARCH_EF = 64
BACKENDS = ("numpy", "qdrant-exact", "qdrant")


class Unavailable(RuntimeError):
    """Never reroute a requested Qdrant search to another engine."""


@cache
def client():
    from qdrant_client import QdrantClient

    if version("qdrant-client") != CONFIG["client"]:
        raise Unavailable("incompatible Qdrant client")
    return QdrantClient(url=URL, check_compatibility=False, timeout=3, trust_env=False)


def configuration(manifest):
    width = profile(manifest["dense"]["encoder"])["width"]
    # Qdrant expresses the scan threshold in KiB. One paper may now supply multiple points.
    return dict(CONFIG, size=width, hnsw=dict(HNSW, full_scan_threshold=SCAN_ROWS * width * 4 // 1024))


def collection(manifest):
    return "nous_" + manifest["bundle_id"] + "_" + digest(configuration(manifest))


def ownership(manifest):
    return dict(bundle_id=manifest["bundle_id"], dataset_id=manifest["source"]["dataset_id"],
                config_sha256=digest(configuration(manifest)))


def remove_owned(manifest):
    try:
        _remove_owned(client(), manifest)
    except Unavailable:
        raise
    except Exception as exc:
        raise Unavailable("projection cleanup pending") from exc


def _remove_owned(service, manifest):
    name = collection(manifest)
    if not service.collection_exists(name):
        return
    if service.info().version != CONFIG["server"] or service.get_collection(name).config.metadata != ownership(manifest):
        raise Unavailable("refusing to remove an unrelated collection")
    if not service.delete_collection(name):
        raise Unavailable("projection cleanup pending")


def payload(index, row):
    return {"bundle_id": index.manifest["bundle_id"], "dataset_id": index.manifest["source"]["dataset_id"],
            "passage_id": index.dense.ids[row], "document_id": index.dense.document_ids[row]}


def _optimized(info, count, width):
    small = count * width * 4 < OPTIMIZER["indexing_threshold"] * 1024
    return info.status == "green" and info.optimizer_status == "ok" and (small or info.indexed_vectors_count == count)


def _verify_points(service, name, index):
    """Scroll in point-ID order and check every row against the immutable local matrix."""
    offset = None
    row = 0
    while True:
        points, offset = service.scroll(name, offset=offset, limit=128, with_payload=True, with_vectors=True)
        for point in points:
            if (type(point.id) is not int or point.id != row or row >= len(index.dense.ids)
                    or point.payload != payload(index, row)):
                raise Unavailable(f"point mapping mismatch at row {row}")
            if (np.shape(point.vector) != (index.dense.vectors.shape[1],)
                    or not np.allclose(point.vector, index.dense.vectors[row], rtol=0, atol=TOL)):
                raise Unavailable(f"point vector mismatch at row {row}")
            row += 1
        if offset is None:
            break
    if row != len(index.dense.ids):
        raise Unavailable("incomplete point set")


def verify(index):
    """Enable Qdrant on this opened index only after full verification."""
    index.qdrant_collection = None
    if index.dense is None:
        raise ValueError("expected a verified dense bundle")
    config = configuration(index.manifest)
    name = collection(index.manifest)
    count = len(index.dense.ids)
    try:
        service = client()
        info = service.get_collection(name)
        cfg = info.config
        if (service.info().version != CONFIG["server"] or not _optimized(info, count, config["size"])
                or cfg.metadata != ownership(index.manifest)
                or cfg.params.shard_number != 1 or cfg.params.vectors.size != config["size"]
                or cfg.params.vectors.distance != "Cosine"
                or any(getattr(cfg.hnsw_config, k) != v for k, v in config["hnsw"].items())
                or any(getattr(cfg.optimizer_config, k) != v for k, v in OPTIMIZER.items())
                or "document_id" not in info.payload_schema or info.payload_schema["document_id"].data_type != "keyword"
                or service.count(name, exact=True).count != count):
            raise Unavailable("stale or unready Qdrant collection")
        _verify_points(service, name, index)
    except Unavailable:
        raise
    except Exception as exc:
        raise Unavailable("Qdrant unavailable or collection not verified") from exc
    index.qdrant_collection = name
    return {"collection": name, "bundle_id": index.manifest["bundle_id"], "config": config,
            "points": count, "indexed": info.indexed_vectors_count, "segments": info.segments_count}


def _checked_hits(index, points, vector, limit, document_ids):
    if len(points) > limit:
        raise Unavailable("too many Qdrant hits")
    hits = {}
    for point in points:
        row = point.id
        if type(row) is not int or not 0 <= row < len(index.dense.ids) or row in hits:
            raise Unavailable("invalid Qdrant point ID")
        if (point.payload != payload(index, row)
                or document_ids is not None and index.dense.document_ids[row] not in document_ids):
            raise Unavailable("Qdrant mapping changed")
        score = point.score
        if (type(score) not in (float, int) or not isfinite(score)
                or abs(score - float(index.dense.vectors[row] @ vector[0])) > TOL):
            raise Unavailable("Qdrant vector score mismatch")
        hits[row] = (index.dense.ids[row], score)
    return sorted(hits.values(), key=lambda item: (-item[1], item[0]))


def query(index, vector, limit, document_ids=None, *, ef=None):
    """Issue one search. Check returned points locally, including filtered and approximate hits."""
    if document_ids is not None and not document_ids:
        raise ValueError("empty Qdrant filter")
    if index.qdrant_collection is None:
        raise Unavailable("Qdrant collection not verified")
    from qdrant_client import models

    check_vectors(vector, 1, configuration(index.manifest)["size"])
    condition = None
    if document_ids is not None:
        condition = models.Filter(must=[models.FieldCondition(
            key="document_id", match=models.MatchAny(any=document_ids))])
    try:
        points = client().query_points(
            index.qdrant_collection, query=vector[0].tolist(), limit=limit, query_filter=condition,
            search_params=models.SearchParams(exact=ef is None, hnsw_ef=ef),
            with_payload=True, with_vectors=False).points
        return _checked_hits(index, points, vector, limit, document_ids)
    except Unavailable:
        raise
    except Exception as exc:
        raise Unavailable("Qdrant request failed") from exc


def build(index, *, rebuild=False):
    """Verify an existing projection or build it offline. Only replace an explicitly owned collection."""
    from qdrant_client import models

    if index.dense is None:
        raise ValueError("expected a verified dense bundle")
    index.qdrant_collection = None
    service = client()
    config = configuration(index.manifest)
    name = collection(index.manifest)
    if service.info().version != CONFIG["server"]:
        raise Unavailable("wrong server version")
    if service.collection_exists(name):
        if not rebuild:
            return verify(index)
        metadata = service.get_collection(name).config.metadata or {}
        if metadata != ownership(index.manifest):
            raise ValueError("refusing to replace an unrelated collection")
        remove_owned(index.manifest)

    service.create_collection(name, vectors_config=models.VectorParams(size=config["size"], distance="Cosine"),
                              hnsw_config=models.HnswConfigDiff(**config["hnsw"]), shard_number=1,
                              optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0, default_segment_number=1),
                              metadata=ownership(index.manifest))
    if service.create_payload_index(name, "document_id", field_schema="keyword", wait=True).status != "completed":
        raise ValueError("Qdrant did not acknowledge payload index")
    count = len(index.dense.ids)
    for start in range(0, count, 128):
        points = [models.PointStruct(id=i, vector=index.dense.vectors[i].tolist(), payload=payload(index, i))
                  for i in range(start, min(start + 128, count))]
        if service.upsert(name, points=points, wait=True).status != "completed":
            raise ValueError("Qdrant did not acknowledge batch")
    service.update_collection(name, optimizers_config=models.OptimizersConfigDiff(**OPTIMIZER))
    deadline = monotonic() + 120
    while not _optimized(service.get_collection(name), count, config["size"]):
        if monotonic() > deadline:
            raise TimeoutError("Qdrant optimizer did not finish")
        sleep(.25)
    return verify(index)
