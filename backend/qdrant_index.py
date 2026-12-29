"""Local, versioned cosine collections. Only the staging writer may upload points."""

import os
from contextlib import contextmanager
from functools import cache
from hashlib import sha256
from importlib.metadata import version
from math import isfinite
from time import monotonic, sleep

import numpy as np

from ingestion.contracts import digest

from .dense import profile, check_vectors


BATCH = 128
TOL = 1e-5
HNSW = {"m": 16, "ef_construct": 100}
SCAN_ROWS = 256
OPTIMIZER = {"indexing_threshold": 64, "default_segment_number": 1}
CONFIG = {"version": 3, "server": "1.18.2", "client": "1.18.0", "distance": "Cosine",
          "hnsw": HNSW, "optimizer": OPTIMIZER, "payload": {"document_id": "keyword"}}
SEARCH_EF = 64
BACKENDS = ("qdrant-exact", "qdrant")


class Unavailable(RuntimeError):
    """Never reroute a requested Qdrant search to another engine."""


class Missing(Unavailable):
    """The expected collection does not exist at the local service."""


class Stale(Unavailable):
    """An existing collection is incomplete, unready or has the wrong identity."""


def _service_errors():
    # Keep lexical-only installations independent of the optional client.
    try:
        from qdrant_client.http.exceptions import ApiException
    except ImportError:
        return (OSError, ImportError)
    return (OSError, ImportError, ApiException)


@contextmanager
def _service():
    try:
        service = client()
        if service is None:
            raise Unavailable("Qdrant client unavailable")
        yield service
    except _service_errors() as exc:
        raise Unavailable("Check local Qdrant and the pinned qdrant dependency group.") from exc


@cache
def client():
    from qdrant_client import QdrantClient

    if version("qdrant-client") != CONFIG["client"]:
        raise Unavailable("incompatible Qdrant client")
    try:
        port = int(os.getenv("NOUS_QDRANT_PORT", "6333"))
    except ValueError as exc:
        raise Unavailable("invalid local Qdrant port") from exc
    if not 1 <= port <= 65535:
        raise Unavailable("invalid local Qdrant port")
    return QdrantClient(url=f"http://127.0.0.1:{port}", check_compatibility=False, timeout=5, trust_env=False)


def configuration(manifest):
    width = profile(manifest["dense"]["encoder"])["width"]
    # Qdrant expresses the scan threshold in KiB. One paper may now supply multiple points.
    return dict(CONFIG, size=width, hnsw=dict(HNSW, full_scan_threshold=SCAN_ROWS * width * 4 // 1024))


def _binding(manifest):
    config = configuration(manifest)
    signature = digest(config)
    owner = dict(bundle_id=manifest["bundle_id"], dataset_id=manifest["source"]["dataset_id"],
                 config_sha256=signature)
    return config, "nous_" + manifest["bundle_id"] + "_" + signature, owner


def collection(manifest):
    return _binding(manifest)[1]


def ownership(manifest):
    return _binding(manifest)[2]


def remove_owned(manifest):
    with _service() as service:
        _, name, owner = _binding(manifest)
        if service.info().version != CONFIG["server"]:
            raise Stale("wrong Qdrant server version")
        if not service.collection_exists(name):
            return
        if service.get_collection(name).config.metadata != owner:
            raise Stale("refusing to remove an unrelated collection")
        if not service.delete_collection(name):
            raise Unavailable("Qdrant cleanup pending")


def payload(index, row):
    return {"bundle_id": index.manifest["bundle_id"], "dataset_id": index.manifest["source"]["dataset_id"],
            "passage_id": index.dense.ids[row], "document_id": index.dense.document_ids[row]}


def _optimized(info, count, width):
    small = count * width * 4 < OPTIMIZER["indexing_threshold"] * 1024
    return info.status == "green" and info.optimizer_status == "ok" and (small or info.indexed_vectors_count == count)


def _vectors(index, points, rows):
    """Authenticate one bounded response and restore requested order."""
    by_id = {}
    for point in points:
        row = point.id
        if type(row) is not int or not 0 <= row < len(index.dense.ids) or row in by_id:
            raise Stale("invalid Qdrant point ID")
        if point.payload != payload(index, row):
            raise Stale("Qdrant mapping changed")
        by_id[row] = point.vector
    if len(by_id) != len(rows) or set(by_id) != set(rows):
        raise Stale("incomplete Qdrant result")
    try:
        values = np.asarray([by_id[row] for row in rows], dtype=np.float32)
        check_vectors(values, len(rows), index.manifest["dense"]["encoder"]["width"])
    except (ValueError, TypeError, OverflowError) as exc:
        raise Stale("invalid Qdrant vector") from exc
    return values


def _hashes(index, rows, values):
    for row, value in zip(rows, values, strict=True):
        yield sha256(index.dense.ids[row].encode() + value.tobytes()).digest()


def _verify_points(service, name, index, reference):
    offset = None
    hashes = []
    while True:
        points, offset = service.scroll(name, offset=offset, limit=BATCH, with_payload=True, with_vectors=True)
        rows = range(len(hashes), len(hashes) + len(points))
        if not points or [p.id for p in points] != list(rows):
            raise Stale("non-contiguous Qdrant points")
        values = _vectors(index, points, rows)
        if reference is not None and not np.allclose(values, reference[rows.start:rows.stop], rtol=0, atol=TOL):
            raise Stale("Qdrant vectors differ from the legacy source")
        hashes.extend(_hashes(index, rows, values))
        if offset is None:
            break
    if len(hashes) != len(index.dense.ids):
        raise Stale("incomplete point set")
    if sha256(b"".join(hashes)).hexdigest() != index.manifest["vectors_sha256"]:
        raise Stale("Qdrant vector mismatch")
    return tuple(hashes)


def _check(service, owner, name, config, count):
    if service.info().version != CONFIG["server"]:
        raise Stale("wrong Qdrant server version")
    try:
        info = service.get_collection(name)
    except _service_errors() as exc:
        if getattr(exc, "status_code", None) == 404:
            raise Missing("Qdrant collection missing. Restore a verified backup or rebuild.") from exc
        raise
    cfg = info.config
    if (not _optimized(info, count, config["size"]) or cfg.metadata != owner
            or cfg.params.shard_number != 1 or getattr(cfg.params.vectors, "size", None) != config["size"]
            or cfg.params.vectors.distance != "Cosine"
            or any(getattr(cfg.hnsw_config, k) != v for k, v in config["hnsw"].items())
            or any(getattr(cfg.optimizer_config, k) != v for k, v in OPTIMIZER.items())
            or "document_id" not in info.payload_schema or info.payload_schema["document_id"].data_type != "keyword"
            or service.count(name, exact=True).count != count):
        raise Stale("stale or unready Qdrant collection")
    return info


@contextmanager
def _checked_service(index):
    """Require fresh point verification after any interrupted check or read."""
    try:
        with _service() as service:
            yield service
    except BaseException:
        index.dense.hashes = None
        index.qdrant_collection = None
        raise


def verify(index, *, full=True, reference=None):
    """Stream all points at registration, on explicit verification and after any outage."""
    if index.dense is None:
        raise ValueError("expected a verified dense bundle")
    config, name, owner = _binding(index.manifest)
    count = len(index.dense.ids)
    with index.dense.lock:
        index.qdrant_collection = None
        with _checked_service(index) as service:
            info = _check(service, owner, name, config, count)
            if full or reference is not None or index.dense.hashes is None:
                hashes = _verify_points(service, name, index, reference)
                # Do not accept a sweep if ownership or count changed while reading it.
                info = _check(service, owner, name, config, count)
                index.dense.hashes = hashes
        index.qdrant_collection = name
    return {"collection": name, "bundle_id": index.manifest["bundle_id"], "config": config,
            "points": count, "indexed": info.indexed_vectors_count, "segments": info.segments_count}


def upload(index, batches, track):
    """Create once. Compare read-back values to each source batch while it is still in memory."""
    meta = index.manifest
    config, name, owner = _binding(meta)
    with _service() as service:
        from qdrant_client import models

        if service.info().version != CONFIG["server"]:
            raise Stale("wrong Qdrant server version")
        if service.collection_exists(name):
            raise Stale("refusing to replace an existing Qdrant collection")
    track(meta)
    with _service() as service:
        if not service.create_collection(
                name, vectors_config=models.VectorParams(size=config["size"], distance="Cosine"),
                hnsw_config=models.HnswConfigDiff(**config["hnsw"]), shard_number=1,
                optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0, default_segment_number=1),
                metadata=owner):
            raise Unavailable("Qdrant did not acknowledge creation")
        if service.create_payload_index(name, "document_id", field_schema="keyword", wait=True).status != "completed":
            raise Unavailable("Qdrant did not acknowledge payload index")
    integrity = sha256()
    start = 0
    for batch in batches:
        check_vectors(batch, len(batch), config["size"])
        rows = range(start, start + len(batch))
        points = [models.PointStruct(id=i, vector=v.tolist(), payload=payload(index, i))
                  for i, v in zip(rows, batch, strict=True)]
        with _service() as service:
            ack = service.upsert(name, points=points, wait=True)
            if ack is None or ack.status != "completed":
                raise Unavailable("Qdrant did not acknowledge batch")
            stored = service.retrieve(name, ids=list(rows), with_vectors=True, with_payload=True)
            values = _vectors(index, stored, rows)
            if not np.allclose(values, batch, rtol=0, atol=TOL):
                raise Stale("uploaded Qdrant vector mismatch")
            for item in _hashes(index, rows, values):
                integrity.update(item)
        start += len(batch)
    if start != len(index.dense.ids):
        raise ValueError("incomplete source vectors")
    with _service() as service:
        service.update_collection(name, optimizers_config=models.OptimizersConfigDiff(**OPTIMIZER))
        deadline = monotonic() + 120
        while not _optimized(service.get_collection(name), start, config["size"]):
            if monotonic() > deadline:
                raise Unavailable("Qdrant optimizer did not finish")
            sleep(.25)
    meta["vectors_sha256"] = integrity.hexdigest()
    return verify(index)


def _checked_vectors(index, points, rows):
    values = _vectors(index, points, rows)
    hashes = index.dense.hashes
    if hashes is None or any(
            hashes[row] != actual for row, actual in zip(rows, _hashes(index, rows, values), strict=True)):
        raise Stale("Qdrant vector mismatch")
    return values


def _checked_hits(index, points, vector, limit, document_ids):
    if len(points) != limit:
        raise Stale("incomplete Qdrant result")
    if not points:
        return []
    rows = [p.id for p in points]
    values = _checked_vectors(index, points, rows)
    hits = []
    for point, value in zip(points, values, strict=True):
        if document_ids is not None and index.dense.document_ids[point.id] not in document_ids:
            raise Stale("Qdrant filter mismatch")
        score = point.score
        if (type(score) not in (float, int) or not isfinite(score)
                or abs(score - float(value @ vector[0])) > TOL):
            raise Stale("Qdrant vector score mismatch")
        hits.append((index.dense.ids[point.id], score))
    return hits


def _verified(index):
    if index.qdrant_collection != collection(index.manifest) or index.dense.hashes is None:
        raise Stale("Qdrant collection not verified")
    return _checked_service(index)


def query(index, vector, limit, document_ids=None, *, ef=None):
    """Extend exact cutoffs through ties, then apply the stable passage-ID tie break."""
    if document_ids is not None and not document_ids:
        raise ValueError("empty Qdrant filter")
    from qdrant_client import models

    check_vectors(vector, 1, index.manifest["dense"]["encoder"]["width"])
    condition = None
    eligible = len(index.dense.ids)
    if document_ids is not None:
        condition = models.Filter(must=[models.FieldCondition(
            key="document_id", match=models.MatchAny(any=document_ids))])
        selected = set(document_ids)
        eligible = sum(doc in selected for doc in index.dense.document_ids)
    if not eligible:
        return []
    with _verified(index) as service:
        hits = []
        seen = []
        while len(hits) < eligible:
            size = min(eligible - len(hits), BATCH if hits else limit + int(ef is None))
            # Qdrant may reorder tied points across page sizes. Offset paging can repeat
            # a hit and omit a lower passage ID. Exclude seen IDs while keeping the filter.
            if seen:
                condition = models.Filter(must=condition.must if condition else None,
                                          must_not=[models.HasIdCondition(has_id=seen)])
            points = service.query_points(
                index.qdrant_collection, query=vector[0].tolist(), limit=size, query_filter=condition,
                search_params=models.SearchParams(exact=ef is None, hnsw_ef=ef),
                with_payload=True, with_vectors=True).points
            hits.extend(_checked_hits(index, points, vector, size, document_ids))
            if ef is not None or len(hits) <= limit or hits[limit - 1][1] != hits[-1][1]:
                break
            seen.extend(p.id for p in points)
        if len({key for key, _ in hits}) != len(hits):
            raise Stale("repeated Qdrant hit")
        return sorted(hits, key=lambda item: (-item[1], item[0]))[:limit]


def candidates(index, hits):
    """Fetch only the final, possibly reranked, candidates in their SQLite rank order."""
    if not hits:
        return np.empty((0, index.manifest["dense"]["encoder"]["width"]), dtype=np.float32)
    with _verified(index) as service:
        rows = [index.dense.positions[h["passage_id"]] for h in hits]
        if any(index.dense.document_ids[row] != hit["document_id"] for row, hit in zip(rows, hits, strict=True)):
            raise Stale("candidate document mismatch")
        points = service.retrieve(index.qdrant_collection, ids=rows, with_vectors=True, with_payload=True)
        return _checked_vectors(index, points, rows)
