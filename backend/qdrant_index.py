"""Build and verify a disposable Qdrant projection of an immutable dense bundle."""

import argparse
import fcntl
import json
from contextlib import ExitStack, contextmanager
from functools import cache
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from time import monotonic, sleep
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4

import numpy as np

from ingestion.contracts import digest

from .dense import WIDTH
from .indexing import ROOT
from .lexical_index import open_lexical


URL = "http://127.0.0.1:6333"
STATE = ROOT / "work/qdrant"
TOL = 1e-5
HNSW = {"m": 16, "ef_construct": 100, "full_scan_threshold": 256}
OPTIMIZER = {"indexing_threshold": 64, "default_segment_number": 1}
CONFIG = {"version": 1, "server": "1.18.2", "client": "1.18.0", "distance": "Cosine", "size": WIDTH,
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


def collection(manifest):
    return "nous_" + manifest["bundle_id"] + "_" + digest(CONFIG)


def payload(manifest, key, parent):
    return {"bundle_id": manifest["bundle_id"], "dataset_id": manifest["source"]["dataset_id"],
            "passage_id": key, "document_id": parent}


def telemetry(name):
    """Read the pinned single-shard server's local write and per-segment search counters."""
    with build_opener(ProxyHandler({})).open(URL + "/telemetry?details_level=4", timeout=3) as response:
        collections = json.load(response)["result"]["collections"]["collections"]
    entry = next(c for c in collections if c["id"] == name)
    shard, = entry["shards"]
    local = shard["local"]
    counters = {}
    for segment in local["segments"]:
        if segment["info"]["num_vectors"] == 0:
            continue
        for index in segment["vector_index_searches"]:
            for path, value in index.items():
                if isinstance(value, dict) and "count" in value:
                    counters[path] = counters.get(path, 0) + value["count"]
    return local["update_queue"]["op_num"], counters


def check_collection(service, name, meta, generation):
    info = service.get_collection(name)
    cfg = info.config
    expected = meta["passage_count"]
    if (service.info().version != CONFIG["server"] or info.status != "green" or info.optimizer_status != "ok"
            or cfg.metadata != {"generation": generation, "bundle_id": meta["bundle_id"]}
            or cfg.params.vectors.size != WIDTH or cfg.params.vectors.distance != "Cosine"
            or any(getattr(cfg.hnsw_config, k) != v for k, v in HNSW.items())
            or any(getattr(cfg.optimizer_config, k) != v for k, v in OPTIMIZER.items())
            or "document_id" not in info.payload_schema or info.payload_schema["document_id"].data_type != "keyword"
            or service.count(name, exact=True).count != expected):
        raise Unavailable("stale or unready Qdrant collection")
    return {"op_num": telemetry(name)[0], "segments": info.segments_count, "indexed": info.indexed_vectors_count, "points": expected,
            "optimizer": str(info.optimizer_status), "status": str(info.status)}


def check_publication(service, name, manifest):
    ready = json.loads((STATE / f"{name}.json").read_bytes())
    if (ready["collection"] != name or ready["config"] != CONFIG or ready["status"] != "ready"
            or ready["bundle_id"] != manifest["bundle_id"]):
        raise Unavailable("wrong Qdrant publication")
    if check_collection(service, name, manifest, ready["generation"]) != ready["stats"]:
        raise Unavailable("collection changed after publication, use --rebuild")
    return ready


@contextmanager
def published(manifest):
    """Pin a verified generation during a read. Only the offline builder takes the write lock."""
    name = collection(manifest)
    with ExitStack() as stack:
        try:
            lock = stack.enter_context((STATE / f"{name}.lock").open("rb"))
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            service = client()
            ready = check_publication(service, name, manifest)
        except Unavailable:
            raise
        except Exception as exc:
            raise Unavailable("Qdrant unavailable or collection not verified") from exc
        yield service, ready


def available(manifest):
    try:
        with published(manifest):
            return True
    except Unavailable:
        return False


def query(service, name, index, vector, limit, document_ids=None, *, ef=None):
    """Return the same passage-ID/score pairs as DenseRows.nearest. None selects exact search."""
    if document_ids is not None and not document_ids:
        raise ValueError("empty Qdrant filter")
    from qdrant_client import models

    condition = None
    if document_ids is not None:
        condition = models.Filter(must=[models.FieldCondition(
            key="document_id", match=models.MatchAny(any=document_ids))])
    try:
        points = service.query_points(name, query=vector[0].tolist(), limit=limit, query_filter=condition,
                                      search_params=models.SearchParams(exact=ef is None, hnsw_ef=ef),
                                      with_payload=True, with_vectors=False).points
    except Exception as exc:
        raise Unavailable("Qdrant request failed") from exc
    hits = []
    seen = set()
    for point in points:
        row = point.id
        if type(row) is not int or not 0 <= row < len(index.dense.ids) or row in seen:
            raise Unavailable("invalid Qdrant point ID")
        seen.add(row)
        key = index.dense.ids[row]
        parent = index.dense.parents[row]
        if point.payload != payload(index.manifest, key, parent) or (document_ids and parent not in document_ids):
            raise Unavailable("Qdrant mapping changed")
        if not np.isfinite(point.score) or abs(point.score - float(index.dense.vectors[row] @ vector[0])) > TOL:
            raise Unavailable("Qdrant vector score mismatch")
        hits.append((key, point.score))
    return sorted(hits, key=lambda item: (-item[1], item[0]))


def fidelity(reference, hits, k, *, exact=False):
    """Reference contains all eligible rows in exact order, including ties beyond k."""
    n = min(k, len(reference))
    if not n:
        if hits:
            raise ValueError("nonempty results for empty selection")
        return None
    cutoff = reference[n - 1][1]
    top = {key for key, _ in reference[:n]}
    required = {key for key, score in reference[:n] if score > cutoff + TOL}
    boundary = {key for key, score in reference if abs(score - cutoff) <= TOL}
    ids = {key for key, _ in hits}
    if len(ids) != len(hits) or len(hits) > n:
        raise ValueError("invalid result set")
    adjusted = len(required & ids) + min(n - len(required), len(boundary & ids))
    if exact:
        expected = dict(reference)
        for (key, score), (_, rank_score) in zip(hits, reference):
            if (not isfinite(score) or key not in expected or abs(score - expected[key]) > TOL
                    or abs(score - rank_score) > TOL):
                raise ValueError("exact parity failure")
        if adjusted != n:
            raise ValueError("exact parity failure")
    return {"overlap": len(top & ids) / n, "adjusted": adjusted / n, "ambiguous": len(boundary) > n - len(required)}


def verify_points(service, name, index):
    offset = None
    count = 0
    while True:
        points, offset = service.scroll(name, offset=offset, limit=128, with_payload=True, with_vectors=True)
        for point in points:
            if point.id != count or point.payload != payload(index.manifest, index.dense.ids[count],
                                                             index.dense.parents[count]):
                raise ValueError(f"point mapping mismatch at row {count}")
            if not np.allclose(point.vector, index.dense.vectors[count], rtol=0, atol=TOL):
                raise ValueError(f"point vector mismatch at row {count}")
            count += 1
        if offset is None:
            break
    if count != len(index.dense.ids):
        raise ValueError("incomplete point set")
    for docs in (None, list(dict.fromkeys(index.dense.parents))[:25]):
        allowed = None if docs is None else [key for key, parent in zip(index.dense.ids, index.dense.parents)
                                             if parent in docs]
        for i in (0, count // 2, count - 1):
            vector = index.dense.vectors[i:i+1]
            reference = index.dense.nearest(vector, count, allowed)
            fidelity(reference, query(service, name, index, vector, 10, docs), 10, exact=True)


def build(index, *, rebuild=False):
    from qdrant_client import models

    if index.dense is None:
        raise ValueError("expected a verified dense bundle")
    start = monotonic()
    meta = index.manifest
    name = collection(meta)
    STATE.mkdir(parents=True, exist_ok=True)
    ready = STATE / f"{name}.json"
    with (STATE / f"{name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        service = client()
        if ready.exists() and not rebuild:
            previous = check_publication(service, name, meta)
            verify_points(service, name, index)
            if check_publication(service, name, meta) != previous:
                raise Unavailable("collection changed during verification")
            return previous

        if service.info().version != CONFIG["server"]:
            raise Unavailable("wrong server version")
        if rebuild and ready.exists():
            ready.replace(ready.with_suffix(".unpublished"))
        # The generation stays private until every point and both exact probes pass.
        generation = uuid4().hex
        identity = {"generation": generation, "bundle_id": meta["bundle_id"]}
        disabled = models.OptimizersConfigDiff(indexing_threshold=0, default_segment_number=1)
        if not service.collection_exists(name):
            service.create_collection(name, vectors_config=models.VectorParams(size=WIDTH, distance="Cosine"),
                                      hnsw_config=models.HnswConfigDiff(**HNSW), optimizers_config=disabled,
                                      shard_number=1, metadata=identity)
        else:
            existing = service.get_collection(name).config.metadata or {}
            if existing.get("bundle_id") != meta["bundle_id"]:
                raise ValueError("refusing to overwrite an unrelated collection")
            service.update_collection(name, optimizers_config=disabled, metadata=identity)
        if service.create_payload_index(name, "document_id", field_schema="keyword", wait=True).status != "completed":
            raise ValueError("Qdrant did not acknowledge payload index")
        for start_row in range(0, len(index.dense.ids), 128):
            stop = min(start_row + 128, len(index.dense.ids))
            points = [models.PointStruct(id=i, vector=index.dense.vectors[i].tolist(),
                                         payload=payload(meta, index.dense.ids[i], index.dense.parents[i]))
                      for i in range(start_row, stop)]
            if service.upsert(name, points=points, wait=True).status != "completed":
                raise ValueError("Qdrant did not acknowledge batch")
        service.update_collection(name, optimizers_config=models.OptimizersConfigDiff(**OPTIMIZER))
        deadline = monotonic() + 120
        while True:
            info = service.get_collection(name)
            small = len(index.dense.ids) * WIDTH * 4 < OPTIMIZER["indexing_threshold"] * 1024
            if info.status == "green" and (small or info.indexed_vectors_count == len(index.dense.ids)):
                break
            if monotonic() > deadline:
                raise TimeoutError(f"optimizer not ready: {info.status}, indexed={info.indexed_vectors_count}")
            sleep(.25)
        stats = check_collection(service, name, meta, generation)
        verify_points(service, name, index)
        if check_collection(service, name, meta, generation) != stats:
            raise Unavailable("collection changed during verification")
        report = {**identity, "collection": name, "status": "ready", "config": CONFIG, "stats": stats,
                  "build_seconds": monotonic() - start}
        staged = ready.with_suffix(".tmp")
        staged.write_text(json.dumps(report, indent=2) + "\n")
        staged.replace(ready)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(required=True).add_parser("build")
    command.add_argument("--bundle", type=Path, required=True)
    command.add_argument("--rebuild", action="store_true", help="withdraw readiness and replay the verified matrix")
    args = parser.parse_args()
    with open_lexical(args.bundle) as index:
        print(json.dumps(build(index, rebuild=args.rebuild), indent=2))


if __name__ == "__main__":
    main()
