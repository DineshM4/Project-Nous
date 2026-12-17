"""Compare a verified local Qdrant projection against its exact NumPy source."""

from time import perf_counter

START = perf_counter()

import argparse
import json
import os
import platform
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from statistics import mean
from urllib.request import ProxyHandler, build_opener

from fastapi.testclient import TestClient
from httpx import TimeoutException

from backend import dense, qdrant_index as db
from backend.app import create_app
from backend.indexing import open_index
from eval.ir import Config, latency, run_identity, validate_inputs, write_json
from ingestion.contracts import checksum, digest


def telemetry(name):
    """Read the pinned single-shard server's local write and per-segment search counters."""
    with build_opener(ProxyHandler({})).open(db.URL + "/telemetry?details_level=4", timeout=3) as response:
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


def fidelity(reference, hits, k, *, exact=False):
    """Compare against the exact top k, including any additional ties at the cutoff."""
    n = min(k, len(reference))
    if not n:
        if hits:
            raise ValueError("nonempty results for empty selection")
        return None
    cutoff = reference[n - 1][1]
    top = {key for key, _ in reference[:n]}
    required = {key for key, score in reference[:n] if score > cutoff + db.TOL}
    boundary = {key for key, score in reference if abs(score - cutoff) <= db.TOL}
    ids = {key for key, _ in hits}
    if len(ids) != len(hits) or len(hits) > n:
        raise ValueError("invalid result set")
    adjusted = len(required & ids) + min(n - len(required), len(boundary & ids))
    if exact:
        expected = dict(reference)
        for (key, score), (_, rank_score) in zip(hits, reference):
            if (not isfinite(score) or key not in expected or abs(score - expected[key]) > db.TOL
                    or abs(score - rank_score) > db.TOL):
                raise ValueError("exact parity failure")
        if adjusted != n:
            raise ValueError("exact parity failure")
    return {"overlap": len(top & ids) / n, "adjusted": adjusted / n, "ambiguous": len(boundary) > n - len(required)}


def checked_sample(reference, hits, k, *, exact):
    return {"underfilled": len(hits) < min(k, len(reference)), "hits": hits,
            **fidelity(reference, hits, k, exact=exact)}


def timed_sample(key, qid, request, check):
    try:
        start = perf_counter()
        result = request(key, qid)
        elapsed = (perf_counter() - start) * 1000
    except (db.Unavailable, TimeoutError, TimeoutException) as exc:
        # Qdrant wraps transport failures. Invalid hits have no transport cause and must abort.
        if isinstance(exc, db.Unavailable) and exc.__cause__ is None:
            raise
        cause = exc.__cause__ or exc
        timeout = isinstance(getattr(cause, "source", cause), (TimeoutError, TimeoutException))
        return {"error": type(cause).__name__, "timeout": timeout}
    if getattr(result, "status_code", None) in (503, 504):
        return {"error": result.status_code, "timeout": result.status_code == 504}
    details = check(key, qid, result)
    if "retrieval" in details:
        stages = [details[k] for k in ("encoding", "dense", "fetch")]
        retrieval, packing = details["retrieval"], details["packing"]
        if (not all(isfinite(t) and t >= 0 for t in (*stages, retrieval, packing))
                or sum(stages) > retrieval or retrieval + packing > elapsed):
            raise ValueError("inconsistent request timings")
    return {**details, "ms": elapsed}


def measure(ids, variants, request, check, collection):
    samples = {key: [] for key in variants}
    first, changed = {}, {key: set() for key in variants}
    for n, order in enumerate([ids[:10], ids, ids, ids]):
        if n == 1:
            initial_op, before = telemetry(collection)
        for i, qid in enumerate(order):
            offset = (i + n) % len(variants)
            for key in variants[offset:] + variants[:offset]:
                details = timed_sample(key, qid, request, check)
                if not n:
                    if "error" in details:
                        raise ValueError(f"warmup failed for {key}: {details['error']}")
                    continue
                if "hits" in details and first.setdefault((key, qid), details["hits"]) != details["hits"]:
                    if key in ("numpy", "exact", "qdrant-exact"):
                        raise ValueError("exact ranking changed between passes")
                    changed[key].add(qid)
                samples[key].append({"pass": n, "qid": qid, **details})
    final_op, after = telemetry(collection)
    if initial_op != final_op:
        raise ValueError("collection changed during measurement")
    counters = {k: v - before.get(k, 0) for k, v in after.items() if v != before.get(k, 0)}
    if any(after.get(k, 0) < v for k, v in before.items()):
        raise ValueError("search counters reset during measurement")
    summary = {}
    for key, attempts in samples.items():
        rows = [r for r in attempts if "error" not in r]
        failed = len(attempts) - len(rows)
        summary[key] = {
            **latency(rows),
            "failed": failed, "failure_rate": failed / len(attempts),
            "timeouts": sum(r.get("timeout", False) for r in attempts),
            "changed_queries": len(changed[key]),
            "passes": [latency([r for r in rows if r["pass"] == n]) for n in (1, 2, 3)],
            "stages": {stage: latency(rows, stage) for stage in ("encoding", "dense", "fetch", "retrieval", "packing")
                       if rows and stage in rows[0]},
        }
        if rows:
            summary[key].update(underfilled=sum(r["underfilled"] for r in rows),
                                overlap=mean(r["overlap"] for r in rows),
                                adjusted=mean(r["adjusted"] for r in rows),
                                ambiguous_queries=len({r["qid"] for r in rows if r["ambiguous"]}))
    if not counters and not any(v["failed"] for v in summary.values()):
        raise ValueError("no search path telemetry")
    return {"counter_deltas": counters, "variants": summary}, samples


def compare(index, config, experiment, out):
    width = experiment["first_documents"]
    breadths = experiment["search_ef"]
    if index.dense is None or type(width) is not int or not 1 <= width <= 100:
        raise ValueError("expected a dense bundle and a filter of 1 to 100 documents")
    if (not isinstance(breadths, list) or len(breadths) != 2
            or any(type(ef) is not int or ef < 1 for ef in breadths) or breadths[0] == breadths[1]):
        raise ValueError("expected two distinct positive search ef values")
    queries, _, _ = validate_inputs(config, index.manifest)
    ids, k = config.query_ids, config.k
    if config.split != "train" or len(set(ids)) < 100:
        raise ValueError("expected at least 100 distinct training queries")
    vectors = {}
    for qid in ids:
        vectors[qid] = dense.encode([queries[qid]], query=True, contract=index.manifest["dense"]["encoder"])[0]
        if len(vectors) == 1:
            cold = (perf_counter() - START) * 1000

    rows = index.dense
    docs = list(dict.fromkeys(rows.document_ids))[:width]
    selected = [key for key, doc in zip(rows.ids, rows.document_ids, strict=True) if doc in docs]
    filters = {"all": (None, None), "filtered": (docs, selected)}
    modes = {"numpy": None, "exact": None, **{f"ef{ef}": ef for ef in breadths}}
    workload = config.model_dump(mode="json")
    summary = {**run_identity("eval/qdrant_benchmark.py", "backend/qdrant_index.py", "backend/app.py", "backend/search.py",
                              "backend/context.py", "backend/evidence.py", "backend/collections.py", "backend/chunking.py",
                              "ingestion/ingest_papers.py", "ingestion/normalize.py"),
               "experiment": experiment, "workload": workload, "workload_sha256": digest(workload),
               "mode": "dense", "live_ef": db.SEARCH_EF, "warmups_per_variant": 10,
               "chunks_sha256": index.manifest["chunks_sha256"], "cpu_count": os.cpu_count(),
               "source": index.manifest["source"], "encoder": index.manifest["dense"]["encoder"], "document_ids": docs,
               "k": k, "queries": len(ids), "seed": config.seed, "atol": db.TOL,
               "startup_through_first_encode_ms": cold, "platform": platform.platform(),
               "python": platform.python_version(), "versions": {p: version(p) for p in
               ("numpy", "torch", "sentence-transformers", "qdrant-client")},
               "threads": {key: os.environ.get(key) for key in
                           ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}}

    start = perf_counter()
    summary["projection"] = db.verify(index)
    summary["projection_verification_ms"] = (perf_counter() - start) * 1000
    name = index.qdrant_collection
    initial_op, _ = telemetry(name)

    # Validate every filter before issuing any approximate queries.
    references = {}
    for label, (documents, allowed) in filters.items():
        for qid, vector in vectors.items():
            ref = rows.nearest(vector, len(rows.ids), allowed)
            exact = db.query(index, vector, k, documents)
            fidelity(ref, exact, k, exact=True)
            # Retain the exact top k and every possible boundary tie.
            cutoff = ref[min(k, len(ref)) - 1][1]
            references[label, qid] = [hit for hit in ref if hit[1] >= cutoff - db.TOL]

    for label, (documents, allowed) in filters.items():
        def request(key, qid):
            if key == "numpy":
                return rows.nearest(vectors[qid], k, allowed)
            return db.query(index, vectors[qid], k, documents, ef=modes[key])

        def check(key, qid, hits):
            return checked_sample(references[label, qid], hits, k, exact=modes[key] is None)

        report, samples = measure(ids, list(modes), request, check, name)
        report["eligible"] = len(rows.ids) if allowed is None else len(allowed)
        summary[label] = report
        write_json(out / f"{label}.json", samples)

    start = perf_counter()
    with TestClient(create_app({"scifact": Path(config.bundle)})) as api:
        summary["api_startup_ms"] = (perf_counter() - start) * 1000

        def live(key, qid):
            return api.post("/search", json={"bundle_alias": "scifact", "mode": "dense", "k": k,
                                             "dense_backend": key, "query": queries[qid]})

        def trace(key, qid, response):
            response.raise_for_status()
            data = response.json()
            service = None if key == "numpy" else {
                "collection": name, "exact": key == "qdrant-exact", "ef": db.SEARCH_EF if key == "qdrant" else None}
            if (data["bundle_id"] != index.manifest["bundle_id"] or data["config"]["bundle_alias"] != "scifact"
                    or data["config"]["dense_backend"] != key or data["qdrant"] != service
                    or data["config"]["mode"] != "dense" or data["config"]["document_ids"] is not None
                    or data["context"]["status"] != "packed"
                    or len(data["results"]) != k or data["config"]["query"] != queries[qid]):
                raise ValueError("unexpected live result")
            hits = [(h["passage_id"], h["score"]) for h in data["results"]]
            branch = [{"rank": i, "passage_id": pid, "score": score, "contribution": None}
                      for i, (pid, score) in enumerate(hits, 1)]
            if data["branches"] != {"dense": branch} or any(h["rank"] != i for i, h in enumerate(data["results"], 1)):
                raise ValueError("dense branch and hydrated ranks differ")
            return {**checked_sample(references["all", qid], hits, k, exact=key != "qdrant"),
                    **data["timings_ms"], "retrieval": data["retrieval_ms"], "packing": data["packing_ms"]}

        summary["live"], samples = measure(ids, list(db.BACKENDS), live, trace, name)
        write_json(out / "live.json", samples)

    if telemetry(name)[0] != initial_op or db.verify(index) != summary["projection"]:
        raise ValueError("collection changed during experiment")
    summary["artifact_sha256"] = {path.name: checksum(path) for path in sorted(out.iterdir())}
    failed = any(v["failed"] for label in (*filters, "live") for v in summary[label]["variants"].values())
    return {**summary, "status": "failed" if failed else "complete"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiments/qdrant.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    try:
        experiment = json.loads(args.config.read_bytes())
        config = Config.model_validate_json(Path(experiment["workload"]).read_bytes())
        with open_index(Path(config.bundle)) as index:
            summary = compare(index, config, experiment, args.out)
        write_json(args.out / "summary.json", summary)
        if summary["status"] == "failed":
            raise SystemExit("Measurement failures recorded in summary.json")
    except (Exception, KeyboardInterrupt) as exc:
        write_json(args.out / "summary.json", {"status": "failed", "error": type(exc).__name__, "message": str(exc)})
        raise


if __name__ == "__main__":
    main()
