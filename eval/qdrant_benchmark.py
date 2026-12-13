"""Compare a verified local Qdrant projection against its exact NumPy source."""

from time import perf_counter

START = perf_counter()

import argparse
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from statistics import mean

from fastapi.testclient import TestClient

from backend import dense, qdrant_index as db
from backend.lexical_index import digest, open_lexical
from backend.search import create_app
from eval.ir import Config, latency, validate_inputs, write_json


def measure(ids, variants, request, check, collection):
    samples = {key: [] for key in variants}
    for n, order in enumerate([ids[:10], ids, ids, ids]):
        if n == 1:
            initial_op, before = db.telemetry(collection)
        for i, qid in enumerate(order):
            offset = (i + n) % len(variants)
            for key in variants[offset:] + variants[:offset]:
                start = perf_counter()
                result = request(key, qid)
                elapsed = (perf_counter() - start) * 1000
                details = check(key, qid, result)
                if n:
                    samples[key].append({"pass": n, "qid": qid, "ms": elapsed, **details})
    final_op, after = db.telemetry(collection)
    if initial_op != final_op:
        raise ValueError("collection changed during measurement")
    counters = {k: v - before.get(k, 0) for k, v in after.items() if v != before.get(k, 0)}
    summary = {}
    for key, rows in samples.items():
        summary[key] = {
            **latency(rows),
            "passes": [latency([r for r in rows if r["pass"] == n]) for n in (1, 2, 3)],
            "stages": {stage: latency(rows, stage) for stage in ("encoding", "dense", "fetch", "packing")
                       if stage in rows[0]},
        }
        if "overlap" in rows[0]:
            summary[key].update(underfilled=sum(r["underfilled"] for r in rows),
                                overlap=mean(r["overlap"] for r in rows),
                                adjusted=mean(r["adjusted"] for r in rows),
                                ambiguous_queries=len({r["qid"] for r in rows if r["ambiguous"]}))
    return {"counter_deltas": counters, "variants": summary}, samples


def compare(index, config, experiment, out):
    queries, _, _ = validate_inputs(config, index.manifest)
    ids, k = config.query_ids, config.k
    if config.split != "train" or len(set(ids)) < 100:
        raise ValueError("expected at least 100 distinct training queries")
    vectors = {}
    for qid in ids:
        vectors[qid] = dense.encode([queries[qid]], query=True)[0]
        if len(vectors) == 1:
            cold = (perf_counter() - START) * 1000

    rows = index.dense
    docs = list(dict.fromkeys(rows.parents))[:experiment["first_documents"]]
    selected = [key for key, doc in zip(rows.ids, rows.parents, strict=True) if doc in docs]
    filters = {"all": (None, None), "filtered": (docs, selected)}
    modes = {"numpy": None, "exact": None, **{f"ef{ef}": ef for ef in experiment["search_ef"]}}
    summary = {"experiment": experiment, "workload_sha256": digest(config.model_dump(mode="json")),
               "k": k, "queries": len(ids), "seed": config.seed, "atol": db.TOL,
               "startup_through_first_encode_ms": cold, "platform": platform.platform(),
               "python": platform.python_version(), "versions": {p: version(p) for p in
               ("numpy", "torch", "sentence-transformers", "qdrant-client")},
               "threads": {key: os.environ.get(key) for key in
                           ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}}

    with db.published(index.manifest) as (service, name):
        summary["publication"] = json.loads((db.STATE / f"{name}.json").read_bytes())
        # Validate every filter before issuing any approximate queries.
        references = {}
        for label, (documents, allowed) in filters.items():
            for qid, vector in vectors.items():
                ref = rows.nearest(vector, len(rows.ids), allowed)
                exact = db.query(service, name, index, vector, k, documents)
                db.fidelity(ref, exact, k, exact=True)
                references[label, qid] = ref

        for label, (documents, allowed) in filters.items():
            def request(key, qid):
                if key == "numpy":
                    return rows.nearest(vectors[qid], k, allowed)
                return db.query(service, name, index, vectors[qid], k, documents, ef=modes[key])

            def check(key, qid, hits):
                ref = references[label, qid]
                return {"underfilled": len(hits) < min(k, len(ref)),
                        **db.fidelity(ref, hits, k, exact=modes[key] is None)}

            report, samples = measure(ids, list(modes), request, check, name)
            report["eligible"] = len(rows.ids) if allowed is None else len(allowed)
            summary[label] = report
            write_json(out / f"{label}.json", samples)

    with TestClient(create_app({"scifact": Path(config.bundle)})) as api:
        def live(key, qid):
            return api.post("/search", json={"bundle_id": "scifact", "mode": "dense", "k": k,
                                             "dense_backend": key, "query": queries[qid]})

        def trace(key, qid, response):
            response.raise_for_status()
            data = response.json()
            if data["config"]["dense_backend"] != key or len(data["results"]) != k:
                raise ValueError("unexpected live result")
            return {**data["timings_ms"], "packing": data["packing_ms"]}

        summary["live"], samples = measure(ids, list(db.BACKENDS), live, trace, name)
        write_json(out / "live.json", samples)
    write_json(out / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiments/qdrant.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    experiment = json.loads(args.config.read_bytes())
    config = Config.model_validate_json(Path(experiment["workload"]).read_bytes())
    args.out.mkdir(parents=True)
    with open_lexical(Path(config.bundle)) as index:
        compare(index, config, experiment, args.out)


if __name__ == "__main__":
    main()
