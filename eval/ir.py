"""Measure verified SciFact indexes using the frozen workloads and document judgments."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sqlite3
from importlib.metadata import version
from pathlib import Path
from statistics import fmean, median
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend import dense, reranker
from backend.indexing import open_index
from backend.retrieval import MODES, search
from ingestion import scifact
from ingestion.contracts import ROOT, checksum, digest


def run_identity(*extra_files):
    files = ("eval/ir.py", "ingestion/scifact.py", "ingestion/contracts.py", "backend/indexing.py", "backend/dense.py",
             "backend/retrieval.py", "backend/snapshot.py", "backend/token_windows.py",
             "backend/encoder_files.json", "backend/reranker.py", "backend/qdrant_index.py",
             "backend/chunking.py", "backend/context.py", "backend/evidence.py", "ingestion/elements.py",
             "ingestion/normalize.py", "ingestion/docling_parser.py", *extra_files)
    return {"code_sha256": digest({n: checksum(ROOT / n) for n in files}), "lock_sha256": checksum(ROOT / "uv.lock")}


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    version: Literal[1]
    mode: Literal["lexical", "dense", "hybrid"]
    split: Literal["train", "test"]
    component_depth: int | None = Field(default=None, ge=10, le=100)
    rrf_constant: int | None = Field(default=None, ge=1, le=1000)
    k: Literal[10]
    seed: int
    input: str = Field(min_length=1)
    bundle: str = Field(min_length=1)
    query_ids: list[str] = Field(min_length=1)


def select_train(queries, labels, seed):
    """Keep the lowest train ID per text and exclude all exact test repeats."""
    seen = {queries[q] for q in labels["test"]}
    eligible = []
    for q in sorted(labels["train"], key=int):
        if labels["train"][q] and queries[q] not in seen:
            eligible.append(q)
            seen.add(queries[q])
    return sorted(eligible, key=lambda q: hashlib.sha256(f"{seed}:{q}".encode()).digest())


def validate_inputs(config, manifest):
    files = scifact.read_inputs(ROOT / config.input)
    docs, passages = scifact.corpus_records(files["corpus.jsonl"])
    queries, labels, counts = scifact.judgments(files, docs)
    source = manifest["source"]
    # A self-consistent bundle from a different release must not inherit these labels.
    passages.sort(key=lambda h: h["passage_id"])
    if (not scifact.matches_release(source) or source.get("splits") != counts
            or manifest["records_sha256"] != digest([docs, passages])):
        raise ValueError("index and pinned SciFact records or judgments differ")
    eligible = select_train(queries, labels, config.seed)
    if config.split == "test":
        test_ids = sorted((q for q in labels["test"] if labels["test"][q]), key=int)
        if config.query_ids != test_ids:
            raise ValueError("test run requires every positive test ID in numeric order")
        return queries, labels["test"], len(eligible)
    if config.query_ids != eligible[:len(config.query_ids)]:
        raise ValueError("query IDs do not match the seeded train selection")
    return queries, labels["train"], len(eligible)


def rank_documents(hits, k):
    """Keep the first (best) passage per parent before the document cutoff."""
    ranked = {}
    for hit in hits:
        key = hit["document_id"]
        if key not in ranked:
            ranked[key] = {"document_id": key, "passage_id": hit["passage_id"],
                           "rank": len(ranked) + 1, "score": hit["score"]}
            if len(ranked) == k:
                break
    return list(ranked.values())


METRICS = ("recall@10", "ndcg@10", "rr@10")


def score_queries(rankings, labels, *, k=10):
    """Score all selected positives together, including empty and failed runs."""
    import ir_measures as ir

    measures = {ir.R@k: f"recall@{k}", ir.nDCG@k: f"ndcg@{k}", ir.RR@k: f"rr@{k}"}
    qrels, run, scores = {}, {}, {}
    for qid, docs in rankings.items():
        if not labels[qid]:
            raise ValueError("zero-positive queries must be reported separately")
        qrels[qid] = dict.fromkeys(sorted(labels[qid]), 1)
        unique = list(dict.fromkeys(docs))[:k]
        run[qid] = {doc: k - i for i, doc in enumerate(unique)}
        scores[qid] = dict(relevant=len(labels[qid]), retrieved=len(unique), hits=len(set(unique) & labels[qid]))
    for item in ir.iter_calc(list(measures), qrels, run):
        scores[item.query_id][measures[item.measure]] = item.value
    if any(not all(name in row for name in measures.values()) for row in scores.values()):
        raise ValueError("missing per-query measures")
    return scores


def score(ranked, relevant):
    return score_queries({"q": ranked}, {"q": relevant})["q"]


def passage_pool(manifest, config):
    if manifest is None or manifest["passage_count"] == manifest["document_count"]:
        return config.k
    return min(20, config.component_depth or 20)


def measure(index, queries, labels, config, modes):
    """Interleave variants per query, rotating first position across the three passes."""
    ids = config.query_ids
    # Freeze a deeper candidate pool before collapsing multiple windows of one record.
    paired = "reranked" in modes
    depth = 20 if paired else passage_pool(index.manifest if index else None, config)
    pools = {}
    rankings, errors, traces = {}, {}, {}
    samples = {mode: [] for mode in modes}
    warmup_errors = {mode: [] for mode in modes}
    # Pass zero warms each mode. Its errors invalidate the run, but its times never enter p50/p95.
    for pass_number, order in enumerate([ids[:10], ids, ids, ids]):
        offset = (pass_number - 1) % len(modes)
        mode_order = modes[offset:] + modes[:offset]
        for qid in order:
            for mode in mode_order:
                key = mode, qid
                method = "hybrid" if mode == "reranked" else mode
                try:
                    start = perf_counter()
                    result = search(index, queries[qid], top_k=depth, mode=method, rerank=mode == "reranked",
                                    component_depth=config.component_depth if method == "hybrid" else None,
                                    rrf_constant=config.rrf_constant if method == "hybrid" else None)
                    elapsed = (perf_counter() - start) * 1000
                    if pass_number == 0:
                        continue
                    docs = rank_documents(result["results"], config.k)
                    if rankings.setdefault(key, docs) != docs:
                        raise ValueError("ranking changed between passes")
                    if mode != "lexical":
                        trace = {"branches": result["branches"], "query_truncated": result["query_truncated"]}
                        if paired:
                            pool = [(h["passage_id"], h["score"]) for h in result["results"]]
                            if mode == "reranked":
                                moves = result["reranker"]["movements"]
                                trace["movements"] = moves
                                pool = [(m["passage_id"], m["retrieval_score"])
                                        for m in sorted(moves, key=lambda m: m["before_rank"])]
                            if pools.setdefault(qid, (pool, result["branches"])) != (pool, result["branches"]):
                                raise ValueError("rerank comparison requires identical candidates and branches")
                            trace["pool"] = pool
                        if traces.setdefault(key, trace) != trace:
                            raise ValueError("branch results changed between passes")
                    samples[mode].append({"pass": pass_number, "qid": qid, "ms": elapsed, **result["timings_ms"]})
                except Exception as exc:
                    failure = {"error": type(exc).__name__, "message": str(exc)}
                    if pass_number == 0:
                        warmup_errors[mode].append({"qid": qid, **failure})
                    else:
                        errors.setdefault(key, []).append({"pass": pass_number, **failure})

    for mode in modes:
        rows = []
        for qid in ids:
            key = mode, qid
            # A failure on any measured pass earns zero, even if another pass succeeded.
            failures = errors.get(key, [])
            docs = [] if failures else rankings[key]
            trace = {} if failures else traces.get(key, {})
            relevant = labels[qid]
            rows.append({"qid": qid, "ranking": docs, "relevant_ids": sorted(relevant),
                         "errors": failures, **trace})
        values = score_queries({r["qid"]: [d["document_id"] for d in r["ranking"]] for r in rows}, labels)
        for row in rows:
            row["metrics"] = values[row["qid"]]
        yield mode, rows, samples[mode], warmup_errors[mode]


def aggregate(rows, k):
    return {
        "queries": len(rows),
        "positive_pairs": sum(r["metrics"]["relevant"] for r in rows),
        "failed": sum(bool(r["errors"]) for r in rows),
        "empty": sum(not r["ranking"] and not r["errors"] for r in rows),
        "underfilled": sum(len(r["ranking"]) < k for r in rows),
        **{name: fmean(r["metrics"][name] for r in rows) for name in METRICS},
    }


def latency(samples, field="ms"):
    times = sorted(s[field] for s in samples if field in s)
    if not times:
        return {"count": 0}
    return {"count": len(times), "p50_ms": median(times), "p95_ms": times[math.ceil(.95 * len(times)) - 1]}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def export(out, rows, samples, queries, summary):
    tag = {"lexical": "lex", "dense": "dense", "hybrid": "rrf"}[summary["config"]["mode"]]
    if summary["config"].get("rerank"):
        tag = "rrf-reranked"
    with (out / "metrics.tsv").open("w", newline="", encoding="utf-8") as table, \
            (out / "run.trec").open("w", encoding="utf-8") as trec, \
            (out / "queries.jsonl").open("w", encoding="utf-8") as details:
        writer = csv.writer(table, delimiter="\t", lineterminator="\n")
        fields = ("relevant", "retrieved", "hits", *METRICS)
        writer.writerow(["qid", *fields, "failed"])
        for row in rows:
            q = row["qid"]
            writer.writerow([q, *(row["metrics"][name] for name in fields), int(bool(row["errors"]))])
            details.write(json.dumps({"query": queries[q], **row}, ensure_ascii=False, allow_nan=False) + "\n")
            for doc in row["ranking"]:
                # TREC readers sort by score. Preserve the engine's tie break with a rank score.
                rank = doc["rank"]
                trec.write(f"{q} Q0 {doc['document_id']} {rank} {11 - rank} nous-{tag}\n")
    write_json(out / "latency.json", samples)
    summary["artifact_sha256"] = {f.name: checksum(f) for f in sorted(out.iterdir())}
    write_json(out / "manifest.json", summary)


def run(config_path, out, *, compare=False, compare_rerank=False):
    config = Config.model_validate_json(config_path.read_bytes())
    if config.mode == "hybrid":
        if config.component_depth is None or config.rrf_constant is None:
            raise ValueError("freeze component_depth and rrf_constant before running hybrid")
    elif compare or config.component_depth is not None or config.rrf_constant is not None:
        raise ValueError("comparison and fusion parameters require a hybrid config")
    if compare_rerank and (compare or config.mode != "hybrid" or config.component_depth < 20):
        raise ValueError("rerank comparison requires a hybrid config with depth of at least 20")
    try:
        scorer = {name: version(name) for name in ("ir-measures", "pytrec-eval-terrier")}
    except ImportError as exc:
        raise ValueError("install the evaluation dependency group to score runs") from exc
    modes = ("hybrid", "reranked") if compare_rerank else MODES if compare else (config.mode,)
    compare = len(modes) > 1
    out.mkdir(parents=True, exist_ok=False)
    reports = {}
    try:
        start = perf_counter()
        with open_index(ROOT / config.bundle) as index:
            if config.mode != "lexical" and index.dense is None:
                raise ValueError("dense and hybrid runs require a verified dense bundle")
            if config.mode != "lexical" and not dense.available(index.manifest["dense"]["encoder"]):
                raise ValueError("dense runs require the local-model group and pinned encoder snapshot")
            manifest = index.manifest
            queries, labels, eligible = validate_inputs(config, manifest)
            setup_ms = (perf_counter() - start) * 1000
            shared = {
                **run_identity(), "bundle_id": manifest["bundle_id"], "report_version": 2, "scorer": scorer,
                "workload": "development" if config.split == "train" else "inspected-test",
                "passages": manifest["passage_count"], "chunks_sha256": manifest["chunks_sha256"],
                "labels_sha256": digest({q: sorted(labels[q]) for q in config.query_ids}),
                "platform": platform.platform(), "cpu_count": os.cpu_count(),
                "threads": {k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                      "VECLIB_MAXIMUM_THREADS")},
                "python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
                "source": manifest["source"], "documents": manifest["document_count"],
                "passage_pool": passage_pool(manifest, config),
                "eligible_train": eligible, "zero_positive_ids": sorted(q for q, docs in labels.items() if not docs),
                "setup_ms": setup_ms, "interleaved_modes": list(modes),
            }
            if compare_rerank:
                start = perf_counter()
                reranker.load()
                shared.update(passage_pool=20, reranker_load_ms=(perf_counter() - start) * 1000)
            if index.dense is not None:
                shared["versions"] = {k: version(k) for k in ("numpy", "torch", "sentence-transformers")}
            for mode, rows, samples, warmup_errors in measure(index, queries, labels, config, modes):
                resolved = config.model_dump(exclude_none=True)
                if compare_rerank:
                    resolved["rerank"] = mode == "reranked"
                else:
                    resolved["mode"] = mode
                if resolved["mode"] != "hybrid":
                    resolved.pop("component_depth", None)
                    resolved.pop("rrf_constant", None)
                metrics = aggregate(rows, config.k)
                report = {
                    **shared, "status": "failed" if metrics["failed"] or warmup_errors else "complete",
                    "warmup_errors": warmup_errors,
                    "config": resolved, "config_sha256": digest(resolved),
                    "metrics": metrics, "warmups": min(10, len(rows)), "latency": latency(samples),
                    "passes": [latency([s for s in samples if s["pass"] == n]) for n in (1, 2, 3)],
                }
                if mode != "lexical":
                    report.update(dense=manifest["dense"], dense_backend="numpy", query_cache=False,
                                  truncated_queries=sum(r.get("query_truncated", False) for r in rows),
                                  encoding=latency(samples, "encoding"))
                if mode == "reranked":
                    report.update(reranker=reranker.SPEC, rerank=latency(samples, "rerank"))
                failures = [error for r in rows for error in r["errors"]]
                report.update(failure_rate=len(failures) / (3 * len(rows)),
                              timeouts=sum(e["error"] == "TimeoutError" for e in failures))
                dest = out / mode if compare else out
                if compare:
                    dest.mkdir()
                export(dest, rows, samples, queries, report)
                reports[mode] = report
        if not compare:
            return reports[config.mode]
        summary = {"status": "complete" if all(r["status"] == "complete" for r in reports.values()) else "failed",
                   "metrics": {mode: r["metrics"] for mode, r in reports.items()}}
        write_json(out / "manifest.json", summary)
        return summary
    except Exception as exc:
        write_json(out / "manifest.json", {"status": "failed", "error": str(exc)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True).add_parser("run")
    command.add_argument("--config", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    comparison = command.add_mutually_exclusive_group()
    comparison.add_argument("--compare", action="store_true", help="interleave all three modes on this hybrid config")
    comparison.add_argument("--compare-rerank", action="store_true", help="compare hybrid with and without reranking")
    args = parser.parse_args()
    try:
        result = run(args.config, args.out, compare=args.compare, compare_rerank=args.compare_rerank)
    except (ValueError, OSError, KeyError, sqlite3.Error, reranker.Unavailable) as exc:
        parser.exit(1, f"Experiment failed: {exc}\n")
    print(json.dumps(result["metrics"], indent=2))
    if result["status"] != "complete":
        parser.exit(1, "Search failed. Check manifest.json and queries.jsonl in the run directories.\n")


if __name__ == "__main__":
    main()
