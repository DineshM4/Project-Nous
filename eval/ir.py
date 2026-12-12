"""Reproduce the frozen lexical SciFact development run without generation."""

import argparse
import csv
import hashlib
import json
import math
import platform
import sqlite3
from pathlib import Path
from statistics import fmean, median
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.indexing import ROOT, checksum
from backend.lexical_index import digest, open_lexical
from backend.retrieval import search
from ingestion import scifact


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    version: Literal[1]
    mode: Literal["lexical"]
    split: Literal["train"]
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
    if (source.get("dataset_id") != scifact.DATASET or source.get("transform") != scifact.TRANSFORM
            or source.get("archive_sha256") != scifact.ARCHIVE_SHA256
            or source.get("input_sha256") != scifact.INPUT_SHA256 or source.get("splits") != counts
            or manifest["records_sha256"] != digest([docs, passages])):
        raise ValueError("index and pinned SciFact records or judgments differ")
    eligible = select_train(queries, labels, config.seed)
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


def score(ranked, relevant):
    """Binary gains, 1-based ranks. Each positive parent can contribute once."""
    if not relevant:
        raise ValueError("zero-positive queries must be reported separately")
    ids = list(dict.fromkeys(ranked))[:10]
    ranks = [i for i, key in enumerate(ids, 1) if key in relevant]
    dcg = sum(1 / math.log2(i + 1) for i in ranks)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(10, len(relevant)) + 1))
    return {"relevant": len(relevant), "retrieved": len(ids), "hits": len(ranks),
            "recall@10": len(ranks) / len(relevant), "ndcg@10": dcg / ideal}


def measure(index, queries, labels, ids, k):
    """Time serial retrieval, including canonical fetch, on one verified connection."""
    rankings, errors = {}, {}
    samples = []
    warmups = ids[:10]
    for n, order in enumerate([warmups, ids, ids, ids]):
        for q in order:
            try:
                start = perf_counter()
                hits = search(index, queries[q], top_k=k)["results"]
                elapsed = (perf_counter() - start) * 1000
                if n == 0:
                    continue
                docs = rank_documents(hits, k)
                if rankings.setdefault(q, docs) != docs:
                    raise ValueError("ranking changed between passes")
                samples.append({"pass": n, "qid": q, "ms": elapsed})
            except Exception as exc:
                # Record a zero for this query and fail the run after scoring all IDs.
                errors.setdefault(q, []).append({"pass": n, "error": type(exc).__name__, "message": str(exc)})

    rows = []
    for q in ids:
        docs = [] if q in errors else rankings[q]
        metrics = score([d["document_id"] for d in docs], labels[q])
        rows.append({"qid": q, "ranking": docs, "relevant_ids": sorted(labels[q]), "metrics": metrics,
                     "errors": errors.get(q, [])})
    return rows, samples


def aggregate(rows, k):
    return {
        "queries": len(rows),
        "positive_pairs": sum(r["metrics"]["relevant"] for r in rows),
        "failed": sum(bool(r["errors"]) for r in rows),
        "empty": sum(not r["ranking"] and not r["errors"] for r in rows),
        "underfilled": sum(len(r["ranking"]) < k for r in rows),
        **{name: fmean(r["metrics"][name] for r in rows) for name in ("recall@10", "ndcg@10")},
    }


def latency(samples):
    times = sorted(s["ms"] for s in samples)
    if not times:
        return {"count": 0}
    return {"count": len(times), "p50_ms": median(times), "p95_ms": times[math.ceil(.95 * len(times)) - 1]}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def export(out, rows, samples, queries, summary):
    with (out / "metrics.tsv").open("w", newline="", encoding="utf-8") as table, \
            (out / "run.trec").open("w", encoding="utf-8") as trec, \
            (out / "queries.jsonl").open("w", encoding="utf-8") as details:
        writer = csv.writer(table, delimiter="\t", lineterminator="\n")
        writer.writerow(["qid", *rows[0]["metrics"], "failed"])
        for row in rows:
            q = row["qid"]
            writer.writerow([q, *row["metrics"].values(), int(bool(row["errors"]))])
            details.write(json.dumps({"query": queries[q], **row}, ensure_ascii=False, allow_nan=False) + "\n")
            for doc in row["ranking"]:
                # TREC readers sort by score. Preserve the engine's tie break with a rank score.
                rank = doc["rank"]
                trec.write(f"{q} Q0 {doc['document_id']} {rank} {11 - rank} nous-lex\n")
    write_json(out / "latency.json", samples)
    summary["artifact_sha256"] = {f.name: checksum(f) for f in sorted(out.iterdir())}
    write_json(out / "manifest.json", summary)


def run(config_path, out):
    config = Config.model_validate_json(config_path.read_bytes())
    out.mkdir(parents=True, exist_ok=False)
    try:
        start = perf_counter()
        with open_lexical(ROOT / config.bundle) as index:
            queries, labels, eligible = validate_inputs(config, index.manifest)
            setup_ms = (perf_counter() - start) * 1000
            rows, samples = measure(index, queries, labels, config.query_ids, config.k)
            manifest = index.manifest
        metrics = aggregate(rows, config.k)
        resolved = config.model_dump()
        files = ["eval/ir.py", "ingestion/scifact.py", "backend/indexing.py",
                 "backend/lexical_index.py", "backend/retrieval.py"]
        summary = {
            "status": "failed" if metrics["failed"] else "complete",
            "config": resolved, "config_sha256": digest(resolved), "bundle_id": manifest["bundle_id"],
            "code_sha256": digest({name: checksum(ROOT / name) for name in files}),
            "lock_sha256": checksum(ROOT / "uv.lock"),
            "python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
            "source": manifest["source"], "documents": manifest["document_count"],
            "eligible_train": eligible, "zero_positive_train": sorted(q for q, docs in labels.items() if not docs),
            "metrics": metrics, "setup_ms": setup_ms, "warmups": min(10, len(rows)),
            "latency": latency(samples),
            "passes": [latency([s for s in samples if s["pass"] == n]) for n in (1, 2, 3)],
        }
        export(out, rows, samples, queries, summary)
        return summary
    except Exception as exc:
        write_json(out / "manifest.json", {"status": "failed", "error": str(exc)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True).add_parser("run")
    command.add_argument("--config", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run(args.config, args.out)
    except (ValueError, OSError, KeyError, sqlite3.Error) as exc:
        parser.exit(1, f"Experiment failed: {exc}\n")
    print(json.dumps(result["metrics"], indent=2))
    if result["status"] != "complete":
        parser.exit(1, "Query failures recorded in queries.jsonl\n")


if __name__ == "__main__":
    main()
