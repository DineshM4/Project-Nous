"""Independently replay exported SciFact rankings and optionally write a text-free Lab summary."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path

import ir_measures as ir

from ingestion import scifact
from ingestion.contracts import ROOT, checksum, digest


MEASURES = {ir.R@10: "recall@10", ir.nDCG@10: "ndcg@10", ir.RR@10: "rr@10"}


def check(qrels, run_path, expected, macro, *, historical=False):
    measures = {m: name for m, name in MEASURES.items() if not historical or name != "rr@10"}
    run = list(ir.read_trec_run(str(run_path)))
    if any(d.query_id not in expected for d in run):
        raise ValueError("unexpected query in TREC run")
    pending = {(qid, m) for qid in expected for m in measures}
    for item in ir.iter_calc(list(measures), qrels, run):
        key = item.query_id, item.measure
        if key not in pending or not isclose(item.value, float(expected[item.query_id][measures[item.measure]]),
                                             rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"per-query mismatch: {item}")
        pending.remove(key)
    if pending:
        raise ValueError("incomplete per-query scores")
    for measure, value in ir.calc_aggregate(list(measures), qrels, run).items():
        if not isclose(value, macro[measures[measure]], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"macro mismatch: {measure} {value}")
    print(f"{run_path}: {len(expected) * len(measures)} per-query and {len(measures)} macro values match "
          f"ir-measures {ir.__version__}")


def toy():
    root = ROOT / "tests/fixtures/ir"
    check(list(ir.read_trec_qrels(str(root / "qrels.txt"))), root / "run.trec", {
        "a": {"recall@10": 0.5, "ndcg@10": 0.38685280723454163, "rr@10": 0.5},
        "b": {"recall@10": 1, "ndcg@10": 1, "rr@10": 1},
        "c": {"recall@10": 0, "ndcg@10": 0, "rr@10": 0},
    }, {"recall@10": 0.5, "ndcg@10": 0.46228426907818054, "rr@10": 0.5})


def read_ranks(path, ids, documents):
    rankings = {q: [] for q in ids}
    for line in path.read_text(encoding="utf-8").splitlines():
        q, marker, doc, rank, score, _ = line.split()
        if q not in rankings or doc not in documents or marker != "Q0":
            raise ValueError("unknown query or document in run")
        position = len(rankings[q]) + 1
        if doc in rankings[q] or position > 10 or int(rank) != position or float(score) != 11 - position:
            raise ValueError("duplicate document or invalid rank-preserving score")
        rankings[q].append(doc)
    return rankings


def verify(root, archive):
    manifest = json.loads((root / "manifest.json").read_bytes())
    if manifest["status"] != "complete" or manifest.get("warmup_errors") or manifest["metrics"]["failed"]:
        raise ValueError("expected a complete run")
    historical = "report_version" not in manifest
    if historical != ("rr@10" not in manifest["metrics"]) or (not historical and manifest["report_version"] != 2):
        raise ValueError("unknown report version")
    config, metrics = manifest["config"], manifest["metrics"]
    ids, split = config["query_ids"], config["split"]
    frozen = "test" if split == "test" else "hybrid"
    workload = json.loads((ROOT / f"experiments/scifact-{frozen}.json").read_bytes())
    if (manifest["config_sha256"] != digest(config) or any(config[k] != workload[k]
            for k in ("seed", "k", "split", "query_ids")) or not scifact.matches_release(manifest["source"])):
        raise ValueError("configuration or pinned workload differs")
    for name in ("metrics.tsv", "run.trec", "latency.json", "queries.jsonl"):
        # Historical releases retained only the ranking, scores and sometimes latency.
        if historical and name in ("latency.json", "queries.jsonl") and not (root / name).exists():
            continue
        if checksum(root / name) != manifest["artifact_sha256"][name]:
            raise ValueError(f"artifact changed: {name}")
    files = scifact.read_inputs(archive)
    documents = {key for key, _ in scifact.records(files["corpus.jsonl"], "corpus.jsonl")}
    _, judgments, _ = scifact.judgments(files, documents)
    labels = {q: sorted(judgments[split][q]) for q in ids}
    if not historical and digest(labels) != manifest["labels_sha256"]:
        raise ValueError("selected qrels differ")
    if split == "test" and ids != sorted((q for q, docs in judgments[split].items() if docs), key=int):
        raise ValueError("incomplete test split")
    with (root / "metrics.tsv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    scores = {r["qid"]: r for r in rows}
    if (list(scores) != ids or len(scores) != len(rows) or len(scores) != metrics["queries"]
            or any(int(r["failed"]) for r in rows)):
        raise ValueError("query selection differs")
    ranking = read_ranks(root / "run.trec", ids, documents)
    trace = []
    for q, docs in ranking.items():
        hits = [i for i, doc in enumerate(docs, 1) if doc in labels[q]]
        row = scores[q]
        if (not labels[q] or int(row["relevant"]) != len(labels[q]) or int(row["retrieved"]) != len(docs)
                or int(row["hits"]) != len(hits)):
            raise ValueError("judgment or hit counts differ")
        trace.append(dict(qid=q, positive=labels[q], ranking=docs, hits=hits,
                          ndcg=float(row["ndcg@10"]), recall=float(row["recall@10"])))
    if (sum(map(len, labels.values())) != metrics["positive_pairs"]
            or sum(not docs for docs in ranking.values()) != metrics["empty"]
            or sum(len(docs) < 10 for docs in ranking.values()) != metrics["underfilled"]):
        raise ValueError("aggregate counts differ")
    if not historical:
        with (root / "queries.jsonl").open(encoding="utf-8") as details:
            for q, line in zip(ids, details, strict=True):
                entry = json.loads(line)
                if (entry["qid"] != q or entry["relevant_ids"] != labels[q] or entry["errors"]
                        or [hit["document_id"] for hit in entry["ranking"]] != ranking[q]
                        or any(float(scores[q][name]) != entry["metrics"][name] for name in MEASURES.values())):
                    raise ValueError("saved query trace differs from exported ranking or labels")
    qrels = [ir.Qrel(q, d, 1) for q in ids for d in labels[q]]
    check(qrels, root / "run.trec", scores, metrics, historical=historical)
    return dict(version=1, dataset="beir-scifact", split=split, historical=historical,
                bundle_id=manifest["bundle_id"], manifest_sha256=checksum(root / "manifest.json"),
                mode=config["mode"], rerank=config.get("rerank", False),
                encoder=manifest.get("dense", {}).get("encoder", {}).get("model"),
                pool=manifest.get("passage_pool", 10),
                metrics={k: metrics[k] for k in ("queries", "positive_pairs", "failed", "empty", "underfilled",
                                                  *MEASURES.values()) if k in metrics},
                latency={k: manifest["latency"][k] for k in ("count", "p50_ms", "p95_ms")}, trace=trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--archive", type=Path, default=Path("work/phase-b/scifact.zip"))
    parser.add_argument("--summary", type=Path, help="write a new checked JSON file for Lab")
    args = parser.parse_args()
    toy()
    summary = verify(args.directory, args.archive)
    if args.summary:
        with args.summary.open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, allow_nan=False)


if __name__ == "__main__":
    main()
