"""Independent metric check. Run with ir-measures in an isolated environment."""

import argparse
import csv
import hashlib
import json
from math import isclose
from pathlib import Path
from zipfile import ZipFile

import ir_measures as ir


MEASURES = {ir.R@10: "recall@10", ir.nDCG@10: "ndcg@10"}


def check(qrels, run_path, expected, macro):
    run = list(ir.read_trec_run(str(run_path)))
    if any(d.query_id not in expected for d in run):
        raise ValueError("unexpected query in TREC run")
    actual = list(ir.iter_calc(list(MEASURES), qrels, run))
    if len(actual) != len(expected) * len(MEASURES):
        raise ValueError("incomplete per-query scores")
    for m in actual:
        if not isclose(m.value, float(expected[m.query_id][MEASURES[m.measure]]), rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"per-query mismatch: {m}")
    for measure, value in ir.calc_aggregate(list(MEASURES), qrels, run).items():
        if not isclose(value, macro[MEASURES[measure]], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"macro mismatch: {measure} {value}")
    print(f"{run_path}: {len(actual)} per-query and 2 macro values match ir-measures {ir.__version__}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--archive", type=Path, default=Path("work/phase-b/scifact.zip"))
    args = parser.parse_args()
    toy = Path("tests/fixtures/ir")
    check(list(ir.read_trec_qrels(str(toy / "qrels.txt"))), toy / "run.trec", {
        "a": {"recall@10": 0.5, "ndcg@10": 0.38685280723454163},
        "b": {"recall@10": 1, "ndcg@10": 1}, "c": {"recall@10": 0, "ndcg@10": 0},
    }, {"recall@10": 0.5, "ndcg@10": 0.46228426907818054})

    root = args.directory
    manifest = json.loads((root / "manifest.json").read_bytes())
    if manifest["status"] != "complete" or manifest["config"]["split"] != "train":
        raise ValueError("expected a complete train run")
    for name in ("metrics.tsv", "run.trec"):
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != manifest["artifact_sha256"][name]:
            raise ValueError(f"artifact changed: {name}")
    with ZipFile(args.archive) as archive:
        data = archive.read("scifact/qrels/train.tsv")
    if hashlib.sha256(data).hexdigest() != manifest["source"]["input_sha256"]["qrels/train.tsv"]:
        raise ValueError("train judgments differ")
    with (root / "metrics.tsv").open(encoding="utf-8") as stream:
        scores = {r["qid"]: r for r in csv.DictReader(stream, delimiter="\t")}
    if list(scores) != manifest["config"]["query_ids"]:
        raise ValueError("query selection differs")
    labels = csv.DictReader(data.decode().splitlines(), delimiter="\t")
    qrels = [ir.Qrel(r["query-id"], r["corpus-id"], int(int(r["score"]) > 0))
             for r in labels if r["query-id"] in scores]
    check(qrels, root / "run.trec", scores, manifest["metrics"])


if __name__ == "__main__":
    main()
