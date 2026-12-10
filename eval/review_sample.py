"""Materialize the predeclared paired review sample from source labels only.

python -m eval.review_sample --labels work/phase5-review/final-source-ai.json --out work/final-sample.json
"""

import argparse
import json
from collections import deque
from hashlib import sha256
from itertools import cycle
from pathlib import Path

from backend.embeddings import QUERIES
from eval import cases, scoring
from ingestion.contracts import CorpusManifest


SEED = "nous-phase5-paired-v1"
STATES = ("present", "absent", "unresolved")


def priority(*parts):
    return sha256("|".join((SEED, *parts)).encode()).digest()


def paired_sample(selected, labels):
    """Balance answerability and dimension within comparison size, using stable hash order."""
    cells = []
    synthesis = []
    counts = []
    for size in (2, 3):
        group = [c for c in selected if len(c.paper_version_ids) == size]
        if not group:
            raise ValueError(f"missing {size}-paper comparison cases")
        synthesis.append(min(group, key=lambda c: priority(c.case_id)).case_id)
        buckets = {state: {dim: [] for dim in QUERIES} for state in STATES}
        for case in group:
            for paper in case.paper_version_ids:
                for dim in QUERIES:
                    state = labels[paper, dim]["answerability"]
                    buckets[state][dim].append((case.case_id, paper, dim))
        queues = {state: deque() for state in STATES}
        for state, by_dim in buckets.items():
            queues[state].extend(deque(sorted(units, key=lambda unit: priority(*unit)))
                                 for units in by_dim.values() if units)
        chosen = {state: 0 for state in STATES}
        for state in cycle(STATES):
            if sum(chosen.values()) == 8 or not any(queues.values()):
                break
            if queues[state]:
                dimension_queue = queues[state].popleft()
                case_id, paper, dim = dimension_queue.popleft()
                cells.append({"case_id": case_id, "paper_version_id": paper, "dimension_id": dim,
                              "comparison_size": size, "answerability": state})
                chosen[state] += 1
                if dimension_queue:
                    queues[state].append(dimension_queue)
        for state in STATES:
            counts.append({"comparison_size": size, "answerability": state,
                           "eligible": sum(map(len, buckets[state].values())), "selected": chosen[state]})
    return {"version": 1, "split": "final", "seed": SEED, "method": "paired, stratified by size and source answerability",
            "cells_per_variant": cells, "counts_per_variant": counts, "synthesis_case_ids": synthesis,
            "synthesis_scope": "Review every emitted synthesis claim and its linked evidence in these cases for both variants. Record missing synthesis and request failures.",
            "denominators": "Report reviewed counts per stratum. The sample oversamples rare answerability labels; pooled rates describe only the reviewed sample."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    sheet = json.loads(args.labels.read_bytes())
    if sheet["split"] != "final":
        parser.error("expected final source worksheet")
    split = json.loads((cases.DATA / "retrieval_split.json").read_bytes())
    manifest = cases.SynthesisManifest.model_validate_json((cases.DATA / "synthesis_cases.json").read_bytes())
    corpus = CorpusManifest.model_validate_json((cases.DATA.parent / "corpus/manifest.json").read_bytes())
    cases.validate_cases(split, manifest, [p.paper_version_id for p in corpus.papers])
    labels = scoring.reviewed_tasks(sheet, [p for p in corpus.papers if p.paper_version_id in split["final"]],
                                   json.loads((cases.DATA / "review_rubric.json").read_bytes()))
    sample = paired_sample([c for c in manifest.cases if c.split == "final"], labels)
    sample["source_worksheet_sha256"] = sha256(args.labels.read_bytes()).hexdigest()
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(sample, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
