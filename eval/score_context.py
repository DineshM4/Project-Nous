"""Score development-only evidence groups before and after round-robin packing."""

import argparse
import json
from pathlib import Path

from backend.context import PAPER_LIMIT, pack_paper
from backend.embeddings import QUERIES
from backend.indexing import ROOT, open_index
from backend.retrieval import MODES


def matched(groups, covered):
    return {group for group, alternatives in groups.items()
            if any(set(option) <= covered for option in alternatives)}


def source_coverage(ids, spans):
    return {locator for key in ids for locator in spans[key]}


def evaluate(index, labels, split, cap=PAPER_LIMIT):
    papers = labels["papers"]
    if set(papers) != set(split["development"]) or set(papers).intersection(split["final"]):
        raise ValueError("evaluation requires exactly the development papers")
    if labels["blocks_sha256"] != index.metadata["blocks_sha256"]:
        raise ValueError("development evidence refers to a different corpus")
    results = {mode: [] for mode in MODES}
    for paper_id, tasks in papers.items():
        if set(tasks) != set(QUERIES):
            raise ValueError("incomplete development task set")
        ranges = labels["required_source_ranges"][paper_id]
        for groups in tasks.values():
            if not groups:
                raise ValueError(f"{paper_id}: expected evidence groups for an answerable development task")
            for group, alternatives in groups.items():
                if not alternatives or any(not option or not set(option) <= ranges.keys() for option in alternatives):
                    raise ValueError(f"{paper_id}: missing source range for evidence group {group}")
        if any(not 0 <= start < end for start, end in ranges.values()):
            raise ValueError(f"{paper_id}: invalid source range")
        spans = {}
        for (raw,) in index.db.execute("SELECT canonical FROM blocks WHERE paper_version_id = ?", (paper_id,)):
            block = json.loads(raw)
            covered = set()
            for span in block["source_spans"]:
                ref = f"{block['locator']['value']}:{span['native_block']}"
                if ref in ranges:
                    start, end = ranges[ref]
                    if span["start"] <= start < end <= span["end"]:
                        covered.add(ref)
            spans[block["block_id"]] = covered
        for mode in MODES:
            section, trace = pack_paper(index, paper_id, mode, cap)
            supplied = {b["id"] for b in section["blocks"]}
            for dimension, groups in tasks.items():
                ranked = {h["block_id"] for h in trace["rankings"][dimension]}
                before = matched(groups, source_coverage(ranked, spans))
                survived = matched(groups, source_coverage(ranked & supplied, spans))
                final = matched(groups, source_coverage(supplied, spans))
                results[mode].append({
                    "paper": paper_id, "dimension": dimension, "groups": list(groups),
                    "ranked": sorted(before), "survived": sorted(survived), "supplied": sorted(final),
                })
    totals = {mode: {k: sum(len(t[k]) for t in tasks) for k in ("groups", "ranked", "survived", "supplied")}
              for mode, tasks in results.items()}
    for mode, tasks in results.items():
        totals[mode]["complete_tasks"] = sum(len(t["supplied"]) == len(t["groups"]) for t in tasks)
    return {"label_version": labels["version"], "per_paper_limit": cap, "corpus_sha256": labels["blocks_sha256"],
            "reviewer": labels["reviewer"], "totals": totals, "tasks": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    args = parser.parse_args()
    labels = json.loads((ROOT / "eval/development_evidence.json").read_bytes())
    split = json.loads((ROOT / "eval/retrieval_split.json").read_bytes())
    with open_index(args.bundle, expected_encoder="gemini") as index:
        print(json.dumps(evaluate(index, labels, split), indent=2))


if __name__ == "__main__":
    main()
