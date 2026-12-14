"""Validate evaluation manifests or prepare a private source-review worksheet.

    python -m eval.cases
    python -m eval.cases --worksheet development --out work/development-review.json
"""

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Literal

from backend.embeddings import QUERIES
from backend.schemas import ComparisonInput
from ingestion.contracts import Contract, CorpusManifest, Text


DATA = Path(__file__).resolve().parent
SIDES = ("development", "final")


class SynthesisCase(ComparisonInput):
    case_id: Text
    split: Literal["development", "final"]


class SynthesisManifest(Contract):
    version: Literal[1]
    allocation: Text
    cases: list[SynthesisCase]


def validate_cases(split, manifest, paper_ids):
    """Check the frozen whole-paper allocation before interpreting case memberships."""
    dimensions = split["dimension_ids"]
    if split["version"] != 1 or sorted(dimensions) != sorted(QUERIES):
        raise ValueError("expected the four fixed retrieval dimensions and split version 1")

    assigned = [paper for side in SIDES for paper in split[side]]
    families = [paper.rsplit("v", 1)[0] for paper in assigned]
    if len(families) != len(set(families)):
        raise ValueError("repeated paper family in retrieval allocation")
    if set(assigned) != set(paper_ids) or any(len(split[side]) != 4 for side in SIDES):
        raise ValueError("expected four pinned corpus papers on each side")

    ids = set()
    seen = set()
    for case in manifest.cases:
        papers = frozenset(case.paper_version_ids)
        if case.case_id in ids:
            raise ValueError(f"duplicate synthesis case ID: {case.case_id}")
        if papers in seen:
            raise ValueError(f"repeated unordered synthesis combination: {case.case_id}")
        if not papers.issubset(split[case.split]):
            raise ValueError(f"{case.case_id}: paper-dimension tasks outside assigned split")
        ids.add(case.case_id)
        seen.add(papers)

    for side in SIDES:
        for size in (2, 3):
            for combo in combinations(split[side], size):
                if frozenset(combo) not in seen:
                    raise ValueError(f"missing {side} synthesis combination: {combo}")


def source_worksheet(side, split, corpus, rubric, suggestions=None):
    """Source annotations are independent of retrieval rankings and generation."""
    if suggestions is not None:
        development = set(split["development"])
        if (side != "development" or development.intersection(split["final"])
                or set(suggestions["papers"]) != development):
            raise ValueError("suggestions require exactly the development papers")
    papers = {paper.paper_version_id: paper for paper in corpus.papers}
    tasks = []
    for paper_id in split[side]:
        paper = papers[paper_id]
        if paper.pdf.pin is None:
            raise ValueError(f"{paper_id}: review requires a pinned source")
        if suggestions is not None:
            labels = suggestions["papers"][paper_id]
            if set(labels) != set(QUERIES):
                raise ValueError(f"{paper_id}: incomplete development task set")
            ranges = suggestions["required_source_ranges"].get(paper_id, {})
            if any(not 0 <= start < end for start, end in ranges.values()):
                raise ValueError(f"{paper_id}: invalid source range")
        for dimension in split["dimension_ids"]:
            groups = {}
            if suggestions is not None:
                try:
                    for fact, alternatives in labels[dimension].items():
                        groups[fact] = [
                            [{"page_block": ref, "range": ranges[ref]} for ref in option]
                            for option in alternatives
                        ]
                except KeyError as exc:
                    raise ValueError(f"{paper_id}: missing source range for {dimension}") from exc
            tasks.append({
                "paper_version_id": paper_id, "paper": paper.short_name,
                "pdf_path": paper.pdf.path, "pdf_sha256": paper.pdf.pin.sha256,
                "dimension_id": dimension, "question": QUERIES[dimension],
                "answerability": None, "evidence_groups": groups,
                "reviewer": "", "pages_examined": "", "rationale": "",
            })
    return {
        "split": side, "rubric": rubric,
        "suggestions_version": suggestions["version"] if suggestions is not None else None,
        "tasks": tasks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worksheet", choices=SIDES)
    parser.add_argument("--out", type=Path, help="new private worksheet path")
    args = parser.parse_args()
    if bool(args.worksheet) != bool(args.out):
        parser.error("--worksheet and --out must be supplied together")

    corpus = CorpusManifest.model_validate_json((DATA.parent / "corpus/manifest.json").read_bytes())
    split = json.loads((DATA / "retrieval_split.json").read_bytes())
    manifest = SynthesisManifest.model_validate_json((DATA / "synthesis_cases.json").read_bytes())
    validate_cases(split, manifest, [paper.paper_version_id for paper in corpus.papers])
    if args.worksheet:
        suggestions = None
        if args.worksheet == "development":
            suggestions = json.loads((DATA / "development_evidence.json").read_bytes())
        rubric = json.loads((DATA / "review_rubric.json").read_bytes())
        worksheet = source_worksheet(args.worksheet, split, corpus, rubric, suggestions)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        try:
            with args.out.open("x", encoding="utf-8") as output:
                output.write(json.dumps(worksheet, indent=2) + "\n")
        except FileExistsError:
            parser.error(f"worksheet already exists: {args.out}")
    for side in SIDES:
        sizes = [len(c.paper_version_ids) for c in manifest.cases if c.split == side]
        tasks = len(split[side]) * len(split["dimension_ids"])
        print(f"{side}: {tasks} retrieval tasks, {sizes.count(2)} pairs, {sizes.count(3)} triples")


if __name__ == "__main__":
    main()
