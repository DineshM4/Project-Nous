"""Deterministic scoring of source labels, retrieval traces and ungraded responses."""

import json
from collections import Counter

from backend.embeddings import QUERIES


def matched(groups, covered):
    return {group for group, alternatives in groups.items()
            if any(set(option) <= covered for option in alternatives)}


def fraction(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None}


def reviewed_tasks(sheet, papers, rubric):
    """Validate a single worksheet against the selected papers and fixed questions."""
    if sheet["rubric"] != rubric:
        raise ValueError("worksheet rubric differs from the evaluation rubric")
    pins = {p.paper_version_id: p.pdf.pin.sha256 for p in papers}
    tasks = {}
    for row in sheet["tasks"]:
        paper, dimension = key = row["paper_version_id"], row["dimension_id"]
        if (paper not in pins or row["pdf_sha256"] != pins[paper] or dimension not in QUERIES
                or row["question"] != QUERIES[dimension] or key in tasks):
            raise ValueError(f"unexpected, stale or duplicate worksheet task: {key}")
        state = row["answerability"]
        if state not in {"present", "absent", "unresolved"} or not all(
            row[field].strip() for field in ("reviewer", "pages_examined", "rationale")
        ):
            raise ValueError(f"worksheet task requires a documented verdict: {key}")
        groups = row["evidence_groups"]
        if not isinstance(groups, dict) or bool(groups) != (state == "present"):
            raise ValueError(f"expected evidence groups only for present labels: {key}")
        normalized = {}
        for name, options in groups.items():
            if not name.strip() or not isinstance(options, list) or not options:
                raise ValueError(f"missing evidence group alternatives: {key}")
            normalized[name] = []
            for option in options:
                if not isinstance(option, list) or not option:
                    raise ValueError(f"empty evidence alternative: {key}")
                spans = []
                for entry in option:
                    page, native = map(int, entry["page_block"].split(":"))
                    start, end = entry["range"]
                    if (page < 1 or native < 0 or type(start) is not int or type(end) is not int
                            or not 0 <= start < end):
                        raise ValueError(f"invalid raw source span: {key}")
                    spans.append((page, native, start, end))
                normalized[name].append(spans)
        tasks[key] = {"answerability": state, "groups": normalized}
    if set(tasks) != {(p, d) for p in pins for d in QUERIES}:
        raise ValueError("worksheet must cover every selected paper and dimension")
    return tasks


def score_paper(index, trace, tasks):
    paper = trace["paper_version_id"]
    blocks = {key: json.loads(raw) for key, raw in index.db.execute(
        "SELECT block_id, canonical FROM blocks WHERE paper_version_id = ?", (paper,))}
    supplied = set()
    for passage in trace["supplied"]:
        key = passage["id"]
        # The current packer emits complete blocks. Future partial packing needs a raw-offset map.
        if passage["span"] != [0, len(blocks[key]["text"])]:
            raise ValueError("scoring expects whole supplied blocks")
        supplied.add(key)
    scores = {}
    for dimension, hits in trace["rankings"].items():
        label = tasks[paper, dimension]
        groups = label["groups"]
        wanted = {span for options in groups.values() for option in options for span in option}
        coverage = {}
        for key, block in blocks.items():
            coverage[key] = {span for span in wanted if span[0] == block["locator"]["value"] and any(
                raw["native_block"] == span[1] and raw["start"] <= span[2] and span[3] <= raw["end"]
                for raw in block["source_spans"]
            )}
        ranked = {hit["block_id"] for hit in hits}
        def matches(keys):
            return sorted(matched(groups, {s for k in keys for s in coverage[k]}))

        scores[dimension] = {"answerability": label["answerability"], "groups": sorted(groups),
                             "indexed": matches(blocks), "ranked": matches(ranked),
                             "retained": matches(ranked & supplied), "supplied": matches(supplied)}
    return scores


def retrieval_summary(paper_scores, cases):
    tasks = [task for paper in paper_scores.values() for task in paper.values()]
    groups = sum(len(t["groups"]) for t in tasks)
    covered = eligible = 0
    for case in cases:
        for dim in QUERIES:
            rows = [paper_scores[p][dim] for p in case.paper_version_ids]
            answerable = [r for r in rows if r["answerability"] == "present"]
            if len(answerable) >= 2:
                eligible += 1
                covered += all(r["ranked"] for r in answerable)
    return {
        "distinct_tasks": len(tasks), "answerability_counts": dict(Counter(t["answerability"] for t in tasks)),
        "evidence_recall_at_5": fraction(sum(len(t["ranked"]) for t in tasks), groups),
        "ranked_groups_retained": fraction(sum(len(t["retained"]) for t in tasks),
                                           sum(len(t["ranked"]) for t in tasks)),
        "complete_supplied_tasks": fraction(sum(bool(t["groups"]) and t["supplied"] == t["groups"] for t in tasks),
                                            sum(t["answerability"] == "present" for t in tasks)),
        "cross_paper_coverage_at_5": fraction(covered, eligible),
    }


def citation_counts(raw, traces):
    """Count emitted cell references, including those in rejected matrices."""
    try:
        cells = json.loads(raw)["cells"]
    except (ValueError, TypeError, KeyError):
        return None
    if not isinstance(cells, list):
        return None
    allowed = {t["paper_version_id"]: {p["id"] for p in t["supplied"]} for t in traces}
    valid = emitted = 0
    for cell in cells:
        if not isinstance(cell, dict):
            return None
        refs = cell.get("evidence_ids", [])
        owner = cell.get("paper_version_id")
        if not isinstance(refs, list):
            return None
        for ref in refs:
            emitted += 1
            valid += isinstance(owner, str) and isinstance(ref, str) and ref in allowed.get(owner, ())
    return fraction(valid, emitted)


def outcome_counts(papers, tasks, response):
    """A displayed claim awaits semantic review even after structural validation."""
    cells = {(c["paper_version_id"], c["dimension_id"]): c["status"] for c in response.get("cells", [])}
    counts = Counter()
    for paper in papers:
        for dimension in QUERIES:
            state = tasks[paper, dimension]["answerability"]
            status = cells.get((paper, dimension), "request_error")
            counts[f"{state}/{status}"] += 1
    return dict(counts)
