"""Replay packing from saved child ranks and export a bounded, text-free Lab comparison."""

import argparse
import json
from math import isfinite
from pathlib import Path

from backend import indexing, retrieval, snapshot
from backend.evidence import Sources
from ingestion.contracts import checksum, digest
from . import pilot, spans


def first_coverage(index, groups, candidates):
    """First prefix covering each entire evidence group, even when it spans children."""
    keys = [h["passage_id"] for h in candidates]
    if [h["rank"] for h in candidates] != list(range(1, len(keys) + 1)) or len(set(keys)) != len(keys):
        raise ValueError("invalid branch ranks")
    found = [None] * len(groups)
    sources = Sources(index, keys, "flat")
    blocks = []
    for rank, key in enumerate(keys, 1):
        blocks.append((sources.children[key].spans, key))
        for i, covered in enumerate(spans.coverage(groups, blocks)["groups"]):
            if covered and found[i] is None:
                found[i] = rank
        if all(found):
            break
    return found


def check_order(cfg, mode, row, baseline):
    """Reconstruct the cutoff from the recorded branches, without running either encoder."""
    branches = row["branches"]
    hybrid = mode not in ("lexical", "dense")
    if (set(branches) != ({"lexical", "dense"} if hybrid else {mode})
            or hybrid and branches != baseline["branches"]
            or (row["mmr"] is not None) != (mode == "mmr")
            or (row["reranker"] is not None) != (mode == "rerank")):
        raise ValueError("inconsistent paper variant")
    pools = {name: [(h["passage_id"], h["score"]) for h in hits] for name, hits in branches.items()}
    if hybrid:
        order, _ = retrieval._fuse(pools["lexical"], pools["dense"], cfg["rrf_constant"])
    else:
        order = pools[mode]
    if mode == "rerank":
        moves = row["reranker"]["movements"]
        pool = order[:row["reranker"]["pool_size"]]
        original = sorted(moves, key=lambda m: m["before_rank"])
        if ([(m["passage_id"], m["retrieval_score"]) for m in original] != pool
                or any(m["before_rank"] != i for i, m in enumerate(original, 1))
                or moves != sorted(original, key=lambda m: -m["score"])
                or any(m["after_rank"] != i or m["displacement"] != m["before_rank"] - i
                       for i, m in enumerate(moves, 1))):
            raise ValueError("invalid rerank movements")
        order = [(m["passage_id"], m["score"]) for m in moves]
    if [key for key, _ in order[:cfg["k"]]] != row["ranks"]:
        raise ValueError("saved cutoff differs from branch order")


def replay(index, cfg, question, row, expansion):
    keys = row["ranks"]
    if (row["failed"] or question.id != row["qid"] or len(keys) > cfg["k"] or len(set(keys)) != len(keys)
            or row["mmr"] is not None and sorted(row["mmr"]) != sorted(keys)):
        raise ValueError("invalid saved paper ranks")
    hits = retrieval._fetch_passages(index.db, [(key, 0.) for key in keys], index.manifest["source"]["dataset_id"])
    ranked = dict(results=hits, mmr=row["mmr"])
    result = pilot.assess(index, question, ranked, expansion, cfg["context_tokens"])
    del result["packing_ms"]
    if any(row[k] != v for k, v in result.items()):
        raise ValueError("saved evidence differs from packing replay")
    decisions = result["decisions"]
    branches = {key: first_coverage(index, question.required_groups, candidates)
                for key, candidates in row["branches"].items()}
    branches["final"] = first_coverage(index, question.required_groups, hits)
    return dict(before=result["before"], after=result["after"], tokens=result["tokens"],
                branches=branches, packing_order=[keys.index(key) + 1 for key in (row["mmr"] or keys)],
                decisions=decisions, additions=sum(len(item["spans"]) for item in result["additions"]),
                relevant_ranks=[h["rank"] for h in hits if h["document_id"] in question.relevant_document_ids])


def checked_variants(index, cfg, questions, name, data, meta, mapping):
    """Validate timing, ranking, source coverage and evidence replay for one immutable build."""
    ids = [q.id for q in questions]
    variants = []
    for key, result in data["results"].items():
        mode, label = key.split("/", 1)
        expansion, _, cap = label.partition("/")
        policy = dict(cfg, context_tokens=int(cap)) if cap else cfg
        times = [s for s in data["samples"] if (s["variant"], s["expansion"]) == (mode, label)]
        if ([(s["turn"], s["qid"]) for s in times] != [(t, q) for t in (1, 2, 3) for q in ids]
                or any(not isfinite(s[k]) or s[k] < 0 for s in times for k in ("rank_ms", "packing_ms"))):
            raise ValueError("invalid paper timing samples")
        rows = result["rows"]
        for row, base in zip(rows, data["results"]["hybrid/flat" + ("/1024" if cap else "")]["rows"], strict=True):
            check_order(cfg, mode, row, base)
            if cap and row["ranks"] != data["results"][mode + "/flat/1024"]["rows"][ids.index(row["qid"])]["ranks"]:
                raise ValueError("packing budget changed retrieval order")
        trace = [replay(index, policy, q, r, expansion) for q, r in zip(questions, rows, strict=True)]
        for qid, item in zip(ids, trace, strict=True):
            item["indexed"] = mapping[qid]
        summary = pilot.summarize(rows, times, questions, cfg["k"])
        del summary["rows"]
        if summary != meta["results"][key] or dict(summary, rows=rows) != result:
            raise ValueError("paper measures differ")
        variants.append(dict(name=name + "/" + key, bundle_id=meta["bundle_id"], trace=trace,
                             documents=summary["documents"], latency=summary["end_to_end"]))
    return variants


def verify(root, cache, labels=pilot.PILOT, reuse=None, reserved_after=None, reviewed_sha256=None):
    path = root / "manifest.json"
    report = json.loads(path.read_bytes())
    cfg = pilot.configuration(report["paper_count"] == 6, reviewed_sha256, reserved_after)
    if (report["version"] != 2 or report["status"] != "complete" or report["errors"]
            or report["config"] != cfg or report["config_sha256"] != digest(cfg)
            or any(report[k] != v for k, v in pilot.identity().items())
            or report.get("reuse_sha256") != (checksum(reuse / "manifest.json") if reuse else None)):
        raise ValueError("incomplete or incompatible paper report")
    if reserved_after:
        pilot.check_development(reserved_after, report)
    papers, questions, losses = pilot.inputs(cfg, labels, cache)
    ids = [q.id for q in questions]
    if report["question_ids"] != ids or report["extraction_losses"] != losses:
        raise ValueError("paper questions or extraction losses differ")
    variants = []
    for model in cfg["encoders"]:
        for preset in cfg["presets"] if model == "minilm" else ["structure"]:
            name = preset + "-" + model
            artifact = root / (name + ".json")
            if checksum(artifact) != report["artifact_sha256"][artifact.name]:
                raise ValueError("paper artifact changed")
            data = json.loads(artifact.read_bytes())
            meta = report["variants"][name]
            expected = {v + "/flat" for v in pilot.methods(preset, model)} | {"hybrid/neighbors", "hybrid/parent"}
            if data["errors"] or set(data["results"]) != expected:
                raise ValueError("incomplete paper variants")
            with indexing.open_index((reuse or root) / name) as index:
                if (index.manifest["bundle_id"] != meta["bundle_id"]
                        or index.manifest["dense"]["encoder"]["key"] != model
                        or index.manifest["chunks_sha256"] != report["builds"][preset]["chunks_sha256"]
                        or any(snapshot.inspection(index.db, d.document_id) != d for d in papers.values())):
                    raise ValueError("paper index differs from pinned input")
                mapping = pilot.mapped_groups(index, questions)
                if mapping != report["mappings"][preset]:
                    raise ValueError("paper group mappings differ")
                variants.extend(checked_variants(index, cfg, questions, name, data, meta, mapping))
    return dict(version=1, dataset="papers", split=cfg["split"], provisional=cfg["provisional"],
                manifest_sha256=checksum(path), labels_sha256=cfg["labels_sha256"], papers=len(papers),
                k=cfg["k"], cap=cfg["context_tokens"], losses=[len(losses[q]) for q in ids], variants=variants)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--reuse", type=Path)
    parser.add_argument("--labels", type=Path, default=pilot.PILOT)
    parser.add_argument("--reviewed-sha256")
    parser.add_argument("--reserved-after", type=Path)
    parser.add_argument("--summary", type=Path, required=True)
    args = vars(parser.parse_args())
    destination = args.pop("summary")
    output = verify(**args)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, allow_nan=False)
