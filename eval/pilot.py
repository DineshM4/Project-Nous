"""Offline full-paper controls. Default to the pinned, provisional development pilot."""

import argparse
import json
import math
import os
import platform
import resource
import sys
from hashlib import sha256
from tempfile import TemporaryDirectory
from importlib.metadata import version
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

from backend import chunking, context, dense, indexing, reranker, retrieval, snapshot, token_windows
from backend.evidence import Sources
from ingestion import docling_parser, ingest_papers, library
from ingestion.contracts import ROOT, Inspection, checksum, digest
from . import ir, spans


CONFIG = ROOT / "experiments/paper-pilot.json"
PROTOCOL = ROOT / "experiments/paper-protocol.json"
PINS = ROOT / "experiments/paper-extractions.json"
PILOT = ROOT / "work/plan4-phase2/development-pilot.json"


def settings(six=False):
    cfg = json.loads(CONFIG.read_bytes())
    if six:
        protocol = json.loads(PROTOCOL.read_bytes())
        papers = json.loads(PINS.read_bytes())
        if ({n: p["sha256"] for n, p in papers.items()} != {p["paper"]: p["sha256"] for p in protocol["papers"]}
                or any(papers[n] != pin for n, pin in cfg["papers"].items())
                or any(cfg[k] != protocol[k] for k in ("k", "context_tokens"))):
            raise ValueError("paper protocol or extraction pins changed")
        cfg.update(papers=papers, protocol_sha256=checksum(PROTOCOL))
    return cfg


def inputs(config, labels, cache):
    raw = labels.read_bytes()
    if sha256(raw).hexdigest() != config["labels_sha256"]:
        raise ValueError("paper labels changed")
    data = json.loads(raw)
    questions = [spans.Question.model_validate(row) for row in data["questions"]]
    if config["provisional"]:
        if (config["labels_sha256"] != settings()["labels_sha256"] or len(questions) != 4
                or any(q.split != "development" or not q.answerable for q in questions)
                or {q.paper for q in questions} != set(settings()["papers"])):
            raise ValueError("expected the four development questions only")
    else:
        if (data.get("status") != "manually-reviewed" or data.get("version") != 1
                or data.get("protocol_sha256") != checksum(PROTOCOL)
                or data.get("extractions_sha256") != checksum(PINS)):
            raise ValueError("expected a reviewed split pinned to this protocol and corpus")
        spans.check_split(questions, json.loads(PROTOCOL.read_bytes()), config["split"])
    papers = {}
    for name, pin in config["papers"].items():
        doc = Inspection.model_validate_json((cache / (name + ".json")).read_bytes())
        if (doc.sha256 != pin["sha256"] or doc.extraction_id != pin["extraction_id"]
                or digest(doc.model_dump()) != pin["inspection_sha256"]
                or any(w.startswith("partial_extraction:") for w in doc.warnings)):
            raise ValueError("paper extraction changed, review version and mappings")
        papers[name] = doc
    return papers, questions, spans.validate(questions, papers)


def extract(config, cache):
    cache.mkdir(parents=True, exist_ok=False, mode=0o700)
    papers = {p.paper_version_id: p for p in ingest_papers.pdf_manifest(ingest_papers.PAPERS).papers}
    with TemporaryDirectory(dir=cache) as tmp, library.catalog(Path(tmp) / "library") as lib:
        key = lib.create("Evaluation papers")["id"]
        for name, pin in config["papers"].items():
            path = ROOT / papers[name].pdf.path
            if checksum(path) != pin["sha256"]:
                raise ValueError("unexpected evaluation PDF")
            with path.open("rb") as stream:
                member = ingest_papers.import_pdf(lib, key, path.name, stream)["member"]
            inspection = docling_parser.inspect_document(lib, key, member["document_id"])
            (cache / (name + ".json")).write_text(inspection.model_dump_json(), encoding="utf-8")


def build(papers, preset, cfg, target, *, settings=None, unit_cache=None, dataset_id=None):
    if settings is None:
        settings = chunking.ChunkConfig(preset=preset, limit=cfg["limit"],
                                        threshold=cfg["semantic_threshold"] if preset == "semantic" else None)
    start = perf_counter()
    records = []
    budget = settings.budget()
    for name, paper in papers.items():
        chunks = chunking.chunk_document(paper, settings, budget=budget, unit_cache=unit_cache)
        records.append((paper, chunks, dict(title=paper.title or name, attribution=name,
                                            license="See pinned manifest", reuse="Private evaluation")))
    chunk_ms = (perf_counter() - start) * 1000
    source = dict(dataset_id=dataset_id or ("paper-evaluation" if len(papers) == 6 else "development-pilot"), transform="private-pdf-v1",
                  members={d.document_id: d.sha256 for d in papers.values()}, boundaries=records[0][1].boundaries)
    if preset == "semantic":
        source["boundary_inputs"] = sum(g.unit_count for _, g, _ in records)
    lengths = sorted(c.token_count for _, group, _ in records for c in group.children)
    start = perf_counter()
    meta = indexing.build_rows(target, source, snapshot.private(records))
    return dict(boundary_inputs=source.get("boundary_inputs", 0),
                inference_ms=1000 * sum(g.inference_seconds for _, g, _ in records),
                chunks_sha256=meta["chunks_sha256"], chunks=len(lengths), tokens=sum(lengths),
                boundaries=source["boundaries"], papers={d.document_id: len(g.children) for d, g, _ in records},
                lexical_bytes=sum(p.stat().st_size for p in target.iterdir()),
                token_median=median(lengths), token_p95=lengths[math.ceil(.95 * len(lengths)) - 1],
                forced_splits=sum(len(group.forced_splits) for _, group, _ in records), chunk_ms=chunk_ms,
                index_ms=(perf_counter() - start) * 1000)


def mapped_groups(index, questions):
    """Locate missing groups before ranking. Overlapping windows have no extra weight."""
    intervals = [chunking.Slice(*row) for row in index.db.execute("SELECT element_id,start,end FROM chunk_spans")]
    blocks = [(spans.union(intervals), "corpus")]
    return {q.id: spans.coverage(q.required_groups, blocks)["groups"] for q in questions}


def assess(index, question, ranked, expansion, cap, *, detailed=False):
    hits = ranked["results"]
    start = perf_counter()
    sources = Sources(index, [h["passage_id"] for h in hits], expansion)
    packed = context.pack_ranked(sources, hits, cap, expansion, ranked["mmr"])
    if packed.status != "packed":
        raise ValueError("missing evidence counter")
    elapsed = (perf_counter() - start) * 1000
    blocks = [(e.spans, sha256(e.text.encode()).hexdigest()) for e in packed.evidence]
    matches = [(d.spans, hit["content_sha256"]) for d, hit in zip(packed.decisions, hits, strict=True)]
    row = dict(before=spans.coverage(question.required_groups, matches),
                documents=[h["document_id"] for h in hits],
                additions=[dict(evidence_id=e.id, spans=[vars(s) for s in e.context_only])
                           for e in packed.evidence if e.context_only],
                evidence_links=[d.evidence_id for d in packed.decisions],
                selected=packed.supplied_ids, decisions=[d.decision for d in packed.decisions],
                after=spans.coverage(question.required_groups, blocks), tokens=packed.used_tokens,
                evidence_ids=[e.id for e in packed.evidence], packing_ms=elapsed)
    if detailed:
        row["attempts"] = [[a.model_dump(mode="json") for a in d.attempts] for d in packed.decisions]
    return row


def measure(index, cfg, questions, variants, *, budgets=None, policies=None, warmups=10, passes=3):
    """Rotate methods. Replay all expansions against each unchanged ordered child ranking."""
    seen, samples, errors = {}, [], []
    branches, hybrid_ranks = {}, {}
    expansions = {name: ("flat", "neighbors", "parent") if name == "hybrid" else ("flat",) for name in variants}
    def plans(variant):
        for cap in budgets or [cfg["context_tokens"]]:
            for expansion in policies or expansions[variant]:
                label = f"{expansion}/{cap}" if budgets else expansion
                yield label, expansion, cap

    k = cfg["k"]
    for turn in range(passes + 1):
        offset = turn % len(variants)
        for question in questions if turn else questions[:warmups]:
            for variant in variants[offset:] + variants[:offset]:
                mode = variant if variant in retrieval.MODES else "hybrid"
                options = dict(mode=mode, top_k=k, rerank=variant == "rerank",
                               mmr_lambda=cfg["mmr_lambda"] if variant == "mmr" else None)
                if mode == "hybrid":
                    options.update(component_depth=cfg["component_depth"], rrf_constant=cfg["rrf_constant"])
                try:
                    start = perf_counter()
                    ranked = retrieval.search(index, question.question, **options)
                    rank_ms = (perf_counter() - start) * 1000
                    trace = dict(ranks=[h["passage_id"] for h in ranked["results"]], branches=ranked["branches"],
                                 mmr=ranked["mmr"], reranker=ranked["reranker"])
                    if policies is not None:
                        trace["scores"] = [h["score"] for h in ranked["results"]]
                    if ranked["query_truncated"]:
                        raise ValueError("truncated query")
                    if mode == "hybrid" and branches.setdefault(question.id, trace["branches"]) != trace["branches"]:
                        raise ValueError("different hybrid candidate pools")
                    if mode == "hybrid":
                        original = trace["ranks"]
                        if options["rerank"]:
                            moves = sorted(trace["reranker"]["movements"], key=lambda m: m["before_rank"])
                            original = [m["passage_id"] for m in moves[:k]]
                        if hybrid_ranks.setdefault(question.id, original) != original:
                            raise ValueError("hybrid cutoff changed before selection")
                    for expansion, policy, cap in plans(variant):
                        row = assess(index, question, ranked, policy, cap, detailed=policies is not None)
                        packing_ms = row.pop("packing_ms")
                        if not turn:
                            continue
                        key = variant, expansion, question.id
                        result = dict(trace, **row)
                        if seen.setdefault(key, result) != result:
                            raise ValueError("non-deterministic pilot trace")
                        samples.append(dict(variant=variant, expansion=expansion, qid=question.id, turn=turn,
                                            rank_ms=rank_ms, packing_ms=packing_ms,
                                            stages=ranked.get("timings_ms", {})))
                except Exception as exc:
                    errors.append(dict(variant=variant, qid=question.id, turn=turn, error=type(exc).__name__))
                    if policies is not None:
                        errors[-1]["detail"] = str(exc)
    results = {}
    for variant in variants:
        for expansion, _, _ in plans(variant):
            rows = []
            timings = [s for s in samples if s["variant"] == variant and s["expansion"] == expansion]
            for q in questions:
                failed = any(e["turn"] and e["qid"] == q.id and e["variant"] == variant for e in errors)
                if failed:
                    empty = spans.coverage(q.required_groups, [])
                    result = dict(before=empty, after=empty, tokens=None, ranks=[], evidence_ids=[])
                else:
                    result = seen[variant, expansion, q.id]
                rows.append(dict(qid=q.id, failed=failed, **result))
            results[variant + "/" + expansion] = summarize(rows, timings, questions, k)
    return results, samples, errors


def summarize(rows, timings, questions, k):
    """Only answerable questions have a coverage denominator, including measured failures."""
    judged = [r for r in rows if r["before"]["groups"]]
    summary = dict(rows=rows, ranking=ir.latency(timings, "rank_ms"), packing=ir.latency(timings, "packing_ms"),
                   end_to_end=ir.latency([{"ms": s["rank_ms"] + s["packing_ms"]} for s in timings]),
                   answerable=len(judged), controls=len(rows) - len(judged),
                   failed=sum(r["failed"] for r in rows), empty=sum(not r["ranks"] and not r["failed"] for r in rows))
    if judged:
        # This is the document order in the top k children, not a deeper SciFact pool.
        labels = {q.id: set(q.relevant_document_ids) for q in questions if q.required_groups}
        scores = ir.score_queries({r["qid"]: r.get("documents", []) for r in judged}, labels, k=k)
        summary["documents"] = {m: fmean(row[m] for row in scores.values())
                                for m in (f"recall@{k}", f"ndcg@{k}", f"rr@{k}")}
    for stage in ("before", "after"):
        summary[stage] = {metric: fmean(r[stage][metric] for r in judged) if judged else None
                          for metric in ("group_recall", "complete", "character_coverage")}
        repeated = [r[stage]["repeated_fraction"] for r in rows if r[stage]["repeated_fraction"] is not None]
        summary[stage]["repeated_fraction"] = fmean(repeated) if repeated else None
        summary[stage]["distinct_location_copies"] = sum(r[stage]["distinct_location_copies"] for r in rows)
    tokens = [r["tokens"] for r in rows if not r["failed"]]
    summary["mean_tokens"] = fmean(tokens) if tokens else None
    return summary


def paired(reference, variant):
    """Compare matched questions, retaining losses and ties even on the four-question smoke test."""
    deltas = {}
    for a, b in zip(reference["rows"], variant["rows"], strict=True):
        if a["qid"] != b["qid"]:
            raise ValueError("pilot question order differs")
        left, right = a["after"]["group_recall"], b["after"]["group_recall"]
        if (left is None) != (right is None):
            raise ValueError("inconsistent control")
        if left is not None:
            deltas[a["qid"]] = right - left
    return dict(deltas=deltas, wins=sum(d > 0 for d in deltas.values()), ties=sum(d == 0 for d in deltas.values()),
                losses=sum(d < 0 for d in deltas.values()))


def configuration(six, reviewed_sha256=None, reserved_after=None):
    cfg = settings(six)
    if reviewed_sha256:
        if not six or reviewed_sha256 == cfg["labels_sha256"]:
            raise ValueError("reviewed runs require separate full-corpus annotations")
        cfg.update(provisional=False, labels_sha256=reviewed_sha256)
    if reserved_after:
        if cfg["provisional"]:
            raise ValueError("cannot run provisional reserved questions")
        cfg.update(split="reserved", development_sha256=checksum(reserved_after))
    return cfg


def check_development(path, report):
    previous = json.loads(path.read_bytes())
    config = dict(report["config"])
    expected = config.pop("development_sha256")
    config.update(split="development", labels_sha256=previous["config"]["labels_sha256"])
    if (checksum(path) != expected or previous["version"] != 2 or previous["status"] != "complete" or previous["errors"]
            or config["labels_sha256"] == settings()["labels_sha256"]
            or config != previous["config"] or digest(config) != previous["config_sha256"]
            or any(previous[k] != report[k] for k in ("code_sha256", "lock_sha256"))
            or any(set(previous[k]) & set(report[k]) for k in ("question_ids", "question_hashes"))):
        raise ValueError("development settings changed or reserved questions overlap")


def methods(preset, model):
    if preset != "structure":
        return ["hybrid"]
    return ["dense", "hybrid"] + (["lexical", "mmr", "rerank"] if model == "minilm" else [])


def identity():
    return ir.run_identity("eval/pilot.py", "eval/spans.py", "ingestion/ingest_papers.py", "ingestion/library.py")


def run(labels, cache, out, *, six=False, reviewed_sha256=None, reserved_after=None, reuse=None):
    cfg = configuration(six, reviewed_sha256, reserved_after)
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    report = dict(version=2, config=cfg, config_sha256=digest(cfg), status="failed", platform=platform.platform(),
                  **identity(),
                  python=platform.python_version(), cpu_count=os.cpu_count(),
                  threads={k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
                  versions={k: version(k) for k in ("numpy", "torch", "sentence-transformers", "tokenizers", "ir-measures", "pytrec-eval-terrier")},
                  reranker=reranker.SPEC, counter_sha256=token_windows.TOKENIZER_SHA256,
                  passes=3, builds={}, variants={}, mappings={}, errors=[], comparisons={})
    try:
        start = perf_counter()
        if reuse and not cache.exists():
            raise ValueError("index reuse requires the pinned extraction cache")
        if not cache.exists():
            extract(cfg, cache)
            report["extraction_ms"] = (perf_counter() - start) * 1000
        else:
            report["extraction_ms"] = None
        papers, questions, report["extraction_losses"] = inputs(cfg, labels, cache)
        report["required_groups"] = sum(len(q.required_groups) for q in questions)
        report["paper_count"] = len(papers)
        report["question_count"] = len(questions)
        report.update(warmups=min(10, len(questions)), question_ids=[q.id for q in questions],
                      question_hashes=[digest(" ".join(q.question.casefold().split())) for q in questions],
                      positives=sum(len(q.relevant_document_ids) for q in questions),
                      multi_group=sum(len(q.required_groups) > 1 for q in questions))
        if reserved_after:
            check_development(reserved_after, report)
        previous = None
        if reuse:
            previous = json.loads((reuse / "manifest.json").read_bytes())
            if (previous["status"] != "complete" or previous.get("version") != 2 or previous.get("reuse_sha256")
                    or any(previous["config"][k] != cfg[k] for k in ("papers", "limit", "semantic_threshold"))
                    or any(previous[k] != report[k] for k in ("code_sha256", "lock_sha256"))):
                raise ValueError("incompatible source run for index reuse")
            report["reuse_sha256"] = checksum(reuse / "manifest.json")
        attempts = 0
        reference = None
        # One immutable lexical snapshot per preset. Both encoders use the very same structure rows.
        for model in cfg["encoders"]:
            for preset in cfg["presets"] if model == "minilm" else ["structure"]:
                lexical = (reuse or out) / preset
                if model == "minilm":
                    report["builds"][preset] = (previous["builds"][preset] if reuse
                                                 else build(papers, preset, cfg, lexical))
                name = preset + "-" + model
                target = (reuse or out) / name
                start = perf_counter()
                if preset == "structure":
                    dense.encode(["pilot warmup"], query=True, contract=dense.PROFILES[model])
                first_encode_ms = (perf_counter() - start) * 1000 if preset == "structure" else None
                start = perf_counter()
                if not reuse:
                    indexing.add_dense(lexical, target, model)
                elapsed = perf_counter() - start
                stats = report["builds"][preset]
                start = perf_counter()
                with indexing.open_index(target) as index:
                    verify_ms = (perf_counter() - start) * 1000
                    meta = index.manifest
                    if (any(snapshot.inspection(index.db, d.document_id) != d for d in papers.values())
                            or meta["source"]["members"] != {d.document_id: d.sha256 for d in papers.values()}
                            or meta["source"]["boundaries"] != stats["boundaries"]
                            or meta["source"]["boundaries"]["preset"] != preset
                            or meta["chunks_sha256"] != stats["chunks_sha256"]
                            or meta["dense"]["encoder"] != dense.PROFILES[model]
                            or reuse and previous["variants"][name]["bundle_id"] != meta["bundle_id"]):
                        raise ValueError("paper input mismatch")
                    mapped = mapped_groups(index, questions)
                    if report["mappings"].setdefault(preset, mapped) != mapped:
                        raise ValueError("encoder inputs map different evidence")
                    variants = methods(preset, model)
                    attempts += len(variants) * len(questions) * report["passes"]
                    results, samples, errors = measure(index, cfg, questions, variants)
                if name == "structure-minilm":
                    reference = results["hybrid/flat"]
                for key, variant in results.items():
                    # Compare one variable at a time. Expansions always share the same ranking.
                    if key != "hybrid/flat" and key.startswith("hybrid/"):
                        base, label = results["hybrid/flat"], name + "/hybrid/flat"
                    elif key == "dense/flat" and model == "bge-m3":
                        base, label = mini_dense, "structure-minilm/dense/flat"
                    else:
                        base, label = reference, "structure-minilm/hybrid/flat"
                    if variant is not base:
                        report["comparisons"][name + "/" + key] = dict(reference=label, **paired(base, variant))
                if name == "structure-minilm":
                    mini_dense = results["dense/flat"]
                ir.write_json(out / (name + ".json"), dict(results=results, samples=samples, errors=errors))
                report["errors"].extend(dict(e, build=name) for e in errors)
                report["variants"][name] = dict(bundle_id=meta["bundle_id"], encoder=meta["dense"]["encoder"],
                    load_through_first_encode_ms=first_encode_ms, truncated_documents=meta["dense"]["truncated_documents"],
                    bytes=sum(p.stat().st_size for p in target.iterdir()), verify_ms=verify_ms,
                    dense_build_ms=None if reuse else elapsed * 1000,
                    chunks_per_second=None if reuse else stats["chunks"] / elapsed,
                    minilm_tokens_per_second=None if reuse else stats["tokens"] / elapsed,
                    results={key: {k: v for k, v in result.items() if k != "rows"} for key, result in results.items()})
        report["failure_rate"] = sum(e["turn"] > 0 for e in report["errors"]) / attempts
        report["timeouts"] = sum(e["error"] == "TimeoutError" for e in report["errors"])
        report["artifact_sha256"] = {p.name: checksum(p) for p in sorted(out.glob("*.json"))}
        if not report["errors"]:
            report["status"] = "complete"
        return report
    finally:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report["process_peak_bytes"] = peak if sys.platform == "darwin" else peak * 1024
        ir.write_json(out / "manifest.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=PILOT)
    parser.add_argument("--six", action="store_true", help="search the shared six-paper corpus")
    parser.add_argument("--reviewed-sha256", help="pinned checksum of a manually reviewed split")
    parser.add_argument("--reserved-after", type=Path, help="reserved only, requires the reviewed development manifest")
    parser.add_argument("--reuse", type=Path, help="reuse verified indexes from a compatible original run")
    parser.add_argument("--cache", type=Path, required=True, help="new or verified pilot extraction directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if run(**vars(args))["status"] != "complete":
        parser.exit(1, "Paper run failed. Review the manifest.\n")
