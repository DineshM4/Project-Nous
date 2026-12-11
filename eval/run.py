"""Run retrieval or comparison benchmarks and retain evidence for independent review.

Offline example with an existing three-paper synthetic comparison index:
    python -m eval.run comparison --split fixture --bundle work/fixture-index --out work/check

For dev, --bundle defaults to work/phase2-release. --labels accepts a completed
source worksheet; dev defaults to the versioned, provisional development labels.
For final, supply --labels, --sample-plan and --freeze. Add --prepare-freeze
to write the configuration without running it; omit it to verify and execute.
Use a new output directory for each run. A partial records.jsonl retains
completed attempts if a run stops before summary.json is written.
"""

import argparse
import getpass
import hashlib
import json
import sqlite3
import sys
import warnings
from collections import Counter
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from time import monotonic
from uuid import uuid4

from backend import comparison, context, generation, indexing, retrieval
from backend.embeddings import QUERIES
from backend.schemas import ComparisonInput, ErrorEnvelope
from eval import cases, scoring
from ingestion.contracts import CorpusManifest


ROOT = indexing.ROOT
FIXTURES = ROOT / "tests/fixtures/comparisons"


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def dataset(args, index):
    fixture = args.split == "fixture"
    corpus_path = FIXTURES / "sources/manifest.json" if fixture else ROOT / "corpus/manifest.json"
    corpus = CorpusManifest.model_validate_json(corpus_path.read_bytes())
    rubric = read(cases.DATA / "review_rubric.json")
    side = "development" if args.split == "dev" else args.split
    if fixture:
        pair = read(FIXTURES / "complete.json")["paper_version_ids"]
        selected = [cases.SynthesisCase(case_id="fixture-pair", split="development", paper_version_ids=pair)]
        split = {"fixture": pair, "dimension_ids": list(QUERIES)}
    else:
        split = read(cases.DATA / "retrieval_split.json")
        manifest = cases.SynthesisManifest.model_validate_json((cases.DATA / "synthesis_cases.json").read_bytes())
        cases.validate_cases(split, manifest, [p.paper_version_id for p in corpus.papers])
        selected = [case for case in manifest.cases if case.split == side]
    papers = [p for p in corpus.papers if p.paper_version_id in split[side]]
    if args.labels:
        sheet = read(args.labels)
        if sheet["split"] != side:
            raise ValueError("worksheet split mismatch")
    elif fixture:
        sheet = cases.source_worksheet(side, split, corpus, rubric)
        # Each synthetic paper has four short method sentences on page one, in fixed question order.
        sentence_ends = {"synthetic-alpha-v1": (62, 46, 74, 84),
                         "synthetic-beta-v1": (59, 49, 56, 104)}
        for row in sheet["tasks"]:
            dim = row["dimension_id"]
            block = list(QUERIES).index(dim) + 1
            end = sentence_ends[row["paper_version_id"]][block - 1]
            row.update(answerability="present", reviewer="synthetic fixture", pages_examined="1",
                       rationale="one method sentence per question",
                       evidence_groups={dim: [[{"page_block": f"1:{block}", "range": [0, end]}]]})
    elif side == "development":
        pilot = read(cases.DATA / "development_evidence.json")
        if pilot["blocks_sha256"] != index.metadata["blocks_sha256"]:
            raise ValueError("development pilot refers to a different release")
        sheet = cases.source_worksheet(side, split, corpus, rubric, pilot)
        for row in sheet["tasks"]:
            row.update(answerability="present", reviewer=pilot["reviewer"], pages_examined="Versioned development source ranges",
                       rationale=f"Provisional development labels v{pilot['version']}")
    else:
        raise ValueError("final evaluation requires adjudicated source labels")
    labels = scoring.reviewed_tasks(sheet, papers, rubric)
    if not fixture:
        # Tie each canonical block, its paper, and its text to the checked-in release approvals.
        expected = {(p.paper_version_id, b.block_id): b.content_sha256 for p in corpus.papers
                    if p.public_reuse.bundle_text == p.public_reuse.displayed_excerpts == "allowed"
                    for b in p.public_reuse.approved_blocks}
        actual = {}
        for owner, key, raw in index.db.execute("SELECT paper_version_id, block_id, canonical FROM blocks"):
            block = json.loads(raw)
            if (owner, key) != (block["paper_version_id"], block["block_id"]):
                raise ValueError("index canonical identity mismatch")
            actual[owner, key] = hashlib.sha256(block["text"].encode()).hexdigest()
        if actual != expected or not actual:
            raise ValueError("index differs from approved release passages")
    return split, selected, labels, sheet, corpus_path


def compare_case(index, case, mode, provider, labels):
    request = ComparisonInput(paper_version_ids=case.paper_version_ids)
    started = monotonic()
    request_id = uuid4().hex
    record = {"request_id": request_id, "case_id": case.case_id, "mode": mode,
              "paper_version_ids": case.paper_version_ids, "provider_calls": 0, "usage": None,
              "citations": None, "traces": [], "timings_ms": {}}
    times = record["timings_ms"]

    def measured(request):
        record["provider_calls"] += 1
        before = monotonic()
        try:
            reply = provider(request)
        except generation.GenerationFailure as error:
            record["failure_detail"] = error.detail
            record["usage"] = error.usage or None
            raise
        finally:
            times["generation"] = (monotonic() - before) * 1000
        record["usage"] = reply.usage or None
        record["raw_output"] = reply.text
        return reply

    try:
        packed = context.assemble(index, case.paper_version_ids, mode)
        times["packing"] = (monotonic() - started) * 1000
        record.update(traces=packed["papers"], supplied_context=packed["context"])
        result = comparison.compare_packed(index, request, packed["context"], provider=measured,
                                           request_id=request_id, started=started)
        record["status"] = result.error.code if isinstance(result, ErrorEnvelope) else "success"
        record["response"] = result.model_dump(mode="json")
        if record["status"] == "invalid_model_output" and "raw_output" in record:
            record["failure_detail"] = "matrix_validation"
    except (ValueError, KeyError, sqlite3.Error, OSError) as error:
        record.update(status="local_failure", error_type=type(error).__name__, response={})
    times["total"] = (monotonic() - started) * 1000
    if "packing" in times:
        times["preflight_and_validation"] = times["total"] - times["packing"] - times.get("generation", 0)
    if "raw_output" in record:
        record["citations"] = scoring.citation_counts(record["raw_output"], record["traces"])
    record["cell_outcomes"] = scoring.outcome_counts(case.paper_version_ids, labels, record["response"])
    return record


def comparison_summary(records):
    outcomes = Counter()
    usage = Counter()
    valid = emitted = 0
    for row in records:
        outcomes.update(row["cell_outcomes"])
        usage.update(row["usage"] or {})
        if row["citations"] is not None:
            valid += row["citations"]["numerator"]
            emitted += row["citations"]["denominator"]
    times = [r["timings_ms"]["total"] for r in records]
    absent = sum(n for key, n in outcomes.items() if key.startswith("absent/"))
    return {
        "failure_rate": scoring.fraction(sum(r["status"] != "success" for r in records), len(records)),
        "status_counts": dict(Counter(r["status"] for r in records)),
        "cell_outcomes": dict(outcomes), "correct_abstention": scoring.fraction(outcomes["absent/insufficient_evidence"], absent),
        "citation_validity": scoring.fraction(valid, emitted),
        "zero_reference_outputs": sum(r["citations"] is not None and not r["citations"]["denominator"] for r in records),
        "unmeasurable_reference_counts": sum(r["citations"] is None for r in records),
        "provider_calls": sum(r["provider_calls"] for r in records),
        "calls_without_reported_usage": sum(r["provider_calls"] for r in records if r["usage"] is None),
        "reported_tokens": dict(usage), "elapsed_ms": {"count": len(times), "median": median(times),
                                                       "min": min(times), "max": max(times)},
        "semantic_support": "awaiting claim review",
    }


def execute(index, args, split, selected, labels, modes, provider, emit):
    by_mode = {}
    if args.command == "retrieval":
        for mode in modes:
            scores = {}
            failures = 0
            for paper in split["development" if args.split == "dev" else args.split]:
                start = monotonic()
                row = {"mode": mode, "paper_version_id": paper}
                try:
                    section, trace = context.pack_paper(index, paper, mode)
                    row["packing_ms"] = (monotonic() - start) * 1000
                    row.update(trace=trace, supplied_section=section)
                    scores[paper] = scoring.score_paper(index, trace, labels)
                    row["status"] = "success"
                except (ValueError, KeyError, sqlite3.Error, OSError) as error:
                    failures += 1
                    row.update(status="local_failure", error_type=type(error).__name__)
                    # Failed attempts earn no hits; retain their gold denominators.
                    scores[paper] = {
                        d: {"answerability": labels[paper, d]["answerability"],
                            "groups": sorted(labels[paper, d]["groups"]), "indexed": None,
                            "ranked": [], "retained": [], "supplied": []} for d in QUERIES
                    }
                row.update(elapsed_ms=(monotonic() - start) * 1000, scores=scores[paper])
                emit(row)
            by_mode[mode] = scoring.retrieval_summary(scores, selected)
            by_mode[mode]["paper_failure_rate"] = scoring.fraction(failures, len(scores))
    else:
        rows = {mode: [] for mode in modes}
        for position, case in enumerate(selected):
            # Alternate dispatch order while comparing identical paper orders and prompts.
            for mode in (modes if position % 2 == 0 else list(reversed(modes))):
                record = compare_case(index, case, mode, provider, labels)
                emit(record)
                rows[mode].append(record)
        by_mode = {mode: comparison_summary(records) for mode, records in rows.items()}
    return by_mode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("retrieval", "comparison"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--split", required=True, choices=["dev", "final", "fixture"])
        cmd.add_argument("--out", required=True, type=Path)
        cmd.add_argument("--bundle", type=Path, default=ROOT / "work/phase2-release")
        cmd.add_argument("--labels", type=Path)
        cmd.add_argument("--sample-plan", type=Path, help="predeclared review method, units and seed")
        cmd.add_argument("--freeze", type=Path, help="configuration for this benchmark command")
        cmd.add_argument("--prepare-freeze", action="store_true", help="write freeze only; no measurements")
        if name == "retrieval":
            cmd.add_argument("--modes", default=",".join(retrieval.MODES))
            cmd.add_argument("--top-k", type=int, choices=[retrieval.MAX_HITS], default=retrieval.MAX_HITS)
        else:
            cmd.add_argument("--baseline", choices=retrieval.MODES, default="lexical")
            cmd.add_argument("--variant", choices=retrieval.MODES, default="dense")
    args = parser.parse_args(argv)
    modes = args.modes.split(",") if args.command == "retrieval" else [args.baseline, args.variant]
    if not set(modes) <= set(retrieval.MODES) or len(modes) != len(set(modes)):
        parser.error("supply distinct lexical, dense or hybrid modes")
    if args.prepare_freeze and args.freeze is None:
        parser.error("--prepare-freeze requires --freeze")
    if args.split == "final" and not (args.freeze and args.sample_plan and args.labels):
        parser.error("final runs require --labels, --sample-plan and --freeze")

    fixture = args.split == "fixture"
    start = monotonic()
    with indexing.open_index(args.bundle, expected_encoder="fixture" if fixture else "gemini") as index:
        open_ms = (monotonic() - start) * 1000
        split, selected, labels, sheet, corpus_path = dataset(args, index)
        config = {
            "command": args.command, "split": args.split, "modes": modes, "case_ids": [c.case_id for c in selected],
            "retrieval_split_sha256": digest(split), "cases_sha256": digest([c.model_dump() for c in selected]),
            "labels_sha256": digest(sheet), "rubric_sha256": digest(sheet["rubric"]),
            "label_source": "worksheet" if args.labels else ("synthetic" if fixture else f"provisional development v{sheet['suggestions_version']}"),
            "corpus_sha256": indexing.checksum(corpus_path), "index_sha256": digest(index.metadata),
            "blocks_sha256": index.metadata["blocks_sha256"], "embedding": index.metadata["embedding"],
            "top_k": retrieval.MAX_HITS, "rrf_depth": retrieval.RRF_DEPTH, "rrf_constant": retrieval.RRF_CONSTANT,
            "paper_limit": context.PAPER_LIMIT, "request_limit": context.REQUEST_LIMIT, "count_rule": context.COUNT_RULE,
            "output_limit": context.OUTPUT_LIMIT, "model": "fixture-replay" if fixture else generation.MODEL,
            "prompt_sha256": digest(comparison.INSTRUCTIONS), "schema_sha256": digest(comparison.generation_schema()),
            "scoring_sha256": indexing.checksum(Path(scoring.__file__)), "query_sha256": digest(QUERIES),
            "implementation_sha256": {str(path.relative_to(ROOT)): indexing.checksum(path) for path in (
                Path(__file__).resolve(), cases.DATA / "score_context.py", ROOT / "backend/comparison.py",
                ROOT / "backend/retrieval.py", ROOT / "backend/context.py", ROOT / "backend/generation.py",
                ROOT / "backend/evidence.py")},
            "sample_plan_sha256": indexing.checksum(args.sample_plan) if args.sample_plan else None,
        }
        if args.prepare_freeze:
            write_json(args.freeze, config)
            return
        if args.freeze and config != read(args.freeze):
            raise ValueError("run differs from frozen configuration")
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out / "config.json", config)
        provider = nullcontext(None)
        if args.command == "comparison":
            if fixture:
                from backend.app import fixture_provider
                provider = nullcontext(fixture_provider("complete"))
            else:
                if not sys.stdin.isatty():
                    raise ValueError("live generation needs an interactive terminal and a Free-project key")
                count = len(modes) * len(selected)
                print(f"Up to {count} Gemini calls. Use the approved Free project with no linked billing.")
                with warnings.catch_warnings():
                    warnings.simplefilter("error", getpass.GetPassWarning)
                    key = getpass.getpass("Gemini Free-project key (hidden): ")
                provider = generation.gemini_provider(key)
        with provider as generate, (args.out / "records.jsonl").open("x", encoding="utf-8") as records:
            def emit(row):
                records.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                records.flush()
            summary = execute(index, args, split, selected, labels, modes, generate, emit)
        write_json(args.out / "summary.json", {"completed_at": datetime.now(UTC).isoformat(),
                                               "index_open_ms": open_ms, "modes": summary})


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, sqlite3.Error) as error:
        sys.exit(f"Evaluation stopped: {error}")
