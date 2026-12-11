"""Offline fixture walkthrough and bounded live checks on approved development papers."""

import argparse
import getpass
import json
import logging
import sys
import warnings
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

from ingestion.cli import build_bundle, verify_bundle

from . import context, indexing
from .comparison import PROMPT_VERSION, compare
from .evidence import validate_model_output
from .generation import MODEL, TIMEOUT_MS, GenerationFailure, GenerationReply, gemini_provider
from .schemas import ComparisonInput, ErrorEnvelope, SupportedCell


FIXTURES = indexing.ROOT / "tests/fixtures/comparisons"
LIVE_SELECTION = ComparisonInput(paper_version_ids=["2112.04426v3", "2310.11511v1"])


def _fixture(name):
    return json.loads((FIXTURES / f"{name}.json").read_bytes())


def _output(response):
    return context.serialize({key: response[key] for key in ("cells", "synthesis")})


def walkthrough(index):
    complete, abstention = _fixture("complete"), _fixture("abstention")
    selection = ComparisonInput(paper_version_ids=complete["paper_version_ids"])
    request_id = _fixture("error")["error"]["request_id"]

    def replay(raw):
        return compare(index, selection, provider=lambda _: GenerationReply(raw, {}), request_id=request_id)

    result = replay(_output(complete))
    if result.model_dump(mode="json") != complete:
        raise ValueError("complete response differs from the shared fixture")
    cell = result.cells[0]
    evidence = next(record for record in result.evidence if record.block_id == cell.evidence_ids[0])

    # Withhold one actual passage to demonstrate both valid abstention and an invalid citation.
    packed = json.loads(context.assemble(index, selection.paper_version_ids)["context"])
    withheld = complete["cells"][-1]["evidence_ids"][0]
    beta = packed["papers"][-1]
    beta["blocks"] = [block for block in beta["blocks"] if block["id"] != withheld]
    limited = context.serialize(packed)
    for response, expected in ((abstention, abstention), (complete, _fixture("error"))):
        checked = validate_model_output(index, selection, supplied_context=limited,
                                        model_output=_output(response), request_id=request_id)
        if checked.model_dump(mode="json") != expected:
            raise ValueError("withheld-evidence response differs from the shared fixture")

    invalid = replay(context.serialize(_fixture("invalid-citation")))
    if invalid.model_dump(mode="json") != _fixture("error"):
        raise ValueError("invalid reference did not yield the shared error envelope")

    def timeout(_):
        raise GenerationFailure("provider_timeout")
    failed = compare(index, selection, provider=timeout, request_id=request_id)
    if not isinstance(failed, ErrorEnvelope) or failed.error.code != "provider_timeout":
        raise ValueError("expected a provider timeout")
    return {"mode": "offline_fixture", "complete_cells": len(result.cells),
            "example": {"claim": cell.claim, **evidence.model_dump(mode="json")},
            "withheld_block_id": withheld, "abstention": abstention["cells"][-1],
            "invalid_citation": invalid.model_dump(mode="json"), "provider_error": failed.model_dump(mode="json")}


def _credential(message="One Gemini generation request using approved RETRO and Self-RAG passages."):
    if not sys.stdin.isatty():
        raise ValueError("run live mode in an interactive Terminal")
    print(message)
    if input("Confirm the key belongs to a Free project with no linked billing account. Type FREE: ").strip() != "FREE":
        raise ValueError("Free project confirmation required")
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        key = getpass.getpass("Gemini key (hidden): ").strip()
    if not key:
        raise ValueError("empty credential")
    return key


def live_sample(index, approved, provider, request_id, *, selection=None):
    selection = selection or LIVE_SELECTION
    started = monotonic()
    report = {"mode": "live", "request_id": request_id, "started_at": datetime.now(UTC).isoformat(),
              "model": MODEL, "prompt_version": PROMPT_VERSION, "retrieval_mode": context.DEFAULT_MODE,
              "paper_version_ids": selection.paper_version_ids, "timeout_ms": TIMEOUT_MS,
              "output_token_limit": context.OUTPUT_LIMIT, "provider_calls": 0, "reported_usage": None}
    def audited(request):
        if report["provider_calls"]:
            raise ValueError("live sample already submitted")
        papers = json.loads(request.context)["papers"]
        if [p["paper_version_id"] for p in papers] != selection.paper_version_ids:
            raise ValueError("unexpected live selection")
        supplied = []
        for paper in papers:
            for block in paper["blocks"]:
                key = block["id"]
                source = approved.get(key)
                start, end = block["span"]
                if (source is None or source["paper_version_id"] != paper["paper_version_id"]
                        or not 0 <= start < end <= len(source["text"])
                        or source["text"][start:end] != block["text"]):
                    raise ValueError("outgoing passage differs from approved release")
                supplied.append({"paper_version_id": paper["paper_version_id"], "block_id": key, "span": [start, end]})
        report["supplied"] = supplied
        report["provider_calls"] += 1
        try:
            reply = provider(request)
        except GenerationFailure as failure:
            report["failure_detail"] = failure.detail
            report["reported_usage"] = failure.usage or None
            raise
        report["reported_usage"] = reply.usage or None
        return reply

    try:
        result = compare(index, selection, provider=audited, request_id=request_id)
    except Exception:
        # Preserve the dispatch count on local failures without persisting exception text.
        report["status"] = "local_failure"
        return report
    finally:
        report["elapsed_ms"] = round((monotonic() - started) * 1000)
    if isinstance(result, ErrorEnvelope):
        report["status"] = result.error.code
        if result.error.code == "invalid_model_output" and "failure_detail" not in report:
            report["failure_detail"] = "matrix_validation"
    else:
        report["status"] = "success"
        report["cells"] = [
            {"paper_version_id": cell.paper_version_id, "dimension_id": cell.dimension_id, "status": cell.status,
             "evidence_ids": cell.evidence_ids if isinstance(cell, SupportedCell) else []}
            for cell in result.cells
        ]
        report["synthesis_claims"] = len(result.synthesis or [])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fixture", "live", "live-check"])
    parser.add_argument("--data-root", type=Path, default=indexing.ROOT, help="checkout containing pinned PDFs and work bundles")
    args = parser.parse_args(argv)
    if args.mode == "fixture":
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = FIXTURES / "sources/manifest.json"
            build_bundle(manifest, folder / "corpus", root=indexing.ROOT)
            indexing.build_index(folder / "corpus/blocks.jsonl", folder / "index", "fixture", fixture_manifest=manifest)
            with indexing.open_index(folder / "index", expected_encoder="fixture") as index:
                print(json.dumps(walkthrough(index), indent=2))
        return 0

    # Never print provider body text or SDK diagnostics in the credential-bearing CLI.
    if (args.data_root / "corpus/manifest.json").read_bytes() != (indexing.ROOT / "corpus/manifest.json").read_bytes():
        raise ValueError("data-root corpus manifest differs from this checkout")
    logging.disable(logging.CRITICAL)
    work = args.data_root / "work"
    release = verify_bundle(work / "phase1-release", root=args.data_root, release=True)
    checked = json.loads(release["report.json"])
    blocks = map(json.loads, release["blocks.jsonl"].splitlines())
    approved = {block["block_id"]: block for block in blocks}
    with indexing.open_index(work / "phase2-release", expected_encoder="gemini") as index:
        if any(index.metadata[k] != checked[k] for k in ("manifest_sha256", "blocks_sha256")):
            raise ValueError("release index does not match verified corpus")
        selections = [LIVE_SELECTION]
        folder = work / "phase3-smoke"
        if args.mode == "live-check":
            selections.append(ComparisonInput(paper_version_ids=[*LIVE_SELECTION.paper_version_ids, "2403.14403v2"]))
            folder = work / "generation-check"
        key = _credential(f"{len(selections)} sequential Gemini request(s) using approved development passages.")
        folder.mkdir(exist_ok=True)
        ok = True
        with gemini_provider(key) as provider:
            for selection in selections:
                request_id = uuid4().hex
                path = folder / f"{request_id}.json"
                with path.open("x") as output:
                    report = live_sample(index, approved, provider, request_id, selection=selection)
                    json.dump(report, output, indent=2)
                    output.write("\n")
                ok = ok and report["status"] == "success"
                print(f"{len(selection.paper_version_ids)} papers: {report['status']}. Redacted trace: {path}")
        return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyboardInterrupt, EOFError):
        sys.exit("Smoke run interrupted.")
    except Exception as error:
        sys.exit(f"Smoke run stopped ({type(error).__name__}).")
