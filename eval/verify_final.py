"""Audit the published final counts against the original private runs, offline."""

import argparse
import json
from collections import Counter
from pathlib import Path

from backend.indexing import checksum
from eval.run import comparison_summary
from eval.scoring import retrieval_summary
from eval.cases import DATA, SynthesisManifest


def read(path):
    return json.loads(path.read_bytes())


def verify(work):
    result = read(DATA / "phase5/final_results.json")
    manifest = SynthesisManifest.model_validate_json((DATA / "synthesis_cases.json").read_bytes())
    cases = [c for c in manifest.cases if c.split == "final"]
    sample_path = work / "phase5-review/final-sample.json"
    sample = read(sample_path)
    if checksum(work / "phase5-review/final-source-ai.json") != sample["source_worksheet_sha256"]:
        raise ValueError("source worksheet differs from reviewed sample")
    for command in ("retrieval", "comparison"):
        folder = work / "phase5-final" / command
        freeze = read(DATA / f"phase5/final_{command}.json")
        if read(folder / "config.json") != freeze or checksum(sample_path) != freeze["sample_plan_sha256"]:
            raise ValueError(f"{command} configuration or sample mismatch")
        for name, expected in result["raw_artifact_sha256"][command].items():
            if checksum(folder / name) != expected:
                raise ValueError(f"{command}/{name} checksum mismatch")
        records = [json.loads(line) for line in (folder / "records.jsonl").read_text().splitlines()]
        for mode in freeze["modes"]:
            rows = [r for r in records if r["mode"] == mode]
            if command == "retrieval":
                summary = retrieval_summary({r["paper_version_id"]: r["scores"] for r in rows}, cases)
                published = result["retrieval"]["modes"][mode]
            else:
                summary = comparison_summary(rows)
                summary.pop("semantic_support")
                published = result["generation"]["modes"][mode]
                by_case = {r["case_id"]: r["response"] for r in rows}
                reviewed = {(r["case"], r["identity"]): r for r in result["review"]["claim_verdicts"]
                            if r["mode"] == mode}
                emitted = set()
                for unit in sample["cells_per_variant"]:
                    paper, dim = unit["paper_version_id"], unit["dimension_id"]
                    case_id = unit["case_id"]
                    for cell in by_case[case_id].get("cells", []):
                        if (cell["paper_version_id"], cell["dimension_id"], cell["status"]) == (paper, dim, "supported"):
                            emitted.add((case_id, f"{paper}/{dim}"))
                if emitted != reviewed.keys():
                    raise ValueError(f"{mode} sampled claim coverage mismatch")
                verdicts = Counter(r["support"] for r in reviewed.values())
                if dict(verdicts) != published["reviewed_sample"]["claim_verdicts"]:
                    raise ValueError(f"{mode} verdict counts mismatch")
            for field, value in summary.items():
                if published[field] != value:
                    raise ValueError(f"{mode} {field} differs from the published result")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="original private work directory")
    verify(parser.parse_args().work)
    print("Verified frozen runs, published scores and sampled claim coverage.")
