import json
from collections import Counter

from backend.embeddings import QUERIES
from eval import cases
from eval.review_sample import paired_sample


def test_paired_sample_is_order_independent_and_includes_rare_labels():
    manifest = cases.SynthesisManifest.model_validate_json((cases.DATA / "synthesis_cases.json").read_bytes())
    selected = [c for c in manifest.cases if c.split == "final"]
    split = json.loads((cases.DATA / "retrieval_split.json").read_bytes())
    labels = {(p, d): {"answerability": "present"} for p in split["final"] for d in QUERIES}
    # Artificial labels exercise all three strata without using the private final worksheet.
    labels[split["final"][0], "retrieval_timing"] = {"answerability": "absent"}
    labels[split["final"][1], "evidence_use"] = {"answerability": "unresolved"}
    sample = paired_sample(selected, labels)
    assert sample == paired_sample(list(reversed(selected)), labels)
    picked = sample["cells_per_variant"]
    assert len({(r["case_id"], r["paper_version_id"], r["dimension_id"]) for r in picked}) == 16
    assert Counter(r["comparison_size"] for r in picked) == {2: 8, 3: 8}
    counts = sample["counts_per_variant"]
    assert sum(r["eligible"] for r in counts) == 96
    for row in counts:
        assert 0 < row["selected"] <= row["eligible"]
    assert {len(c.paper_version_ids) for c in selected if c.case_id in sample["synthesis_case_ids"]} == {2, 3}

    for label in labels.values():
        label["answerability"] = "present"
    only_present = paired_sample(selected, labels)
    assert len(only_present["cells_per_variant"]) == 16
    assert all(r["eligible"] == r["selected"] == 0 for r in only_present["counts_per_variant"]
               if r["answerability"] != "present")
