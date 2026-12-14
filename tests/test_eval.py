import json
import subprocess
import sys
from collections import Counter

import pytest

from eval import cases, run, scoring


def read(name):
    return json.loads((cases.DATA / name).read_bytes())


@pytest.fixture
def inputs():
    split = read("retrieval_split.json")
    manifest = cases.SynthesisManifest.model_validate(read("synthesis_cases.json"))
    paper_ids = [paper["paper_version_id"] for paper in read("../corpus/manifest.json")["papers"]]
    return split, manifest, paper_ids


def test_manifest_uses_every_pair_and_triple_without_reusing_final_tasks(inputs):
    split, manifest, paper_ids = inputs
    cases.validate_cases(split, manifest, paper_ids)
    keys = {}
    for side in cases.SIDES:
        selections = [c.paper_version_ids for c in manifest.cases if c.split == side]
        assert Counter(map(len, selections)) == {2: 6, 3: 4}
        keys[side] = {(p, d) for group in selections for p in group for d in split["dimension_ids"]}
        assert len(keys[side]) == 16
    assert keys["development"].isdisjoint(keys["final"])


@pytest.mark.parametrize("substitute_revision", [False, True])
def test_retrieval_allocation_rejects_repeated_paper_family(inputs, substitute_revision):
    split, manifest, paper_ids = inputs
    paper = split["development"][0]
    split["final"][0] = paper.rsplit("v", 1)[0] + "v99" if substitute_revision else paper
    with pytest.raises(ValueError, match="repeated paper family"):
        cases.validate_cases(split, manifest, paper_ids)


def test_changing_comparison_partner_cannot_move_a_retrieval_task_across_splits(inputs):
    split, manifest, paper_ids = inputs
    final = next(c for c in manifest.cases if c.split == "final")
    final.paper_version_ids[0] = split["development"][0]
    with pytest.raises(ValueError, match="tasks outside assigned split"):
        cases.validate_cases(split, manifest, paper_ids)


@pytest.mark.parametrize("side", cases.SIDES)
def test_reversing_paper_order_cannot_create_a_new_combination(inputs, side):
    split, manifest, paper_ids = inputs
    first = manifest.cases[0]
    duplicate = cases.SynthesisCase(case_id="another-id", split=side,
                                    paper_version_ids=list(reversed(first.paper_version_ids)))
    manifest.cases.append(duplicate)
    with pytest.raises(ValueError, match="repeated unordered"):
        cases.validate_cases(split, manifest, paper_ids)


def test_duplicate_id_and_missing_combination(inputs):
    split, manifest, paper_ids = inputs
    removed = manifest.cases.pop()
    with pytest.raises(ValueError, match="missing final synthesis combination"):
        cases.validate_cases(split, manifest, paper_ids)
    removed.case_id = manifest.cases[0].case_id
    manifest.cases.append(removed)
    with pytest.raises(ValueError, match="duplicate synthesis case ID"):
        cases.validate_cases(split, manifest, paper_ids)


@pytest.mark.parametrize("side", cases.SIDES)
def test_source_review_cli_keeps_suggestions_separate_and_preserves_edits(tmp_path, side):
    path = tmp_path / "private" / "sources.json"
    command = [sys.executable, "-m", "eval.cases", "--worksheet", side, "--out", str(path)]
    subprocess.run(command, cwd=cases.DATA.parent, check=True)
    sheet = json.loads(path.read_bytes())
    tasks = sheet["tasks"]
    assert sheet["rubric"] == read("review_rubric.json")
    assert {(t["paper_version_id"], t["dimension_id"]) for t in tasks} == {
        (p, d) for p in read("retrieval_split.json")[side] for d in cases.QUERIES
    }
    assert len(tasks) == 16
    assert all(t["answerability"] is None and not t["reviewer"] for t in tasks)
    if side == "development":
        labels = read("development_evidence.json")
        assert sheet["suggestions_version"] == labels["version"]
        for task in tasks:
            paper = task["paper_version_id"]
            for fact, options in labels["papers"][paper][task["dimension_id"]].items():
                assert task["evidence_groups"][fact] == [
                    [{"page_block": ref, "range": labels["required_source_ranges"][paper][ref]}
                     for ref in option] for option in options
                ]
    else:
        assert sheet["suggestions_version"] is None
        assert all(t["evidence_groups"] == {} for t in tasks)

    path.write_text("review in progress")
    result = subprocess.run(command, cwd=cases.DATA.parent, capture_output=True, text=True)
    assert result.returncode != 0 and "worksheet already exists" in result.stderr
    assert path.read_text() == "review in progress"


@pytest.mark.parametrize("mutation, message", [
    ("paper", "unexpected, stale or duplicate"),
    ("pin", "unexpected, stale or duplicate"),
    ("duplicate", "unexpected, stale or duplicate"),
    ("pending", "documented verdict"),
    ("absence_with_spans", "only for present"),
    ("empty_alternative", "empty evidence alternative"),
    ("bad_range", "invalid raw source span"),
    ("missing_task", "every selected paper"),
])
def test_reviewed_worksheet_cannot_silently_change_denominators(mutation, message):
    from eval.scoring import reviewed_tasks

    corpus = cases.CorpusManifest.model_validate(read("../corpus/manifest.json"))
    split = read("retrieval_split.json")
    rubric = read("review_rubric.json")
    papers = [p for p in corpus.papers if p.paper_version_id in split["development"]]
    sheet = cases.source_worksheet("development", split, corpus, rubric)
    for row in sheet["tasks"]:
        row.update(answerability="unresolved", reviewer="test reviewer",
                   pages_examined="1–4", rationale="fixture ambiguity")
    row = sheet["tasks"][0]
    row.update(answerability="present", evidence_groups={"fact": [[{"page_block": "1:0", "range": [0, 1]}]]})
    assert len(reviewed_tasks(sheet, papers, rubric)) == 16
    if mutation == "paper":
        row["paper_version_id"] = split["final"][0]
    elif mutation == "pin":
        row["pdf_sha256"] = "0" * 64
    elif mutation == "duplicate":
        sheet["tasks"].append(row)
    elif mutation == "pending":
        row["answerability"] = None
    elif mutation == "absence_with_spans":
        row["answerability"] = "absent"
    elif mutation == "empty_alternative":
        row["evidence_groups"]["fact"] = [[]]
    elif mutation == "bad_range":
        row["evidence_groups"]["fact"][0][0]["range"] = [3, 3]
    else:
        sheet["tasks"].pop()
    with pytest.raises(ValueError, match=message):
        reviewed_tasks(sheet, papers, rubric)


def test_requirement_groups_need_a_complete_alternative():
    groups = {"joined": [["a", "b"]], "equivalents": [["b"], ["c"]]}
    assert scoring.matched(groups, {"a", "c"}) == {"equivalents"}
    assert scoring.matched(groups, {"a", "b", "c"}) == set(groups)


def test_supplied_tearag_second_stage_passage_satisfies_training_group():
    labels = read("development_evidence.json")
    paper = "2511.05385v2"
    groups = labels["papers"][paper]["training_requirements"]
    assert labels["required_source_ranges"][paper]["13:10"] == [0, 972]
    assert scoring.matched(groups, {"13:10"}) == {"SFT followed by process preference optimization"}


@pytest.mark.parametrize("damage, message", [
    ("held-out", "development papers"),
    ("dimension", "incomplete development task set"),
    ("groups", "expected evidence groups"),
    ("alternatives", "missing evidence group alternatives"),
    ("option", "empty evidence alternative"),
    ("range", "missing source range"),
    ("invalid", "invalid source range"),
    ("corpus", "different release"),
])
def test_development_scoring_rejects_invalid_labels(monkeypatch, damage, message):
    from types import SimpleNamespace

    labels = read("development_evidence.json")
    index = SimpleNamespace(metadata={"blocks_sha256": labels["blocks_sha256"]})
    paper = next(iter(labels["papers"]))
    tasks = labels["papers"][paper]
    if damage == "held-out":
        labels["papers"][read("retrieval_split.json")["final"][0]] = tasks
    elif damage == "dimension":
        del tasks["retrieval_timing"]
    elif damage == "groups":
        tasks["retrieval_timing"] = {}
    elif damage == "alternatives":
        tasks["retrieval_timing"] = {"g": []}
    elif damage == "option":
        tasks["retrieval_timing"] = {"g": [[]]}
    elif damage == "range":
        tasks["retrieval_timing"] = {"g": [["missing"]]}
    elif damage == "invalid":
        labels["required_source_ranges"][paper]["4:16"] = [4, 4]
    else:
        labels["blocks_sha256"] = "wrong"

    def read_inputs(path):
        if path.name == "development_evidence.json":
            return labels
        return json.loads(path.read_bytes())

    monkeypatch.setattr(run, "read", read_inputs)
    with pytest.raises(ValueError, match=message):
        run.dataset(SimpleNamespace(split="dev", labels=None), index)
