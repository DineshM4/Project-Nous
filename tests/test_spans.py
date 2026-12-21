from hashlib import sha256
from types import SimpleNamespace

import pytest

from backend.chunking import Slice
from eval import spans
from ingestion.contracts import digest


def test_union_touching_overlap_no_double_credit_and_distinct_copies():
    full = Slice("a", 0, 10)
    group = SimpleNamespace(alternatives=[[full]])
    blocks = [([Slice("a", 0, 5)], "same"), ([Slice("a", 5, 10)], "second"),
              ([Slice("a", 3, 8)], "third"), ([Slice("b", 0, 5)], "same")]
    result = spans.coverage([group], blocks)
    assert result["complete"] and result["group_recall"] == result["character_coverage"] == 1
    assert result["unique_chars"] == 15 and result["repeated_fraction"] == .25
    assert result["distinct_location_copies"] == 1


def test_alternatives_cannot_be_mixed_and_empty_is_not_a_perfect_score():
    first = SimpleNamespace(alternatives=[[Slice("a", 0, 2), Slice("a", 4, 6)], [Slice("b", 0, 4)]])
    other = SimpleNamespace(alternatives=[[Slice("a", 0, 2)]])
    result = spans.coverage([first, other], [([Slice("a", 0, 2), Slice("b", 2, 4)], "text")])
    assert result["groups"] == [False, True] and result["character_coverage"] == .5
    assert result["group_recall"] == .5 and not result["complete"]
    empty = spans.coverage([first], [])
    assert empty["group_recall"] == empty["character_coverage"] == 0
    assert empty["repeated_fraction"] is None
    control = spans.coverage([], [])
    assert control["complete"] is control["group_recall"] is control["character_coverage"] is None


def test_label_identity_pages_leakage_and_extraction_loss():
    key = digest("element")
    text = "αβ"
    pin = sha256(text.encode()).hexdigest()
    span = spans.Range(element_id=key, start=0, end=2, physical_page=3,
                       anchor=text, anchor_sha256=pin, range_sha256=pin)
    g = spans.Group(rationale="both characters", alternatives=[[span]])
    question = spans.Question(id="a", question="What?", split="development", paper="revision",
                              answerable=True, relevant_document_ids=[digest("doc")], sha256=pin,
                              extraction_id=digest("parser"), required_groups=[g], optional_ranges=[])
    element = SimpleNamespace(element_id=key, eligible=True, locations=[SimpleNamespace(page=3)], text=text)
    doc = SimpleNamespace(document_id=digest("doc"), sha256=pin, extraction_id=digest("parser"), elements=[element])
    papers = {"revision": doc}
    assert spans.validate([question], papers) == {"a": []}
    with pytest.raises(ValueError, match="duplicate"):
        spans.validate([question, question.model_copy(update={"id": "b", "question": "WHAT?"})], papers)
    with pytest.raises(ValueError, match="both splits"):
        spans.validate([question, question.model_copy(update={"id": "b", "split": "reserved", "question": "Why?"})], papers)
    with pytest.raises(ValueError, match="extraction changed"):
        spans.validate([question.model_copy(update={"extraction_id": digest("updated")})], papers)
    element.locations[0].page = 4
    with pytest.raises(ValueError, match="physical page"):
        spans.validate([question], papers)
    doc.elements = []
    assert spans.validate([question], papers) == {"a": [pin]}
    assert spans.coverage([g], [([Slice("foreign", 0, 2)], pin)])["group_recall"] == 0


def test_paper_protocol_pins_separate_splits_and_limits_pilot_to_development():
    import json
    from collections import Counter
    from ingestion.contracts import ROOT, checksum
    from eval import pilot

    path = ROOT / "experiments/paper-protocol.json"
    assert checksum(path) == "f814677412dbf60e7d7b29ae9c96dae536b8b39a944a1523a6a8afb4d9e353b8"
    protocol = json.loads(path.read_bytes())
    pins = {p["paper_version_id"]: p["pdf"]["pin"]
            for p in json.loads((ROOT / "corpus/manifest.json").read_bytes())["papers"]}
    papers = protocol["papers"]
    assert len({p["paper"].rsplit("v", 1)[0] for p in papers}) == len({p["sha256"] for p in papers}) == 6
    assert Counter(p["split"] for p in papers) == {"development": 3, "reserved": 3}
    assert len({p["topic"] for p in papers}) >= 2
    cfg = json.loads(pilot.CONFIG.read_bytes())
    assert len(cfg["papers"]) == 2
    for p in papers:
        pin = pins[p["paper"]]
        assert pin["sha256"] == p["sha256"] and 1 <= p["layout_review_page"] <= pin["page_count"]
        if p["paper"] in cfg["papers"]:
            assert p["split"] == "development" and cfg["papers"][p["paper"]]["sha256"] == p["sha256"]


def test_pilot_failure_denominator_and_warmup(monkeypatch):
    from eval import pilot

    questions = [SimpleNamespace(id="1", question="test", relevant_document_ids=["doc"], required_groups=[
        SimpleNamespace(alternatives=[[Slice("a", 0, 1)]])])]
    cfg = dict(k=5, context_tokens=1024)
    turns = iter(range(4))

    def search(*args, **kwargs):
        if next(turns) in (0, 2):
            raise TimeoutError()
        return dict(results=[], branches={}, mmr=None, reranker=None, query_truncated=False)

    def pack(*args, detailed=False):
        assert not detailed
        metric = spans.coverage(questions[0].required_groups, [([Slice("a", 0, 1)], "x")])
        return dict(before=metric, after=metric, tokens=10, packing_ms=0.1)

    monkeypatch.setattr(pilot.retrieval, "search", search)
    monkeypatch.setattr(pilot, "assess", pack)
    results, samples, errors = pilot.measure(None, cfg, questions, ["lexical"])
    assert len(samples) == 2 and [e["turn"] for e in errors] == [0, 2]
    assert results["lexical/flat"]["after"]["group_recall"] == 0
    assert results["lexical/flat"]["rows"][0]["failed"]


def test_paired_group_recall_includes_losses():
    from eval.pilot import paired

    def rows(values):
        return {"rows": [{"qid": str(i), "after": {"group_recall": v}} for i, v in enumerate(values)]}

    assert paired(rows([0, 1, .5]), rows([1, .5, .5])) == {
        "deltas": {"0": 1, "1": -.5, "2": 0}, "wins": 1, "losses": 1, "ties": 1}


def test_control_is_counted_but_has_no_relevance_or_paired_score(lexical_bundle, toy_counter):
    from backend.indexing import open_index
    from eval import pilot, check_papers

    with open_index(lexical_bundle) as index:
        pid, doc, text = index.db.execute("SELECT passage_id,document_id,text FROM chunks LIMIT 1").fetchone()
        query = text[:90]
        questions = [
            SimpleNamespace(id="positive", question=query, relevant_document_ids=[doc],
                            required_groups=[SimpleNamespace(alternatives=[[Slice(pid, 0, 1)]])]),
            SimpleNamespace(id="control", question="zzzzunmatchable", relevant_document_ids=[], required_groups=[]),
        ]
        cfg = dict(k=5, context_tokens=1024)
        results, samples, errors = pilot.measure(index, cfg, questions, ["lexical"])
        result = results["lexical/flat"]
        assert not errors and len(samples) == result["end_to_end"]["count"] == 6
        assert result["answerable"] == result["controls"] == 1
        assert result["documents"]["recall@5"] == 1
        assert result["after"]["group_recall"] == result["after"]["complete"] == 1
        row, control = result["rows"]
        assert control["after"]["group_recall"] is control["before"]["complete"] is None
        assert pilot.paired(result, result)["deltas"] == {"positive": 0}
        for q, r in zip(questions, result["rows"], strict=True):
            redacted = check_papers.replay(index, cfg, q, r, "flat")
            assert q.question not in str(redacted) and "qid" not in redacted
        with pytest.raises(ValueError, match="packing replay"):
            check_papers.replay(index, cfg, questions[0], dict(row, tokens=1), "flat")


def test_alternate_paper_must_be_named_and_judged():
    text = "evidence"
    sha = sha256(text.encode()).hexdigest()
    a, b = (SimpleNamespace(document_id=digest(i), sha256=digest([i]), extraction_id=digest(i),
            elements=[SimpleNamespace(element_id=digest(str(i)), eligible=True,
                                      locations=[SimpleNamespace(page=1)], text=text)]) for i in (0, 1))
    def span(i, paper):
        return spans.Range(paper=paper, element_id=digest(str(i)), start=0, end=len(text),
                           physical_page=1, anchor=text, anchor_sha256=sha, range_sha256=sha)

    group = spans.Group(rationale="equivalent sources", alternatives=[[span(0, None)], [span(1, "b")]])
    q = spans.Question(id="q", question="Where?", split="development", paper="a", sha256=a.sha256,
                       extraction_id=a.extraction_id, answerable=True, required_groups=[group],
                       relevant_document_ids=[a.document_id, b.document_id], optional_ranges=[])
    papers = {"a": a, "b": b}
    assert spans.validate([q], papers) == {"q": []}
    assert spans.coverage([group], [([Slice(digest("1"), 0, len(text))], sha)])["complete"]
    with pytest.raises(ValueError, match="judged documents"):
        spans.validate([q.model_copy(update={"relevant_document_ids": [a.document_id]})], papers)
    group.alternatives[1] = [span(0, "b")]
    with pytest.raises(ValueError, match="another paper"):
        spans.validate([q], papers)


def test_split_counts_and_provisional_guards(tmp_path):
    import json
    from eval import pilot
    from ingestion.contracts import checksum

    protocol = json.loads(pilot.PROTOCOL.read_bytes())
    cfg = pilot.settings(True)
    assert len(cfg["papers"]) == 6
    questions = [SimpleNamespace(split=p["split"], paper=p["paper"], answerable=i != 3)
                 for p in protocol["papers"] if p["split"] == "development" for i in range(4)]
    spans.check_split(questions, protocol, "development")
    for split, rows in (("reserved", questions), ("development", questions[:-1])):
        with pytest.raises(ValueError, match="split counts"):
            spans.check_split(rows, protocol, split)
    questions[3].answerable = True
    with pytest.raises(ValueError, match="split counts"):
        spans.check_split(questions, protocol, "development")
    path = tmp_path / "draft.json"
    path.write_text('{"status":"provisional","questions":[]}')
    with pytest.raises(ValueError, match="provisional reserved"):
        pilot.configuration(True, reserved_after=path)
    with pytest.raises(ValueError, match="separate full-corpus"):
        pilot.configuration(True, cfg["labels_sha256"])
    with pytest.raises(ValueError, match="reviewed split"):
        pilot.inputs(pilot.configuration(True, checksum(path)), path, tmp_path)
    with pytest.raises(ValueError, match="labels changed"):
        pilot.inputs(cfg, path, tmp_path)


def test_reserved_requires_matching_reviewed_development_and_disjoint_questions(tmp_path):
    from eval import pilot, ir
    path = tmp_path / "manifest.json"
    cfg = pilot.configuration(True, digest("development"))
    dev = dict(version=2, config=cfg, config_sha256=digest(cfg), status="complete", errors=[],
               question_ids=["dev"], question_hashes=[digest("a")], **pilot.identity())
    ir.write_json(path, dev)
    report = dict(dev, config=pilot.configuration(True, digest("held-out"), path),
                  question_ids=["held-out"], question_hashes=[digest("b")])
    pilot.check_development(path, report)
    for change in (dict(question_ids=["dev"]), dict(question_hashes=[digest("a")]),
                   dict(config=dict(report["config"], k=4)), dict(code_sha256=digest("other"))):
        with pytest.raises(ValueError, match="overlap"):
            pilot.check_development(path, dict(report, **change))
    ir.write_json(path, dict(dev, status="failed"))
    with pytest.raises(ValueError, match="development settings"):
        pilot.check_development(path, report)


def test_factorial_packing_reuses_ranks(lexical_bundle, toy_counter, monkeypatch):
    from backend import indexing
    from eval import pilot

    calls = []
    search = pilot.retrieval.search

    def counted(*args, **kwargs):
        calls.append(kwargs["mode"])
        return search(*args, **kwargs)

    monkeypatch.setattr(pilot.retrieval, "search", counted)
    with indexing.open_index(lexical_bundle) as index:
        query, = index.db.execute("SELECT text FROM chunks LIMIT 1").fetchone()
        control = SimpleNamespace(id="ctrl", question=query[:80], required_groups=[])
        results, samples, errors = pilot.measure(index, dict(k=5), [control], ["lexical"],
            policies=["flat", "parent"], budgets=[1024, 2048], warmups=1, passes=3)
    assert not errors and len(calls) == 4 and len(samples) == 12
    assert set(results) == {f"lexical/{p}/{b}" for p in ("flat", "parent") for b in (1024, 2048)}
    rows = [v["rows"][0] for v in results.values()]
    assert all(r["ranks"] == rows[0]["ranks"] and r["attempts"] for r in rows)
    assert all(r["after"]["group_recall"] is None for r in rows)
