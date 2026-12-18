import json
import math
import sqlite3
from pathlib import Path

import pytest

from backend.indexing import build_lexical
from eval import ir
from ingestion import scifact
from ingestion.contracts import digest


def test_hand_worked_document_ranking():
    root = Path(__file__).parent / "fixtures/ir"
    relevant, ranking = {}, {}
    for line in (root / "qrels.txt").read_text().splitlines():
        q, _, doc, _ = line.split()
        relevant.setdefault(q, set()).add(doc)
    for line in (root / "run.trec").read_text().splitlines():
        q, _, doc, *_ = line.split()
        ranking.setdefault(q, []).append(doc)
    scores = [ir.score(ranking.get(q, []), labels) for q, labels in relevant.items()]
    # A has one of two positives at rank 2. B is exact. C has no result.
    discounted = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert [s["recall@10"] for s in scores] == [0.5, 1, 0]
    assert [s["ndcg@10"] for s in scores] == pytest.approx([discounted, 1, 0])
    assert [s["rr@10"] for s in scores] == [0.5, 1, 0]
    with pytest.raises(ValueError, match="zero-positive"):
        ir.score(["a"], set())


def test_parent_dedup_before_cutoff_and_binary_gain():
    hits = [{"document_id": doc, "passage_id": str(i), "score": 1.0} for i, doc in enumerate("AABC")]
    docs = ir.rank_documents(hits, 2)
    assert [(d["document_id"], d["passage_id"], d["rank"]) for d in docs] == [("A", "0", 1), ("B", "2", 2)]
    labels = {str(i) for i in range(11)}
    scores = ir.score(["0", "0", *map(str, range(1, 11))], labels)
    assert scores["recall@10"] == 10 / 11
    assert scores["ndcg@10"] == 1
    assert ir.score([*map(str, range(11))], {"10"})["hits"] == 0


def test_seeded_train_only_no_text_leaks():
    labels = {"train": {"1": {"a"}, "2": {"b"}, "3": {"c"}, "4": set(), "5": {"e"}}, "test": {"6": {"f"}}}
    queries = dict(zip("123456", ["repeat", "same", "same", "zero", "other", "repeat"]))
    ids = ir.select_train(queries, labels, 42)
    assert set(ids) == {"2", "5"}
    assert ids == ir.select_train(queries, labels, 42)


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    files = {
        "corpus.jsonl": b'{"_id":"a","title":"red","text":"blue"}\n{"_id":"b","title":"cat","text":"dog"}',
        "queries.jsonl": b'\n'.join(json.dumps({"_id": str(i), "text": text}).encode()
                                   for i, text in enumerate(("red", "dog", "nomatch", "unseen"))),
        "qrels/train.tsv": b"query-id\tcorpus-id\tscore\n0\ta\t1\n1\tb\t1\n2\ta\t1\n",
        "qrels/test.tsv": b"query-id\tcorpus-id\tscore\n3\tb\t1\n",
    }
    docs, passages = scifact.corpus_records(files["corpus.jsonl"])
    queries, labels, counts = scifact.judgments(files, docs)
    source = {"dataset_id": scifact.DATASET, "transform": scifact.TRANSFORM, "splits": counts,
              "archive_sha256": scifact.ARCHIVE_SHA256, "input_sha256": scifact.INPUT_SHA256}
    build_lexical(tmp_path / "bundle", source, docs, passages)
    monkeypatch.setattr(scifact, "read_inputs", lambda _: files)
    config = {"version": 1, "split": "train", "mode": "lexical", "seed": 42, "k": 10, "input": "unused",
              "bundle": str(tmp_path / "bundle"), "query_ids": ir.select_train(queries, labels, 42)}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return path


def test_repeat_and_no_overwrite(experiment, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    first, second = ir.run(experiment, a), ir.run(experiment, b)
    assert first["status"] == "complete"
    assert first["metrics"]["empty"] == 1
    assert first["metrics"]["recall@10"] == pytest.approx(2 / 3)
    assert first["latency"]["count"] == 9
    assert first["warmups"] == 3
    for key in ("config_sha256", "code_sha256", "lock_sha256", "bundle_id", "metrics"):
        assert first[key] == second[key]
    with pytest.raises(FileExistsError):
        ir.run(experiment, a)
    for name in ("metrics.tsv", "run.trec", "queries.jsonl"):
        assert (a / name).read_bytes() == (b / name).read_bytes()
    assert len((a / "run.trec").read_text().splitlines()) == 2


def test_query_failure_stays_in_denominator(experiment, tmp_path, monkeypatch):
    real_search = ir.search

    def failing(index, query, **kwargs):
        if query == "red":
            raise sqlite3.OperationalError("forced failure")
        return real_search(index, query, **kwargs)

    monkeypatch.setattr(ir, "search", failing)
    out = tmp_path / "failed"
    result = ir.run(experiment, out)
    assert result["status"] == "failed"
    assert result["metrics"] == {"queries": 3, "positive_pairs": 3, "failed": 1, "empty": 1,
                                 "underfilled": 3, "recall@10": 1 / 3, "ndcg@10": 1 / 3, "rr@10": 1 / 3}
    row = next(r for r in map(json.loads, (out / "queries.jsonl").read_text().splitlines()) if r["qid"] == "0")
    assert not row["ranking"] and row["errors"][0]["message"] == "forced failure"


@pytest.mark.parametrize("damage", ["test-id", "mismatched-index"])
def test_mixed_inputs_never_complete(experiment, tmp_path, monkeypatch, damage):
    out = tmp_path / "bad"
    if damage == "test-id":
        config = json.loads(experiment.read_bytes())
        config["query_ids"] = ["3"]
        experiment.write_text(json.dumps(config))
    else:
        monkeypatch.setattr(scifact, "TRANSFORM", "another-version")
    with pytest.raises(ValueError):
        ir.run(experiment, out)
    assert json.loads((out / "manifest.json").read_bytes())["status"] == "failed"


def check_published_scores(root, manifest, ids):
    import csv
    from statistics import fmean

    for name in ("metrics.tsv", "run.trec"):
        assert ir.checksum(root / name) == manifest["artifact_sha256"][name]
    with (root / "metrics.tsv").open() as stream:
        scores = list(csv.DictReader(stream, delimiter="\t"))
    assert [r["qid"] for r in scores] == ids
    assert sum(int(r["relevant"]) for r in scores) == manifest["metrics"]["positive_pairs"]
    for metric in ("recall@10", "ndcg@10"):
        assert fmean(float(r[metric]) for r in scores) == pytest.approx(manifest["metrics"][metric])
    return scores


def test_published_train_run_is_internally_consistent():
    root = ir.ROOT / "eval/scifact-lex"
    manifest = json.loads((root / "manifest.json").read_bytes())
    assert manifest["status"] == "complete"
    config = json.loads((ir.ROOT / "experiments/scifact-lex.json").read_bytes())
    assert manifest["config"] == config and manifest["config_sha256"] == digest(config)
    ids = config["query_ids"]
    assert len(set(ids)) == len(ids) == 100
    assert not {"871", "1291"}.intersection(ids)
    scores = check_published_scores(root, manifest, ids)
    assert ir.checksum(root / "latency.json") == manifest["artifact_sha256"]["latency.json"]
    ranking = {q: [] for q in ids}
    for line in (root / "run.trec").read_text().splitlines():
        q, _, doc, rank, value, _ = line.split()
        assert int(rank) == len(ranking[q]) + 1 and int(value) == 11 - int(rank)
        assert doc not in ranking[q]
        ranking[q].append(doc)
    assert all(len(ranking[r["qid"]]) == int(r["retrieved"]) for r in scores)
    samples = json.loads((root / "latency.json").read_bytes())
    assert [s["qid"] for s in samples] == ids * 3
    assert ir.latency(samples) == manifest["latency"]


@pytest.mark.parametrize(("split", "size"), [("train", 100), ("test", 300)])
def test_published_modes_share_selection_and_cutoff(split, size):
    name = "hybrid" if split == "train" else "test"
    frozen = json.loads((ir.ROOT / f"experiments/scifact-{name}.json").read_bytes())
    assert frozen["component_depth"] == 20 and frozen["rrf_constant"] == 60
    assert len(set(frozen["query_ids"])) == len(frozen["query_ids"]) == size
    if split == "train":
        assert frozen["query_ids"] == json.loads((ir.ROOT / "experiments/scifact-lex.json").read_bytes())["query_ids"]
    identities = set()
    for mode in ir.MODES:
        root = ir.ROOT / "eval/scifact-local" / split / mode
        report = json.loads((root / "manifest.json").read_bytes())
        assert report["status"] == "complete"
        expected = {**frozen, "mode": mode}
        if mode != "hybrid":
            del expected["component_depth"], expected["rrf_constant"]
        assert report["config"] == expected
        assert report["config_sha256"] == digest(expected)
        assert report["config"]["mode"] == mode and report["config"]["k"] == 10
        assert report["config"]["split"] == split
        assert report["latency"]["count"] == size * 3
        if mode != "lexical":
            assert report["encoding"]["count"] == size * 3
            assert not report["query_cache"]
        identities.add((report["bundle_id"], report["code_sha256"], report["lock_sha256"]))
        check_published_scores(root, report, frozen["query_ids"])
    assert len(identities) == 1


def test_partial_test_split_rejected(experiment, tmp_path):
    data = json.loads(experiment.read_bytes())
    data["split"] = "test"
    experiment.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="every positive test ID"):
        ir.run(experiment, tmp_path / "partial-test")


def test_inconsistent_branch_trace_fails_even_when_final_ranking_matches(experiment, tmp_path, monkeypatch):
    config = ir.Config.model_validate_json(experiment.read_bytes())
    config.query_ids = ["0"]
    branches = iter([1, 1, 2, 1])

    def changing(*args, **kwargs):
        return {"results": [], "branches": {"dense": [next(branches)]},
                "query_truncated": False, "timings_ms": {}}

    monkeypatch.setattr(ir, "search", changing)
    (_, rows, _, _), = ir.measure(None, {"0": "red"}, {"0": {"a"}}, config, ("dense",))
    assert rows[0]["errors"][0]["pass"] == 2
    assert "branches" not in rows[0] and rows[0]["metrics"]["recall@10"] == 0


def test_failed_warmup_invalidates_run_without_changing_measured_scores(experiment, tmp_path, monkeypatch):
    original = ir.search
    calls = 0

    def cold_failure(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise sqlite3.OperationalError("warmup failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(ir, "search", cold_failure)
    report = ir.run(experiment, tmp_path / "warmup")
    assert report["status"] == "failed"
    assert report["warmup_errors"] == [{"qid": report["config"]["query_ids"][0],
                                        "error": "OperationalError", "message": "warmup failed"}]
    assert report["metrics"]["failed"] == 0
    assert report["metrics"]["recall@10"] == pytest.approx(2 / 3)
    assert report["latency"]["count"] == 9


def test_rerank_comparison_rejects_changed_pool(experiment, monkeypatch):
    config = ir.Config.model_validate_json(experiment.read_bytes())
    config.query_ids = ["0"]

    def search(index, query, **settings):
        assert settings["top_k"] == 20 and settings["mode"] == "hybrid"
        return {"results": [{"passage_id": "a", "score": 1., "document_id": "a"}],
                "reranker": {"movements": [{"before_rank": 1, "passage_id": "b", "retrieval_score": 1.}]},
                "branches": {}, "timings_ms": {}, "query_truncated": False}

    monkeypatch.setattr(ir, "search", search)
    baseline, reranked = ir.measure(None, {"0": "red"}, {"0": {"a"}}, config, ("hybrid", "reranked"))
    assert baseline[1][0]["metrics"]["recall@10"] == 1
    assert reranked[1][0]["metrics"]["recall@10"] == 0
    assert "identical candidates" in reranked[1][0]["errors"][0]["message"]


def test_rank_scores_empty_runs_and_underfilled_pool(tmp_path):
    from eval import check_ir

    check_ir.toy()
    rows = ir.score_queries({"a": [], "b": []}, {"a": {"1"}, "b": {"2"}})
    assert all(row["rr@10"] == row["ndcg@10"] == row["recall@10"] == 0 for row in rows.values())
    # Twenty children can still yield fewer than ten unique parents.
    hits = [dict(passage_id=str(i), document_id=str(i % 9), score=1.) for i in range(20)]
    docs = ir.rank_documents(hits, 10)
    assert len(docs) == 9 and [r["rank"] for r in docs] == list(range(1, 10))
    summary = ir.aggregate([dict(ranking=docs, errors=[], metrics=ir.score([d["document_id"] for d in docs], {"0"}))], 10)
    assert summary["underfilled"] == 1 and summary["rr@10"] == 1
    path = tmp_path / "ranking"
    for lines in ["a Q0 d 1 0.99 test", "a Q0 d 1 10 test\na Q0 d 2 9 test", "b Q0 d 1 10 test"]:
        path.write_text(lines)
        with pytest.raises(ValueError):
            check_ir.read_ranks(path, ["a"], {"d"})


def test_new_export_replays_rr_and_rejects_score_drift(experiment, tmp_path):
    import csv
    from eval import check_ir
    from ir_measures import Qrel

    out = tmp_path / "run"
    manifest = ir.run(experiment, out)
    assert manifest["report_version"] == 2 and manifest["workload"] == "development"
    assert manifest["metrics"]["rr@10"] == pytest.approx(2 / 3)
    with (out / "metrics.tsv").open() as stream:
        scores = {row["qid"]: row for row in csv.DictReader(stream, delimiter="\t")}
    qrels = [Qrel("0", "a", 1), Qrel("1", "b", 1), Qrel("2", "a", 1)]
    check_ir.check(qrels, out / "run.trec", scores, manifest["metrics"])
    scores["2"]["rr@10"] = "1"
    with pytest.raises(ValueError, match="per-query"):
        check_ir.check(qrels, out / "run.trec", scores, manifest["metrics"])
