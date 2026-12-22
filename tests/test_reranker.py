"""The default suite exercises the scoring contract without loading models."""

import os
from unittest.mock import Mock

import numpy as np
import pytest
from tests.synthetic import local_client

from backend import cli, indexing, reranker, retrieval
from backend.app import create_app
from ingestion.scifact import corpus_records


@pytest.mark.parametrize(("k", "pool"), [(1, 20), (21, 21), (50, 50)])
def test_fixed_pool_single_hydration_and_stable_ties(tmp_path, monkeypatch, k, pool):
    rows = [f'{{"_id":"{i:02}","title":"blue","text":"sky"}}'.encode() for i in range(55)]
    docs, passages = corpus_records(b"\n".join(rows))
    indexing.build_lexical(tmp_path / "bundle", {"dataset_id": "toy"}, docs, passages)
    fetch = Mock(wraps=retrieval._fetch_passages)
    scores = Mock(return_value=[-3.] * (pool - 1) + [-1.])
    monkeypatch.setattr(retrieval, "_fetch_passages", fetch)
    monkeypatch.setattr(reranker, "score", scores)
    with indexing.open_index(tmp_path / "bundle") as index:
        result = retrieval.search(index, " blue ", top_k=k, rerank=True)
    fetch.assert_called_once()
    scores.assert_called_once_with("blue", ["blue\nsky"] * pool)
    candidates = result["branches"]["lexical"]
    assert len(candidates) == len(fetch.call_args.args[1]) == pool
    trace = result["reranker"]
    assert trace["pool_size"] == pool
    assert [m["before_rank"] for m in trace["movements"]] == [pool, *range(1, pool)]
    assert [m["after_rank"] for m in trace["movements"]] == list(range(1, pool + 1))
    assert trace["movements"][0]["displacement"] == pool - 1
    assert trace["movements"][1]["displacement"] == -1
    assert trace["movements"][0]["retrieval_score"] == candidates[-1]["score"]
    assert len(result["results"]) == k and result["results"][0]["score"] == -1
    assert result["results"][0]["passage_id"] == candidates[-1]["passage_id"]
    assert result["timings_ms"]["rerank"] >= 0


def test_pair_tokenizer_includes_specials_and_checks_all_before_predict(monkeypatch):
    model = Mock()
    monkeypatch.setattr(reranker, "load", lambda: model)
    model.tokenizer.return_value = {"input_ids": [[1] * 512, [2] * 513]}
    with pytest.raises(reranker.PairTooLong, match="512"):
        reranker.score("q", ["short", "long"])
    model.tokenizer.assert_called_once_with(["q", "q"], ["short", "long"], add_special_tokens=True,
                                           padding=False, truncation=False, verbose=False)
    model.predict.assert_not_called()
    model.tokenizer.return_value = {"input_ids": [[1] * 512]}
    model.predict.return_value = np.array([-8.5])
    assert reranker.score("q", ["fits"]) == [-8.5]
    assert model.predict.call_args.args[0] == [("q", "fits")]
    for invalid in (np.nan, [np.inf], [np.nan], [0., 1.], [], [[0.]], [True]):
        model.predict.return_value = np.array(invalid)
        with pytest.raises(reranker.Unavailable, match="one finite"):
            reranker.score("q", ["fits"])


def test_lexical_cli_api_packing_and_failures(toy_counter, lexical_bundle, monkeypatch):
    model = Mock()
    monkeypatch.setattr(reranker, "load", model)
    config = {"bundle_alias": "fixture", "query": "inference training", "k": 1}
    with local_client(create_app({"fixture": lexical_bundle})) as api:
        original = api.post("/search", json=config).json()
        assert original["reranker"] is None and "rerank" not in original["timings_ms"]
        assert api.post("/search", json={**config, "rerank": 1}).status_code == 422
        model.assert_not_called()
        config["rerank"] = True
        model.side_effect = reranker.Unavailable("private path")
        response = api.post("/search", json=config)
        assert response.status_code == 503 and response.json()["error"]["code"] == "reranker_unavailable"
        assert "private path" not in response.text
        model.side_effect = None
        model.return_value.tokenizer.return_value = {"input_ids": [[0] * 513]}
        response = api.post("/search", json=config)
        assert response.status_code == 422 and response.json()["error"]["code"] == "pair_too_long"
        assert "512" in response.text
        monkeypatch.setattr(reranker, "score", lambda q, texts: list(map(float, range(len(texts)))))
        run = api.post("/search", json=config).json()
        assert run["config"]["rerank"] and run["reranker"]["movements"][0]["before_rank"] > 1
        assert run["results"][0]["passage_id"] != original["results"][0]["passage_id"]
        assert run["context"]["supplied_ids"] == [run["results"][0]["passage_id"]]
        empty = api.post("/search", json={**config, "query": "zzzzzz"}).json()
        assert empty["results"] == empty["reranker"]["movements"] == []
    args = cli.parse_args(["search", "--bundle", str(lexical_bundle), "--query", config["query"], "--rerank", "--top-k", "1"])
    assert cli.run(args)["reranker"] == run["reranker"]


@pytest.mark.skipif(os.getenv("NOUS_RERANK_TEST") != "1", reason="requires cached MiniLM cross-encoder")
@pytest.mark.optional
def test_pinned_cross_encoder_is_offline_and_returns_raw_logits():
    model = reranker.load()
    assert type(model.activation_fn).__name__ == "Identity"
    # One query token, three special tokens and up to 508 passage tokens.
    assert len(reranker.score("test", ["word " * 508])) == 1
    with pytest.raises(reranker.PairTooLong):
        reranker.score("test", ["word " * 509])
    scores = reranker.score("test", ["abc", "test"])
    assert scores[0] < 0 and scores[0] < scores[1]
    assert scores == reranker.score("test", ["abc", "test"])
