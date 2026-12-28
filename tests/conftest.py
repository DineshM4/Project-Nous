import shutil

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from backend import context
from backend.indexing import build_lexical
from backend.token_windows import TokenBudget
from ingestion.ingest_papers import FIXTURE
from ingestion.normalize import pdf_records


@pytest.fixture
def tmp_path(tmp_path):
    """Keep pytest's per-test allocation, but discard synthetic libraries on failure too."""
    try:
        yield tmp_path
    finally:
        shutil.rmtree(tmp_path)


@pytest.fixture
def lexical_bundle(tmp_path):
    target = tmp_path / "lexical"
    build_lexical(target, *pdf_records(FIXTURE))
    return target


@pytest.fixture
def toy_counter(monkeypatch):
    """Exercise budget decisions without a model cache."""
    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]",
                                                       special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    budget = TokenBudget(tok, 224)
    monkeypatch.setattr(context, "counter", lambda: budget)
    return budget.tokenizer


@pytest.fixture
def service(monkeypatch):
    """Run storage/HTTP fault injection without the optional SDK or a network connection."""
    import sys
    from types import SimpleNamespace
    from backend import qdrant_index
    from tests.synthetic import PointService

    models = SimpleNamespace(**{name: SimpleNamespace for name in (
        "VectorParams", "HnswConfigDiff", "OptimizersConfigDiff", "PointStruct",
        "Filter", "HasIdCondition", "FieldCondition", "MatchAny", "SearchParams")})
    monkeypatch.setitem(sys.modules, "qdrant_client", SimpleNamespace(models=models))
    instance = PointService()
    monkeypatch.setattr(qdrant_index, "client", lambda: instance)
    return instance
