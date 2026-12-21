import pytest

from backend.indexing import build_lexical
from ingestion.ingest_papers import FIXTURE
from ingestion.normalize import pdf_records


# These synthetic tests import the frozen runners, which construct retired profiles
# at import time. test_archive.py runs all three in the pinned four-encoder checkout.
collect_ignore = ["test_paper_reports.py", "test_evidence_supplement.py", "test_evidence_held_out.py"]


@pytest.fixture
def lexical_bundle(tmp_path):
    target = tmp_path / "lexical"
    build_lexical(target, *pdf_records(FIXTURE))
    return target


@pytest.fixture
def toy_counter(monkeypatch):
    """Exercise budget decisions in the lean profile without a model cache."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from backend import context, token_windows

    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]",
                                                       special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    budget = token_windows.TokenBudget(tok, 224)
    monkeypatch.setattr(context, "counter", lambda: budget)
    return tok
