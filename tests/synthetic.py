"""Synthetic PDF, tokenizer and loopback API fixtures for local tests."""

from functools import partial

from fastapi.testclient import TestClient

from tokenizers import Tokenizer, models, pre_tokenizers, processors

from backend.indexing import build_lexical
from backend.token_windows import TokenBudget
from ingestion.ingest_papers import FIXTURE
from ingestion.normalize import pdf_records


local_client = partial(TestClient, base_url="http://127.0.0.1")


def build_fixture(root):
    target = root / "lexical"
    build_lexical(target, *pdf_records(FIXTURE))
    return target


def toy_budget():
    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]",
                                                       special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    return TokenBudget(tok, 224)
