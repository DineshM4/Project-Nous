"""Local fixtures shared by pytest and the lean Playwright server."""

from tokenizers import Tokenizer, models, pre_tokenizers, processors

from backend.indexing import build_lexical
from backend.token_windows import TokenBudget
from ingestion.ingest_papers import FIXTURE
from ingestion.normalize import pdf_records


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
