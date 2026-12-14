import pytest

from backend.indexing import build_lexical
from ingestion.ingest_papers import FIXTURE
from ingestion.normalize import pdf_records


@pytest.fixture
def lexical_bundle(tmp_path):
    target = tmp_path / "lexical"
    build_lexical(target, *pdf_records(FIXTURE))
    return target
