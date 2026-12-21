import shutil

import pytest

from backend import context
from tests.synthetic import build_fixture, toy_budget


# These synthetic tests import the frozen runners, which construct retired profiles
# at import time. test_archive.py runs all three in the pinned four-encoder checkout.
collect_ignore = ["test_paper_reports.py", "test_evidence_supplement.py", "test_evidence_held_out.py"]


@pytest.fixture
def tmp_path(tmp_path):
    """Keep pytest's per-test allocation, but discard synthetic libraries on failure too."""
    try:
        yield tmp_path
    finally:
        shutil.rmtree(tmp_path)


@pytest.fixture
def lexical_bundle(tmp_path):
    return build_fixture(tmp_path)


@pytest.fixture
def toy_counter(monkeypatch):
    """Exercise budget decisions in the lean profile without a model cache."""
    budget = toy_budget()
    monkeypatch.setattr(context, "counter", lambda: budget)
    return budget.tokenizer
