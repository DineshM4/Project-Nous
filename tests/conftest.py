import shutil

import pytest

from backend import context
from tests.synthetic import build_fixture, toy_budget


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
    """Exercise budget decisions without a model cache."""
    budget = toy_budget()
    monkeypatch.setattr(context, "counter", lambda: budget)
    return budget.tokenizer
