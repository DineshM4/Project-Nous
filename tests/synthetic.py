"""Shared loopback client and vector checks for synthetic tests."""

from functools import partial
from math import isclose

import numpy as np
from fastapi.testclient import TestClient

from backend import dense
from backend.qdrant_index import TOL


local_client = partial(TestClient, base_url="http://127.0.0.1")


def unit_vectors(texts, *, query, contract):
    """Stand in for encoding when only publication or loading matters."""
    matrix = np.zeros((len(texts), contract["width"]), dtype=np.float32)
    matrix[:, 0] = 1
    return matrix, 0


def assert_exact_hits(reference, hits, k):
    """Check Qdrant against NumPy, allowing interchangeable IDs tied at the cutoff."""
    top = reference[:k]
    ids = {key for key, _ in hits}
    assert len(ids) == len(hits) == len(top)
    if top:
        cutoff = top[-1][1]
        assert {key for key, score in top if score > cutoff + TOL} <= ids
    scores = dict(reference)
    for (key, score), (_, ranked) in zip(hits, top, strict=True):
        assert isclose(score, scores[key], abs_tol=TOL, rel_tol=0)
        assert isclose(score, ranked, abs_tol=TOL, rel_tol=0)
