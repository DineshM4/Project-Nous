"""Compare live Qdrant hits with NumPy, allowing ties at the cutoff."""

from math import isfinite

from backend import qdrant_index as db


def fidelity(reference, hits, k, *, exact=False):
    """Compare against the exact top k, including any additional ties at the cutoff."""
    n = min(k, len(reference))
    if not n:
        if hits:
            raise ValueError("nonempty results for empty selection")
        return None
    cutoff = reference[n - 1][1]
    top = {key for key, _ in reference[:n]}
    required = {key for key, score in reference[:n] if score > cutoff + db.TOL}
    boundary = {key for key, score in reference if abs(score - cutoff) <= db.TOL}
    ids = {key for key, _ in hits}
    if len(ids) != len(hits) or len(hits) > n:
        raise ValueError("invalid result set")
    adjusted = len(required & ids) + min(n - len(required), len(boundary & ids))
    if exact:
        expected = dict(reference)
        for (key, score), (_, rank_score) in zip(hits, reference):
            if (not isfinite(score) or key not in expected or abs(score - expected[key]) > db.TOL
                    or abs(score - rank_score) > db.TOL):
                raise ValueError("exact parity failure")
        if adjusted != n:
            raise ValueError("exact parity failure")
    return {"overlap": len(top & ids) / n, "adjusted": adjusted / n, "ambiguous": len(boundary) > n - len(required)}
