"""Optional offline cross-encoder over an already hydrated candidate pool."""

from functools import cache
from threading import Lock

import numpy as np

from ingestion.contracts import digest
from . import dense


KEY = "ms-marco-MiniLM-L6-v2"
SPEC = dict(key=KEY, model=f"cross-encoder/{KEY}", revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
            max_wordpieces=512, activation="identity", device="cpu", batch_size=8,
            snapshot_sha256=digest(dense.MODEL_FILES[KEY]))
_lock = Lock()


class Unavailable(RuntimeError):
    """A requested rerank cannot be served."""


class PairTooLong(ValueError):
    """Reject the entire pool before any pair is clipped."""


@cache
def load():
    try:
        return _load()
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise Unavailable("Check the local-model group and pinned MiniLM cross-encoder files.") from exc


def _load():
    from sentence_transformers import CrossEncoder
    from torch.nn import Identity

    directory = dense.checked_snapshot(dict(SPEC, files=dense.MODEL_FILES[KEY]))
    model = CrossEncoder(str(directory), device=SPEC["device"], local_files_only=True, trust_remote_code=False,
                         activation_fn=Identity(), model_kwargs={"use_safetensors": True, "weights_only": True})
    if model.num_labels != 1 or model.max_seq_length != SPEC["max_wordpieces"]:
        raise ValueError("incompatible cross-encoder")
    return model.eval().float()


def score(query, passages):
    with _lock:
        model = load()
        try:
            if not passages:
                return []
            queries = [query] * len(passages)
            pairs = model.tokenizer(queries, passages, add_special_tokens=True, padding=False,
                                    truncation=False, verbose=False)["input_ids"]
            if any(len(tokens) > SPEC["max_wordpieces"] for tokens in pairs):
                raise PairTooLong("MiniLM accepts at most 512 tokens per query and passage including separators. "
                                  "Disable reranking or rebuild with smaller chunks.")
            logits = model.predict(list(zip(queries, passages, strict=True)), batch_size=SPEC["batch_size"],
                                   show_progress_bar=False, convert_to_numpy=True)
        except PairTooLong:
            raise
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise Unavailable("MiniLM cross-encoder scoring failed.") from exc
    if (not isinstance(logits, np.ndarray) or logits.shape != (len(passages),)
            or logits.dtype.kind != "f" or not np.isfinite(logits).all()):
        raise Unavailable("Expected one finite cross-encoder score per passage.")
    return logits.tolist()


def reorder(query, hits, pool_size):
    logits = score(query, [hit["text"] for hit in hits])
    ordered = sorted(zip(hits, logits, strict=True), key=lambda pair: (-pair[1], pair[0]["rank"]))
    results, movements = [], []
    for rank, (hit, logit) in enumerate(ordered, 1):
        movements.append(dict(passage_id=hit["passage_id"], before_rank=hit["rank"], after_rank=rank,
                              displacement=hit["rank"] - rank, retrieval_score=hit["score"], score=logit))
        results.append(dict(hit, rank=rank, score=logit))
    return results, dict(SPEC, pool_size=pool_size, movements=movements)
