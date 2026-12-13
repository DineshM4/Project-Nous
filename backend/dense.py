"""Optional CPU MiniLM and exact cosine search for verified v2 bundles."""

from dataclasses import dataclass
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from threading import Lock

import numpy as np

from .indexing import checksum


MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
WIDTH = 384
LIMIT = 256
BATCH = 32
FILES = ("model.safetensors", "config.json", "config_sentence_transformers.json", "modules.json",
         "sentence_bert_config.json", "1_Pooling/config.json", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "vocab.txt")
CONTRACT = {
    "model": MODEL, "revision": REVISION, "tokenizer_revision": REVISION,
    "snapshot_sha256": "0cfc83afb449f81d5535c4f5d76b097ee7074a09fdb02ad94ea5bb3c282e01f6",
    "pooling": "mean", "max_wordpieces": LIMIT, "document_prompt": "", "query_prompt": "",
    "width": WIDTH, "dtype": "float32", "normalization": "l2", "metric": "cosine",
}
_lock = Lock()


class EncoderUnavailable(RuntimeError):
    """The pinned local encoder could not serve this request."""


def snapshot():
    from huggingface_hub import snapshot_download

    from .lexical_index import digest

    directory = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True))
    if digest({name: checksum(directory / name) for name in FILES}) != CONTRACT["snapshot_sha256"]:
        raise ValueError("incompatible MiniLM files")
    return directory


def available():
    try:
        return find_spec("sentence_transformers") is not None and snapshot().is_dir()
    except (ImportError, OSError, ValueError):
        return False


@cache
def _load():
    from sentence_transformers import SentenceTransformer

    # Recheck the files at first use. The local cache can change after catalog startup.
    model = SentenceTransformer(str(snapshot()), device="cpu", local_files_only=True, trust_remote_code=False,
                                model_kwargs={"use_safetensors": True})
    if model.max_seq_length != LIMIT:
        raise ValueError("incompatible MiniLM truncation limit")
    return model.eval().float()


def check_vectors(values, count):
    if not isinstance(values, np.ndarray) or values.shape != (count, WIDTH) or values.dtype != np.float32:
        raise ValueError("incompatible MiniLM shape or dtype")
    if not np.isfinite(values).all() or not np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-5, rtol=0):
        raise ValueError("expected finite unit MiniLM vectors")


def encode(texts, *, query):
    # Serialize cold load and CPU inference. Never import the optional stack on lexical searches.
    with _lock:
        try:
            model = _load()
            lengths = model.tokenizer(texts, truncation=False, padding=False, verbose=False)["input_ids"]
            encode_batch = model.encode_query if query else model.encode_document
            vectors = encode_batch(texts, prompt="", batch_size=BATCH, normalize_embeddings=True,
                                   show_progress_bar=False, convert_to_numpy=True)
            check_vectors(vectors, len(texts))
            return vectors, sum(len(tokens) > LIMIT for tokens in lengths)
        except Exception as exc:
            raise EncoderUnavailable("Check the local-model group and pinned MiniLM snapshot") from exc


@dataclass(frozen=True)
class DenseRows:
    vectors: np.ndarray
    ids: tuple[str, ...]
    positions: dict[str, int]
    parents: tuple[str, ...]

    def nearest(self, vector, limit, allowed=None):
        check_vectors(vector, 1)
        ids, rows = self.ids, self.vectors
        if allowed is not None:
            ids = tuple(allowed)
            if not ids:
                return []
            rows = rows[[self.positions[key] for key in ids]]
        scores = rows @ vector[0]
        return sorted(zip(ids, scores.tolist(), strict=True), key=lambda h: (-h[1], h[0]))[:limit]


def read_rows(path, meta, ids, parents):
    info = meta["dense"]
    if (not isinstance(info, dict) or type(info.get("truncated_documents")) is not int
            or info["encoder"] != CONTRACT or info["records_sha256"] != meta["records_sha256"]
            or info["row_map_sha256"] != meta["row_map_sha256"]
            or not 0 <= info["truncated_documents"] <= len(ids)):
        raise ValueError("incompatible dense encoder or document fingerprint")
    if checksum(path) != info["matrix_sha256"]:
        raise ValueError("dense matrix checksum mismatch")
    try:
        matrix = np.load(path, allow_pickle=False)
    except EOFError as exc:
        raise ValueError("incomplete dense matrix") from exc
    check_vectors(matrix, len(ids))
    matrix.setflags(write=False)
    return DenseRows(matrix, ids, {key: i for i, key in enumerate(ids)}, parents)
