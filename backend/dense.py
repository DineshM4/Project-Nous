"""Pinned offline CPU encoders and exact cosine search."""

import json
from dataclasses import dataclass
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from threading import Lock

import numpy as np

from ingestion.contracts import MIGRATION_REQUIRED, RETIRED_ENCODERS, checksum, digest


MODEL_FILES = json.loads(Path(__file__).with_name("encoder_files.json").read_text())


def _profile(key, model, revision, width, limit, pooling, batch, *, query_prompt=""):
    files = MODEL_FILES[key]
    return dict(key=key, model=model, revision=revision, tokenizer_revision=revision,
                files=files, snapshot_sha256=digest(files), pooling=pooling, max_wordpieces=limit,
                document_prompt="", query_prompt=query_prompt, width=width, dtype="float32", normalization="l2",
                metric="cosine", device="cpu", batch_size=batch, weights="safetensors", weights_only=True)


MINILM = _profile("minilm", "sentence-transformers/all-MiniLM-L6-v2",
                  "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", 384, 256, "mean", 32)
BGE_BASE = _profile("bge-base", "BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
                    768, 512, "cls", 8,
                    query_prompt="Represent this sentence for searching relevant passages: ")
PROFILES = {p["key"]: p for p in (MINILM, BGE_BASE)}
_lock = Lock()
_loaded = None


class EncoderUnavailable(RuntimeError):
    """The pinned local encoder could not serve this request."""


class RetiredEncoder(ValueError):
    """The original bundle must be preserved for migration."""


class InputTooLong(ValueError):
    """The actual encoder input would be truncated."""


def profile(contract):
    key = contract.get("key") if isinstance(contract, dict) else None
    if key in RETIRED_ENCODERS:
        raise RetiredEncoder(MIGRATION_REQUIRED)
    expected = PROFILES.get(key)
    if expected is None or digest(contract) != digest(expected):
        raise ValueError("incompatible encoder contract")
    return expected


def snapshot(contract=MINILM):
    return checked_snapshot(profile(contract))


def checked_snapshot(spec):
    from huggingface_hub import snapshot_download

    directory = Path(snapshot_download(spec["model"], revision=spec["revision"],
                                       allow_patterns=list(spec["files"]), local_files_only=True))
    for name, expected in spec["files"].items():
        if checksum(directory / name) != expected:
            raise ValueError(f"incompatible {spec['key']} files")
    return directory


def available(contract=MINILM):
    try:
        return find_spec("sentence_transformers") is not None and snapshot(contract).is_dir()
    except (ImportError, OSError, ValueError):
        return False


def _load(encoder):
    """Load only a validated registry entry, under the encoding lock."""
    global _loaded
    from sentence_transformers import SentenceTransformer

    spec = PROFILES[encoder]
    key = digest(spec)
    if _loaded and _loaded[0] == key:
        return _loaded[1]
    _loaded = None
    path = checked_snapshot(spec)
    model = SentenceTransformer(str(path), device=spec["device"], local_files_only=True, trust_remote_code=False,
                                model_kwargs={"weights_only": True, "use_safetensors": True})
    # The pinned Sentence Transformers modules specify mean or CLS pooling.
    if (model.max_seq_length != spec["max_wordpieces"] or model.get_embedding_dimension() != spec["width"]
            or model[1].pooling_mode != spec["pooling"]):
        raise ValueError("incompatible encoder shape, limit or pooling")
    _loaded = (key, model.eval().float())
    return _loaded[1]


def check_vectors(values, count, width=MINILM["width"]):
    if not isinstance(values, np.ndarray) or values.shape != (count, width) or values.dtype != np.float32:
        raise ValueError("incompatible vector shape or dtype")
    if not np.isfinite(values).all() or not np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-5, rtol=0):
        raise ValueError("expected finite unit vectors")


def encode(texts, *, query, contract=MINILM):
    spec = profile(contract)
    if not texts or any(not t.strip() for t in texts):
        raise ValueError("empty encoder input")
    prompt = spec["query_prompt" if query else "document_prompt"]
    with _lock:
        try:
            model = _load(spec["key"])
            lengths = model.tokenizer([prompt + t for t in texts], truncation=False,
                                      padding=False, add_special_tokens=True, verbose=False)["input_ids"]
            if any(len(tokens) > spec["max_wordpieces"] for tokens in lengths):
                raise InputTooLong(f"{spec['key']} accepts at most {spec['max_wordpieces']} tokens including specials")
            batch = model.encode_query if query else model.encode_document
            vectors = batch(texts, prompt=prompt, batch_size=spec["batch_size"], normalize_embeddings=True,
                            show_progress_bar=False, convert_to_numpy=True)
            check_vectors(vectors, len(texts), spec["width"])
            return vectors, 0
        except InputTooLong:
            raise
        except Exception as exc:
            raise EncoderUnavailable(f"Check the local-model group and pinned {spec['key']} snapshot") from exc


@dataclass(frozen=True)
class DenseRows:
    vectors: np.ndarray
    ids: tuple[str, ...]
    positions: dict[str, int]
    document_ids: tuple[str, ...]

    def nearest(self, vector, limit, allowed=None):
        check_vectors(vector, 1, self.vectors.shape[1])
        ids, rows = self.ids, self.vectors
        if allowed is not None:
            ids = tuple(allowed)
            if not ids:
                return []
            rows = rows[[self.positions[key] for key in ids]]
        scores = rows @ vector[0]
        return sorted(zip(ids, scores.tolist(), strict=True), key=lambda h: (-h[1], h[0]))[:limit]


def alignment(ids, matrix, spec):
    """Bind each stable passage ID to the bytes of its own vector, independently of the file hash."""
    rows = digest([(key, sha256(row).hexdigest()) for key, row in zip(ids, matrix, strict=True)])
    # Preserve existing v3 digests. Bind new matrices to the full encoder even when widths coincide.
    return rows if spec == MINILM else digest([spec, rows])


def read_matrix(path, meta):
    info = meta["dense"]
    spec = profile(info["encoder"])
    if (type(info.get("truncated_documents")) is not int or info["truncated_documents"] != 0
            or info["records_sha256"] != meta["records_sha256"] or info["row_map_sha256"] != meta["row_map_sha256"]
            or info["chunks_sha256"] != meta["chunks_sha256"]):
        raise ValueError("incompatible dense manifest changed or rows misaligned")
    if checksum(path) != info["matrix_sha256"]:
        raise ValueError("dense matrix checksum mismatch")
    try:
        matrix = np.load(path, allow_pickle=False)
    except EOFError as exc:
        raise ValueError("incomplete dense matrix") from exc
    check_vectors(matrix, meta["passage_count"], spec["width"])
    matrix.setflags(write=False)
    return matrix
