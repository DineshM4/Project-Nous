"""Write two MiniLM document vectors, or query them from a fresh offline process."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DOCUMENTS = [
    "A search index ranks passages from research papers by their relevance to a question.",
    "A baker leaves bread dough to rise before putting it in a hot oven.",
]


def check_vectors(rows, count):
    if rows.shape != (count, 384) or rows.dtype != np.float32:
        raise ValueError(f"Unexpected embedding shape or dtype: {rows.shape}, {rows.dtype}")
    if not np.isfinite(rows).all() or not np.allclose(np.linalg.norm(rows, axis=1), 1, atol=1e-5):
        raise ValueError("Expected finite L2-normalized vectors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vectors", type=Path, help="New document .npy file, or existing file with --query")
    parser.add_argument("--query", help="Encode this new query and score the two saved document vectors")
    args = parser.parse_args()

    start = perf_counter()
    model = SentenceTransformer(MODEL, revision=REVISION, device="cpu", local_files_only=True,
                                trust_remote_code=False)
    loaded = perf_counter()
    if args.query is None:
        vectors = model.encode_document(DOCUMENTS, normalize_embeddings=True, show_progress_bar=False)
        check_vectors(vectors, len(DOCUMENTS))
        with args.vectors.open("xb") as output:
            np.save(output, vectors, allow_pickle=False)
        result = {"documents": len(vectors)}
    else:
        documents = np.load(args.vectors, allow_pickle=False)
        check_vectors(documents, len(DOCUMENTS))
        vectors = model.encode_query([args.query], normalize_embeddings=True, show_progress_bar=False)
        check_vectors(vectors, 1)
        scores = documents @ vectors[0]
        result = {"top_document": DOCUMENTS[int(np.argmax(scores))], "scores": scores.tolist()}

    print(json.dumps({**result, "revision": REVISION, "shape": list(vectors.shape),
                      "norms": np.linalg.norm(vectors, axis=1).tolist(),
                      "load_seconds": round(loaded - start, 3),
                      "encode_and_io_seconds": round(perf_counter() - loaded, 3)}))


if __name__ == "__main__":
    main()
