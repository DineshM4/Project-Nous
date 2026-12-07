"""Offline encoders and the fixed query contract used by the index loader."""

import getpass
import hashlib
import re
import sys
import warnings
from contextlib import contextmanager

import numpy as np


QUERIES = {
    "retrieval_timing": "When does retrieval occur during training or inference?",
    "retrieval_unit": "What units of text does the method retrieve?",
    "evidence_use": "How does the generator incorporate retrieved evidence?",
    "training_requirements": "Which components are trained and what supervision is used?",
}
MODELS = {"fixture": ("fixture-token-hash-v1", 64), "gemini": ("gemini-embedding-001", 768)}
DOCUMENT = "RETRIEVAL_DOCUMENT"
QUERY = "RETRIEVAL_QUERY"


def embedding_contract(encoder):
    model, width = MODELS[encoder]
    return {
        "encoder": encoder, "model": model, "width": width, "normalization": "l2-float32",
        "document_task": DOCUMENT, "query_task": QUERY, "query_version": 1,
        "queries": [
            {"id": key, "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest()}
            for key, text in QUERIES.items()
        ],
    }


def fixture_vectors(texts, task):
    width = MODELS["fixture"][1]
    vectors = np.zeros((len(texts), width), dtype=np.float32)
    for row, text in enumerate(texts):
        for token in re.findall(r"\w+|[^\w\s]", text.casefold()):
            digest = hashlib.sha256(token.encode()).digest()
            vectors[row, int.from_bytes(digest[:4], "big") % width] += 1
    return vectors


@contextmanager
def offline_encoder(name):
    if name == "fixture":
        yield fixture_vectors
        return

    from google import genai
    from google.genai import types

    if not sys.stdin.isatty():
        raise ValueError("Gemini requires an interactive terminal for the hidden free-project key prompt")
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        key = getpass.getpass("Gemini Free project API key (hidden): ")
    if not key.strip():
        raise ValueError("empty Gemini API key")
    model, width = MODELS["gemini"]
    options = types.HttpOptions(base_url="https://generativelanguage.googleapis.com",
                                timeout=30_000, retry_options=types.HttpRetryOptions(attempts=1))
    with genai.Client(api_key=key, vertexai=False, enterprise=False, http_options=options) as client:
        def encode(texts, task):
            try:
                response = client.models.embed_content(
                    model=model, contents=texts,
                    config=types.EmbedContentConfig(task_type=task, output_dimensionality=width),
                )
                return [embedding.values for embedding in response.embeddings]
            except Exception as error:
                raise ValueError(f"Gemini embedding request failed ({type(error).__name__})") from None
        yield encode


def normalized(rows, count, width):
    values = np.asarray(rows, dtype=np.float32)
    if values.shape != (count, width):
        raise ValueError("encoder returned an incompatible matrix shape")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError("encoder returned a zero or non-finite vector")
    return values / norms
