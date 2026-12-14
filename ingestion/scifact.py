"""Build a local lexical bundle from the pinned BEIR SciFact archive or extracted directory."""

import argparse
import csv
import hashlib
import json
import sqlite3
import warnings
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from backend.indexing import checksum
from backend.lexical_index import build_lexical
from ingestion.contracts import digest


ARCHIVE_SHA256 = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
INPUT_SHA256 = {
    "corpus.jsonl": "dec31c8182f3d744c7d2c09423756fd1d17cbef75808db13ba01cc0aab4d1ac6",
    "queries.jsonl": "8ff84a7c903f722981cd8d595c022660140c51867b27608a6d4910db86080313",
    "qrels/train.tsv": "a53f2114831916c096b6c37d9e54da68cef4efdcdbd5ed46533601af972acf1d",
    "qrels/test.tsv": "0864bb985e0ca2367ba217977e72004d549054b2b06666ed9d4825ac7c21284c",
}
DATASET = "beir-scifact"
TRANSFORM = "title-newline-abstract-v1"
# This rights record applies only to the checksummed distribution.
CREDIT = {
    "attribution": "SciFact (Wadden et al., 2020), BEIR distribution (Thakur et al., 2021)",
    "license": {"claims_and_annotations": "CC-BY-4.0", "abstract_database": "ODC-By-1.0",
                "source": "https://github.com/allenai/scifact/blob/master/LICENSE.md"},
    "reuse": "Local benchmark. Review the source and mirror terms before redistribution.",
}


def matches_release(source):
    return (source.get("dataset_id") == DATASET and source.get("transform") == TRANSFORM
            and source.get("archive_sha256") == ARCHIVE_SHA256 and source.get("input_sha256") == INPUT_SHA256)


def read_inputs(path):
    if path.is_dir():
        files = {name: (path / name).read_bytes() for name in INPUT_SHA256}
    else:
        if checksum(path) != ARCHIVE_SHA256:
            raise ValueError("SciFact archive checksum mismatch")
        with ZipFile(path) as archive:
            files = {name: archive.read("scifact/" + name) for name in INPUT_SHA256}
    for name, data in files.items():
        if hashlib.sha256(data).hexdigest() != INPUT_SHA256[name]:
            raise ValueError(f"SciFact input checksum mismatch: {name}")
    return files


def records(data, filename):
    seen = set()
    for i, line in enumerate(data.splitlines(), 1):
        row = json.loads(line)
        key = row["_id"]
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError(f"{filename}:{i}: empty or duplicate record ID")
        seen.add(key)
        yield key, row


def judgments(files, documents):
    """Validate split membership once and retain the positive document IDs for scoring."""
    queries = {}
    for key, row in records(files["queries.jsonl"], "queries.jsonl"):
        text = row["text"].strip()
        if not text:
            raise ValueError(f"missing query text for {key}")
        queries[key] = text
    relevant = {}
    splits = {}
    for split in ("train", "test"):
        filename = f"qrels/{split}.tsv"
        rows = csv.reader(files[filename].decode("utf-8").splitlines(), delimiter="\t")
        if next(rows, None) != ["query-id", "corpus-id", "score"]:
            raise ValueError(f"{filename}: invalid qrels header")
        seen = set()
        positives = {}
        for query, doc, score in rows:
            if query not in queries or doc not in documents:
                raise ValueError(f"{filename}: orphan judgment for {query}/{doc}")
            if (query, doc) in seen:
                raise ValueError(f"{filename}: duplicate judgment")
            seen.add((query, doc))
            positives.setdefault(query, set())
            if int(score) > 0:
                positives[query].add(doc)
        relevant[split] = positives
        histogram = Counter(map(len, positives.values()))
        splits[split] = {
            "queries": len(positives), "judgments": len(seen),
            "positive_pairs": sum(map(len, positives.values())),
            "positive_count_histogram": {str(n): count for n, count in sorted(histogram.items())},
        }
    train, test = relevant["train"].keys(), relevant["test"].keys()
    if train & test:
        raise ValueError("overlapping query split")
    if train | test != queries.keys():
        raise ValueError("SciFact queries and judged split IDs differ")
    test_texts = {queries[key] for key in test}
    overlap = sorted(key for key in train if queries[key] in test_texts)
    if overlap:
        warnings.warn(f"To avoid repeated test queries, exclude train IDs from tuning: {', '.join(overlap)}")
    return queries, relevant, splits


def split_counts(files, documents):
    return judgments(files, documents)[2]


def corpus_records(data):
    documents = {}
    passages = []
    for key, row in records(data, "corpus.jsonl"):
        title, abstract = row["title"], row["text"]
        if not title.strip() or not abstract.strip():
            raise ValueError(f"missing title or abstract for {key}")
        text = title + "\n" + abstract
        documents[key] = {**CREDIT, "title": title}
        passages.append({
            "document_id": key, "passage_id": digest([DATASET, ARCHIVE_SHA256, key, TRANSFORM, 0]),
            "text": text, "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "locator": {"kind": "dataset_record", "record_id": key, "release": ARCHIVE_SHA256,
                        "fields": {"title": [0, len(title)], "text": [len(title) + 1, len(text)]}},
        })
    return documents, passages


def build_scifact(path, output):
    files = read_inputs(path)
    documents, passages = corpus_records(files["corpus.jsonl"])
    splits = split_counts(files, documents)
    if len(documents) != 5183 or splits["test"]["queries"] != 300:
        raise ValueError("unexpected SciFact release counts")
    source = {"dataset_id": DATASET, "archive_sha256": ARCHIVE_SHA256, "input_sha256": INPUT_SHA256,
              "distribution": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
              "transform": TRANSFORM, "rights": CREDIT, "splits": splits}
    return build_lexical(output, source, documents, passages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    build = parser.add_subparsers(dest="command", required=True).add_parser("build")
    build.add_argument("--input", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(build_scifact(args.input, args.out), indent=2))
    except (ValueError, OSError, KeyError, sqlite3.Error) as exc:
        parser.exit(1, f"SciFact build failed: {exc}\n")


if __name__ == "__main__":
    main()
