"""Phase 7B. Offline, reviewed six-paper comparisons. No publication or model downloads."""

import argparse
import json
import os
import platform
import resource
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from backend import chunking, dense, indexing, snapshot, token_windows
from ingestion.contracts import checksum, digest
from . import check_papers, ir, pilot


# One shared lexical snapshot for A. Its MiniLM build is also the lightweight baseline for B.
SHARED = "mini-structure-224"
PRIMARY = "bge-structure-512"
CHUNKS = {
    SHARED: chunking.ChunkConfig(),
    PRIMARY: chunking.ChunkConfig(profile="bge-m3"),
    "bge-structure-256": chunking.ChunkConfig(profile="bge-m3", limit=256),
    "bge-structure-768": chunking.ChunkConfig(profile="bge-m3", limit=768, parent_limit=2048),
    "bge-fixed-512": chunking.ChunkConfig(profile="bge-m3", preset="fixed"),
    "bge-sliding-512": chunking.ChunkConfig(profile="bge-m3", preset="sliding"),
    "bge-semantic-512-t55": chunking.ChunkConfig(profile="bge-m3", preset="semantic", threshold=0.55),
    "bge-semantic-512-t70": chunking.ChunkConfig(profile="bge-m3", preset="semantic", threshold=0.70),
}
BUDGETS = (1024, 2048)
LABELS = {
    "development": "80667f33cb8acfdddc1f56819c0c9fe14ec84131c2d56de94a6e88397bdf71a9",
    "reserved": "7558aa472e6b86264b22f5917c2f2723f816024d20b5d5e48e7722576191bff5",
}


def identity():
    return ir.run_identity("eval/pilot.py", "eval/spans.py", "eval/check_papers.py", "eval/native.py",
                           "ingestion/ingest_papers.py", "ingestion/library.py")


def builds(names):
    yield SHARED, "minilm"
    for name in names:
        yield name, "bge-m3"


def frozen(root, extra=None):
    path = root / "development" / "manifest.json"
    report = json.loads(path.read_bytes())
    names = [SHARED, PRIMARY]
    if extra and extra not in names:
        names.append(extra)
    if (report["status"] != "complete" or report["errors"] or report["config"]["split"] != "development"
            or report["config"]["labels_sha256"] != LABELS["development"]
            or any(report[k] != v for k, v in identity().items()) or not set(names) <= CHUNKS.keys()
            or any(checksum(path.parent / (tag.replace("/", "-") + ".json")) != data["artifact_sha256"]
                   for tag, data in report["variants"].items())
            or report["config"]["profiles"] != {k: v.model_dump() for k, v in CHUNKS.items()}):
        raise ValueError("incomplete or changed development run")
    return dict(development_sha256=checksum(path), names=names, reserved_sha256=LABELS["reserved"],
                exposed=True, bundles={f"{n}/{m}": report["variants"][f"{n}/{m}"]["bundle_id"]
                                       for n, m in builds(names)})


def freeze(root, extra=None):
    plan = frozen(root, extra)
    with (root / "freeze.json").open("x") as stream:
        json.dump(plan, stream, indent=2)


def run(root, cache, labels, split):
    validation = split == "reserved"
    previous = root / "development" / "manifest.json" if validation else None
    cfg = pilot.configuration(True, LABELS[split], previous)
    cfg.update(profiles={k: v.model_dump() for k, v in CHUNKS.items()}, budgets=list(BUDGETS),
               backend="numpy", methods=["dense", "hybrid"], rerank=False, filters=[], exposed_reserved=True)
    # Keep the original six-paper protocol pins and ranking controls, replace its chunk settings.
    for key in ("presets", "limit", "semantic_threshold", "mmr_lambda"):
        del cfg[key]
    names = list(CHUNKS)
    if validation:
        plan = json.loads((root / "freeze.json").read_bytes())
        names = plan["names"]
        if plan != frozen(root, names[-1]):
            raise ValueError("development freeze changed")
    papers, questions, losses = pilot.inputs(cfg, labels, cache)
    ids = [q.id for q in questions]
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    out = root / split
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    report = dict(version=2, config=cfg, config_sha256=digest(cfg), status="failed", **identity(),
                  platform=platform.platform(), python=platform.python_version(), cpu_count=os.cpu_count(),
                  versions={k: version(k) for k in ("numpy", "torch", "sentence-transformers", "transformers",
                                                   "tokenizers", "ir-measures", "pytrec-eval-terrier")},
                  threads={k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
                  counter_sha256=token_windows.TOKENIZER_SHA256, question_ids=ids,
                  question_hashes=[digest(" ".join(q.question.casefold().split())) for q in questions],
                  extraction_losses=losses, passes=3, warmups=10, builds={}, variants={}, comparisons={}, errors=[])
    if validation:
        pilot.check_development(previous, report)
        report.update(freeze_sha256=checksum(root / "freeze.json"))
    import psutil

    process = psutil.Process()
    traces, unit_cache, reference = [], {}, {}
    try:
        for name, model in builds(names):
            tag = name + "/" + model
            print(split, tag, flush=True)
            target = root / "development" / (name + "-" + model)
            settings = CHUNKS[name]
            if not validation:
                lexical = out / name
                if name not in report["builds"]:
                    report["builds"][name] = pilot.build(papers, settings.preset, cfg, lexical, settings=settings,
                                                          unit_cache=unit_cache)
                start = perf_counter()
                indexing.add_dense(lexical, target, model)
                elapsed = perf_counter() - start
            with indexing.open_index(target) as index:
                meta = index.manifest
                info = meta["dense"]
                if (info["encoder"] != dense.PROFILES[model] or info["truncated_documents"]
                        or any(snapshot.inspection(index.db, d.document_id) != d for d in papers.values())
                        or meta["source"]["boundaries"] != settings.boundaries(settings.budget())
                        or validation and meta["bundle_id"] != plan["bundles"][tag]):
                    raise ValueError("unverified model, source, boundaries or bundle")
                record = dict(bundle_id=meta["bundle_id"], encoder=info["encoder"], truncated_documents=0,
                              chunks_sha256=meta["chunks_sha256"], row_map_sha256=meta["row_map_sha256"],
                              bytes=sum(p.stat().st_size for p in target.iterdir()))
                if not validation:
                    stats = report["builds"][name]
                    if stats["chunks_sha256"] != meta["chunks_sha256"]:
                        raise ValueError("different encoder inputs")
                    record.update(dense_build_ms=1000 * elapsed, chunks_per_second=stats["chunks"] / elapsed)
                mapping = pilot.mapped_groups(index, questions)
                results, samples, errors = pilot.measure(index, cfg, questions, cfg["methods"], budgets=BUDGETS)
                artifact = out / (name + "-" + model + ".json")
                data = dict(results=results, samples=samples, errors=errors)
                ir.write_json(artifact, data)
                report["errors"].extend(errors)
                if errors:
                    raise ValueError("failed or truncated queries, see private trace")
                record.update(artifact_sha256=checksum(artifact), mappings=mapping,
                              results={k: {f: v for f, v in r.items() if f != "rows"} for k, r in results.items()})
                record["resident_mib"] = process.memory_info().rss / 1024 ** 2
                record["process_peak_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
                    1024 ** 2 if sys.platform == "darwin" else 1024)
                report["variants"][tag] = record
                traces.extend(check_papers.checked_variants(index, cfg, questions, tag, data, record, mapping))
                for key, result in results.items():
                    if model == "minilm":
                        reference[key] = result
                    else:
                        report["comparisons"][tag + "/" + key] = pilot.paired(reference[key], result)
                print(meta["passage_count"], "chunks, packed group recall",
                      results["hybrid/flat/1024"]["after"]["group_recall"], flush=True)
                ir.write_json(out / "manifest.json", report)
        report["status"] = "complete"
    finally:
        ir.write_json(out / "manifest.json", report)
    ir.write_json(out / "summary.json", dict(version=2, dataset="papers", split=split, provisional=False,
        manifest_sha256=checksum(out / "manifest.json"), labels_sha256=cfg["labels_sha256"], papers=len(papers),
        k=cfg["k"], losses=[len(losses[q]) for q in ids], variants=traces))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["development", "freeze", "reserved"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--extra", choices=list(CHUNKS)[2:])
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.root, args.extra)
    elif args.cache and args.labels and not args.extra:
        run(args.root, args.cache, args.labels, args.action)
    else:
        parser.error("provide --cache and --labels for each run, --extra only at freeze")
