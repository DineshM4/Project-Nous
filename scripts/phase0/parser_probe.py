"""Disposable Phase 0 parser probe. Run outside pytest's global Docling stub.

Writes previews and measurements, not production canonical blocks. RSS limits
are polled safeguards; macOS does not provide a portable hard RSS limit here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def worker(args):
    from importlib.metadata import version
    import resource

    started = time.monotonic()
    root = Path(args.repo).resolve()
    manifest = json.loads((root / "docs/phase0/pilot-manifest.json").read_text())
    paper = next(p for p in manifest["papers"] if p["arxiv_id"] == args.paper)
    source = root / paper["input_path"]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == paper["sha256"], "Input checksum mismatch"
    output = Path(args.output).resolve()
    first, last = (map(int, args.pages.split(":")) if args.pages else (1, paper["pdf_page_count"]))
    assert 1 <= first <= last <= paper["pdf_page_count"]
    blocks = []
    config = {}
    if args.parser == "pymupdf":
        import pymupdf

        parser_version = version("pymupdf")
        config = {"sort": False, "text_flags": "library defaults", "ocr": False}
        ready = time.monotonic()
        with pymupdf.open(source) as doc:
            for page_no in range(first, last + 1):
                page = doc[page_no - 1]
                for item in page.get_text("blocks", sort=False):
                    x0, y0, x1, y1, text, block_no, kind = item
                    if kind == 0 and text.strip():
                        blocks.append({"ordinal": len(blocks), "text": text, "label": "text", "pages": [page_no], "bbox": [x0, y0, x1, y1], "native_block_no": block_no})
        markdown = "\n\n".join(b["text"] for b in blocks)
        status = "success"
    else:
        import torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
        from docling.datamodel.accelerator_options import AcceleratorOptions
        from docling.datamodel.settings import settings
        from docling.document_converter import DocumentConverter, PdfFormatOption

        settings.perf.doc_batch_size = 1
        settings.perf.doc_batch_concurrency = 1
        settings.perf.page_batch_size = 1
        settings.perf.elements_batch_size = 1
        settings.inference.compile_torch_models = False
        options = PdfPipelineOptions(
            do_ocr=False, do_table_structure=args.tables,
            do_code_enrichment=False, do_formula_enrichment=False,
            do_picture_classification=False, do_picture_description=False,
            generate_page_images=False, generate_picture_images=False,
            generate_parsed_pages=False, images_scale=1.0,
            ocr_batch_size=1, layout_batch_size=1, table_batch_size=1,
            queue_max_size=1, document_timeout=args.timeout,
            accelerator_options=AcceleratorOptions(device="cpu", num_threads=2),
        )
        options.table_structure_options.mode = TableFormerMode.FAST
        config = options.model_dump(mode="json", serialize_as_any=True)
        config["probe_table_mode"] = "fast" if args.tables else "disabled"
        cache = Path.home() / ".cache/huggingface/hub"
        config["cached_model_revisions"] = {
            "docling-layout-heron": (cache / "models--docling-project--docling-layout-heron/refs/main").read_text().strip(),
        }
        if args.tables:
            config["cached_model_revisions"]["docling-models-v2.3.0"] = (cache / "models--docling-project--docling-models/refs/v2.3.0").read_text().strip()
        converter = DocumentConverter(allowed_formats=[InputFormat.PDF], format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
        ready = time.monotonic()
        result = converter.convert(source, page_range=(first, last), raises_on_error=True)
        status = result.status.value
        doc = result.document
        for item, level in doc.iterate_items():
            text = getattr(item, "text", "")
            if not text and getattr(item, "label", None) == "table":
                text = item.export_to_markdown(doc=doc)
            if text.strip():
                blocks.append({"ordinal": len(blocks), "text": text, "label": str(item.label), "pages": sorted({p.page_no for p in item.prov}), "provenance": [p.model_dump(mode="json") for p in item.prov], "self_ref": item.self_ref, "level": level})
        markdown = doc.export_to_markdown()
        write_json(output / "document.json", doc.export_to_dict())
        parser_version = version("docling")
    ended = time.monotonic()
    write_json(output / "blocks.json", blocks)
    (output / "preview.md").write_text(markdown)
    write_json(output / "worker-result.json", {
        "parser": args.parser, "parser_version": parser_version, "paper": args.paper,
        "sha256": paper["sha256"], "page_range": [first, last], "status": status,
        "import_and_setup_seconds": ready - started, "conversion_export_seconds": ended - ready,
        "worker_seconds": ended - started, "block_count": len(blocks),
        "text_characters": sum(len(b["text"]) for b in blocks),
        "pages_with_blocks": sorted({p for b in blocks for p in b["pages"]}),
        "ru_maxrss_bytes_darwin": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "config": config,
    })


def terminate_group(proc):
    if proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)


def supervise(args):
    import psutil

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    mib = 1024 * 1024
    available = psutil.virtual_memory().available
    policy = {"rss_limit_mib": args.rss_limit_mib, "minimum_available_mib": args.min_available_mib, "minimum_start_available_mib": args.start_available_mib, "timeout_seconds": args.timeout, "poll_interval_seconds": 0.2, "concurrent_parser_processes": 1, "device": "cpu", "compute_threads": 2, "note": "Sampled process-tree RSS, not an OS hard memory limit. No network or paid API calls."}
    write_json(output / "policy.json", policy)
    if available < args.start_available_mib * mib:
        write_json(output / "metrics.json", {"status": "not_started", "reason": "insufficient_start_memory", "available_mib": available / mib, "policy": policy})
        print("NOT STARTED: insufficient available memory", flush=True)
        return 2
    env = os.environ.copy()
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "VECLIB_MAXIMUM_THREADS": "2", "DOCLING_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_CACHE": str(Path.home() / ".cache/huggingface/hub"), "HF_HOME": str(output / "hf"), "MPLCONFIGDIR": str(output / "mpl"), "XDG_CACHE_HOME": str(output / "cache"), "TORCH_HOME": str(output / "torch"), "TORCHINDUCTOR_CACHE_DIR": str(output / "torchinductor")})
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", "--repo", args.repo, "--parser", args.parser, "--paper", args.paper, "--output", str(output), "--timeout", str(args.timeout)]
    if args.pages:
        command += ["--pages", args.pages]
    if args.tables:
        command += ["--tables"]
    if args.self_test:
        command = [sys.executable, "-B", "-c", "import time; x=bytearray(96*1024*1024); time.sleep(10)"]
    started = time.monotonic()
    peak, minimum_available, samples = 0, available, 0
    reason = None
    proc = None
    try:
        with (output / "worker.log").open("w") as log:
            proc = subprocess.Popen(command, cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            observed = psutil.Process(proc.pid)
            while proc.poll() is None:
                try:
                    processes = [observed, *observed.children(recursive=True)]
                    rss = sum(p.memory_info().rss for p in processes if p.is_running())
                except psutil.NoSuchProcess:
                    continue
                except (psutil.AccessDenied, PermissionError):
                    reason = "monitor_access_denied"
                    break
                available = psutil.virtual_memory().available
                peak = max(peak, rss)
                minimum_available = min(minimum_available, available)
                samples += 1
                if rss > args.rss_limit_mib * mib:
                    reason = "rss_limit"
                elif available < args.min_available_mib * mib:
                    reason = "available_memory_floor"
                elif time.monotonic() - started > args.timeout:
                    reason = "timeout"
                if reason:
                    break
                time.sleep(0.2)
            if reason:
                terminate_group(proc)
            else:
                proc.wait()
    finally:
        if proc is not None:
            terminate_group(proc)
    metrics = {"status": "stopped" if reason else ("success" if proc.returncode == 0 else "failed"), "reason": reason, "returncode": proc.returncode, "elapsed_seconds": time.monotonic() - started, "sampled_tree_peak_rss_mib": peak / mib, "minimum_available_mib": minimum_available / mib, "samples": samples, "policy": policy, "command": command}
    write_json(output / "metrics.json", metrics)
    print(json.dumps(metrics), flush=True)
    return 0 if (args.self_test and reason == "rss_limit") or metrics["status"] == "success" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=str(Path.cwd()))
    parser.add_argument("--parser", choices=["pymupdf", "docling"], default="pymupdf")
    parser.add_argument("--paper", default="2403.14403v2")
    parser.add_argument("--pages", help="Inclusive physical PDF page range, e.g. 4:5")
    parser.add_argument("--output", required=True)
    parser.add_argument("--tables", action="store_true", help="Enable Docling FAST table structure model")
    parser.add_argument("--rss-limit-mib", type=int, default=1800)
    parser.add_argument("--min-available-mib", type=int, default=2048)
    parser.add_argument("--start-available-mib", type=int, default=3072)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--self-test", action="store_true", help="Validate termination using a 96 MiB synthetic child")
    parser.add_argument("--allow-large-run", action="store_true", help="Allow more than ten Docling pages solely to reproduce a large-run experiment; watchdog remains active")
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return 0
    if args.parser == "docling" and not args.self_test and not args.allow_large_run:
        manifest = json.loads((Path(args.repo) / "docs/phase0/pilot-manifest.json").read_text())
        paper = next(p for p in manifest["papers"] if p["arxiv_id"] == args.paper)
        first, last = (map(int, args.pages.split(":")) if args.pages else (1, paper["pdf_page_count"]))
        if last - first + 1 > 10:
            parser.error("Docling probes are limited to ten pages per fresh process. Use --pages FIRST:LAST; do not raise the memory limit to complete a document.")
    return supervise(args)


if __name__ == "__main__":
    raise SystemExit(main())
