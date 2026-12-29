"""Offline Docling conversion. Release native/model memory after each page range."""

import json
import os
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from . import errors
from .contracts import checksum

RANGE_SIZE = 5
TIMEOUT = 180
MIB = 1024**2
TABLE = "model_artifacts/tableformer/fast"
ASSETS = (
    ("docling-layout-heron", "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", {
        "model.safetensors": "00333a43451945aaf89db8ca9c0a17e75d1537c17db60fdb91aa95f4c7929e0c",
        "config.json": "fdea30805ce2f5666b147fca941dcdd27ad468e27d6ed21902207d3da056a97d",
        "preprocessor_config.json": "cd38cd59999e7a95d68e487fbe5132df3d4e5c32a0836add57e6126ba0c4eaf1",
    }),
    ("docling-models", "fc0f2d45e2218ea24bce5045f58a389aed16dc23", {
        f"{TABLE}/tableformer_fast.safetensors": "3119563aab5a7c96fda4d621119b63fd8806272b86c30936d15507616422f718",
        f"{TABLE}/tm_config.json": "dca6762508dddfae6d57d6cb4ef822c6000119dff0f3b6489db7413118c2622a",
    }),
)


def prepare_assets(cache: Path, destination: Path):
    """Expose only pinned files to Docling, independent of a moving cache branch."""
    for model, revision, files in ASSETS:
        folder = f"docling-project--{model}"
        snapshot = cache / f"models--{folder}" / "snapshots" / revision
        for name, expected in files.items():
            source = snapshot / name
            try:
                if checksum(source) != expected:
                    raise errors.AssetsUnavailable(f"incorrect cached file for {model}: {name}")
            except OSError as error:
                raise errors.AssetsUnavailable(f"missing offline model {model} at revision {revision}") from error
            link = destination / folder / name
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(source.resolve())


def _worker(first, last):
    from io import BytesIO
    import torch
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.base_models import DocumentStream, InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.datamodel.settings import settings
    from docling.document_converter import DocumentConverter, PdfFormatOption

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    settings.perf.doc_batch_size = settings.perf.doc_batch_concurrency = 1
    settings.perf.page_batch_size = settings.perf.elements_batch_size = 1
    settings.inference.compile_torch_models = False
    options = PdfPipelineOptions(
        artifacts_path=Path(sys.argv[3]), enable_remote_services=False, do_ocr=False, do_table_structure=True,
        do_code_enrichment=False, do_formula_enrichment=False,
        do_picture_classification=False, do_picture_description=False,
        generate_page_images=False, generate_picture_images=False, generate_parsed_pages=False,
        images_scale=1.0, ocr_batch_size=1, layout_batch_size=1, table_batch_size=1, queue_max_size=1,
        document_timeout=TIMEOUT, accelerator_options=AcceleratorOptions(device="cpu", num_threads=2),
    )
    options.table_structure_options.mode = TableFormerMode.FAST
    converter = DocumentConverter(allowed_formats=[InputFormat.PDF],
                                  format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    source = DocumentStream(name="original.pdf", stream=BytesIO(sys.stdin.buffer.read()))
    result = converter.convert(source, page_range=(first, last), raises_on_error=False)
    if result.status.value not in ("success", "partial_success"):
        raise errors.ExtractionFailed("Docling conversion failed")
    json.dump({"document": result.document.export_to_dict(),
               "partial": bool(result.errors) or result.status.value != "success",
               "options": options.model_dump(mode="json", serialize_as_any=True, exclude={"artifacts_path"})}, sys.stdout)


def _run(source, first, last, artifacts):
    import psutil

    if psutil.virtual_memory().available < 3072 * MIB:
        raise errors.ExtractionMemoryLimit("insufficient available memory to start Docling")
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false")
    source.seek(0)
    deadline = time.monotonic() + TIMEOUT
    with TemporaryFile() as output:
        process = subprocess.Popen([sys.executable, "-m", "ingestion.docling_parser", str(first), str(last), artifacts],
                                   env=env, stdin=source, stdout=output, stderr=subprocess.DEVNULL)
        try:
            worker = psutil.Process(process.pid)
            while process.poll() is None:
                if time.monotonic() >= deadline:
                    raise errors.ExtractionTimeout(f"Docling timed out on pages {first}-{last}")
                try:
                    rss = sum(p.memory_info().rss for p in [worker, *worker.children(recursive=True)])
                except psutil.NoSuchProcess:
                    continue
                if rss > 1800 * MIB or psutil.virtual_memory().available < 2048 * MIB:
                    raise errors.ExtractionMemoryLimit(f"Docling memory limit on pages {first}-{last}")
                time.sleep(0.2)
            if process.returncode:
                raise errors.ExtractionFailed(f"Docling failed on pages {first}-{last}, check ingestion environment and assets")
            output.seek(0)
            return json.load(output)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()


def parser_identity():
    """Invalidate extracted elements when the adapter, normalization, assets or runtime changes."""
    from . import elements
    try:
        versions = {name: version(name) for name in ("docling", "docling-core", "docling-parse",
                                                   "docling-ibm-models", "pypdfium2", "torch", "torchvision")}
    except PackageNotFoundError as error:
        raise errors.AssetsUnavailable("install the ingestion dependency group to inspect PDFs") from error
    return dict(versions=versions, assets=ASSETS, range_size=RANGE_SIZE,
                adapter=checksum(Path(__file__)), normalization=checksum(Path(elements.__file__)))


def inspect_document(library, key, document_id):
    from .elements import normalize_document

    member = library.member(key, document_id)
    data = library.read_original(key, document_id)
    versions = parser_identity()["versions"]
    cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    ranges = []
    options = None
    with TemporaryDirectory() as artifacts, TemporaryFile() as source:
        prepare_assets(cache, Path(artifacts))
        source.write(data)
        for first in range(1, member["page_count"] + 1, RANGE_SIZE):
            last = min(first + RANGE_SIZE - 1, member["page_count"])
            result = _run(source, first, last, artifacts)
            if options is not None and result["options"] != options:
                raise errors.ExtractionFailed("inconsistent Docling configuration between ranges")
            options = result["options"]
            ranges.append((first, last, result["document"], result["partial"]))
    config = dict(versions=versions, assets=ASSETS, range_size=RANGE_SIZE, options=options)
    return normalize_document(member, ranges, config)


if __name__ == "__main__":
    _worker(int(sys.argv[1]), int(sys.argv[2]))
