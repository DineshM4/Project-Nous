"""Build and verify local evidence bundles from pinned PDFs, entirely offline."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .contracts import CorpusManifest
from .normalize import MAX_BLOCK_UTF8_BYTES, NormalizationError, normalize_paper, stable_json, validate_parser


ARXIV_CORPUS_SIZE = 8


class BundleError(Exception):
    """A bundle failed to build or verify."""


def render_bundle(manifest: CorpusManifest, root: Path) -> dict[str, bytes]:
    if manifest.kind == "arxiv" and len(manifest.papers) != ARXIV_CORPUS_SIZE:
        raise BundleError(f"incomplete corpus: expected {ARXIV_CORPUS_SIZE} arXiv papers")
    validate_parser(manifest.parser)
    records = []
    papers = []
    for paper in manifest.papers:
        try:
            result = normalize_paper(root, paper, manifest.parser)
        except NormalizationError as error:
            raise BundleError(f"{paper.paper_version_id}: {error}") from error

        records.extend(stable_json(block.model_dump(mode="json")) for block in result.blocks)
        papers.append({
            "paper_version_id": paper.paper_version_id,
            "source_sha256": result.pin.sha256,
            "page_count": result.pin.page_count,
            "block_count": len(result.blocks),
            "empty_pages": result.empty_pages,
            "corrected_pages": result.corrected_pages,
            "max_block_utf8_bytes": max(len(block.text.encode("utf-8")) for block in result.blocks),
        })

    snapshot = stable_json(manifest.model_dump(mode="json")) + b"\n"
    blocks = b"\n".join(records) + b"\n"
    report = {
        "bundle_version": 1,
        "purpose": "local",
        "manifest_sha256": sha256(snapshot).hexdigest(),
        "blocks_sha256": sha256(blocks).hexdigest(),
        "block_count": len(records),
        "max_block_utf8_bytes": MAX_BLOCK_UTF8_BYTES,
        "parser": manifest.parser.model_dump(mode="json"),
        "papers": papers,
    }
    return {
        "manifest.json": snapshot,
        "blocks.jsonl": blocks,
        "report.json": (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    }


def check_files(bundle: Path, expected: dict[str, bytes]) -> None:
    if not bundle.is_dir() or {path.name for path in bundle.iterdir()} != set(expected):
        raise BundleError(f"{bundle}: incomplete or unexpected bundle files")
    for name, content in expected.items():
        path = bundle / name
        if path.is_symlink() or not path.is_file() or path.read_bytes() != content:
            raise BundleError(f"{bundle}: {name} differs from the pinned-source build")


def verify_bundle(bundle: Path, *, root: Path) -> dict[str, bytes]:
    manifest = CorpusManifest.model_validate_json((bundle / "manifest.json").read_bytes())
    expected = render_bundle(manifest, root)
    check_files(bundle, expected)
    return expected


def check_existing_output(output: Path, expected: dict[str, bytes]) -> None:
    try:
        if output.is_symlink():
            raise BundleError("output is a symlink")
        check_files(output, expected)
    except (BundleError, OSError) as error:
        raise BundleError(f"existing output preserved at {output}. Use a new --out path ({error})") from error


def build_bundle(manifest_path: Path, output: Path, *, root: Path) -> dict[str, bytes]:
    manifest = CorpusManifest.model_validate_json(manifest_path.read_bytes())
    expected = render_bundle(manifest, root)

    if output.exists() or output.is_symlink():
        check_existing_output(output, expected)
        return expected

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.") as temporary:
        stage = Path(temporary)
        for name, content in expected.items():
            (stage / name).write_bytes(content)
        check_files(stage, expected)

        try:
            stage.rename(output)
        except OSError:
            if not output.exists() and not output.is_symlink():
                raise
            check_existing_output(output, expected)
    return expected


def describe(files: dict[str, bytes]) -> str:
    report = json.loads(files["report.json"])
    paper_count = len(report["papers"])
    paper_label = "paper" if paper_count == 1 else "papers"
    return f"{paper_count} {paper_label}, {report['block_count']} blocks, SHA-256 {report['blocks_sha256']}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="build a local evidence bundle")
    build.add_argument("--manifest", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--offline", action="store_true", help="use cached PDFs, the build default")
    verify = commands.add_parser("verify", help="rebuild from pinned sources and verify a local bundle")
    verify.add_argument("--bundle", type=Path, required=True)
    verify.add_argument("--compare", type=Path, help="verify a second bundle and compare canonical blocks")

    args = parser.parse_args()
    root = Path.cwd()
    try:
        if args.command == "build":
            files = build_bundle(args.manifest, args.out, root=root)
            print(f"Built {args.out}: {describe(files)}")
        else:
            files = verify_bundle(args.bundle, root=root)
            if args.compare is not None:
                other = verify_bundle(args.compare, root=root)
                if files["blocks.jsonl"] != other["blocks.jsonl"]:
                    raise BundleError("verified bundles have different canonical blocks")
                print(f"Canonical blocks and SHA-256 match: {describe(files)}")
            else:
                print(f"Verified {args.bundle}: {describe(files)}")
    except (BundleError, NormalizationError, OSError, ValueError) as error:
        print(f"{args.command} failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
