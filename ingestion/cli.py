"""Build and verify local evidence bundles from pinned PDFs, entirely offline."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .contracts import CanonicalBlock, CorpusManifest, Paper
from .normalize import MAX_BLOCK_UTF8_BYTES, NormalizationError, normalize_paper, stable_json, validate_parser


ARXIV_CORPUS_SIZE = 8


class BundleError(Exception):
    """A bundle failed to build or verify."""


def approved_blocks(paper: Paper, blocks: list[CanonicalBlock]) -> list[CanonicalBlock]:
    approved = {entry.block_id: entry.content_sha256 for entry in paper.public_reuse.approved_blocks}
    selected = [block for block in blocks if block.block_id in approved]
    if len(selected) != len(approved):
        raise BundleError(f"{paper.paper_version_id}: approved block missing from this pinned source")
    for block in selected:
        if block.content_sha256 != approved[block.block_id]:
            raise BundleError(f"{paper.paper_version_id}: approved text hash differs for {block.block_id}")
    return selected


def render_bundle(manifest: CorpusManifest, root: Path, *, release: bool = False) -> dict[str, bytes]:
    if release and manifest.kind != "arxiv":
        raise BundleError("release bundles require the eight-paper arXiv corpus")
    if manifest.kind == "arxiv" and len(manifest.papers) != ARXIV_CORPUS_SIZE:
        raise BundleError(f"incomplete corpus: expected {ARXIV_CORPUS_SIZE} arXiv papers")
    if release:
        for paper in manifest.papers:
            reuse = paper.public_reuse
            if reuse.bundle_text != "allowed" or reuse.displayed_excerpts != "allowed":
                raise BundleError(f"{paper.paper_version_id}: public text and excerpt reuse must both be allowed")
            if not paper.license.terms_url or not paper.license.evidence_url:
                raise BundleError(f"{paper.paper_version_id}: missing license terms or version-specific evidence")
            if not reuse.approved_blocks:
                raise BundleError(f"{paper.paper_version_id}: no approved blocks for public use")
    validate_parser(manifest.parser)
    records = []
    papers = []
    for paper in manifest.papers:
        try:
            result = normalize_paper(root, paper, manifest.parser)
        except NormalizationError as error:
            raise BundleError(f"{paper.paper_version_id}: {error}") from error

        blocks = approved_blocks(paper, result.blocks) if release else result.blocks
        records.extend(stable_json(block.model_dump(mode="json")) for block in blocks)
        paper_report = {
            "paper_version_id": paper.paper_version_id,
            "source_sha256": result.pin.sha256,
            "page_count": result.pin.page_count,
            "block_count": len(blocks),
            "empty_pages": result.empty_pages,
            "corrected_pages": result.corrected_pages,
            "max_block_utf8_bytes": max(len(block.text.encode("utf-8")) for block in blocks),
        }
        if release:
            paper_report["excluded_block_count"] = len(result.blocks) - len(blocks)
        papers.append(paper_report)

    snapshot = stable_json(manifest.model_dump(mode="json")) + b"\n"
    blocks = b"\n".join(records) + b"\n"
    report = {
        "bundle_version": 1,
        "purpose": "release" if release else "local",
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


def verify_bundle(
    bundle: Path, *, root: Path, manifest_path: Path | None = None, release: bool = False
) -> dict[str, bytes]:
    if release:
        if manifest_path is not None:
            raise BundleError("release verification uses the repository corpus manifest")
        manifest_path = root / "corpus/manifest.json"
    elif manifest_path is None:
        snapshot = CorpusManifest.model_validate_json((bundle / "manifest.json").read_bytes())
        manifest_path = root / (
            "tests/fixtures/corpus/manifest.json" if snapshot.kind == "fixture" else "corpus/manifest.json"
        )
    manifest = CorpusManifest.model_validate_json(manifest_path.read_bytes())
    expected = render_bundle(manifest, root, release=release)
    check_files(bundle, expected)
    return expected


def check_existing_output(output: Path, expected: dict[str, bytes]) -> None:
    try:
        if output.is_symlink():
            raise BundleError("output is a symlink")
        check_files(output, expected)
    except (BundleError, OSError) as error:
        raise BundleError(f"existing output preserved at {output}. Use a new --out path ({error})") from error


def build_bundle(manifest_path: Path, output: Path, *, root: Path, release: bool = False) -> dict[str, bytes]:
    if release and manifest_path.resolve() != (root / "corpus/manifest.json").resolve():
        raise BundleError("release builds use the repository corpus manifest")
    manifest = CorpusManifest.model_validate_json(manifest_path.read_bytes())
    expected = render_bundle(manifest, root, release=release)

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
    build.add_argument("--release", action="store_true", help="build only blocks with recorded public reuse approval")
    verify = commands.add_parser("verify", help="rebuild from pinned sources and verify a local bundle")
    verify.add_argument("--bundle", type=Path, required=True)
    verify.add_argument("--manifest", type=Path, help="independent manifest for a custom local build")
    verify.add_argument("--release", action="store_true", help="verify the approved public selection against corpus/manifest.json")
    verify.add_argument("--compare", type=Path, help="verify a second bundle and compare canonical blocks")

    args = parser.parse_args()
    root = Path.cwd()
    try:
        if args.command == "build":
            files = build_bundle(args.manifest, args.out, root=root, release=args.release)
            print(f"Built {args.out}: {describe(files)}")
        else:
            files = verify_bundle(args.bundle, root=root, manifest_path=args.manifest, release=args.release)
            if args.compare is not None:
                check_files(args.compare, files)
                print(f"Canonical blocks and SHA-256 match: {describe(files)}")
            else:
                print(f"Verified {args.bundle}: {describe(files)}")
    except (BundleError, NormalizationError, OSError, ValueError) as error:
        print(f"{args.command} failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
