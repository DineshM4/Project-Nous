import json
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from ingestion.cli import BundleError, build_bundle, main, verify_bundle
from ingestion.contracts import CanonicalBlock, SourceSpan
from ingestion.normalize import MAX_BLOCK_UTF8_BYTES, NativeBlock, bounded_groups, normalize_text


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/corpus"
MANIFEST = FIXTURE / "manifest.json"


def test_fixture_rebuild_is_identical_and_uses_physical_pages(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    files = build_bundle(MANIFEST, first, root=ROOT)
    assert files == build_bundle(MANIFEST, second, root=ROOT)
    assert files == verify_bundle(first, root=ROOT) == verify_bundle(second, root=ROOT)
    assert files == build_bundle(MANIFEST, first, root=ROOT)
    blocks = [CanonicalBlock.model_validate_json(line) for line in files["blocks.jsonl"].splitlines()]
    expected = json.loads((FIXTURE / "expected.json").read_bytes())
    assert len({block.block_id for block in blocks}) == len(blocks)
    assert {block.paper_version_id for block in blocks} == {expected["paper_version_id"]}
    assert {(block.text, block.locator.value) for block in blocks} >= {
        (item["text"], item["page"]) for item in expected["passages"]
    }


def test_size_cap_splits_at_raw_word_offsets():
    raw = ("Cafe\u0301\u00ad   " * 450) + "\nend of sample"
    span = SourceSpan(native_block=0, start=0, end=len(raw), bbox=(10, 20, 100, 120))
    native = {0: NativeBlock(raw, span)}
    groups = list(bounded_groups([span], native))
    assert len(groups) > 1
    assert " ".join(text for text, _ in groups) == normalize_text(raw)
    for text, (piece,) in groups:
        assert piece.bbox == span.bbox
        assert text == normalize_text(raw[piece.start:piece.end])
        assert len(text.encode("utf-8")) <= MAX_BLOCK_UTF8_BYTES


def test_invalid_input_preserves_existing_bundle(tmp_path, monkeypatch, capsys):
    out = tmp_path / "last-good"
    expected = build_bundle(MANIFEST, out, root=ROOT)
    bad_manifest = tmp_path / "bad-manifest.json"
    data = json.loads(MANIFEST.read_bytes())
    data["papers"][0]["pdf"]["pin"]["sha256"] = "0" * 64
    bad_manifest.write_text(json.dumps(data))
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "argv", [
        "ingestion.cli", "build", "--manifest", str(bad_manifest), "--out", str(out), "--offline",
    ])
    assert main() == 1
    assert "PDF checksum mismatch" in capsys.readouterr().err
    assert {name: (out / name).read_bytes() for name in expected} == expected
    assert verify_bundle(out, root=ROOT) == expected
    assert list(tmp_path.glob(".last-good.*")) == []


def test_verify_rejects_a_tampered_source_locator_even_with_a_new_checksum(tmp_path):
    out = tmp_path / "bad-locator"
    files = build_bundle(MANIFEST, out, root=ROOT)
    lines = files["blocks.jsonl"].splitlines()
    block = json.loads(lines[0])
    block["locator"]["value"] = 7
    block["source_link"] = block["source_link"].replace("#page=1", "#page=7")
    lines[0] = json.dumps(block).encode("utf-8")
    changed = b"\n".join(lines) + b"\n"
    (out / "blocks.jsonl").write_bytes(changed)
    report = json.loads(files["report.json"])
    report["blocks_sha256"] = sha256(changed).hexdigest()
    (out / "report.json").write_text(json.dumps(report))
    with pytest.raises(BundleError, match=r"blocks\.jsonl differs from the pinned-source build"):
        verify_bundle(out, root=ROOT)


def test_incomplete_corpus_fails_without_creating_output(tmp_path):
    partial = tmp_path / "partial.json"
    out = tmp_path / "partial-bundle"
    data = json.loads((ROOT / "corpus/manifest.json").read_bytes())
    data["papers"].pop()
    partial.write_text(json.dumps(data))
    with pytest.raises(BundleError, match="expected 8 arXiv papers"):
        build_bundle(partial, out, root=ROOT)
    assert not out.exists()
