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


@pytest.mark.parametrize("change", ["attribution", "revision", "reuse"])
def test_verify_uses_an_independent_manifest(tmp_path, change):
    data = json.loads(MANIFEST.read_bytes())
    paper = data["papers"][0]
    if change == "attribution":
        paper["attribution"]["authors"] = ["Different author"]
    elif change == "revision":
        paper["paper_version_id"] = "different-v2"
    else:
        paper["public_reuse"]["bundle_text"] = "allowed"
    custom = tmp_path / "custom.json"
    custom.write_text(json.dumps(data))
    out = tmp_path / "self-consistent"
    build_bundle(custom, out, root=ROOT)
    with pytest.raises(BundleError, match="manifest.json differs"):
        verify_bundle(out, root=ROOT)
    assert verify_bundle(out, root=ROOT, manifest_path=custom)


def test_release_build_requires_exact_approved_text_and_excludes_other_blocks(tmp_path, monkeypatch):
    from backend import lexical_index

    data = json.loads(MANIFEST.read_bytes())
    data["kind"] = "arxiv"
    pdf = (FIXTURE / "synthetic.pdf").read_bytes()
    papers = []
    for index in range(8):
        revision = f"2301.0000{index}v1"
        paper = json.loads(MANIFEST.read_bytes())["papers"][0]
        local = tmp_path / f"{revision}.pdf"
        local.write_bytes(pdf)
        paper["paper_version_id"] = revision
        paper["pdf"].update(path=local.name, versioned_url=f"https://arxiv.org/pdf/{revision}")
        paper["public_reuse"].update(bundle_text="allowed", displayed_excerpts="allowed")
        paper["license"].update(
            identifier="CC-BY-4.0",
            terms_url="https://creativecommons.org/licenses/by/4.0/",
            evidence_url=f"https://arxiv.org/abs/{revision}",
        )
        papers.append(paper)
    data["papers"] = papers
    trusted = tmp_path / "corpus/manifest.json"
    trusted.parent.mkdir()
    trusted.write_text(json.dumps(data))
    out = tmp_path / "release"
    with pytest.raises(BundleError, match="no approved blocks"):
        build_bundle(trusted, out, root=tmp_path, release=True)
    assert not out.exists()

    local = build_bundle(trusted, tmp_path / "draft", root=tmp_path)
    rows = [json.loads(row) for row in local["blocks.jsonl"].splitlines()]
    expected = [row for row in rows if row["ordinal"] == 1]
    for paper, row in zip(papers, expected, strict=True):
        assert row["paper_version_id"] == paper["paper_version_id"]
        paper["public_reuse"]["approved_blocks"] = [{
            "block_id": row["block_id"], "content_sha256": row["content_sha256"],
        }]
    trusted.write_text(json.dumps(data))
    release = build_bundle(trusted, out, root=tmp_path, release=True)
    assert [json.loads(row) for row in release["blocks.jsonl"].splitlines()] == expected
    report = json.loads(release["report.json"])
    assert report["purpose"] == "release"
    assert sum(p["excluded_block_count"] for p in report["papers"]) == len(rows) - len(expected)
    assert verify_bundle(out, root=tmp_path, release=True) == release

    monkeypatch.setattr(lexical_index, "ROOT", tmp_path)
    target = tmp_path / "papers"
    lexical_index.build_pdf_lexical(out, target, root=tmp_path)
    with lexical_index.open_lexical(target) as index:
        assert index.manifest["passage_count"] == len(expected)
        docs = {k: json.loads(v) for k, v in index.db.execute("SELECT paper_version_id, metadata FROM papers")}
        passages = [json.loads(v) for v, in index.db.execute("SELECT canonical FROM blocks")]
        passages[0]["passage_id"] = "a" * 64
        with pytest.raises(ValueError, match="approved selection"):
            lexical_index.build_lexical(tmp_path / "wrong", index.manifest["source"], docs, passages)

    full_text = tmp_path / "full"
    build_bundle(trusted, full_text, root=tmp_path)
    with pytest.raises(BundleError, match="blocks.jsonl differs"):
        verify_bundle(full_text, root=tmp_path, release=True)

    for field, decision in (("bundle_text", "pending"), ("displayed_excerpts", "excluded")):
        papers[-1]["public_reuse"][field] = decision
        trusted.write_text(json.dumps(data))
        with pytest.raises(BundleError, match="must both be allowed"):
            verify_bundle(out, root=tmp_path, release=True)
        with pytest.raises(ValueError, match="permissions"):
            with lexical_index.open_lexical(target):
                pass
        papers[-1]["public_reuse"][field] = "allowed"

    evidence_url = papers[-1]["license"].pop("evidence_url")
    trusted.write_text(json.dumps(data))
    with pytest.raises(BundleError, match="missing license terms or version-specific evidence"):
        verify_bundle(out, root=tmp_path, release=True)
    papers[-1]["license"]["evidence_url"] = evidence_url

    approved = papers[-1]["public_reuse"]["approved_blocks"][0]
    for field, error in (("block_id", "approved block missing"), ("content_sha256", "approved text hash differs")):
        original = approved[field]
        approved[field] = "0" * 64
        trusted.write_text(json.dumps(data))
        with pytest.raises(BundleError, match=error):
            build_bundle(trusted, out, root=tmp_path, release=True)
        approved[field] = original
    trusted.write_text(json.dumps(data))
    assert verify_bundle(out, root=tmp_path, release=True) == release
    with pytest.raises(BundleError, match="repository corpus"):
        verify_bundle(out, root=tmp_path, release=True, manifest_path=out / "manifest.json")
    with pytest.raises(BundleError, match="repository corpus"):
        build_bundle(out / "manifest.json", tmp_path / "alternate", root=tmp_path, release=True)
