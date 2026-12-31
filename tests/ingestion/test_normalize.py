import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend import cli, indexing
from ingestion import ingest_papers, normalize
from ingestion.contracts import CorpusManifest, SourceSpan
from ingestion.ingest_papers import FIXTURE, FULL_PAPERS
from ingestion.normalize import MAX_BLOCK_UTF8_BYTES, NativeBlock, bounded_groups, normalize_text


ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = ROOT / "tests/fixtures/corpus"
MANIFEST = FIXTURE_DIR / "manifest.json"


def test_unpinned_pdf_is_invalid():
    data = json.loads(MANIFEST.read_bytes())
    data["papers"][0]["pdf"]["pin"] = None
    with pytest.raises(ValidationError, match="pin"):
        CorpusManifest.model_validate(data)


def test_manifest_rejects_duplicate_paper_versions():
    data = json.loads(MANIFEST.read_bytes())
    data["papers"].append(data["papers"][0])
    with pytest.raises(ValidationError, match="duplicate paper version"):
        CorpusManifest.model_validate(data)


def test_manifest_rejects_revision_mismatch():
    data = json.loads((ROOT / "corpus/manifest.json").read_bytes())
    data["papers"][0]["pdf"]["versioned_url"] = "https://arxiv.org/pdf/2112.04426v2"
    with pytest.raises(ValidationError, match="PDF URL does not match the arXiv revision"):
        CorpusManifest.model_validate(data)


def test_fixture_rebuild_is_identical_and_uses_physical_pages():
    manifest = CorpusManifest.model_validate_json(MANIFEST.read_bytes())
    paper, = manifest.papers
    rows = normalize.normalize_paper(ROOT, paper, manifest.parser)
    assert rows == normalize.normalize_paper(ROOT, paper, manifest.parser)
    expected = json.loads((FIXTURE_DIR / "expected.json").read_bytes())
    assert len({row["passage_id"] for row in rows}) == len(rows)
    assert {row["document_id"] for row in rows} == {expected["paper_version_id"]}
    assert {(row["text"], row["locator"]["value"]) for row in rows} >= {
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


def test_full_page_groups_preserve_text_and_column_boundaries():
    fragments = ["Heading", "\x00", "the first paragraph", "left column right column", "caption"]
    native = {i: NativeBlock(text, SourceSpan(native_block=i, start=0, end=len(text), bbox=(0, 0, 1, 1)))
              for i, text in enumerate(fragments)}
    left = normalize.edit_span(native[3].span, 0, 11)
    right = normalize.edit_span(native[3].span, 12, 24)
    groups = [[native[0].span], [native[1].span], [native[2].span], [left], [right], [native[4].span]]
    assert normalize.full_page_groups(groups, native) == [
        [native[0].span, native[2].span, left], [right, native[4].span],
    ]


def test_cli_checks_pins_once_and_preserves_existing_index(tmp_path, monkeypatch, capsys):
    calls = []
    parse = normalize.normalize_paper

    def traced(root, paper, parser, **kwargs):
        calls.append(paper.paper_version_id)
        return parse(root, paper, parser, **kwargs)

    monkeypatch.setattr(normalize, "normalize_paper", traced)
    out = tmp_path / "fixture"
    cli.main(["build", "fixture", "--out", str(out)])
    assert calls == [p.paper_version_id for p in ingest_papers.pdf_manifest(FIXTURE).papers]
    expected = json.loads(capsys.readouterr().out)
    assert {path.name for path in out.iterdir()} == {"bundle.json", "index.sqlite"}
    assert list(tmp_path.iterdir()) == [out]
    cli.main(["verify", "--bundle", str(out)])
    assert json.loads(capsys.readouterr().out) == expected
    assert len(calls) == 3
    previous = {p.name: p.read_bytes() for p in out.iterdir()}
    monkeypatch.setattr(normalize, "ROOT", tmp_path)
    cached = tmp_path / ingest_papers.pdf_manifest(FIXTURE).papers[0].pdf.path
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"damaged")
    with pytest.raises(SystemExit, match="PDF checksum mismatch"):
        cli.main(["build", "fixture", "--out", str(out)])
    assert {p.name: p.read_bytes() for p in out.iterdir()} == previous


@pytest.mark.parametrize("args", [["papers", "--input", "fixture"], ["fixture", "--input", "custom"], ["scifact"]])
def test_cli_disallows_pdf_overrides_and_requires_scifact_input(tmp_path, args):
    with pytest.raises(SystemExit) as exc:
        cli.main(["build", *args, "--out", str(tmp_path / "bad")])
    assert exc.value.code == 2
    assert not (tmp_path / "bad").exists()


def test_incomplete_corpus_fails(tmp_path, monkeypatch):
    path = tmp_path / "corpus/manifest.json"
    path.parent.mkdir()
    data = json.loads((ROOT / "corpus/manifest.json").read_bytes())
    data["papers"].pop()
    path.write_text(json.dumps(data))
    monkeypatch.setattr(ingest_papers, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="expected 8 arXiv papers"):
        normalize.pdf_records(FULL_PAPERS)


@pytest.fixture
def pinned_papers(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest_papers, "ROOT", tmp_path)
    monkeypatch.setattr(normalize, "ROOT", tmp_path)

    data = json.loads(MANIFEST.read_bytes())
    data["kind"] = "arxiv"
    pdf = (FIXTURE_DIR / "synthetic.pdf").read_bytes()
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
    return data, trusted


def test_full_papers_cover_every_page_without_an_excerpt_selection(tmp_path, pinned_papers):
    data, trusted = pinned_papers
    full = tmp_path / "full"
    meta = cli.run(cli.parse_args(["build", "papers", "--out", str(full)]))
    assert meta["source"]["dataset_id"] == FULL_PAPERS
    assert meta["document_count"] == 8
    with indexing.open_index(full) as index:
        for paper in data["papers"]:
            rows = index.db.execute("""SELECT location, text FROM elements JOIN locations USING(element_id)
                                     WHERE document_id=? ORDER BY ordinal""", (paper["paper_version_id"],))
            pages = {json.loads(loc)["value"]: text for loc, text in rows}
            assert "synthetic field guide" in pages[1]
            assert "fixed retriever" in pages[2]
    source, docs, rows = normalize.pdf_records(FULL_PAPERS)
    with pytest.raises(ValueError, match="page coverage"):
        indexing.build_lexical(tmp_path / "partial", source, docs, rows[:-1])

    data["papers"][0]["attribution"]["title"] = "Changed attribution"
    trusted.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="attribution"):
        with indexing.open_index(full):
            pass


def test_retired_excerpt_indexes_cannot_be_built_or_searched(tmp_path):
    with pytest.raises(SystemExit) as exc:
        cli.parse_args(["build", "curated", "--out", str(tmp_path)])
    assert exc.value.code == 2

    (tmp_path / "index.sqlite").touch()
    (tmp_path / "bundle.json").write_text(json.dumps({"source": {"dataset_id": "nous-approved-papers"}}))
    with pytest.raises(SystemExit, match="Excerpt indexes are retired"):
        cli.main(["search", "--bundle", str(tmp_path), "--query", "retrieval"])
