from hashlib import sha256

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from backend import dense, token_windows
from backend.chunking import ChunkConfig, chunk_document, render, Slice
from backend.token_windows import TokenBudget
from ingestion.contracts import Element, Inspection, Section, digest


PRESETS = ("fixed", "sliding", "structure", "semantic")


@pytest.fixture
def tokenizer():
    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]",
                                                       special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    return tok


def document(*texts, breaks=(), skip=(), revision="a"):
    sections = [Section(section_id=digest(0), ordinal=0, parent_id=None, heading_id=None, level=None)]
    elements = []
    for i, text in enumerate(texts):
        eid = digest([revision, i, text])
        if i in breaks:
            sections.append(Section(section_id=digest(i+1), ordinal=len(sections), parent_id=digest(0),
                                    heading_id=eid, level=1))
        elements.append(Element(element_id=eid, ordinal=i, text=text, parser_ref=str(i),
                                kind="section_header" if i in breaks else "text",
                                section_id=sections[-1].section_id, eligible=i not in skip,
                                locations=[], page_range=(1, 5), warnings=[]))
    return Inspection(document_id=digest(revision), sha256=digest(texts), extraction_id=digest(elements[0].text if texts else ""),
                      title=None, sections=sections, elements=elements, excluded_count=len(skip), warnings=[], page_count=5)


def build(doc, config, *, tokenizer):
    return chunk_document(doc, config, budget=TokenBudget(tokenizer, config.limit))


def fake_vectors(monkeypatch, axes=None, truncated=0):
    calls = []

    def encode(texts, *, query, contract=None):
        assert not query
        calls.append(texts)
        vectors = np.zeros((len(texts), dense.MINILM["width"]), dtype=np.float32)
        vectors[np.arange(len(texts)), axes if axes is not None else 0] = 1
        return vectors, truncated

    monkeypatch.setattr(dense, "encode", encode)
    return calls


def verify(doc, result, tokenizer, limit):
    elements = {e.element_id: e for e in doc.elements}
    coverage = {e.element_id: set() for e in doc.elements if e.eligible}
    assert len({c.passage_id for c in result.children}) == len(result.children)
    for index, child in enumerate(result.children):
        assert child.ordinal == index and child.document_id == doc.document_id
        assert child.text == render(elements, child.spans)
        assert child.text_sha256 == sha256(child.text.encode()).hexdigest()
        assert 2 < child.token_count == len(tokenizer.encode(child.text).ids) <= limit
        for span in child.spans:
            coverage[span.element_id].update(range(span.start, span.end))
    for eid, positions in coverage.items():
        assert positions == set(range(len(elements[eid].text)))
    for parent in result.parents:
        family = result.children[parent.first_ordinal:parent.last_ordinal+1]
        assert 1 <= len(family) <= 4 and all(c.parent_id == parent.parent_id for c in family)
        assert {c.section_id for c in family} == {parent.section_id}
        text = render(elements, parent.spans)
        assert len(tokenizer.encode(text, add_special_tokens=False).ids) == parent.token_count <= 768
        assert all(c.text in text for c in family)


@pytest.mark.parametrize("profile", ["minilm", "bge-base"])
def test_saved_padding_and_truncation(tokenizer, tmp_path, monkeypatch, profile):
    tokenizer.enable_padding(length=128)
    tokenizer.enable_truncation(max_length=128)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    monkeypatch.setattr(token_windows, "try_to_load_from_cache", lambda *a, **k: str(path))
    spec = dense.PROFILES[profile]
    with pytest.raises(ValueError, match="checksum"):
        TokenBudget.for_model(profile)
    checksum = sha256(path.read_bytes()).hexdigest()
    monkeypatch.setitem(spec["files"], "tokenizer.json", checksum)
    budget = TokenBudget.for_model(profile, 224)
    assert budget.identity["model"] == spec["model"]
    assert budget.identity["revision"] == spec["tokenizer_revision"]
    assert budget.identity["file_sha256"] == checksum
    assert [budget.count("word " * n) for n in (1, 222, 450)] == [3, 224, 452]
    assert len(list(budget.windows("word " * 450))) == 3


def test_window_edges_prompt_and_unicode(tokenizer):
    b = TokenBudget(tokenizer, 7, prompt="passage: ")
    assert b.capacity == 4 and list(b.windows("")) == []
    text = "  a β 😀 x y z o n e h  "
    assert [text[a:b] for a, b in b.windows(text, 1)] == ["  a β 😀 x ", "x y z o ", "o n e h  "]
    assert list(b.windows("a b c d")) == [(0, 7)]
    assert list(b.windows("a b c d e")) == [(0, 8), (8, 9)]
    assert list(b.windows("a b c d e", 3)) == [(0, 8), (2, 9)]
    with pytest.raises(ValueError, match="no tokens"):
        list(b.windows("  "))


@pytest.mark.parametrize("settings", [
    {"limit": 0}, {"limit": 2}, {"limit": 257}, {"limit": True}, {"preset": "other"},
    {"overlap": 1}, {"preset": "sliding", "overlap": -1}, {"preset": "sliding", "overlap": 222},
    {"preset": "semantic", "minimum": 223}, {"threshold": 0}, {"preset": "semantic", "threshold": 1.1},
    {"preset": "semantic", "threshold": float("nan")}, {"preset": "semantic", "threshold": -1.1},
])
def test_bad_config(tokenizer, settings):
    with pytest.raises(ValueError):
        build(document("a"), ChunkConfig(**settings), tokenizer=tokenizer)


@pytest.mark.parametrize("preset", PRESETS)
def test_coverage_repeatability_gaps_and_seams(preset, tokenizer, monkeypatch):
    calls = fake_vectors(monkeypatch)
    args = {"minimum": 2} if preset == "semantic" else {"overlap": 2} if preset == "sliding" else {}
    config = ChunkConfig(preset=preset, limit=6, **args)
    assert not build(document(), config, tokenizer=tokenizer).children and not calls
    doc = document("  café a b c d e f g ", "h i", "omitted", "k", "l", "m", "n", skip=(2,), breaks=(4,))
    doc.elements[-1].page_range = (6, 10)
    result = build(doc, config, tokenizer=tokenizer)
    verify(doc, result, tokenizer, 6)
    assert result == build(doc, config, tokenizer=tokenizer)
    assert all("omitted" not in c.text for c in result.children)
    assert result.children[-1].text == "n" and result.neighbors(len(result.children)-1) == (None, None)
    for child in result.children:
        if "k" in child.text:
            assert result.neighbors(child.ordinal)[0] is None
            if preset in ("structure", "semantic"):
                assert child.text == "k"
            else:
                assert child.section_id is None and result.neighbors(child.ordinal) == (None, None)


def test_captions_tables_and_forced_splits(tokenizer):
    doc = document("intro text", "a b\nc d", "caption", "a b c\nd e f", "a b c d e f g")
    doc.elements[1].kind = doc.elements[3].kind = "table"
    doc.elements[1].caption_ids = [doc.elements[2].element_id]
    doc.elements[2].kind = "caption"
    result = build(doc, ChunkConfig(limit=7), tokenizer=tokenizer)
    verify(doc, result, tokenizer, 7)
    assert [c.text for c in result.children[:3]] == ["intro text", "a b\nc d\ncaption", "a b c\n"]
    assert result.forced_splits == [doc.elements[4].element_id]


def test_semantic_adjacent_threshold_and_tail(tokenizer, monkeypatch):
    calls = fake_vectors(monkeypatch, [0, 0, 1, 1])
    doc = document("Red one. Red one. Blue two. Blue two.")
    config = ChunkConfig(preset="semantic", limit=10, minimum=2, threshold=0.5)
    result = build(doc, config, tokenizer=tokenizer)
    assert calls == [["Red one. ", "Red one. ", "Blue two. ", "Blue two."]]
    assert result.unit_count == 4 and result.boundaries["boundary_model"] == dense.MINILM
    assert [c.text for c in result.children] == ["Red one. Red one. ", "Blue two. Blue two."]
    for threshold, minimum in [(0, 2), (0.5, 5)]:
        result = build(doc, ChunkConfig(preset="semantic", limit=10, minimum=minimum,
                                                threshold=threshold), tokenizer=tokenizer)
        assert len(result.children) == 1
    doc = document("Smith et al. report 3.14 units. They agree.")
    fake_vectors(monkeypatch, [0, 1])
    result = build(doc, ChunkConfig(preset="semantic", limit=12, minimum=3), tokenizer=tokenizer)
    assert result.unit_count == 2 and len(result.children) == 1


def test_semantic_hard_cap_and_failure(tokenizer, monkeypatch):
    doc = document("a b c d e f g h i")
    config = ChunkConfig(preset="semantic", limit=6, minimum=2)
    calls = fake_vectors(monkeypatch)
    result = build(doc, config, tokenizer=tokenizer)
    verify(doc, result, tokenizer, 6)
    assert result.short_ordinals == [2] and len(calls) == 1
    fake_vectors(monkeypatch, truncated=1)
    with pytest.raises(ValueError, match="truncated"):
        build(doc, config, tokenizer=tokenizer)


def test_overlap_parent_and_neighbor_permissions(tokenizer):
    doc = document(" ".join(str(n) for n in range(20)))
    result = build(doc, ChunkConfig(preset="sliding", overlap=1, limit=6), tokenizer=tokenizer)
    verify(doc, result, tokenizer, 6)
    assert result.parents[0].token_count == 13 and result.parents[0].kind == "group"
    children = result.children
    assert result.neighbors(0) == (None, children[1])
    assert result.neighbors(1) == (children[0], children[2])
    assert result.neighbors(1, allowed={c.passage_id for c in children[1:]}) == (None, children[2])
    children[2].document_id = digest("another")
    assert result.neighbors(1) == (children[0], None)
    with pytest.raises(ValueError):
        result.neighbors(-1)


def test_parent_token_bound_and_ids(tokenizer):
    doc = document("word " * 888, breaks=(0,))
    result = build(doc, ChunkConfig(preset="fixed"), tokenizer=tokenizer)
    assert [p.token_count for p in result.parents] == [666, 222]
    assert result.parents[0].kind == "section"
    flat = build(doc, ChunkConfig(preset="fixed", hierarchy=False), tokenizer=tokenizer)
    assert [c.passage_id for c in flat.children] == [c.passage_id for c in result.children]
    assert not flat.parents and all(c.parent_id is None for c in flat.children)
    changed = build(doc, ChunkConfig(preset="sliding", overlap=0), tokenizer=tokenizer)
    assert changed.children[0].passage_id != result.children[0].passage_id
    with pytest.raises(ValueError):
        render({doc.elements[0].element_id: doc.elements[0]}, (Slice(doc.elements[0].element_id, -1, 1),))


def test_shared_offsets_must_not_split_one_character():
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]", vocab={"[UNK]": 0}, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    text = "a😀éñz"
    budget = TokenBudget(tokenizer, 4)
    assert [text[a:b] for a, b in budget.windows(text)] == ["a", "😀", "éñ", "z"]
    with pytest.raises(ValueError, match="no complete"):
        list(TokenBudget(tokenizer, 3).windows(text))


def test_retokenized_wordpieces_shorten_without_losing_text():
    # The initial tokenization ends in ##xy and ##z. Standalone "xyz" needs three tokens.
    vocab = {v: i for i, v in enumerate(["[UNK]", "a", "##b", "##xy", "##z", "x", "##y", "z"])}
    tok = Tokenizer(models.WordPiece(vocab=vocab, unk_token="[UNK]"))
    b = TokenBudget(tok, 2)
    assert b.count("xyz") == 3
    assert list(b.windows("abxyz")) == [(0, 2), (2, 4), (4, 5)]
    text = "x" * 200
    assert list(b.windows(text)) == [(0, 200)]


def test_oversized_prose_prefers_sentences_and_respects_sections(tokenizer):
    doc = document("First sentence. Second longer sentence.", "One.", breaks=(1,))
    result = build(doc, ChunkConfig(limit=6), tokenizer=tokenizer)
    assert [c.text for c in result.children] == ["First sentence. ", "Second longer sentence.", "One."]
    assert result.neighbors(1)[1] is None
    assert not result.forced_splits


def test_cli_preview_preserves_catalog(tmp_path, tokenizer, monkeypatch):
    from backend.cli import parse_args, run
    from ingestion import docling_parser
    from ingestion.library import catalog

    with catalog(tmp_path) as library:
        collection = library.create("Test", "fixed", "minilm")
    doc = document("a b c d e")
    monkeypatch.setattr(docling_parser, "inspect_document", lambda *args: doc)
    monkeypatch.setattr(token_windows, "_file_tokenizer", lambda spec: tokenizer)
    command = ["library", "--root", str(tmp_path), "chunks", collection["id"], "document", "--limit", "6"]
    result = run(parse_args(command))
    assert [c["text"] for c in result["children"]] == ["a b c d ", "e"]
    assert len(result["parents"]) == 1
    result = run(parse_args(command + ["--preset", "sliding", "--overlap", "1", "--no-hierarchy"]))
    assert not result["parents"] and result["children"][1]["text"] == "d e"
    with catalog(tmp_path) as library:
        assert library.collection(collection["id"]) == collection


@pytest.mark.parametrize("profile,cap,overlap", [
    ("minilm", 224, 32), ("bge-base", 384, 48),
])
@pytest.mark.parametrize("preset", PRESETS)
def test_native_profiles(monkeypatch, tokenizer, profile, cap, overlap, preset):
    monkeypatch.setattr(token_windows, "_file_tokenizer", lambda *args: tokenizer)
    models = []

    def encode(texts, *, query, contract):
        models.append(contract["key"])
        return np.eye(len(texts), contract["width"], dtype=np.float32), 0

    monkeypatch.setattr(dense, "encode", encode)
    config = ChunkConfig(profile=profile, preset=preset)
    assert config.limit == cap
    doc = document("β 😀 word " * 600 + "end")
    chunks = chunk_document(doc, config)
    assert models == ([profile] if preset == "semantic" else [])
    assert all(c.token_count <= cap for c in chunks.children)
    assert all(p.token_count <= config.parent_limit for p in chunks.parents)
    assert chunks == chunk_document(doc, config)
    assert chunks.children[0].spans[0].start == 0
    assert chunks.children[-1].spans[-1].end == len(doc.elements[0].text)
    for a, b in zip(chunks.children, chunks.children[1:]):
        shared = doc.elements[0].text[b.spans[0].start:a.spans[0].end]
        assert len(shared.split()) == (overlap if preset == "sliding" else 0)


def test_independent_semantic_model_and_parent_cap(monkeypatch, tokenizer):
    monkeypatch.setattr(token_windows, "_file_tokenizer", lambda *args: tokenizer)
    calls = fake_vectors(monkeypatch)
    cfg = ChunkConfig(profile="bge-base", preset="semantic", boundary_model="minilm")
    result = chunk_document(document("x " * 700), cfg)
    assert result.boundaries["boundary_model"] == dense.MINILM
    assert max(len(s.split()) for s in calls[0]) <= 254
    assert all(c.token_count <= 384 for c in result.children)
    with pytest.raises(ValueError):
        ChunkConfig(profile="bge-base", limit=513)
    with pytest.raises(ValueError):
        ChunkConfig(profile="bge-base", parent_limit=383)


def test_wordpiece_windows_keep_unicode_and_whitespace_tail():
    tok = Tokenizer(models.WordPiece(vocab={"[UNK]": 0, "ab": 1, "##cd": 2}))
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    budget = TokenBudget(tok, 2)
    text = "abcd β 😀  "
    assert [text[a:b] for a, b in budget.windows(text)] == ["abcd ", "β 😀  "]
