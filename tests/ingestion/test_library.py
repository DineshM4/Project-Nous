from io import BytesIO
from pathlib import Path

import httpx
import pymupdf
import pytest

from ingestion import ingest_papers
from ingestion.ingest_papers import AcquisitionError, arxiv_id, import_arxiv, import_pdf
from ingestion.library import catalog


def test_private_catalog(tmp_path):
    root = tmp_path / "library"
    with catalog(root) as library:
        assert library.collections() == []
        first = library.create(" Reading ")
        second = library.create("Reading", "fixed", "bge-base")
        assert first["name"] == second["name"] == "Reading"
        assert first["id"] != second["id"]
        assert first["fingerprint"] != second["fingerprint"]
        assert first["status"] == "empty" and first["active_digest"] is None
        assert library.members(first["id"]) == []
        assert [c["member_count"] for c in library.collections()] == [0, 0]
        with pytest.raises(ValueError, match="busy"), catalog(root):
            pass
    with catalog(root) as library:
        for reserved in ["papers", "scifact", "fixture", "../outside"]:
            with pytest.raises(ValueError, match="unknown"):
                library.remove(reserved)
        for args in [("  ",), ("a", "other"), ("a", "fixed", "other")]:
            with pytest.raises(ValueError):
                library.create(*args)
        library.remove(first["id"])
        assert library.collections() == [dict(second, member_count=0)]
    with catalog(tmp_path / "independent") as library:
        assert not library.collections()


PDF = (Path(__file__).parents[1] / "fixtures/corpus/synthetic.pdf").read_bytes()


@pytest.fixture
def private(tmp_path):
    with catalog(tmp_path / "private") as library:
        yield library, library.create("Papers")["id"]


def test_duplicate_changed_revision_and_removal(private):
    library, key = private
    empty = library.collection(key)
    result = import_pdf(library, key, "one.pdf", BytesIO(PDF))
    row = result["member"]
    assert not result["duplicate"]
    changed = library.collection(key)
    assert changed["status"] == "dirty" and changed["fingerprint"] != empty["fingerprint"]
    assert import_pdf(library, key, "two.pdf", BytesIO(PDF)) == dict(result, duplicate=True)
    assert library.collection(key) == changed
    other = library.create("Other")["id"]
    import_pdf(library, other, "one.pdf", BytesIO(PDF))
    newer = import_pdf(library, key, "one.pdf", BytesIO(PDF + b"\n"))["member"]
    assert newer["document_id"] != row["document_id"] and len(library.members(key)) == 2
    library.remove(key, newer["document_id"])
    assert library.collection(key) == changed
    original = library.original(key, row["sha256"])
    assert original.stat().st_mode & 0o777 == 0o600
    assert library.read_original(key, row["document_id"]) == PDF
    original.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        import_pdf(library, key, "one.pdf", BytesIO(PDF))
    library.remove(key)
    assert not original.exists()
    assert library.read_original(other, row["document_id"]) == PDF


@pytest.mark.parametrize("case", ["empty", "spoof", "damaged", "big", "name", "pages",
                                  "encrypted", "blank", "interrupt", "symlink", "commit"])
def test_rejected_upload_leaves_no_member(private, monkeypatch, case):
    library, key = private
    name, stream = "paper.pdf", BytesIO(PDF)
    if case in ("empty", "spoof", "damaged"):
        stream = BytesIO({"empty": b"", "spoof": b"html", "damaged": b"%PDF-1.4\n%%EOF"}[case])
    elif case == "big":
        monkeypatch.setattr(ingest_papers, "MAX_PDF_BYTES", len(PDF) - 1)
    elif case == "name":
        name = "../private.pdf"
    elif case == "pages":
        monkeypatch.setattr(ingest_papers, "MAX_PAGES", 1)
    elif case in ("encrypted", "blank"):
        with pymupdf.open() as doc:
            doc.new_page()
            if case == "encrypted":
                doc[0].insert_text((70, 70), "Hello")
                stream = BytesIO(doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="password"))
            else:
                stream = BytesIO(doc.tobytes())
    elif case == "interrupt":
        def interrupted(size):
            raise OSError("disconnected")
        monkeypatch.setattr(stream, "read", interrupted)
    elif case == "symlink":
        (library.root / "originals").symlink_to(library.root.parent)
    elif case == "commit":
        def fail(key):
            raise OSError("write failed")
        monkeypatch.setattr(library, "_invalidate", fail)
    with pytest.raises((AcquisitionError, OSError, ValueError)):
        import_pdf(library, key, name, stream)
    assert not library.members(key) and library.collection(key)["status"] == "empty"
    assert not list(library.root.parent.rglob("*.pdf"))
    assert not list(library.root.rglob("*.part"))


@pytest.mark.parametrize("suffix,identifier", [
    ("abs/0704.0001", "0704.0001"), ("abs/1501.00001v3", "1501.00001v3"),
    ("pdf/hep-th/9901001v2.pdf", "hep-th/9901001v2"),
    ("abs/math.GT/0309136", "math.GT/0309136"),
])
def test_arxiv_id(suffix, identifier):
    assert arxiv_id(f"https://arxiv.org/{suffix}") == identifier


def test_arxiv_import(private):
    library, key = private
    url = "https://arxiv.org/pdf/2403.14403.pdf#page=8"
    canonical = "https://arxiv.org/pdf/2403.14403"

    def download(request):
        assert str(request.url) == canonical and request.headers["accept-encoding"] == "identity"
        return httpx.Response(200, headers={"content-type": "application/pdf"}, stream=httpx.ByteStream(PDF))
    result = import_arxiv(library, key, url, transport=httpx.MockTransport(download))
    row = result["member"]
    assert row["reference"] == url and row["resolved_url"] == canonical
    assert row["revision"] is None and library.read_original(key, row["document_id"]) == PDF
    assert import_pdf(library, key, "again.pdf", BytesIO(PDF)) == dict(result, duplicate=True)


@pytest.mark.parametrize("part", [
    "other.org/pdf/2403.14403", "a@arxiv.org/pdf/2403.14403", "arxiv.org:443/abs/2403.14403",
    "arxiv.org/html/2403.14403", "arxiv.org/abs/2403.14403?x", "arxiv.org/pdf/2403.14403#other",
    "arxiv.org/pdf/2403%2E14403", "arxiv.org/pdf/2413.14403", "arxiv.org/pdf/2403.14403v0",
    "arxiv.org/pdf/xyz/9901001", "arxiv.org/pdf/hep-th/1203001", "arxiv.org/abs/1501.0001",
    "arxiv.org/pdf/0703.0001", "arxiv.org/pdf/2403.00000",
])
def test_invalid_reference(part):
    with pytest.raises(AcquisitionError):
        arxiv_id("https://" + part)


@pytest.mark.parametrize("case,headers,error", [
    ("short", {"content-length": str(len(PDF) + 1)}, "incorrect content length"),
    ("size", {"content-length": "99999999"}, "excessive declared PDF length"),
    ("invalid", {"content-length": "-1"}, "invalid content length"),
    ("type", {"content-type": "text/plain"}, "expected application/pdf"),
    ("encoded", {"content-encoding": "gzip"}, "encoded PDF response"),
    ("redirect", {"Location": "https://other.org"}, "HTTP 302"),
    ("socket", {}, "download failed"),
    ("elapsed", {}, "timed out"),
])
def test_download(private, case, headers, error, monkeypatch):
    library, key = private
    if case == "elapsed":
        times = iter((0, ingest_papers.DOWNLOAD_TIMEOUT_SECONDS + 1))
        monkeypatch.setattr(ingest_papers, "monotonic", lambda: next(times))

    def respond(request):
        if case == "socket":
            raise httpx.ReadTimeout("timeout")
        return httpx.Response(302 if case == "redirect" else 200, headers={"content-type": "application/pdf", **headers},
                              stream=httpx.ByteStream(PDF))

    with pytest.raises(AcquisitionError, match=error):
        import_arxiv(library, key, "https://arxiv.org/abs/2403.14403", transport=httpx.MockTransport(respond))
    assert not library.members(key) and not list(library.root.rglob("*.part"))


def test_download_revision(private):
    library, key = private
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "arXiv:2403.14403v2 [cs.CL]")
        body = doc.tobytes()

    def respond(request):
        return httpx.Response(200, headers={"content-type": "application/pdf"}, stream=httpx.ByteStream(body))

    url = "https://arxiv.org/abs/2403.14403"
    transport = httpx.MockTransport(respond)
    with pytest.raises(AcquisitionError, match="watermark"):
        import_arxiv(library, key, url + "v1", transport=transport)
    assert not library.members(key) and not list(library.root.rglob("*.part"))
    assert import_arxiv(library, key, url, transport=transport)["member"]["revision"] == "2403.14403v2"


def test_detach_before_cleanup_and_retry(private, monkeypatch):
    library, key = private
    row = import_pdf(library, key, "one.pdf", BytesIO(PDF))["member"]
    path = library.original(key, row["sha256"])
    with monkeypatch.context() as patch:
        def denied(*args, **kwargs):
            raise PermissionError("busy")
        patch.setattr(Path, "unlink", denied)
        with pytest.raises(ValueError, match="cleanup pending"):
            library.remove(key, row["document_id"])
    assert not library.members(key) and path.exists()
    library.cleanup()
    assert not path.exists()
    import_pdf(library, key, "one.pdf", BytesIO(PDF))
    library.cleanup()
    assert path.read_bytes() == PDF


def test_restart_cleans_interrupted_stage(tmp_path):
    with catalog(tmp_path) as library:
        abandoned = library.staging / ".intake-xyz.part"
        abandoned.write_bytes(b"partial")
    with catalog(tmp_path):
        assert not abandoned.exists()


def test_cli_round_trip_and_preflight_before_parser(tmp_path, monkeypatch):
    from backend.cli import parse_args, run
    from ingestion import docling_parser

    def command(*args):
        return run(parse_args(["library", "--root", str(tmp_path), *args]))

    key = command("create", "Read")["id"]
    pdf = Path(__file__).parents[1] / "fixtures/corpus/synthetic.pdf"
    row = command("import", key, "--pdf", str(pdf))["member"]
    assert command("members", key) == [row]
    assert command("list")[0]["status"] == "dirty"
    monkeypatch.setattr(docling_parser, "version", lambda name: "test")
    monkeypatch.setattr(docling_parser, "prepare_assets", lambda cache, target: None)

    def convert(source, first, last, cache):
        source.seek(0)
        assert source.read() == PDF
        assert (first, last) == (1, 2)
        raise ValueError("Docling timed out")

    monkeypatch.setattr(docling_parser, "_run", convert)
    with pytest.raises(ValueError, match="timed out"):
        command("inspect", key, row["document_id"])
    assert command("list")[0]["active_digest"] is None
    with catalog(tmp_path) as library:
        library.original(key, row["sha256"]).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="checksum"):
        command("inspect", key, row["document_id"])
    command("remove", key)
    assert not command("list")


def test_restart_after_original_promotion_before_membership_commit(tmp_path):
    with catalog(tmp_path) as library:
        first = library.create("Existing")["id"]
        member = import_pdf(library, first, "one.pdf", BytesIO(PDF))["member"]
        key = library.create("Interrupted")["id"]
        sha = member["sha256"]
        # Simulate the durable state after link() but before committing the member.
        with library.db:
            library.db.execute("INSERT INTO pending_cleanup VALUES (?,?)", (key, sha))
        staged = library.staging / ".intake-interrupted.part"
        staged.write_bytes(PDF)
        library.original(key, sha).hardlink_to(staged)
    with catalog(tmp_path) as library:
        assert not staged.exists() and not library.members(key)
        assert library.collection(key)["status"] == "empty"
        imported = import_pdf(library, key, "retry.pdf", BytesIO(PDF))
        assert not imported["duplicate"] and len(library.members(key)) == 1
        assert not library.db.execute("SELECT * FROM pending_cleanup").fetchall()
        for owner in (first, key):
            assert library.read_original(owner, member["document_id"]) == PDF
