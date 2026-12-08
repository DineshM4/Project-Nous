import pytest


@pytest.fixture(scope="module")
def comparison_index_dir(tmp_path_factory):
    from backend import indexing
    from ingestion.cli import build_bundle

    folder = tmp_path_factory.mktemp("comparison-index")
    manifest = indexing.ROOT / "tests/fixtures/comparisons/sources/manifest.json"
    build_bundle(manifest, folder / "corpus", root=indexing.ROOT)
    indexing.build_index(folder / "corpus/blocks.jsonl", folder / "index", "fixture", fixture_manifest=manifest)
    return folder / "index"


@pytest.fixture(scope="module")
def comparison_index(comparison_index_dir):
    from backend import indexing

    with indexing.open_index(comparison_index_dir) as opened:
        yield opened
