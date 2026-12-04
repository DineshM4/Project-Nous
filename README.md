# Project Nous

Nous helps readers compare retrieval methods in research papers side by side, with evidence linked to the exact source revision and page.

Phase 1 verified eight pinned PDFs and approved 57 source-linked method blocks for the V1 bundle and excerpt display. See the [source and reuse review](docs/phase1-provenance.md).

## Where to start

| Path | What it contains |
|---|---|
| [PLAN2.md](PLAN2.md) | The active V1 plan and progress tracker |
| [corpus/manifest.json](corpus/manifest.json) | The eight paper revisions, checksums, and reuse status |
| [ingestion/](ingestion/) | PDF acquisition, page-local normalization, and bundle verification |
| [tests/ingestion/](tests/ingestion/) and [tests/fixtures/corpus/](tests/fixtures/corpus/) | Ingestion regression tests and the checked-in synthetic PDF fixture |
| [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock) | The Python requirements and pinned dependency versions |
| [docs/feasibility.md](docs/feasibility.md) and [scripts/phase0/](scripts/phase0/) | Phase 0 results and reproduction scripts. |
| [docs/archive/](docs/archive/) | The original plan, old requirements list, and draft chunker |

Local working folders are ignored by Git. The `raw/phase0/` and `raw/phase1/` directories cache the pinned PDFs. The `raw/legacy/` directory holds earlier unversioned records, `parsed/phase0/` holds parser pilot outputs, and `work/` is for generated builds.

## Verify the current checkpoint

From the repository root with Python 3.13 and uv 0.13.10:

```sh
uv run --locked --group ingestion --group test python -m pytest -q tests/ingestion
uv run --locked --group ingestion python -m ingestion.ingest_papers --manifest corpus/manifest.json --offline
uv run --locked --group ingestion python -m ingestion.cli build --manifest corpus/manifest.json --out work/phase1-release --offline --release
uv run --locked --group ingestion python -m ingestion.cli verify --bundle work/phase1-release --release
```

Run the acquisition command with the manifest and omit `--offline` to populate an empty PDF cache from the pinned URLs. Each build writes a manifest snapshot, `blocks.jsonl`, and `report.json`. Use a fresh output directory when inputs or parser settings change.

Release verification checks every approved block ID and text hash against the repository manifest and the pinned PDFs. For a full-text local build, omit `--release` and choose a separate output directory. Keep raw PDFs and full-text builds in ignored local paths.
