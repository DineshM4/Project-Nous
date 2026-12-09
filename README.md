# Project Nous

Nous helps readers compare retrieval methods in research papers side by side, with evidence linked to the exact source revision and page.

The index contains 57 approved passages from eight pinned papers and four precomputed query vectors. Dense retrieval supplied complete evidence for 12 of 16 development tasks and is the default retrieval mode.

## Where to start

| Path | What it contains |
|---|---|
| [corpus/manifest.json](corpus/manifest.json) | The eight paper revisions, checksums, and reuse status |
| [ingestion/](ingestion/) | PDF acquisition, page-local normalization, and bundle verification |
| [tests/ingestion/](tests/ingestion/) and [tests/fixtures/corpus/](tests/fixtures/corpus/) | Ingestion regression tests and the checked-in synthetic PDF fixture |
| [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock) | The Python requirements and pinned dependency versions |
| [scripts/phase0/](scripts/phase0/) | Parser and provider reproduction scripts. |
| [docs/archive/](docs/archive/) | Earlier requirements and draft chunker |

Local working folders are ignored by Git. The `raw/phase0/` and `raw/phase1/` directories cache the pinned PDFs. The `raw/legacy/` directory holds earlier unversioned records, `parsed/phase0/` holds parser pilot outputs, and `work/` is for generated builds.

## Verify the current checkpoint

From the repository root with Python 3.13 and uv 0.13.10:

```sh
uv run --locked --group ingestion --group test python -m pytest -q tests
uv run --locked --group ingestion python -m ingestion.ingest_papers --manifest corpus/manifest.json --offline
uv run --locked --group ingestion python -m ingestion.cli build --manifest corpus/manifest.json --out work/phase1-release --offline --release
uv run --locked --group ingestion python -m ingestion.cli verify --bundle work/phase1-release --release
```

Run the acquisition command with the manifest and omit `--offline` to populate an empty PDF cache from the pinned URLs. Each build writes a manifest snapshot, `blocks.jsonl`, and `report.json`. Use a fresh output directory when inputs or parser settings change.

Release verification checks every approved block ID and text hash against the repository manifest and the pinned PDFs. For a full-text local build, omit `--release` and choose a separate output directory. Keep raw PDFs and full-text builds in ignored local paths.

## Comparison walkthrough

Run the synthetic two-paper example offline from the repository root:

```sh
uv run --locked --group ingestion python -m backend.smoke fixture
```

The walkthrough rebuilds the fixture index and checks the shared response files. It prints one claim with its canonical excerpt and PDF page, then demonstrates a withheld passage, an invalid citation, and a simulated provider timeout.

With the verified release bundles in `work/phase1-release` and `work/phase2-release`, run one live comparison in an interactive terminal:

```sh
uv run --locked --group ingestion python -m backend.smoke live
```

The command verifies the pinned sources, prompts for the Free-project Gemini key with input hidden, and submits approved RETRO and Self-RAG passages. It writes a redacted report under `work/phase3-smoke/` with the supplied IDs and spans, outcome, timing, and available token usage. A failed comparison exits with a nonzero status.

## Local fixture API

Build the three-paper index once from the checked-in synthetic PDFs. The test dependency group includes the PDF parser used for this offline step.

```sh
uv run --locked --group test python -m ingestion.cli build --manifest tests/fixtures/comparisons/sources/manifest.json --out work/ui-fixture-corpus
uv run --locked --group test python -m backend.indexing build --blocks work/ui-fixture-corpus/blocks.jsonl --out work/ui-fixture-index --embedding fixture --fixture-manifest tests/fixtures/comparisons/sources/manifest.json
NOUS_MODE=fixture uv run --locked uvicorn backend.app:app --port 8000
```

In another terminal, inspect readiness, list the fixture papers, and request their comparison.

```sh
curl --fail http://localhost:8000/healthz
curl --fail http://localhost:8000/papers
curl -i http://localhost:8000/comparisons -H 'Content-Type: application/json' \
  -d '{"paper_version_ids":["synthetic-alpha-v1","synthetic-beta-v1"]}'
```

Each response carries a server-generated `X-Request-ID` and `X-Nous-Mode: fixture`. The complete example returns four supported cells per selected paper. Set `NOUS_FIXTURE_EXAMPLE=abstention` or `NOUS_FIXTURE_EXAMPLE=invalid-citation` when starting the service to exercise missing evidence or a 502 validation error. All three examples use local retrieval and citation validation without credentials.

## Comparison screen

Start the local fixture API on port 8000 using the instructions above. The three-paper index lives in its own directory, so an existing two-paper build can coexist with it. Run the frontend from the repository root with Node 24 and npm.

```sh
npm --prefix frontend ci
npm --prefix frontend run dev
```

Open the local URL printed by Vite. The development server forwards the paper library and comparison requests to the API. Select two or three papers and choose **Compare papers**. Select a supported claim to inspect its canonical excerpts, paper version, and PDF page. Each source link opens the pinned PDF in a new tab. Use Escape or Close to return to the claim. Follow a synthesis link to jump to its supporting matrix cell. Changing the selection clears the comparison.

Run the browser checks with the complete three-paper fixture API running on port 8000. Playwright starts a separate frontend on port 5174.

```sh
npm --prefix frontend run build
(cd frontend && npx playwright install chromium)
npm --prefix frontend test
```
