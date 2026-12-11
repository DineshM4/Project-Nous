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

From the repository root, use Python 3.13, uv 0.13.10, and Node 24 with npm. Build the three-paper index from the checked-in PDFs, then build the comparison screen. The fixture runs without a provider key.

```sh
uv run --locked --group test python -m ingestion.cli build --manifest tests/fixtures/comparisons/sources/manifest.json --out work/ui-fixture-corpus
uv run --locked --group test python -m backend.indexing build --blocks work/ui-fixture-corpus/blocks.jsonl --out work/ui-fixture-index --embedding fixture --fixture-manifest tests/fixtures/comparisons/sources/manifest.json
npm --prefix frontend ci
npm --prefix frontend run build
NOUS_MODE=fixture uv run --locked uvicorn backend.app:app --port 8000
```

Open the [comparison screen](http://127.0.0.1:8000/) in a browser. Uvicorn serves the built HTML, JavaScript, CSS, API, and fixture PDFs on this port. In another terminal, inspect readiness, list the fixture papers, and request their comparison.

```sh
curl --fail http://localhost:8000/healthz
curl --fail http://localhost:8000/papers
curl -i http://localhost:8000/comparisons -H 'Content-Type: application/json' \
  -d '{"paper_version_ids":["synthetic-alpha-v1","synthetic-beta-v1"]}'
```

Each response carries a server-generated `X-Request-ID` and `X-Nous-Mode: fixture`. The complete example returns four supported cells per selected paper. Set `NOUS_FIXTURE_EXAMPLE=abstention` or `NOUS_FIXTURE_EXAMPLE=invalid-citation` when starting the service to exercise missing evidence or a 502 validation error. All three examples use local retrieval and citation validation without credentials.

## Comparison screen

Select two or three papers and choose **Compare papers**. Select a supported claim to inspect its canonical excerpts, paper version, and PDF page. Each source link opens the pinned PDF in a new tab. Use Escape or Close to return to the claim. Follow a synthesis link to jump to its supporting matrix cell. Changing the selection clears the comparison.

After preparing the index and installing the frontend dependencies as above, run the API and browser checks from the repository root. The browser suite rebuilds the frontend and starts its own fixture server on port 8174. It checks page refresh, production assets, two- and three-paper comparisons, loading and failure states, and keyboard evidence inspection.

```sh
uv run --locked --group test python -m pytest -q tests/test_api.py tests/integration/test_api.py
(cd frontend && npx playwright install chromium)
npm --prefix frontend test
```

For frontend development with hot reload, keep the API on port 8000 and run `npm --prefix frontend run dev` in a second terminal. Open the URL printed by Vite.

## Held-out benchmark and live release blocker

Dense remains the default retriever. On four held-out papers it supplied all labeled evidence for 9 of 15 answerable tasks, tied with hybrid and ahead of lexical at 7/15. All three modes found 13 of 20 gold groups in the top five. The full normalized extraction contained all 20, and the approved release index contained a labeled alternative for 13.

**The frozen benchmark blocked live release at commit `614165f`.** Only 3 of 20 Gemini comparisons produced valid matrices (2/10 lexical, 1/10 dense). All eight three-paper attempts failed. Thirteen invalid outputs reported 1,581–1,584 candidate tokens under a 1,600-token cap. Four provider failures had unknown usage. The records do not establish the underlying causes.

The paired sample contained 16 cell positions per variant. Twelve per variant were lost to request errors. One shared case yielded all six graded claims. Five had full citation support, one was partially supported, and both variants answered one of six source-absent positions with a valid abstention. Both selected synthesis cases failed under both modes. Source labels and claim judgments were AI-reviewed. [Measured results, grading verdicts and open blocker](eval/phase5/final_results.json) · [Development selection and sampling design](eval/phase5/development_decision.json)

With the original private artifacts, `python -m eval.verify_final --work /path/to/work` checks the frozen configurations, scores and sampled claim coverage offline.

### Live generation repair

Gemini returned `MAX_TOKENS` when the original three-paper development request ran out of its 1,600-token allowance. The service now reserves up to 3,200 output tokens and asks for one short answer per dimension. It still checks the serialized SDK request plus the output reserve against the 16,384-unit limit and makes one attempt per comparison. Diagnostics retain the finish category or HTTP status when available. The public error envelope carries the request ID.

The repaired dense configuration returned complete eight- and twelve-cell matrices on the development pair and triple and on two previously failing, exposed benchmark cases. All 45 citation references across the four repaired responses resolved to supplied same-paper evidence. The original four generic provider failures did not recur and lack enough diagnostic data for attribution. These are live repair checks; the original benchmark scores remain the held-out measurement. [Before/after results](eval/phase5/generation_repair.json)

With the original pinned PDFs, verified release bundles, and approved Free-project key, run the two development comparisons from the phase checkout. If the private data is in another checkout, pass its repository root with `--data-root`.

```sh
uv run --locked --group test python -m backend.smoke live-check --data-root /path/to/Project-Nous
```
