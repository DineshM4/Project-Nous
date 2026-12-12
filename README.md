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

## Phase A · Offline MiniLM check

From the repository root, install the optional CPU model group using Python 3.13 and uv 0.13.10. It shares the existing NumPy, torch and Transformers pins with the macOS ingestion profile. The model group skips Docling and torchvision. The base application still installs the historical Gemini SDK, but this smoke uses only the local encoder. The Linux x86-64 lock selects the official PyTorch CPU wheel.

```sh
uv sync --locked --group local-model
```

For a machine with an empty Hugging Face cache, fetch the pinned snapshot files once. Skip this step if that revision is already cached.

```sh
.venv/bin/hf download sentence-transformers/all-MiniLM-L6-v2 \
  --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
  model.safetensors config.json config_sentence_transformers.json modules.json \
  sentence_bert_config.json 1_Pooling/config.json tokenizer.json tokenizer_config.json \
  special_tokens_map.json vocab.txt
```

Run the commands below in one shell. The first Python process encodes two documents and exits. The second loads the pinned encoder again, encodes a new question and scores the saved vectors. Set a fresh output directory each time. Both runs check for finite, 384-dimensional, unit-length float32 vectors.

```sh
probe_dir=$(mktemp -d)
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
.venv/bin/python scripts/minilm_smoke.py "$probe_dir/documents.npy"
.venv/bin/python scripts/minilm_smoke.py "$probe_dir/documents.npy" \
  --query 'Which passage describes how to find useful excerpts for a reader’s question?'
```

On December 11, 2026 the baseline at `81dc07b` passed all 219 Python tests and rebuilt the keyless eight-cell fixture. The first Alpha citation matched characters [0, 62) of the canonical block and the text on physical PDF page 1. That passage ranked first for the timing question in both lexical and fixture-dense search.

The local-model check used macOS 26.6.2 ARM64, CPython 3.13.7, Sentence Transformers 6.3.0, torch 2.13.0, Transformers 5.8.1 and NumPy 2.5.1. The weights had SHA-256 `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`. The fresh query scored the search and bread passages 0.4918 and −0.0256 respectively. The persisted document matrix was identical before and after the query. The measured processes also rejected Python socket connections, DNS resolution and datagram sends.

| One observed run, local cached weights | Document process | Fresh query process |
|---|---:|---:|
| Wall time including imports and exit | 6.480 s | 5.842 s |
| Model constructor after imports | 0.093 s | 0.059 s |
| Encode, vector check and file I/O | 0.125 s | 0.016 s |
| Peak process RSS | 446.4 MiB | 469.1 MiB |

OS caches were warm. These timings describe one smoke run. The Linux x86-64 CPython 3.13 CPU package set passed a locked install dry run. Linux inference and application hosting remain unverified.

## Phase B · Arbitrary lexical search

The v2 CLI searches arbitrary text with SQLite FTS5. The dense default and fixed queries above apply to the legacy comparison workflow.

Build a v2 lexical bundle from the official BEIR SciFact zip or its extracted `scifact/` directory. The importer checks pinned SHA-256 values for the input files, validates train/test judgments and records their counts. Store the downloaded dataset, indexes and text-bearing results under the ignored `work/` directory. The dataset's approved use here is a local benchmark. [BEIR SciFact archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) · [Upstream notices](https://github.com/allenai/scifact/blob/master/LICENSE.md)

```sh
uv run --locked python -m ingestion.scifact build --input work/phase-b/scifact.zip --out work/phase-b/scifact-lex
uv run --locked python -m backend.indexing verify --bundle work/phase-b/scifact-lex
uv run --locked python -m backend.retrieval search --bundle work/phase-b/scifact-lex --query "cell growth" --top-k 3
```

**Keep test queries out of tuning.** The pinned archive has 809 train and 300 test query IDs. Train IDs `871` and `1291` repeat the exact text of test IDs `870` and `1292`, respectively, and share judged documents. The importer warns about these train IDs and preserves the official counts. Exclude both from development selection. Within train, `85`/`86` and `89`/`90` also repeat text.

Build the paper-search bundle from a verified Phase 1 release. Supply `--data-root` if the pinned PDFs and matching repository manifest live in a different checkout. For synthetic PDFs, use a Phase 1 fixture bundle as the source and its checked-in `--fixture-manifest`.

```sh
uv run --locked --group test python -m backend.indexing build-lexical --source work/phase1-release --out work/phase-b/papers-lex
uv run --locked python -m backend.retrieval search --bundle work/phase-b/papers-lex --query "retrofit frozen language model" --document-id 2112.04426v3 --top-k 1
```

Omit the document filter to search the corpus, or repeat `--document-id` to restrict eligible hits before top-k. BM25 term frequencies for each passage are scored against the same corpus-wide FTS5 index. Filtering changes the eligible list while document frequencies and average passage length remain corpus-wide. Scores use negated SQLite BM25, with higher values ranked first and passage ID breaking ties. Query terms are literal and OR-combined. A punctuation-only or unmatched query returns an empty list. Blank queries and unknown document filters produce an error.

Each hit includes its dataset, original document ID, stable passage ID, text hash, attribution and source locator. SciFact title and abstract offsets are half-open Unicode character ranges in the joined text. For PDFs, raw spans and the one-based page refer to the pinned PDF revision. Rebuilding into the same directory verifies the existing snapshot. Use a new directory for changed inputs.

## Phase C · Search API and context decisions

Start the local search service from the repository root with either Phase B bundle present. The comparison fixture retains its own entry point, `backend.app:app`.

```sh
uv run --locked uvicorn backend.search:app --host 127.0.0.1 --port 8000
```

`GET /healthz` lists verified aliases and their immutable bundle IDs. `scifact` maps to `work/phase-b/scifact-lex` and `papers-local` to `work/phase-b/papers-lex`. Use `GET /healthz?bundle_id=scifact` to check one alias. Startup verifies each bundle independently. A changed or unavailable snapshot returns 503 for that alias. Restart after publishing a verified replacement.

```sh
curl -sS http://127.0.0.1:8000/healthz
for budget in 1600 3200; do
  curl -sS http://127.0.0.1:8000/search -H 'Content-Type: application/json' \
    -d "{\"bundle_id\":\"scifact\",\"query\":\"cell growth\",\"k\":5,\"context_bytes\":$budget}"
done
```

`POST /search` accepts a registered alias and a query of 1–1,024 characters. Optional settings are `mode` (lexical), `document_ids` (1–100 IDs), `k` (1–50, default 10) and `context_bytes` (13–32,768, default 3,200). An unknown alias, invalid filter, unavailable search mode or invalid budget returns 422. Match the response's `request_id` or `error.request_id` to the server-generated `X-Request-ID` header.

Compare the two ordered `results` lists and the corresponding `context.decisions`. The packer considers whole passages by rank, skips duplicates and continues after a passage exceeds the cap. Each decision includes bytes before selection, the trial envelope size (null for duplicates), and the supplied half-open character span when selected. The exact UTF-8 byte count applies to the decoded `context.serialized` string, including the JSON envelope, escaping and separators. `supplied_ids` lists passages in that envelope. Generation and citation checks are marked `not_run`. Retrieval time includes the lexical query and canonical lookup. Packing time covers selection and context serialization. Both exclude HTTP transport.
