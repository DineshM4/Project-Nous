# Reproduction notes

[Quickstart](../README.md#quickstart) · [Developer guide](developer-guide.md) · [Development](#development) · [Search API](#search-api) · [PDFs](#approved-pdfs) · [SciFact](#scifact) · [MiniLM](#offline-minilm-check) · [Qdrant](#qdrant) · [Release readiness](#release-readiness)

Run from the repository root. Use **fresh evaluation output directories**. Keep verified v3 indexes. For older builds, follow the [migration steps](#migrating-to-schema-v3). Keep one offline writer per output, let a competing builder finish before retrying, and restart the app after changing built-in bundles. Keep inputs and generated results in ignored `raw/` and `work/` directories.

## Dependency groups

Follow the [README quickstart](../README.md#quickstart) for the local application. The reference setup used macOS arm64, CPython 3.13.5, SQLite 3.47.1 with FTS5, uv 0.13.10, Node 24.18.0 and npm 11.16.0. [pyproject.toml](../pyproject.toml), [uv.lock](../uv.lock) and [package-lock.json](../frontend/package-lock.json) define the install. Use `uv sync --locked` with **all** groups you want to keep, then use `.venv/bin/python`. A plain sync can prune optional dependencies.

| Group | What it supplies | Additional requirements |
|---|---|---|
| Base | API, SQLite search, NumPy, tokenizers and SciFact import | A verified index for search. Packing uses the pinned MiniLM tokenizer even for lexical results. |
| `curated` | PyMuPDF and certifi for fixture and approved PDF builds | Included fixtures or verified approved revisions |
| `intake` | HTTPX and PDFium for private import | A text PDF or network access to arXiv |
| `chunking` | Sentence splitting with pySBD | Tokenizer for the selected profile |
| `ingestion` | All three groups above, Docling runtime and worker memory checks | Layout and fast table files for private extraction. Lexical builds still need chunk tokenization. |
| `local-model` | CPU embedding, semantic boundaries and optional reranking | Cache weights for the requested model. A lexical semantic build also needs its boundary encoder. |
| `qdrant` | Local projection client | Optional [Compose service](#qdrant) and a verified dense build |
| `provider` | Google GenAI SDK | Optional [server key and explicit transfer](#optional-generation) |
| `evaluation` | IR metrics and independent scoring | Separate SciFact inputs for research runs |
| `test` | pytest, HTTP test client, evaluation, curated, intake and chunking | Real parser, model, service and provider checks need their respective groups |

**Fixture only.** If you need just the synthetic lexical demo, use `uv sync --locked --group curated` and the [tokenizer-only download](#offline-minilm-check) in place of the application sync and model downloads. Keep the npm steps for the UI. Continue with [Build and search](../README.md#build-and-search). Library remains visible even when its dependencies are missing.

## Development

### Lean CI

The [GitHub Actions workflow](../.github/workflows/ci.yml) runs on pushes to `main` and pull requests targeting `main`. One Ubuntu 24.04 job has a 15-minute limit and read-only repository access. The package caches use `uv.lock` and `frontend/package-lock.json`. No model cache, library, credentials, private archive, research exports or live services are required. The first installation needs network access to fetch tools, packages and Chromium.

Run these checks from the repository root with uv 0.13.10 and Node 24. Use a separate test checkout if you want to keep an existing full environment. The locked sync selects only the base and test dependencies. Leave port 8174 free.

```sh
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
uv sync --locked --python 3.13.5 --group test
.venv/bin/python -c "import sqlite3; sqlite3.connect(':memory:').execute('CREATE VIRTUAL TABLE smoke USING fts5(text)'); print(sqlite3.sqlite_version)"
.venv/bin/python -m pytest -q -rs --strict-markers -m "not optional" tests
npm --prefix frontend ci
npm --prefix frontend run build
(cd frontend && ./node_modules/.bin/playwright install --no-shell chromium)
(cd frontend && NOUS_LEAN=1 ./node_modules/.bin/playwright test --reporter=list)
```

On the Ubuntu runner, Playwright also uses `--with-deps` to install system libraries. Use full Chromium for PDF popup navigation. The headless shell can leave that popup at `about:blank`. The build runs TypeScript with unused local and parameter checks before Vite. The browser profile uses one worker, fresh browser contexts and a temporary server with a new lexical fixture and library. It ignores optional service flags. It substitutes a synthetic counter only in this test process. The five-match and first-match costs are 136 and 36 test tokens. The full profile retains the pinned MiniLM checks of 372 and 83.

**Required tests should produce zero skips.** pytest deselects `optional` cases and Playwright excludes `@optional`. The remaining suite includes offline integration tests, mocked failures, citation and privacy checks, source navigation, comparisons and stale responses. CI writes temporary JUnit reports and fails on a missing or empty suite or any unexpected skip. Test failures, focused Playwright tests and build errors fail the job. The local commands above print results directly. To repeat the browser checks, append `--repeat-each=2` to the Playwright test command.

### Full local validation

Use a test checkout with synthetic inputs. Before enabling offline mode, cache the [selected model and parser assets](../README.md#prepare-the-local-application). Leave credentials unset. Include all desired groups together in the sync. For example, to run the ordinary suite plus available local checks, use the following commands.

```sh
uv sync --locked --python 3.13.5 --group test --group ingestion --group local-model
.venv/bin/python -m pytest -q -rs tests
```

Use `-m optional` to select just the optional pytest cases. Inspect the skip reasons. A skipped capability has not been validated.

| Optional profile | Prerequisites and selection |
|---|---|
| Real counter and encoders | The [pinned counter](#offline-minilm-check) enables the exact envelope test. Cache both encoders and Docling for `NOUS_PRIVATE_TEST=1` and the synthetic private round trip. [Fixture vectors](#offline-minilm-check) enable dense and MMR browser tests. |
| Cross-encoder | Cache the [reranker](#optional-minilm-reranking) and set `NOUS_RERANK_TEST=1`. |
| Qdrant | Add `--group qdrant`, prepare [the service and SciFact dense bundle](#qdrant) and set `NOUS_QDRANT_TEST=1`. The private round trip can also check both vector widths. |
| Provider transport | Add `--group provider` for the four SDK transport tests. Requests are mocked. No key is needed. |
| Historical archive | The [private recovery procedure](#four-encoder-archive) enables the isolated synthetic regression wrapper. The legacy command redirect stays in the required suite. |
| Additional browser coverage | Approved and SciFact indexes, a synthetic collection ID in `NOUS_PRIVATE_FIXTURE`, or separately prepared saved summaries enable the corresponding optional cases. Use only existing authorized summaries. |

For the broader browser suite, finish the [quickstart](../README.md#quickstart) and stop the server. Leave `NOUS_LEAN` unset. Playwright rebuilds the UI and starts the ordinary app on port 8174 using that checkout’s library. The private round trip adds a disposable server on 8175. Keep uv on PATH and set `UV_NO_SYNC=1` to preserve installed groups. Use installed Chrome as below or set `BROWSER_CHANNEL=chromium` with the full Chromium installation above.

```sh
UV_NO_SYNC=1 BROWSER_CHANNEL=chrome npm --prefix frontend test
```

For hot reload, keep the app on port 8000 and run `npm --prefix frontend run dev` in a second terminal. [Vite](../frontend/vite.config.ts) proxies `/search`, `/collections` and fixture PDFs. Use the built UI on port 8000 for same-origin writes.

## Release readiness

**Ready for single-user local release review.** The [hosted run](https://github.com/DineshM4/Project-Nous/actions/runs/50924759461) passed on main at `e7e6917` before the rehearsal. The following checks cover that application revision. This checkpoint changes documentation only.

**Cache-assisted clean install.** A fresh main clone on Apple silicon macOS 26.6.2 started without a virtual environment, frontend dependencies, build, indexes or library. It reused installed Python 3.13.5, uv 0.13.10, Node 24.18.0 and npm 11.16.0, local uv and npm package caches, pinned Hugging Face files for MiniLM, BGE-base, Docling layout and fast tables, the optional reranker and the pinned Qdrant image. Playwright downloaded Chromium 159.0.8154.6 and FFmpeg into fresh storage. First-time downloads of the application packages, weights and container image remain untested.

| Check | Observed result |
|---|---|
| [Quickstart](../README.md#quickstart) | Locked ingestion and local-model groups passed `uv pip check`, as did the expanded environment with test, provider and Qdrant groups. SQLite 3.47.1 FTS5, asset hashes, `npm ci`, TypeScript including unused declarations and Vite passed. Three fixture PDFs produced 20 verified passages. |
| [Lean CI](#lean-ci) | Hosted Ubuntu and a separate local checkout each passed 375 backend and 27 browser tests with zero required skips. The profile excluded 9 backend and 13 browser cases. |
| [Full local](#full-local-validation) | 382 backend passed, 2 skipped (archive and SciFact Qdrant). 33 browser passed, 7 skipped (four saved reports, two research-index cases and SciFact Qdrant). No test failures. SWIG and pySBD warnings and npm’s optional `fsevents` script warning were nonblocking. |
| [Private Library](#collection-api) | Empty start, import, duplicate, Docling extraction, MiniLM, shared and native Balanced, lexical, dense and hybrid search passed. Shared boundaries preserved child IDs. Native boundaries changed them. Verified source slices, document hash, extraction ID, page links and evidence IDs. Removal survived restart with an empty library. |
| [Lab walkthrough](#five-minute-lab-walkthrough) | Chromium reproduced 372 → 83 tokens, the fused cutoff, reranker movement, both PDF links and the Explore request ID in Lab. A separate synthetic PDF expanded a 295-token core to 827 tokens. At 295 the core survived alone. At 294 it was omitted. |
| [Recovery](#collection-recovery) | An empty model cache caused `503 assets_unavailable`. The PDF stayed intact and no build activated. Restoring the pinned cache, restarting and retrying with `{}` succeeded. A rebuild rejected the prior digest with `409 stale_bundle`. |
| [Live Qdrant](#qdrant) | The targeted private integration test passed. Exact result IDs matched NumPy on both vector widths. Stopping the service returned 503 for search and projection while NumPy worked. Restart and re-verification recovered the same projection. Chromium also exercised exact, default Qdrant and NumPy on the synthetic fixture. The disposable volume was removed. |
| [Private archive](#four-encoder-archive) | A separate restore verified the bundle checksum, parent, commit, tree and Git integrity. Both archive tests passed there. A stale remote HEAD left by removing the temporary clone’s remote was cleared in that clone before the successful rerun. |
| Release files | `git fsck --full` passed in the source repository and fresh checkout. A tracked-path and common credential pattern scan found no secrets, private documents, indexes, weights or private archives among 123 text files and three manifest-verified synthetic PDFs. The scan covers the release tree only. |

**Evidence limits.** Of 166 historical manifest entries, 139 were rehashed successfully. The remaining 27 were checked for manifest format and file presence only to avoid opening held-out questions or related drafts. The [saved ranking failure](#replay-query-3) and [development intervals](developer-guide.md#compare-chunk-profiles-by-source-interval) were checked against existing outputs. No benchmark or live generation ran. Provider tests used mocks. A completely cold install, full Linux model validation, external research profiles and answer quality remain outside this result.

## Search API

Start `backend.app:app` as shown in the [quickstart](../README.md#start-the-app). It serves Library, Explore and Lab at `/`. Check `GET /search/healthz` for available indexes or append `?bundle_alias=fixture` to check one alias. A missing frontend build leaves the search API available.

| Collection | Request alias | Preferred index | Lexical fallback |
|---|---|---|---|
| Synthetic papers | `fixture` | `work/demo-dense` | `work/demo-lex` |
| Approved papers | `papers` | `work/papers-dense` | `work/phase-b/papers-lex` |
| BEIR SciFact | `scifact` | `work/scifact-dense` | `work/phase-b/scifact-lex` |

At startup the service tries dense first, then the lexical fallback for a missing or invalid dense bundle. A **retired encoder** on the preferred path blocks that alias, including fallback, until [migration](#migrating-to-schema-v3). A dense index includes the lexical data and can still serve BM25 if the model is absent. If neither index verifies, the collection stays out of the search catalog. Restart after changing built-in files. The service never swaps snapshots during a search.

A private build registers its verified `u_<id>` alias on completion. The Lab checks the ready catalog on focus, on returning to a visible tab, every two seconds while visible and after a stale response. A changed or removed selection clears both displayed runs and cancels outstanding searches. Use `{}` on the [build endpoint](../README.md#build-and-search-a-private-collection) to retry the last valid settings after a failure.

`GET /search/catalog` reports each `bundle_alias`, snapshot digest `bundle_id`, document and passage counts, paper choices, modes and backends. Send the alias in [the POST body](../experiments/fixture-context.json). The response echoes it in `config.bundle_alias` and identifies the snapshot in `bundle_id`. The old `bundle_id` request field returns 422. Rebuild browser assets when upgrading.

| Field | Meaning and limits |
|---|---|
| `bundle_alias`, `query` | Registered alias and 1–1,024 trimmed characters. Lexical search joins literal terms with OR. Punctuation-only queries produce no lexical hits. |
| `expected_bundle_id` | Optional digest from the catalog. A different active digest or a removed private alias returns 409. Fetch the catalog again before retrying. |
| `document_ids` | Omit for all documents or supply 1–100 known IDs. Repeat `--document-id` on the CLI. |
| `mode`, `dense_backend` | `lexical` by default. For `dense` or `hybrid`, use `numpy` (default), `qdrant-exact` or `qdrant`. Omit the backend for lexical search. |
| `k`, `context_tokens` | Return 1–50 hits (default 10). Allow 10–32,768 MiniLM tokens including the JSON envelope (default 1,024). |
| `expansion` | Choose `flat` (default), `neighbors` or `parent`. |
| `mmr_lambda` | Optional weight from 0 to 1 for greedy MMR packing. Requires compatible local vectors. |
| `component_depth`, `rrf_constant` | Hybrid only. Set each branch limit from k to 100 (default the larger of k and 20). The constant is 1–1,000 (default 60). |
| `rerank` | Boolean, off by default. [Local MiniLM reranking](#optional-minilm-reranking) scores up to `max(k, 20)` filtered passages before the final cutoff. Hybrid depth must cover that pool. |
| `generate` | Strict boolean, default `false`. Only `POST /search` supports [optional answers](#optional-generation). |

The generic CLI defaults to k 10, like the API. Library CLI search uses k 5. Both CLI search commands accept `--context-tokens`, `--expansion` and `--mmr-lambda`. Use token counts throughout. Follow the [counter setup](#offline-minilm-check) before enabling offline mode or running the browser suite. The counter checks the MiniLM revision and tokenizer file hash, disables padding and truncation, then includes one [CLS] and one [SEP] around the entire compact JSON envelope. The empty envelope costs ten tokens. A missing or incompatible counter returns rankings with `context.status` set to `counter_unavailable` and null usage and serialization.

For a reproducible request, fetch the catalog, copy the selected `bundle_id` into `expected_bundle_id` and send the alias. This example uses only the included fixture and the [tracked request](../experiments/fixture-context.json). Run from a second shell.

```sh
.venv/bin/python - <<'PYTHON'
import json
from pathlib import Path
from urllib.request import Request, urlopen

base = "http://127.0.0.1:8000/search"
body = json.loads(Path("experiments/fixture-context.json").read_text())
with urlopen(base + "/catalog") as response:
    catalog = json.load(response)
entry = next(item for item in catalog if item["bundle_alias"] == body["bundle_alias"])
body.update(expected_bundle_id=entry["bundle_id"], context_tokens=83, generate=False)
request = Request(base, json.dumps(body).encode(), {"Content-Type": "application/json"})
with urlopen(request) as response:
    run = json.load(response)
print(run["bundle_id"], len(run["results"]), run["context"]["used_tokens"], run["answer"])
PYTHON
```

Expect the digest, five hits, 83 tokens and `None`. For a stale digest, refresh the catalog and check the build before repeating the request. An unknown alias normally returns 422, a missing private alias or stale digest returns 409 and an unavailable registered built-in can return 503. Use the local origin for writes. A mismatched browser origin returns 403.

### Collection API

Use `GET /collections` for library state, including unavailable built-ins and unbuilt private collections. Retired private collections report `read_only=true` and `status="retired"`. Their stored digest may remain visible. Only the search catalog advertises active builds. A retired search or mutation returns 409. Keep originals and follow the [separate collection migration](../README.md#build-and-search-a-private-collection).

| Operation | Request and result |
|---|---|
| Create | `POST /collections` with `{"name":"Reading"}` returns 201 and an `id`. Defaults are `structure` and `minilm`. Use this ID for `{key}`, without the search alias prefix. |
| Import | `POST /collections/{key}/documents` with raw `application/pdf` bytes and optional URL-encoded `X-Filename`, or JSON `{"arxiv":"https://arxiv.org/abs/2403.14403v2"}`. Use `result.member.document_id` for `{doc}`. New membership invalidates the build. Duplicate bytes reuse a member. |
| Inspect | `GET /collections/{key}` lists members. `GET /collections/{key}/documents/{doc}` uses verified stored elements when ready or runs Docling on an unbuilt active collection. Append `/source` for the verified PDF, including on retired collections. |
| Build | `POST /collections/{key}/build` with `{}` builds or retries stored settings. For shared Balanced use `{"preset":"structure","model":"bge-base","chunk_profile":"minilm"}`. For native Balanced set `chunk_profile` to `bge-base`. A successful build returns `bundle_alias` and `bundle_id` for search. |
| Project | On a dense build, use `POST /collections/{key}/projection` with `{}` or include `"project":true` in the build request. If projection fails, check the catalog for the local build before retrying the projection. |
| Remove | `DELETE /collections/{key}/documents/{doc}` invalidates the build and detaches a member. `DELETE /collections/{key}` removes the entire private collection. Back up originals first. |

### Collection recovery

| Private state | Available operations |
|---|---|
| `empty` | Import or remove the collection. Add a document before building. |
| `dirty` or `failed` | Review members and originals, inspect with Docling, import, remove or build. No search or projection. |
| `building` | Wait and refresh. The synchronous writer can return 409 `busy` to other library requests. The alias stays out of search. |
| `ready` | Explore advertised modes, inspect stored structure, rebuild or edit membership. Project only a verified dense build. |
| `retired` | List members and open verified originals. Preserve the collection and migrate separately. |

**Interrupted import or removal.** Restart with the same library and inspect membership. Startup discards abandoned staging files. Retry a missing import with the same bytes. Duplicate bytes reuse the member. A pending original left before membership committed is cleaned on the next new import or explicit cleanup. A removal can commit before cleanup fails. Check membership before retrying. For `cleanup_pending` or `cleanup_failed`, restore any needed local services, stop the app and run `.venv/bin/python -m backend.cli library cleanup`. Cleanup can delete detached originals and superseded owned builds. Keep independent backups. Never edit SQLite to clear pending work.

**Failed build.** Restart converts interrupted builds to `failed`. The requested valid settings remain for **Retry build** or `POST /collections/{key}/build` with `{}`. A failure leaves no searchable replacement. The old digest is not reactivated. Staging a replacement defers cleanup and retains the previous verified directory through that build attempt. Later cleanup can reclaim inactive files. Check `last_error` and the HTTP error code before retrying.

| Symptom | Next step |
|---|---|
| `invalid_document`, `too_large`, `download_failed` | Check the link or import an unencrypted text PDF up to 32 MiB and 100 pages. For a network failure, check connectivity or use a local copy. |
| `intake_unavailable`, `assets_unavailable`, `encoder_unavailable` | Restore the [locked groups and pinned assets](../README.md#prepare-the-local-application), then restart. A verified dense index may still offer lexical search. A missing evidence counter leaves rankings only and sends no evidence. |
| `memory_limit`, `parser_timeout`, `parser_failed` | Free memory, try a smaller document or inspect the PDF and Docling setup. Incomplete extraction cannot activate a build. |
| `source_changed`, `stale_bundle`, `index_unavailable`, `evidence_unavailable` | Refresh the catalog and discard stale results. If the build stays unavailable, verify originals against backups and rebuild. Restart after replacing built-ins. Do not cite an unverified result. |
| `projection_unavailable` or Qdrant search fails | Check whether the local build is ready. Select NumPy explicitly, or restore [Qdrant](#qdrant) and retry projection. Use repair only for a projection owned by that build. A requested Qdrant search never silently switches engines. |

Use the request ID when reporting an error. Leave document contents, questions, paths and credentials out of diagnostics.

### Optional generation

With `generate=false` the search stays local and `answer` is null. For generation add `--group provider` to the same locked sync, set `GEMINI_API_KEY` in the Uvicorn process environment using your secret manager and restart. The app reads the environment directly. Keep keys out of the browser, request body, logs and version control. The server does not load a project `.env` file automatically. Leave it unset for local demos.

Only with permission to transmit the selected text, choose **Send to Google and answer** in Explore or send `{"bundle_alias":"fixture","query":"inference time","k":5,"context_tokens":1024,"generate":true}` to `POST /search`. This runs a new search. [answers.py](../backend/answers.py) sends the question and final evidence block IDs and text, along with instructions and a response schema, to Google Gemini (`gemini-3.1-flash-lite`). Private passages can be included. Original PDFs and unsupplied hits stay local. Hugging Face offline mode does **not** block provider calls or arXiv requests.

The server makes at most one attempt with a 20-second deadline, a conservative input estimate and a 2,048-token output limit. Missing evidence or a missing key yields `no_evidence` or `missing_key` without a call. Inspect `answer.status` even on HTTP 200. `unavailable`, `limit`, `quota`, `timeout`, `provider_error`, `malformed` and `invalid_citation` leave retrieval intact. For `supported` or `partial`, resolve each claim’s `evidence_ids` against this response's `context.evidence[].id`. `insufficient` has no claims. Check claim support yourself. Live answers and quality remain unverified.

### Evidence trace

By default the server tries the top k cores in rank order, skipping duplicates and continuing past oversized matches. It then attempts to expand accepted matches. A parent contains at most four children. If it cannot fit, try both immediate neighbors, then the preceding and following sides separately. Keep the core when all trials fail. Native windows may join inside a single approved block or SciFact record. Separate excerpts, gaps and section boundaries stop expansion.

Each trial merges compatible intervals in a copy, renders the final blocks and tokenizes the whole candidate envelope. This costs one full count per proposal, at most five per match. Only a fitting trial commits. Inspect `context.decisions[].attempts` for token counts and reasons. A match keeps its original rank, score, text and source. Follow its `evidence_id` to `context.evidence[].id` within the response. Each block links the contributing `match_ids` and records added `context_only` ranges. Half-open element offsets count Unicode code points. The renderer adds one newline between elements. The evidence ID binds the revision, extraction, ordered intervals, renderer and text digest. `context.serialized` contains exactly the supplied IDs and text. Packing includes evidence rendering and token counting. Both timers exclude generation, HTTP and browser rendering.

MMR changes the order of packing attempts over the same final hits. It rewards query cosine and penalizes maximum similarity to already chosen passages. With λ zero the first tie follows original rank, while λ one sorts by query cosine. Compare `mmr`, `timings_ms.mmr` and the selected source ranges. Diversity can displace a useful match under a tight cap.

### Two budget checks

The [synthetic walkthrough](../README.md#see-the-difference-between-ranking-and-packing) supplies five matches at 1,024 tokens (372 used) and one at 83 tokens. Ranking and branch scores stay fixed.

With the v3 approved dense index, select paper `2403.14403v2`, search `architecture parameters adaption` in lexical mode, set k to 1 and choose adjacent passages. At 302 tokens the previous window adds the discussion of choosing a strategy for each query on page 5. At 301 tokens the same 302-token trial fails and the 80-token core remains. The other side belongs to a separate excerpt and cannot be joined.

**Troubleshooting.** For 422 check aliases, filters, mode and bounds. For 503 check the requested alias, run `.venv/bin/python -m backend.cli verify --bundle work/demo-lex` with the relevant directory and restart. A changed bundle requires a verified replacement. A missing model may leave a dense bundle available for lexical use only. If the API works but `/` returns 503, rebuild frontend assets and restart.

## Data and attribution

- **PDFs.** [corpus/manifest.json](../corpus/manifest.json) records versioned sources, pins, authors, change notices, reuse decisions and license evidence, including the separate TeaRAG notice. Retain them with excerpts. Keep original PDFs and full extractions private. Review [PyMuPDF licensing](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright) before packaging the parser.
- **SciFact** (Wadden et al., 2020), distributed through **BEIR** (Thakur et al., 2021). The [upstream notices](https://github.com/allenai/scifact/blob/master/LICENSE.md) reference CC BY 4.0 for claims and annotations and ODC-By 1.0 for the abstract database. The [BEIR mirror](https://huggingface.co/datasets/BeIR/scifact) and [AllenAI dataset card](https://huggingface.co/datasets/allenai/scifact) list different terms. Use the pinned archive locally and review terms before redistributing text, vectors or traces.

## Approved PDFs

The [manifest](../corpus/manifest.json) pins each revision, checksum, size, page count and approved selection. On a fresh machine, use `fetch-papers` to download missing files. Add `--offline` to require cached files. A failed check leaves the cached PDF and manifest untouched. If the cache is complete, you can skip the fetch command.

```sh
.venv/bin/python -m backend.cli fetch-papers
.venv/bin/python -m backend.cli build papers --out work/phase-b/papers-lex
.venv/bin/python -m backend.cli verify --bundle work/phase-b/papers-lex
.venv/bin/python -m backend.cli search --bundle work/phase-b/papers-lex --query "retrofit frozen language model" --document-id 2112.04426v3 --top-k 1
```

The offline build checks the original bytes, parses each PDF once and indexes only the 57 approved excerpts. `verify` checks the published files, source metadata, approved IDs and text hashes, FTS postings and any vectors. It can run without the original PDFs or parser. Repeat `build` to recheck the raw inputs and compare the resulting records with the existing output.

The paper locator preserves the PDF revision, one-based physical page and native block spans. Context spans use half-open character offsets in normalized text.

## Migrating to schema v3

The synthetic fixture, approved papers **and SciFact** now share one SQLite and FTS5 format. The v3 reader rejects v2 bundles. Use the [six registered paths](#search-api) to check each lexical and dense bundle you use.

1. Run `.venv/bin/python -m backend.cli verify --bundle PATH` for each existing directory. Keep verified v3 bundles. Check the source and encoder in the manifest before choosing a replacement.
2. Stop the app before changing built-in directories. Move each old bundle intact to a unique backup path outside the registered paths. Keep the original PDFs, pinned SciFact archive, old projections and historical runs. Never edit a manifest version or SQLite file in place.
3. Rebuild missing lexical indexes at fresh paths using the [synthetic PDFs](../README.md#build-and-search), [approved revisions](#approved-pdfs) or [SciFact archive](#scifact). The fixture and approved builders use the `curated` group. The record importer needs only the core environment.
4. For dense search, cache the [pinned MiniLM files](#offline-minilm-check) and run the matching commands below **only for missing dense outputs**. Each dense bundle includes its own lexical index. These examples use MiniLM. To change encoders, cache [the pinned files](../README.md#build-and-search-a-private-collection) and pass `--model bge-base` to `add-dense` with a fresh output path. Use the original lexical bundle as input. Never overwrite a retired vector bundle.
5. Verify each new bundle. If using [Qdrant](#qdrant), run `build-qdrant --bundle PATH` against each new dense bundle with the app stopped. The digest selects a separate projection. Rebuild frontend assets, restart the app and compare `GET /search/catalog` with the new manifests.

```sh
.venv/bin/python -m backend.cli add-dense --from-bundle work/demo-lex --out work/demo-dense
.venv/bin/python -m backend.cli add-dense --from-bundle work/phase-b/papers-lex --out work/papers-dense
.venv/bin/python -m backend.cli add-dense --from-bundle work/phase-b/scifact-lex --out work/scifact-dense
```

| Pinned source | Lexical passages | Dense passages in the verified MiniLM build |
|---|---:|---:|
| Three synthetic PDFs | 20 | 20 |
| Eight approved papers | 57 | 62 |
| SciFact titles and abstracts | 5,183 | 10,473 |

The dense builder splits long inputs before encoding and rejects truncation. A slice retains its approved block or record ID and range. The original document counts stay the same. When the Lab selects a dense bundle, BM25 also searches its bounded passages.

### Historical replay

Use a separate directory with the original code, lockfile, inputs and instructions for each experiment. Save new outputs under fresh `work/` paths. Keep the checked-in `eval/` files unchanged.

| Historical run | Revision and instructions |
|---|---|
| Standalone lexical train run | [e2c9cfb](https://github.com/DineshM4/Project-Nous/blob/e2c9cfb9a1c749fec283493cd5b849c2c299405a/README.md#reproduce-the-lexical-benchmark) |
| Frozen three-mode train and test tables | [3b4cc03](https://github.com/DineshM4/Project-Nous/blob/3b4cc03803a5b6cd1cbb67541fbeaea9c18637a5/README.md#local-dense-and-hybrid-search) |
| Archived Qdrant threshold experiment | [cf23d3c](https://github.com/DineshM4/Project-Nous/tree/cf23d3c274544229090a5f66111a9fd3a58a8659) |

For example, export the three-mode revision from the repository root. In that directory follow its README to prepare the pinned SciFact archive, model cache and indexes, then run **Repeat and verify**. Compare `metrics.tsv` and `run.trec` with the corresponding mode under `eval/scifact-local/` in that export. Wall times vary by host.

```sh
replay=$(mktemp -d)
git archive 3b4cc03 | tar -x -C "$replay"
cd "$replay"
```

Return to the current checkout for the v3 instructions below.

## SciFact

Download the [BEIR archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) once. Skip the download if cached. The importer checks the archive and member hashes. It also accepts an extracted directory, but the frozen experiments expect this zip path.

```sh
mkdir -p work/phase-b
curl --fail --location https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip \
  -o work/phase-b/scifact.zip
```

```sh
.venv/bin/python -m backend.cli build scifact --input work/phase-b/scifact.zip --out work/phase-b/scifact-lex
.venv/bin/python -m backend.cli verify --bundle work/phase-b/scifact-lex
.venv/bin/python -m backend.cli search --bundle work/phase-b/scifact-lex --query "cell growth" --top-k 3
```

### Lexical benchmark

The research commands in this section and the comparisons below are optional. Include `--group evaluation` in your sync for scoring. The local demo needs no benchmark runs.

[Training selection](../experiments/scifact-lex.json) covers 100 queries and 110 positives over all 5,183 documents. Of 809 train IDs, `871` and `1291` repeat the text of test IDs `870` and `1292` respectively. The warning about them is expected. Keep the lowest train ID per distinct remaining query (duplicates 85/86 and 89/90). Sort the 805 eligible IDs by SHA-256 of `seed:qid`, using seed 20261212. Test IDs stay out of tuning.

```sh
.venv/bin/python -m eval.ir run --config experiments/scifact-lex.json --out work/lex-run-01
.venv/bin/python -m eval.ir run --config experiments/scifact-lex.json --out work/lex-run-02
(
  set -e
  for file in run.trec metrics.tsv queries.jsonl; do
    cmp "work/lex-run-01/$file" "work/lex-run-02/$file"
  done
)
```

Expect silent comparisons between repeated runs. The historical lexical baseline scored Recall@10 **0.8150** and nDCG@10 **0.7091**. Use only complete manifests. Compare config, bundle, code and lock hashes across repetitions. The [original standalone run](../eval/scifact-lex/manifest.json) measured 13.35 / 21.96 ms p50 / p95 across [300 samples](../eval/scifact-lex/latency.json). Treat timings as host-specific.

**Replay a miss.** Print the first query with zero hits on judged positives. With the app restarted, paste it into **BEIR SciFact** in the Lab with k set to 10.

```sh
.venv/bin/python -c 'import json; print(next(r["query"] for r in map(json.loads, open("work/lex-run-01/queries.jsonl")) if r["metrics"]["hits"] == 0))'
```

For ID 187, `17374970` ranked first. The sole judged positive `16855829` was eligible and matched under a document filter, but missed the unfiltered top 50. A larger context budget cannot repair this ranking.

## Offline MiniLM check

The [application setup](../README.md#prepare-the-local-application) caches the required models. The [encoder registry](../backend/dense.py), [file hashes](../backend/encoder_files.json) and [Docling assets](../ingestion/docling_parser.py) pin the inputs.

| Cached asset | Revision | Needed for |
|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | `tokenizer.json` for packing and short boundaries, full snapshot for Lightweight inference |
| `BAAI/bge-base-en-v1.5` | `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` | Balanced inference and its optional native tokenizer |
| `docling-project/docling-layout-heron` | `8f39ad3c0b4c58e9c2d2c84a38465abf757272d8` | Private PDF layout |
| `docling-project/docling-models` | `fc0f2d45e2218ea24bce5045f58a389aed16dc23` | Fast TableFormer weights and configuration |

For **fixture-only lexical search with evidence**, the only model file needed is the counter. Skip this separate download after the full setup.

```sh
.venv/bin/hf download sentence-transformers/all-MiniLM-L6-v2 tokenizer.json \
  --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
```

If assets are missing, check the cache path used by the server. In a shell with `HF_HUB_OFFLINE` unset, repeat the pinned download, then restore offline mode and restart. Keep the same cache path across shells. For offline model checks after caching the optional assets, use the following settings.

```sh
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

For the optional fixture check, run the builder and query in separate processes.

```sh
.venv/bin/python -m backend.cli add-dense --from-bundle work/demo-lex --out work/demo-dense
.venv/bin/python -m backend.cli search --bundle work/demo-dense --mode dense \
  --query "When does a model retrieve evidence during inference?" --top-k 3
.venv/bin/python -m backend.cli verify --bundle work/demo-dense
```

Use a fresh output directory for a first build. The second process encodes a new question and returns three ranked passages. Verification rechecks the saved matrix checksum, 384-dimensional float32 shape and finite unit-length rows. The same bundle also works with `--mode hybrid`.

## Optional MiniLM reranking

Use the [local-model group](#dependency-groups) and include `--group test` for the pytest command. Before setting `HF_HUB_OFFLINE=1`, cache these six pinned files once. The reranker uses the same CPU profile for lexical, dense and hybrid search. Existing indexes need no changes.

```sh
.venv/bin/hf download cross-encoder/ms-marco-MiniLM-L6-v2 \
  --revision 233902d25c440f23af6f7d6e94d2946bac0bee0a \
  config.json model.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt
```

Set the offline and thread variables above. In the Lab choose **Reranking → MiniLM cross-encoder**, send `"rerank": true` to `POST /search`, or add `--rerank` to either CLI search command. Try the synthetic example. The final command is a separate research run requiring the [SciFact dense index](#compare-retrieval-modes), evaluation group and a fresh output directory.

```sh
.venv/bin/python -m backend.cli search --bundle work/demo-lex --top-k 3 --rerank \
  --query "training inference plain text passages"
NOUS_RERANK_TEST=1 .venv/bin/python -m pytest -q tests/test_reranker.py
.venv/bin/python -m eval.ir run --config experiments/scifact-hybrid.json \
  --compare-rerank --out work/rerank-train-01
```

The branch lists retain their original scores. The final score is a raw logit, which can be negative. Higher logits rank first. Equal logits preserve retrieval order. Inspect `reranker.movements` for every candidate, including those outside the final k. Positive displacement means a passage moved up. Only the final k reach packing. A pair over 512 tokens including special tokens fails the whole request with 422. A missing or incompatible model returns 503. Disable reranking explicitly to retry without it.

### SciFact reranking development comparison

The December 16, 2026 run used the existing MiniLM v3 index, NumPy, depth 20 and RRF constant 60. Both variants hydrated the same 20 passages and kept the first occurrence of each document to score the top ten. The comparison checked identical branch lists and candidate pools for 100 training queries. Each variant had ten excluded warmups and 300 measurements across three rotating passes. Times cover retrieval through hydration and any reranking, excluding packing and HTTP.

| Variant | Recall@10 | nDCG@10 | Retrieval median / p95 (ms) |
|---|---:|---:|---:|
| Hybrid | 0.845 | 0.7582 | 28.64 / 40.18 |
| Hybrid with MiniLM reranking | 0.880 | 0.7649 | 190.54 / 224.16 |

Loading the cross-encoder took 2.17 seconds in a fresh process. Scoring and reordering took 160.98 ms at the median and 187.57 ms at p95. No requests failed. nDCG improved on 16 queries, stayed level on 69 and fell on 15. For query 895 the judged passage rose from 12th to first. For query 739 it fell from sixth to 14th. A reranker cannot recover a passage missing from its pool. These results cover this training sample and machine only.

## Compare retrieval modes

For a new v3 comparison, include `--group evaluation` in the sync and use a verified SciFact dense index and fresh output directories. If missing, build [SciFact](#scifact) first and follow [MiniLM setup](#offline-minilm-check) in the same shell. Use the frozen [training](../experiments/scifact-hybrid.json) and [test](../experiments/scifact-test.json) configs. Keep the depth at 20 and RRF constant at 60. Omit `--compare` to run only the configured mode. A [dense-only config](../experiments/scifact-dense.json) is also available.

```sh
# Skip add-dense if you already have the matching v3 index.
.venv/bin/python -m backend.cli add-dense --from-bundle work/phase-b/scifact-lex --out work/scifact-dense
.venv/bin/python -m backend.cli verify --bundle work/scifact-dense
.venv/bin/python -m eval.ir run --compare --config experiments/scifact-hybrid.json --out work/local-train
.venv/bin/python -m eval.ir run --compare --config experiments/scifact-test.json --out work/local-test
```

The table below records the original one-vector-per-record experiment. Follow [historical replay](#historical-replay) to reproduce it. The v3 comparison uses the same query sets on bounded passages. It takes a pool of 20 passages for these configs and keeps the best occurrence of each document before scoring the top ten. Compare repeated v3 runs with the same bundle and configuration.

| [Frozen runs](../eval/scifact-local) | Train Recall@10 / nDCG@10 | Test Recall@10 / nDCG@10 |
|---|---:|---:|
| Lexical | 0.8150 / 0.7091 | 0.7956 / 0.6683 |
| Dense | 0.8250 / 0.7269 | 0.7833 / 0.6451 |
| Hybrid | 0.8850 / 0.7700 | 0.8393 / 0.6957 |

The test split has 300 queries and 339 positives. Train and test selections share 37 judged documents but no exact query text. Treat subsequent test replays as regressions. After ten excluded warmups per mode, three serial passes rotate mode order for each pass. Expect 300 train and 900 test samples per mode. The [clean replay](../eval/scifact-local/replay.json) recorded different SQLite bytes between 3.47.1 and 3.50.4 with the same row map, matrix, rankings and scores. Compare UI digests with your local manifest.

### Independent scoring

The locked `evaluation` group supplies `ir_measures` for both scoring and replay. The `test` group includes it. [check_ir.py](../eval/check_ir.py) checks the toy fixture, artifact hashes and original judgments, then independently scores the exported TREC ranks with absolute tolerance `1e-12`. TREC scores use `11 - rank` to preserve ordering. Current runs include MRR@10 alongside Recall@10 and binary nDCG@10. Historical files retain the original two measures.

```sh
.venv/bin/python -m eval.check_ir work/local-train/dense --summary work/dense.json
.venv/bin/python -m eval.check_ir work/local-train/hybrid --summary work/hybrid.json
```

Open one or both files under **Lab → Compare saved SciFact reports**. Compare runs with the same split, ordered query IDs and judgments. Summaries omit query text. Keep the detailed `queries.jsonl` files local. Use fresh summary paths each time.

### Model-aware paper comparisons

For approved-paper and SciFact records, `add-dense --model bge-base` uses shared 224-token MiniLM windows. Add `--window-profile bge-base` for native 384-token windows. Plain `add-dense` retains MiniLM. Use separate fresh output paths. For retired models, preserve the old bundle outside the registered paths. Build from a verified lexical source at a fresh [registered dense path](#search-api) and restart. Existing projections cannot be reused across bundle identities.

### Full-paper development pilot

**Legacy only.** Use **Lab → Compare saved full-paper results** to inspect previously checked Phase 7 and 7B summaries locally. The selectors compare recorded variants, including BGE-M3. They cannot change the active encoder, run retrieval or import V2 traces. A relevant paper at rank one can still lack the required passage in the packed evidence.

| Historical workflow | Source for inspection |
|---|---|
| `eval.pilot` and `eval.check_papers`, Phase 7 shared controls and reviewed reports | `5bc0b48141d6603e238035cc7742a4109ef6a73f` matches the reviewed code and lock hashes. Earlier provisional runs have different hashes. |
| `eval.native`, Phase 7B native comparison | `927c58ba8f2a4d8d35611dc192aa87e251439ec2` matches both saved splits. These reserved questions were already exposed. |
| Benchmark 2C, supplement and held-out | Use the [private archive](#four-encoder-archive) and the experiment-specific source layout below. |

Do **not** run the pilot or checker from current main. Their frozen protocol requires BGE-M3, and the pilot can start extraction and write partial output before reaching that encoder. The two files remain byte-for-byte intact because the 2C manifest checks them directly. Keep the [pilot settings](../experiments/paper-pilot.json), label pins and extraction identities intact. Never substitute BGE-base. The native command now exits before loading any profile.

### Four-encoder archive

The application and ordinary tests require no private archive. The original four-encoder implementation lives in a **private local Git archive**. A GitHub clone alone lacks it. Never push the archive branch, mirror this repository or publish the bundle. The delta includes experimental code, protocol and extraction metadata, model pins and synthetic tests. Its base also contains historical results and fixture PDFs. Keep private PDFs, labels, approvals, outputs, weights and credentials separate. Keep an access-controlled encrypted copy of the bundle and checksum off the project disk. A local copy alone cannot survive disk loss.

| Identity | Expected value |
|---|---|
| Source ref | `refs/heads/codex/nous-four-encoder-archive` |
| Commit | `27f0a2c8b77f15527155a2d759f44d1c4d1fd39a` |
| Tree | `903b2f1033ef1be80ca3f917dd9102ca9e4744fc` |
| Required parent on main | `927c58ba8f2a4d8d35611dc192aa87e251439ec2` |
| Original incremental bundle SHA-256 | `8312b7b3d09fdd4aaec7a4f86972f695b166777e5758078341997bfd0afb6164` |

**Recovery.** Start in a separate full-history main clone with `uv sync --locked --group test`. Run from its repository root. Place the original bundle and its `SHA256SUMS` in the ignored `work/embedding-archive/` directory with directory mode 0700 and file modes 0600. Check against the trusted digest above. The fetch creates a private ref outside the branch namespace and leaves main and the working tree untouched.

```sh
(
  set -eu
  bundle="$PWD/work/embedding-archive/nous-four-encoder-27f0a2c8.bundle"
  rev=27f0a2c8b77f15527155a2d759f44d1c4d1fd39a
  src=refs/heads/codex/nous-four-encoder-archive
  dst=refs/nous/private/four-encoder
  (cd work/embedding-archive && shasum -a 256 -c SHA256SUMS)
  test "$(shasum -a 256 "$bundle" | cut -d' ' -f1)" = 8312b7b3d09fdd4aaec7a4f86972f695b166777e5758078341997bfd0afb6164
  parent=927c58ba8f2a4d8d35611dc192aa87e251439ec2
  git --no-replace-objects cat-file -e "$parent^{commit}"
  git bundle verify "$bundle"
  test "$(git bundle list-heads "$bundle")" = "$rev $src"
  git fetch --no-tags "$bundle" "${src}:${dst}"
  test "$(git --no-replace-objects rev-parse "$dst")" = "$rev"
  test "$(git --no-replace-objects rev-parse "$rev^{tree}")" = 903b2f1033ef1be80ca3f917dd9102ca9e4744fc
  test "$(git --no-replace-objects rev-parse "$rev^")" = "$parent"
  git fsck --full
  HF_HUB_OFFLINE=1 .venv/bin/python -B -m pytest -q -rs tests/test_archive.py
)
```

Require a pass for `test_archived_regressions`. Without Git or the commit it skips. It exports the pinned tree to a temporary directory and runs only the three synthetic historical test modules. The closure audit tested restoration in a main-only clone initially missing the commit.

**Recreate only from the verified local branch.** Check the commit, tree and parent above, inspect `git diff --name-status 927c58b 27f0a2c8` and the contents privately. With `umask 077` in a fresh private directory under `work/`, use `git --no-replace-objects bundle create archive.bundle refs/heads/codex/nous-four-encoder-archive ^927c58ba8f2a4d8d35611dc192aa87e251439ec2`. Verify the single head, prerequisite and restore as above. Repacking can change bundle bytes. Record the new digest separately and retain all original checksums.

**Frozen provenance.** Review saved results only. Held-out approval authorized one execution and is spent.

- Original 2C used the parent above with the archive copies of `eval/pilot.py`, `eval/spans.py`, `eval/check_papers.py`, `eval/evidence_v2.py`, `eval/evidence_v2_report.py` and `eval/validate_evidence_v2.py` overlaid in a disposable tree. This reproduces the development code digest `2f3bc4d979fc443b0adb9302ab2ed310bfb93be56b906142053fd07b937ece6b`.
- Supplement and held-out used the archived tree directly. Inspect `backend/dense.py`, `backend/encoder_files.json`, `experiments/evidence-embeddings-v1.json` and `uv.lock` there. The common code digest is `5a6b778d04f515a6d1a4c35ee6ff254f9ba5e8b89001bee064a05765a9d5dc84`. The archived held-out runner matches the approved Draft 2 plan.
- Authorized custodians can check the original `work/evidence-v2/development`, `work/evidence-embeddings-v1` and `work/evidence-held-out-v2` with `shasum -a 256 -c SHA256SUMS` inside each directory. The first two manifests also require external source and protocol files in their original relative locations. Never regenerate the historical manifests to accommodate a new checkout.

### Replay query 3

Restart the [app](../README.md#start-the-app) with the model group active. From another terminal print the claim, then paste it into **BEIR SciFact**. Compare **Lexical** and **Hybrid RRF** with NumPy, k 10, depth 20 and constant 60.

```sh
.venv/bin/python -c 'import json; print(next(r["query"] for r in map(json.loads, open("work/local-test/hybrid/queries.jsonl")) if r["qid"] == "3"))'
```

In the [historical run](#historical-replay), judged document `14717500` scored `1/61 + 1/63 = 0.032266` from ranks 1 and 3. Document `2739854` scored `1/62 + 1/61 = 0.032522` from ranks 2 and 1. The judged hit dropped to second even though it was first lexically. Recall stayed at 1 and nDCG fell from 1 to 0.6309.

## Five-minute Lab walkthrough

Prepare the app before starting the clock. Use a fresh checkout for the optional Library exercise. Build [fixture vectors](#offline-minilm-check) before starting the server if you want the hybrid step. The [lean test counter](#lean-ci) gives different totals.

Spend two minutes on the four lexical runs, one on the hybrid cutoff, one on citation support and one opening a private source in Explore and Lab. Prepare the private collection ahead of time for a timed presentation. Reranking, rebuilds and service recovery can follow separately.

Follow the [quickstart](../README.md#quickstart) with the pinned MiniLM tokenizer. Leave generation off. Use **Lab → Synthetic papers**, **All papers**, **Lexical**, **Matches only**, reranking off and MMR off. Keep the [fixture query](../experiments/fixture-context.json) `training inference plain text passages` fixed. The fact to find is **how many words an Alpha passage contains**.

| Run | Top k | Tokens | What to inspect |
|---|---:|---:|---|
| Find the fact | 5 | 1,024 | Five ranked and selected, 372 tokens used. Rank 3 links to supplied block [3]. Open the [Alpha PDF](../tests/fixtures/search/synthetic-alpha-v1.pdf) on page 1 and check “Alpha retrieves passages of one hundred words.” |
| Limit packing | 5 | 83 | **Previous run** shows unchanged ranks. Rank 1 fits exactly. Trials for ranks 2 and 3 would use 152 and 155 tokens respectively. Neither commits. Rank 3 says **Omitted** and has no evidence link. |
| Restore the budget | 5 | 1,024 | Rank 3 returns to the supplied blocks. This also restores the baseline before changing k. |
| Limit ranking | 2 | 1,024 | Expand **3 left the ranking**. The Alpha fact was previously #3. A plain lexical request returns only its first k candidates. The shorter trace alone cannot establish the order beyond k. There is no packing attempt for the missing passage. |

**Observe a candidate lost at fusion.** With [MiniLM fixture vectors](#offline-minilm-check) prepared and the app restarted, choose **Hybrid RRF**, **NumPy exact**, depth 20 and constant 60. Run at k 5 and then k 2 with 1,024 tokens. Under **Run details**, expand **BM25 candidates** and **Cosine candidates**. Passage `bd1c75bc…` is third and fifth respectively in both runs. Its RRF score is `1/63 + 1/65 ≈ 0.031258`. It ranks third at k 5. At k 2, **Below top 2 after fusion** identifies the loss. Raising the budget only affects the final two matches.

**Separate reranking from packing.** If the [local cross-encoder](#optional-minilm-reranking) is cached, return to lexical at k 3 and toggle reranking on. Check the pool movements in **Run details**. In the reference run, the fourth lexical passage moved to third and the Alpha fact fell from third to fifth. At k 3, only the former reached packing. A hybrid branch candidate may also miss the pool entirely. Only final matches receive packing decisions. The MMR option changes packing order.

**Check citation support without generation.** Return to the first run’s settings. Imagine the claim “Alpha retrieves 100 passages [3].” Its reference resolves to a supplied block, but that block gives the word count per passage. It gives no passage count. The claim “Each Alpha passage has 100 words [3]” is supported. Block numbers are local to this response. For the actual ID, follow the selected hit’s `evidence_id` to **Supplied evidence → Evidence mapping**. The [mocked browser test](../frontend/tests/library.spec.ts) exercises the unsupported claim without calling a provider.

**Compare carefully.** Lab matches passage IDs from two successful runs in the same inspector. Check **Changed settings** and the bundle digest. Changing the paper filter changes eligibility. For example, choose Alpha in the first lexical run to move the third passage to first. A new collection or build clears the comparison. For different chunk profiles, follow the [saved interval example](developer-guide.md#compare-chunk-profiles-by-source-interval). **Save run JSON (redacted)** exports settings and counts. Full exports include private text and traces. Keep them local.

**Optional private source check.** In a disposable Library collection, keep Structure and Lightweight, import [synthetic.pdf](../tests/fixtures/corpus/synthetic.pdf) and choose **Build index**. Inspect the structure, open Explore and ask `retrieval timing`. Open a source page and select **Inspect in Lab** to review that run. To check stale requests, save the alias and digest, rebuild the test collection with a different preset and submit the old `expected_bundle_id`. Expect 409. Refresh the catalog before retrying. Remove only the disposable test PDF and collection. Restart and confirm the source returns 404 and the collection is absent.

## Qdrant

Exact NumPy requires no service. For this optional synthetic example, use the verified [fixture vectors](#offline-minilm-check) in `work/demo-dense`, Docker with Compose and the offline model settings above. The first start may pull the image. Use the pinned server 1.18.2 and client 1.18.0. Docker Compose binds the [pinned image](../compose.yaml) to loopback port 6333. Its named volume survives a stop. **Stop the app before building or rebuilding a built-in projection.** Use one offline writer and a dedicated collection. Its name comes from the bundle and Qdrant configuration hashes.

```sh
uv sync --locked --group ingestion --group local-model --group test --group qdrant
docker compose up -d qdrant
curl -fsS --max-time 3 http://127.0.0.1:6333/readyz
```

**Wait for HTTP 200.** Compose can return before the first HTTP request succeeds. Retry the probe after an empty reply. If it still fails after 30 seconds, stop here and check `docker compose ps` and `docker compose logs qdrant`.

```sh
.venv/bin/python -m backend.cli build-qdrant --bundle work/demo-dense
.venv/bin/python -m backend.cli search --bundle work/demo-dense --mode dense \
  --dense-backend qdrant-exact --query "retrieval timing"
```

Restart the app and select **Synthetic papers**. For the optional research checks, use a verified `work/scifact-dense` in both commands with the server stopped, then restart and select **BEIR SciFact**. For a private build use the [guarded projection endpoint](#collection-api) while serving or `library project COLLECTION_ID` with the server stopped. Reserve `{"repair":true}` or `--repair` for a damaged projection owned by that collection.

The built-in build command verifies a matching existing collection. On startup the app checks every point against the local vectors, IDs and payloads. Existing collections can pass this check without their old `work/qdrant` files. A CLI search that requests Qdrant performs its own check. In Lab select **Dense** or **Hybrid RRF**, then choose the backend.

- **Incomplete or stale collection.** With the app stopped, rerun the build command with `--rebuild`. This deletes and recreates the projection owned by that bundle. A mismatched bundle ID blocks replacement. Restart after the build succeeds.
- **Service absent at startup.** The catalog offers NumPy for dense search. Start Qdrant and restart the app to verify and enable the projection.
- **Outage during use.** The catalog describes capabilities at the last registration. A failed Qdrant request returns 503. Choose NumPy explicitly or restart the same service, wait for readiness and retry. If a private projection attempt failed, repeat the guarded projection request to verify and register the existing points. Changes to points during serving are unsupported.

For a live synthetic regression on an isolated service with both encoders and Docling cached, run the private round trip alone. It creates and removes its own projections. The SciFact index is unnecessary for this check.

```sh
NOUS_PRIVATE_TEST=1 NOUS_QDRANT_TEST=1 .venv/bin/python -m pytest -q -rs tests/integration/test_private_index.py
```

### Neighbor fidelity and latency

The opt-in test creates and removes an isolated collection. Run the [benchmark](../experiments/qdrant.json) on an otherwise idle service. For the browser checks against real built-ins also prepare the [synthetic search index](../README.md#quickstart), [fixture vectors](#offline-minilm-check), [approved PDFs](#approved-pdfs), frontend assets and Chrome.

```sh
NOUS_QDRANT_TEST=1 .venv/bin/python -m pytest -q tests/integration/test_qdrant.py
.venv/bin/python -m eval.qdrant_benchmark --config experiments/qdrant.json --out work/qdrant-run-01
UV_NO_SYNC=1 NOUS_QDRANT_TEST=1 BROWSER_CHANNEL=chrome npm --prefix frontend test
docker compose stop qdrant
```

Check `summary.json` for `status: complete`, the verified `projection`, the workload, software versions and sample hashes. The benchmark measures `projection_verification_ms` separately from queries. It checks exact results against NumPy before timing approximate queries. Only the benchmark reads telemetry, outside the timed requests. Inspect `counter_deltas` for the actual search paths and compare `all`, `filtered` and `live` separately.

#### SciFact v3 development run

On December 16, 2026 the pinned MiniLM model and Qdrant 1.18.2 ran on one Apple silicon Mac. The same 100 training queries ran in three rotating passes after ten excluded warmups per variant. Each cell gives the median and nearest-rank p95 in milliseconds across 300 successful samples. Startup through first encoding took 2,975 ms, separate projection verification took 1,294 ms and TestClient startup including its own verification took 1,554 ms.

| Backend | All 10,473 passages, lookup | 173 eligible passages, lookup | Unfiltered retrieval through hydration | Packing | Full unfiltered request |
|---|---:|---:|---:|---:|---:|
| NumPy exact | 3.153 / 3.375 | 0.152 / 0.232 | 7.050 / 7.862 | 0.079 / 0.091 | 8.609 / 9.535 |
| Qdrant exact | 1.752 / 2.005 | 1.678 / 2.485 | 6.205 / 7.271 | 0.066 / 0.075 | 7.766 / 8.850 |
| Qdrant ef 16 | 1.285 / 1.588 | 1.665 / 2.346 | — | — | — |
| Qdrant ef 64 | 1.335 / 1.508 | 1.635 / 2.263 | 5.594 / 6.550 | 0.066 / 0.076 | 7.118 / 8.151 |

Lookup reuses query vectors and includes loopback REST and hit checks for Qdrant. Live retrieval includes encoding, ranking and hydration. The full TestClient request includes retrieval, packing and response serialization. Validation and counter reads run outside the timers. Failed attempts are excluded from latency and mark the run failed. A 503 counts as a service failure because the API hides its underlying cause.

Exact top tens matched NumPy within `1e-5` for both selections. There were no cutoff ties, underfills, failures or changes across passes. The 600 unfiltered HNSW lookups reached 93.8% overlap at ef 16 and 98.9% at ef 64 on this graph. The first 80 distinct documents selected 173 vectors (259.5 KiB), below the width-adjusted 384 KiB threshold. All 600 filtered approximate requests used `filtered_small_cardinality` and reached 100% overlap. That result measures a scan. Graph rebuilds can change overlap, and neighbor overlap does not measure relevance.

#### Same-graph comparison

This comparison used the pre-v3 SciFact index. On December 14, 2026 the old and new paths ran against the same Qdrant 1.18.2 collection on one Apple silicon Mac. Each variant used ten excluded warmups and three rotating passes over 100 train queries. Times below are full, unfiltered FastAPI TestClient requests in milliseconds. These include encoding, retrieval, fetch, packing and serialization. Model startup and projection verification are separate. Timing varies with host load and cache state.

| Backend | Per-request checks p50 / p95 | Startup verification p50 / p95 |
|---|---:|---:|
| NumPy exact | 7.80 / 10.23 | 7.00 / 7.81 |
| Qdrant exact | 21.52 / 27.80 | 7.60 / 9.29 |
| Qdrant ef 64 | 21.12 / 26.81 | 7.58 / 9.50 |

The new process spent 931 ms verifying all 5,183 vectors and payloads before timing requests. All 2,400 timed lookup hit lists and scores matched the earlier run. Exact top tens matched NumPy within 0.00001 on both workloads. Unfiltered HNSW overlap was 92.5% at ef 16 and 98.9% at ef 64. Both variants reached 100% overlap with 80 eligible documents. Counters confirmed 600 unfiltered HNSW searches and 600 small-cardinality filtered scans. There were no underfills or cutoff ties.

The largest change was in full requests. Lookup alone at ef 64 took 1.42 ms before and 1.31 ms after at the median. For the selective filter, median lookup rose from 1.32 to 1.68 ms. NumPy remains the default and avoids a separate service.

#### Historical measurements

The [archived experiment](../eval/scifact-qdrant/threshold-256.json) predates the current completion checks. It used 100 train queries, ten warmups per variant and 300 serial samples per variant. Each pair is p50 / p95. Qdrant exact matched NumPy within 0.00001 on both workloads. There were no cutoff ties, errors or underfills.

| Backend | All 5,183 overlap | Search ms | 80 eligible overlap | Filtered search ms | Full unfiltered request ms |
|---|---:|---:|---:|---:|---:|
| NumPy exact | 100% | 1.50 / 1.81 | 100% | 0.08 / 0.17 | 7.59 / 8.67 |
| Qdrant exact | 100% | 1.60 / 1.99 | 100% | 1.24 / 2.28 | 21.37 / 23.70 |
| Qdrant ef 16 | 93.5% | 1.26 / 1.63 | 100% | 1.25 / 2.15 | — |
| Qdrant ef 64 | 99.1% | 1.27 / 1.51 | 100% | 1.24 / 2.05 | 21.23 / 23.18 |

Lookup used identical precomputed vectors and included serialization and loopback REST for Qdrant. These historical full requests included encoding, per-request readiness checks, retrieval, fetch, packing and response serialization through FastAPI TestClient. The additional service calls outweighed the small lookup advantage. Server-only timing was unavailable.

Qdrant 1.18.2 used HNSW m 16, construction ef 100, a 64 KiB indexing threshold and a 256 KiB full-scan threshold. Counters showed 600 unfiltered HNSW searches across the two breadths. The first 80 documents in frozen row order selected 1.54% of the corpus. All 600 filtered default searches used `filtered_small_cardinality`. The [earlier 10 KiB threshold](../eval/scifact-qdrant/threshold-10.json) yielded only 2.5% filtered overlap. Independent graph builds can differ.

## Historical parser and provider pilots

The [archived pilot notes](https://github.com/DineshM4/Project-Nous/blob/7423d74a47c93dc9ce77b961e6a080a3a278e4a6/docs/reproduction.md#historical-parser-and-provider-pilots) document the earlier experiments. The synthetic and approved PDF builders use PyMuPDF. Private PDFs use Docling. Retrieval runs locally without a generation provider.
