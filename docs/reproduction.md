# Reproduction notes

[Quickstart](../README.md#quickstart) · [Developer guide](developer-guide.md) · [Development](#development) · [Search API](#search-api) · [PDFs](#approved-pdfs) · [SciFact](#scifact) · [MiniLM](#offline-minilm-check) · [Qdrant](#qdrant)

Run from the repository root. Use **fresh evaluation output directories**. Matching index builds can be repeated. Keep one offline writer per output, let a competing builder finish before retrying, and restart the app after changing registered bundles. Keep inputs and generated results in ignored `raw/` and `work/` directories.

## Development

The reference setup used macOS 26.6.2 arm64, CPython 3.13.5, SQLite 3.47.1 with FTS5, uv 0.13.10, Node 24.18.0 and npm 11.16.0. Use the checked-in locks. Each `uv sync` selects its listed groups. A plain `uv run` can remove optional packages. Use `.venv/bin/python` after syncing the profile you need.

```sh
uv sync --locked --group test
.venv/bin/python -m pytest -q -rs tests
```

The test group includes PDF ingestion, pytest and the HTTP test client dependency. For browser checks, complete the [quickstart](../README.md#quickstart) first. Playwright builds the frontend and starts its own loopback server on port 8174. Use installed Chrome as below, or run `(cd frontend && npx playwright install chromium)` once and omit `BROWSER_CHANNEL=chrome`.

```sh
UV_NO_SYNC=1 BROWSER_CHANNEL=chrome npm --prefix frontend test
```

For hot reload, keep the [app](../README.md#start-the-app) on port 8000 and run `npm --prefix frontend run dev` in a second terminal. [Vite](../frontend/vite.config.ts) proxies search and fixture PDF requests. The optional MiniLM browser test needs [fixture vectors](#offline-minilm-check). The [Qdrant checks](#qdrant) require a real verified service.

## Search API

Start `backend.app:app` as shown in the [quickstart](../README.md#start-the-app). It serves Retrieval Lab at `/`. Check `GET /search/healthz` for available indexes or append `?bundle_alias=fixture` to check one alias. A missing frontend build leaves the search API available.

| Collection | Request alias | Preferred index | Lexical fallback |
|---|---|---|---|
| Synthetic papers | `fixture` | `work/demo-dense` | `work/demo-lex` |
| Approved papers | `papers` | `work/papers-dense` | `work/phase-b/papers-lex` |
| BEIR SciFact | `scifact` | `work/scifact-dense` | `work/phase-b/scifact-lex` |

At startup the service picks the first verified index per collection. A dense index includes the lexical data and can still serve BM25 if the model is absent. If neither index verifies, the collection stays out of the catalog. Restart after changing files. The service never swaps snapshots during a search.

`GET /search/catalog` reports each `bundle_alias`, snapshot digest `bundle_id`, document and passage counts, paper choices, modes and backends. Send the alias in [the POST body](../experiments/fixture-context.json). The response echoes it in `config.bundle_alias` and identifies the snapshot in `bundle_id`. The old `bundle_id` request field returns 422. Rebuild browser assets when upgrading.

| Field | Meaning and limits |
|---|---|
| `bundle_alias`, `query` | Registered alias and 1–1,024 trimmed characters. Lexical search joins literal terms with OR. Punctuation-only queries produce no lexical hits. |
| `document_ids` | Omit for all documents or supply 1–100 known IDs. Repeat `--document-id` on the CLI. |
| `mode`, `dense_backend` | `lexical` by default. For `dense` or `hybrid`, use `numpy` (default), `qdrant-exact` or `qdrant`. Omit the backend for lexical search. |
| `k`, `context_bytes` | Return 1–50 hits (default 10). Allow 13–32,768 bytes including the JSON envelope (default 3,200). |
| `component_depth`, `rrf_constant` | Hybrid only. Each branch returns k–100 candidates (default the larger of k and 20). The constant is 1–1,000 (default 60). |

`results` can be empty, or hits can be present while `context.supplied_ids` is empty. `trial_bytes` measures the attempted envelope. `used_bytes` counts the decoded `context.serialized` string in UTF-8. Retrieval includes the stage timings and final lookup. Packing measures selection and serialization. Both exclude HTTP and rendering.

**Troubleshooting.** For 422 check aliases, filters, mode and bounds. For 503 check the requested alias, run `.venv/bin/python -m backend.cli verify --bundle work/demo-lex` with the relevant directory and restart. A changed bundle requires a verified replacement. A missing model may leave a dense bundle available for lexical use only. If the API works but `/` returns 503, rebuild frontend assets and restart.

## Data and attribution

- **PDFs.** [corpus/manifest.json](../corpus/manifest.json) records versioned sources, pins, authors, change notices, reuse decisions and license evidence, including the separate TeaRAG notice. Retain them with excerpts. Keep original PDFs and full extractions private. Review [PyMuPDF licensing](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright) before packaging the parser.
- **SciFact** (Wadden et al., 2020), distributed through **BEIR** (Thakur et al., 2021). The [upstream notices](https://github.com/allenai/scifact/blob/master/LICENSE.md) reference CC BY 4.0 for claims and annotations and ODC-By 1.0 for the abstract database. The [BEIR mirror](https://huggingface.co/datasets/BeIR/scifact) and [AllenAI dataset card](https://huggingface.co/datasets/allenai/scifact) list different terms. Use the pinned archive locally and review terms before redistributing text, vectors or traces.

## Approved PDFs

The [manifest](../corpus/manifest.json) pins each revision, checksum, size, page count and approved selection. On a fresh machine, use `fetch-papers` to download missing files. Add `--offline` to require cached files. A failed check leaves the cached PDF and manifest untouched. If the cache is complete, you can skip the fetch command.

```sh
uv sync --locked --group ingestion
.venv/bin/python -m backend.cli fetch-papers
.venv/bin/python -m backend.cli build papers --out work/phase-b/papers-lex
.venv/bin/python -m backend.cli verify --bundle work/phase-b/papers-lex
.venv/bin/python -m backend.cli search --bundle work/phase-b/papers-lex --query "retrofit frozen language model" --document-id 2112.04426v3 --top-k 1
```

The offline build checks the original bytes, parses each PDF once and indexes only the 57 approved excerpts. `verify` checks the published files, source metadata, approved IDs and text hashes, FTS postings and any vectors. It can run without the original PDFs or parser. Repeat `build` to recheck the raw inputs and compare the resulting records with the existing output.

The paper locator preserves the PDF revision, one-based physical page and native block spans. Context spans use half-open character offsets in normalized text.

### Upgrading PDF indexes

The direct builder records the pinned manifest and final records. This changes PDF bundle IDs. Before upgrading, stop the service and move any older `work/demo-lex`, `work/demo-dense`, `work/phase-b/papers-lex` and `work/papers-dense` directories you use to backup paths. Keep the pinned PDFs. Repeat the [fixture quickstart](../README.md#build-and-search) or [approved PDF build](#approved-pdfs) as needed. Existing SciFact indexes and experiments are unaffected.

For dense PDF search, follow the [offline model setup](#offline-minilm-check) and run `add-dense` for each rebuilt lexical index. For example, after building the approved excerpts, run the following and restart the service.

```sh
.venv/bin/python -m backend.cli add-dense --from-bundle work/phase-b/papers-lex --out work/papers-dense
```

## SciFact

Download the [BEIR archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) once. Skip the download if cached. The importer checks the archive and member hashes. It also accepts an extracted directory, but the frozen experiments expect this zip path.

```sh
mkdir -p work/phase-b
curl --fail --location https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip \
  -o work/phase-b/scifact.zip
```

```sh
uv sync --locked
.venv/bin/python -m backend.cli build scifact --input work/phase-b/scifact.zip --out work/phase-b/scifact-lex
.venv/bin/python -m backend.cli verify --bundle work/phase-b/scifact-lex
.venv/bin/python -m backend.cli search --bundle work/phase-b/scifact-lex --query "cell growth" --top-k 3
```

### Lexical benchmark

[Training selection](../experiments/scifact-lex.json) covers 100 queries and 110 positives over all 5,183 documents. Of 809 train IDs, `871` and `1291` repeat the text of test IDs `870` and `1292` respectively. The warning about them is expected. Keep the lowest train ID per distinct remaining query (duplicates 85/86 and 89/90). Sort the 805 eligible IDs by SHA-256 of `seed:qid`, using seed 20261212. Test IDs stay out of tuning.

```sh
.venv/bin/python -m eval.ir run --config experiments/scifact-lex.json --out work/lex-run-01
.venv/bin/python -m eval.ir run --config experiments/scifact-lex.json --out work/lex-run-02
(
  set -e
  for file in run.trec metrics.tsv queries.jsonl; do
    cmp "work/lex-run-01/$file" "work/lex-run-02/$file"
  done
  cmp work/lex-run-01/metrics.tsv eval/scifact-lex/metrics.tsv
  cmp work/lex-run-01/run.trec eval/scifact-lex/run.trec
)
```

Expect silent comparisons, Recall@10 **0.8150** and nDCG@10 **0.7091**. Use only complete manifests. Compare config, bundle, code and lock hashes across repetitions. The [original standalone run](../eval/scifact-lex/manifest.json) measured 13.35 / 21.96 ms p50 / p95 across [300 samples](../eval/scifact-lex/latency.json). Treat timings as host-specific.

**Replay a miss.** Print the first query with zero hits on judged positives. With the app restarted, paste it into **BEIR SciFact** in the Lab with k set to 10.

```sh
.venv/bin/python -c 'import json; print(next(r["query"] for r in map(json.loads, open("work/lex-run-01/queries.jsonl")) if r["metrics"]["hits"] == 0))'
```

For ID 187, `17374970` ranked first. The sole judged positive `16855829` was eligible and matched under a document filter, but missed the unfiltered top 50. A larger context budget cannot repair this ranking.

## Offline MiniLM check

For the small offline check, build `work/demo-lex` with the [synthetic quickstart](../README.md#quickstart) before installing the model group. For SciFact alone, skip the synthetic build and fixture check.

From the repository root, install the optional CPU model group using Python 3.13 and uv 0.13.10. The Linux x86-64 lock selects the official PyTorch CPU wheel.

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

Set these variables for offline model work, including the SciFact runs below.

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

## Compare retrieval modes

Build [SciFact](#scifact) first, then follow [MiniLM setup](#offline-minilm-check) in the same shell. Use the frozen [training](../experiments/scifact-hybrid.json) and [test](../experiments/scifact-test.json) configs. Keep the depth at 20 and RRF constant at 60. Omit `--compare` to run only the configured mode. A [dense-only config](../experiments/scifact-dense.json) is also available.

```sh
.venv/bin/python -m backend.cli add-dense --from-bundle work/phase-b/scifact-lex --out work/scifact-dense
.venv/bin/python -m backend.cli verify --bundle work/scifact-dense
.venv/bin/python -m eval.ir run --compare --config experiments/scifact-hybrid.json --out work/local-train
.venv/bin/python -m eval.ir run --compare --config experiments/scifact-test.json --out work/local-test
(
  set -e
  for split in train test; do
    for mode in lexical dense hybrid; do
      for file in metrics.tsv run.trec; do
        cmp "work/local-$split/$mode/$file" "eval/scifact-local/$split/$mode/$file"
      done
    done
  done
)
```

| [Frozen runs](../eval/scifact-local) | Train Recall@10 / nDCG@10 | Test Recall@10 / nDCG@10 |
|---|---:|---:|
| Lexical | 0.8150 / 0.7091 | 0.7956 / 0.6683 |
| Dense | 0.8250 / 0.7269 | 0.7833 / 0.6451 |
| Hybrid | 0.8850 / 0.7700 | 0.8393 / 0.6957 |

The test split has 300 queries and 339 positives. Train and test selections share 37 judged documents but no exact query text. Treat subsequent test replays as regressions. After ten excluded warmups per mode, three serial passes rotate mode order for each pass. Expect 300 train and 900 test samples per mode. The [clean replay](../eval/scifact-local/replay.json) recorded different SQLite bytes between 3.47.1 and 3.50.4 with the same row map, matrix, rankings and scores. Compare UI digests with your local manifest.

### Independent scoring

[check_ir.py](../eval/check_ir.py) verifies the toy fixture and the chosen run against the original split with absolute tolerance `1e-12`. Substitute `work/lex-run-01` or any mode directory. TREC scores use `11 - rank` to preserve ordering. Local `queries.jsonl` keeps query text and original scores. The check requires a separate cached or downloadable environment.

```sh
uv run --no-project --python 3.13 --with ir-measures==0.4.3 --with pytrec-eval-terrier==0.5.11 \
  python -m eval.check_ir work/local-test/hybrid
```

### Replay query 3

Restart the [app](../README.md#start-the-app) with the model group active. From another terminal print the claim, then paste it into **BEIR SciFact**. Compare **Lexical** and **Hybrid RRF** with NumPy, k 10, depth 20 and constant 60.

```sh
.venv/bin/python -c 'import json; print(next(r["query"] for r in map(json.loads, open("work/local-test/hybrid/queries.jsonl")) if r["qid"] == "3"))'
```

Judged document `14717500` scored `1/61 + 1/63 = 0.032266` from ranks 1 and 3. Document `2739854` scored `1/62 + 1/61 = 0.032522` from ranks 2 and 1. The judged hit dropped to second even though it was first lexically. Recall stayed at 1 and nDCG fell from 1 to 0.6309.

### Five-minute Lab walkthrough

With the three collections and SciFact vectors ready, start the app and keep the query above handy.

1. **First minute.** Run the [synthetic example](../README.md#see-the-difference-between-ranking-and-packing). Save the trace and open page 2. Reduce the budget to 165 and point out the second passage's 288-byte trial. Filter to Alpha and compare ranks.
2. **Second minute.** Restore 3,200 bytes. Choose **Approved papers**, select *Improving language models by retrieving from trillions of tokens* and search for `retrofit frozen language model`. Inspect revision `2112.04426v3`, page 4. The excerpt is local. Opening arXiv requires network access.
3. **Minutes three and four.** Switch to **BEIR SciFact**. Replay [query 3](#replay-query-3) and open record `14717500`. Compare both sets of branch ranks and explain why recall stayed constant when nDCG fell.
4. **Last minute.** Try a new question. If Qdrant is available, compare it with NumPy. On a 503, read the request ID and the last successful settings, explicitly select NumPy and rerun. A failed request never replaces the previous trace.

## Qdrant

Use a verified `work/scifact-dense` and the offline model settings above. Docker Compose binds the [pinned image](../compose.yaml) to loopback port 6333. Its named volume survives a stop. **Stop the app before building or rebuilding.** Use one offline writer and a dedicated collection. Its name comes from the bundle and Qdrant configuration hashes.

```sh
uv sync --locked --group test --group local-model --group qdrant
docker compose up -d qdrant
.venv/bin/python -m backend.cli build-qdrant --bundle work/scifact-dense
.venv/bin/python -m backend.cli search --bundle work/scifact-dense --mode dense \
  --dense-backend qdrant-exact --query "cell growth"
```

The build command verifies a matching existing collection. On startup the app checks every point against the local vectors, IDs and payloads. Existing collections can pass this check without their old `work/qdrant` files. A CLI search that requests Qdrant performs its own check. After startup select **BEIR SciFact**, **Dense** or **Hybrid RRF**, then choose the backend.

- **Incomplete or stale collection.** With the app stopped, rerun the build command with `--rebuild`. This deletes and recreates the projection owned by that bundle. A mismatched bundle ID blocks replacement. Restart after the build succeeds.
- **Service absent at startup.** The catalog offers NumPy for dense search. Start Qdrant and restart the app to verify and enable the projection.
- **Outage during use.** The catalog describes startup capabilities. A failed Qdrant request returns 503. Choose NumPy or retry after the same service recovers. Changes to points during serving are unsupported.

### Neighbor fidelity and latency

The opt-in test creates and removes an isolated collection. Run the [benchmark](../experiments/qdrant.json) on an otherwise idle service. For full browser coverage also prepare the [synthetic search index](../README.md#quickstart), [fixture vectors](#offline-minilm-check), [approved PDFs](#approved-pdfs), frontend assets and Chrome.

```sh
NOUS_QDRANT_TEST=1 .venv/bin/python -m pytest -q tests/integration/test_qdrant.py
.venv/bin/python -m eval.qdrant_benchmark --config experiments/qdrant.json --out work/qdrant-run-01
UV_NO_SYNC=1 NOUS_QDRANT_TEST=1 BROWSER_CHANNEL=chrome npm --prefix frontend test
docker compose stop qdrant
```

Check `summary.json` for `status: complete`, the verified `projection`, the workload, software versions and sample hashes. The benchmark measures `projection_verification_ms` separately from queries. It checks exact results against NumPy before timing approximate queries. Only the benchmark reads telemetry, outside the timed requests. Inspect `counter_deltas` for the actual search paths and compare `all`, `filtered` and `live` separately.

#### Same-graph comparison

On December 14, 2026 the old and new paths ran against the same Qdrant 1.18.2 collection on one Apple silicon Mac. Each variant used ten excluded warmups and three rotating passes over 100 train queries. Times below are full, unfiltered FastAPI TestClient requests in milliseconds. These include encoding, retrieval, fetch, packing and serialization. Model startup and projection verification are separate. Timing varies with host load and cache state.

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

The [archived pilot notes](https://github.com/DineshM4/Project-Nous/blob/7423d74a47c93dc9ce77b961e6a080a3a278e4a6/docs/reproduction.md#historical-parser-and-provider-pilots) document the earlier experiments. Current PDF builds use PyMuPDF. Retrieval runs locally without a generation provider.
