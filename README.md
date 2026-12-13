# Project Nous

Search scientific passages locally and trace each result to its source. The **Retrieval Lab, v2 command line and search API** accept arbitrary queries over pinned PDFs or BEIR SciFact using SQLite FTS5, optional local MiniLM search or reciprocal rank fusion (RRF). The **v1 comparison demo** uses four fixed questions and shows the evidence behind each answer.

[Five-minute walkthrough](#five-minute-walkthrough) · [Replay the measured comparison](#repeat-and-verify) · [Release checks and scale limits](#release-checks-and-scale-limits)

| Local profile | Required inputs | What you can verify |
|---|---|---|
| [Lexical quickstart](#try-a-search-without-credentials) | Three bundled synthetic PDFs, `ingestion` at build time | FTS5 ranking, page links, byte limits and JSON exports |
| [Offline MiniLM](#local-dense-and-hybrid-search) | A lexical index, `local-model` and the pinned model cache | Exact NumPy search and hybrid RRF. The public benchmark also needs the local SciFact archive |
| [Qdrant](#optional-local-qdrant-comparison) | The same dense bundle, `qdrant` group and pinned Docker image | Exact parity, optional graph search and service failure behavior |
| [Comparison fixture](#run-the-comparison-demo) | Separate synthetic v1 index | Replayed generation with citation checks |

All four profiles run without provider keys. Build the frontend once for browser access. Use the Python CLI for a terminal-only run. The tested release host was macOS 26.6.2 on Apple silicon with CPython 3.13.5, SQLite 3.47.1, uv 0.13.10, Node 24.18.0 and npm 11.16.0. Linux x86-64 is in the dependency lock but has no release smoke here. Hosted deployment, Windows and live generation are outside the verified profiles.

## Try a search without credentials

Run from the repository root with Python 3.13, uv 0.13.10 and SQLite with FTS5. The first run installs the locked packages. These commands use three checked-in synthetic PDFs and work offline after setup.

```sh
manifest=tests/fixtures/comparisons/sources/manifest.json
uv run --locked --group ingestion python -m ingestion.cli build \
  --manifest "$manifest" --out work/ui-fixture-corpus
uv run --locked --group ingestion python -m backend.indexing build-lexical \
  --source work/ui-fixture-corpus --fixture-manifest "$manifest" --out work/demo-lex
uv run --locked python -m backend.retrieval search \
  --bundle work/demo-lex --query "inference time" --top-k 3
```

Look for the original document ID, stable passage ID, score, text hash, attribution and source locator. Add `--document-id synthetic-alpha-v1` to restrict the results. Repeat the flag for multiple documents. Use `--context-bytes` to inspect the same packing decisions as the API, with a default budget of 3,200 bytes. The filter applies before top-k while BM25 uses corpus-wide statistics. Higher scores rank first, with passage IDs breaking ties.

Lexical search joins literal terms with OR. Punctuation-only or unmatched queries return no lexical hits. Blank queries and unknown document IDs are errors. Matching builds can reuse an existing output. Choose a fresh directory when inputs change.

## Inspect a search in the browser

After building the quickstart index, use Node 24 and npm to build the browser app.

```sh
npm --prefix frontend ci
npm --prefix frontend run build
uv run --locked uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

### Five-minute walkthrough

1. **0–1 min.** Open [Retrieval Lab](http://127.0.0.1:8000/lab), select **Synthetic papers** and search for **training inference plain text passages**. Use k = 5 and 3,200 bytes. All five results fit in 749 bytes.
2. **1–2 min.** Open the top result at page 2. Compare the passage with its PDF, then open **Source details** to find the revision, source spans and content hash.
3. **2–3 min.** Open **Run details** and save the run. Change only **Byte budget** to 165 and select **Run again**. The first passage fits exactly. Adding the second would require 288 bytes. All five ranks and scores stay fixed.
4. **3–4 min.** Expand **Previous run** and compare the selected IDs. The second passage was retrieved both times. The context limit explains its omission. Choose **Research Explorer** and select Alpha to see what changes when a filter restricts eligibility before ranking.
5. **4–5 min.** Open the [test results](#scifact-comparison) and trace the loss on query 3. In this example fusion changes the first document. A larger context budget cannot change the order. [Replay it locally](#repeat-and-verify) with the measured configuration.

The same [initial request](experiments/fixture-context.json) works without the browser. Leave the app running and use another terminal at the repository root.

```sh
curl --fail http://127.0.0.1:8000/search/healthz
curl --fail -H 'Content-Type: application/json' --data-binary @experiments/fixture-context.json http://127.0.0.1:8000/search
.venv/bin/python -m backend.retrieval search --bundle work/demo-lex \
  --query "training inference plain text passages" --top-k 5 --context-bytes 165
```

Check the bundle digest and passage IDs across the CLI, UI and saved JSON. Each request has its own ID. The two latest successful runs stay in browser memory. **Save run JSON** includes the query and passage text. Use synthetic data for shared examples.

The app lists verified indexes at `/search/catalog` and reports search readiness at `/search/healthz`. The [comparison matrix](http://127.0.0.1:8000/) has its own fixture index and health check. To restart offline, stop the foreground server with Ctrl+C, restart it with `.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000` and repeat the health check and search.

## Search real sources

- [BEIR SciFact](docs/reproduction.md#scifact) has 5,183 searchable titles and abstracts. The importer verifies checksums and judgments. Use the data locally and keep the test split out of tuning.
- [Approved PDFs](docs/reproduction.md#approved-pdfs) provide 57 passages from [eight pinned revisions](corpus/manifest.json). Each result links to the physical PDF page and retains native text spans.

## Search API and context decisions

Build at least one search index. The example uses [SciFact](docs/reproduction.md#scifact). For the PDF index, replace `scifact` with `papers-local` in the request. Use `fixture` for the synthetic quickstart index at `work/demo-lex`.

The browser app already serves the search API. To run the API alone, stop the browser server on port 8000 and run the following command from the repository root.

```sh
uv run --locked uvicorn backend.search:app --host 127.0.0.1 --port 8000
```

In a second terminal, check standalone service health and send the same query with two context budgets. When using the browser app, substitute `/search/healthz` for `/healthz`.

`GET /healthz` lists verified aliases and their immutable bundle IDs. `scifact` maps to `work/phase-b/scifact-lex` and `papers-local` to `work/phase-b/papers-lex`. Use `GET /healthz?bundle_id=scifact` to check one alias. Startup verifies each bundle independently. A changed or unavailable snapshot returns 503 for that alias. Restart after publishing a verified replacement.

```sh
curl -sS http://127.0.0.1:8000/healthz
for budget in 1600 3200; do
  curl -sS http://127.0.0.1:8000/search -H 'Content-Type: application/json' \
    -d "{\"bundle_id\":\"scifact\",\"query\":\"cell growth\",\"k\":5,\"context_bytes\":$budget}"
done
```

`POST /search` accepts a registered alias and a query of 1–1,024 characters. Optional settings are `mode` (lexical by default, dense or hybrid with MiniLM), `document_ids` (1–100 IDs), `k` (1–50, default 10) and `context_bytes` (13–32,768, default 3,200). An unknown alias, invalid filter, unsupported search mode or invalid budget returns 422. Match the response's `request_id` or `error.request_id` to the server-generated `X-Request-ID` header.

Compare the two ordered `results` lists and the corresponding `context.decisions`. The packer considers whole passages by rank, skips duplicates and continues after a passage exceeds the cap. Each decision includes bytes before selection, the trial envelope size (null for duplicates), and the supplied half-open character span when selected.

The exact UTF-8 byte count applies to the decoded `context.serialized` string, including the JSON envelope, escaping and separators. `supplied_ids` lists passages in that envelope. Generation and citation checks are marked `not_run`. Retrieval time includes the requested ranking stages and canonical lookup. Packing time covers selection and context serialization. The stage timings in **Run details** are parts of retrieval. Both totals exclude HTTP transport and browser rendering. The UI rounds milliseconds to two decimal places. Saved JSON retains full precision.

## Local dense and hybrid search

Build the [SciFact lexical index](docs/reproduction.md#scifact) and follow the [pinned MiniLM setup](docs/reproduction.md#offline-minilm-check) once. The optional `local-model` group supplies Sentence Transformers and CPU Torch. Keep the ten pinned files in the Hugging Face cache. After setup, run these commands from the repository root with the model environment active.

```sh
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m backend.indexing add-dense --from-bundle work/phase-b/scifact-lex --encoder minilm --out work/scifact-dense
.venv/bin/python -m backend.indexing verify --bundle work/scifact-dense
.venv/bin/python -m backend.retrieval search --bundle work/scifact-dense --mode hybrid --component-depth 20 --rrf-constant 60 --query "How does disrupted sleep affect the ability to recall a new skill?"
.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

After building the frontend, open [Retrieval Lab](http://127.0.0.1:8000/lab), select **BEIR SciFact + MiniLM**, and compare **Lexical**, **Dense** and **Hybrid RRF**. Run details show the snapshot, encoder revision and stage timings. Each hybrid hit shows the two ranks, raw scores and contributions. Both presets use `POST /search`. To add a paper collection, repeat `add-dense` with the corresponding paths below and restart the server.

| Lexical source | Dense output | API alias |
|---|---|---|
| `work/phase-b/scifact-lex` | `work/scifact-dense` | `scifact-dense` |
| `work/demo-lex` | `work/demo-dense` | `fixture-dense` |
| `work/phase-b/papers-lex` | `work/papers-dense` | `papers-dense` |

```sh
curl --fail http://127.0.0.1:8000/search -H 'Content-Type: application/json' \
  -d '{"bundle_id":"scifact-dense","query":"cell growth","mode":"hybrid","dense_backend":"numpy","k":10,"component_depth":20,"rrf_constant":60}'
```

The builder stages a copy of the verified SQLite snapshot and a 384-column float32 matrix. Reuse requires matching source, ordered passage IDs, encoder and file checksums. Changed inputs need a fresh destination. MiniLM uses the pinned tokenizer, empty prompts for both roles, mean pooling and L2 normalization. The service shares read-only vectors and loads the CPU model on first use. Lexical requests skip inference. Each dense or hybrid request encodes its query once.

Both branches apply the same document filter before ranking. NumPy scores every eligible vector by dot product. For hybrid, each list supplies up to `component_depth` results (k–100, default the larger of 20 and k). A passage gets `1 / (rrf_constant + rank)` per list where it appears, using one-based ranks and a constant of 1–1,000 (default 60). Missing entries contribute zero. Ties use ascending passage ID. Set depth and constant only in hybrid mode.

### SciFact comparison

The [training config](experiments/scifact-hybrid.json) uses the same 100 queries as the lexical benchmark. We froze the depth at 20 and the constant at 60 before evaluating [all 300 test queries](experiments/scifact-test.json) in numeric order. All modes searched the same 5,183 documents and returned ten results per query. The 339 positive test pairs are document judgments. All six runs completed without errors or underfills. The selected train and test queries have no identical text. They share 37 judged positive documents, so this measures new queries over a shared corpus. Future comparisons on this exposed test split are regressions.

| Mode | Train Recall@10 | Train nDCG@10 | Test Recall@10 | Test nDCG@10 | Test p50 / p95 | Encoding p50 |
|---|---:|---:|---:|---:|---:|---:|
| [Lexical](eval/scifact-local/test/lexical) | 0.8150 | 0.7091 | 0.7956 | 0.6683 | 6.27 / 12.72 ms | — |
| [Dense](eval/scifact-local/test/dense) | 0.8250 | 0.7269 | 0.7833 | 0.6451 | 4.78 / 5.53 ms | 3.09 ms |
| [Hybrid](eval/scifact-local/test/hybrid) | 0.8850 | 0.7700 | 0.8393 | 0.6957 | 11.04 / 18.22 ms | 3.09 ms |

Hybrid had the highest average scores and the longest median latency. Dense alone scored lower than lexical on the test split. MiniLM truncated 3,681 documents and zero measured queries at 256 wordpieces including special tokens. FTS5 saw the full text. These results do not isolate the effect of truncation.

**A ranking loss.** For test query 3, judged document `14717500` was first lexically and third by cosine. Its RRF score was `1/61 + 1/63 = 0.032266`. Document `2739854` was second lexically and first by cosine, scoring `1/62 + 1/61 = 0.032522`. The judged hit moved to second. Recall stayed at 1 and nDCG fell from 1 to 0.6309. The judgments leave the usefulness of the new first result uncertain.

**Timing boundaries.** On the same M4 host, adding vectors in batches of 32 took 57.05 s and peaked at 784 MiB process RSS. The first live query's encoding stage took 4.79 s including model loading. Warm timings include uncached query encoding, search, fusion when used and final record lookup. They exclude HTTP, context packing and startup. After ten warmups per mode, three serial passes interleaved the modes for each query, rotating their order each pass. Each test mode had 900 samples. These timings describe this local workload.

### Repeat and verify

Choose fresh output paths. Use `--compare` with a hybrid config to run all three modes. For individual runs, omit that flag or use [the dense config](experiments/scifact-dense.json).

```sh
.venv/bin/python -m eval.ir run --config experiments/scifact-hybrid.json --out work/hybrid-01
.venv/bin/python -m eval.ir run --compare --config experiments/scifact-hybrid.json --out work/local-train
.venv/bin/python -m eval.ir run --compare --config experiments/scifact-test.json --out work/local-test
```

For a single reproduction, run just the last command above. Compare both files for each mode and print the locally stored claim for test query 3.

```sh
(
  set -e
  for mode in lexical dense hybrid; do
    for file in metrics.tsv run.trec; do
      cmp "work/local-test/$mode/$file" "eval/scifact-local/test/$mode/$file"
    done
  done
)
.venv/bin/python -c 'import json; print(next(r["query"] for r in map(json.loads, open("work/local-test/hybrid/queries.jsonl")) if r["qid"] == "3"))'
```

Paste the claim into **BEIR SciFact + MiniLM**. Set **Top k** to 10, run **Lexical**, then **Hybrid RRF** with NumPy, depth 20 and constant 60. Inspect the two branch ranks for `14717500`. The [lexical](eval/scifact-local/test/lexical/manifest.json), [dense](eval/scifact-local/test/dense/manifest.json) and [hybrid](eval/scifact-local/test/hybrid/manifest.json) manifests identify the original runs. The [clean replay](eval/scifact-local/replay.json) records the newer build separately.

[Published results](eval/scifact-local) include the manifests, per-query scores and TREC rankings. Local runs also save timing samples and query text with branch ranks and scores. Keep these files and the matrices local. The [independent checker](eval/check_ir.py) accepts each mode directory, for example `work/local-test/hybrid`, using the isolated command below.

## Optional local Qdrant comparison

NumPy stays the default. To compare it with Qdrant, start with the verified `work/scifact-dense` bundle and offline settings above. Use Docker Compose and a free loopback port 6333. Keep the service local. The named volume survives `docker compose stop qdrant`.

```sh
uv sync --locked --group test --group local-model --group qdrant
docker compose up -d qdrant
.venv/bin/python -m backend.qdrant_index build --bundle work/scifact-dense
.venv/bin/python -m backend.retrieval search --bundle work/scifact-dense --mode dense --dense-backend qdrant-exact --query "cell growth"
.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

In Retrieval Lab, choose **BEIR SciFact + MiniLM**, then **Dense** or **Hybrid RRF** and the dense backend. The CLI and API accept `numpy`, `qdrant-exact` and `qdrant` (search ef 64). Filters apply before ranking. Run details identify the collection and search settings. Refresh the catalog after a build. An unavailable or stale projection drops out of the catalog and explicit requests return 503. Select NumPy to continue.

SQLite owns the text. Qdrant stores the normalized matrix with unsigned row numbers and passage, document, dataset and bundle IDs. Each bundle and backend configuration gets its own collection. Run one offline builder per collection from the serving checkout. Retry an interrupted build with the same command. To repair a stale publication, append `--rebuild` to withdraw readiness and replay the rows. Publication requires a healthy optimizer, a full mapping and vector check, and filtered and unfiltered exact parity. Reads check generation, configuration, counts and write position. At the cutoff, Qdrant may choose a different tied neighbor. Exact parity checks both ID-specific scores and rank scores within the stated tolerance.

### Neighbor fidelity and latency

Run the [experiment](experiments/qdrant.json) on an idle service using a fresh output path. The opt-in integration test creates and removes its own collection. New runs record the frozen workload, code and lock digests, filter IDs, publication and sample checksums in `summary.json`. Use only runs marked `complete`. The historical summaries below predate these checks.

```sh
NOUS_QDRANT_TEST=1 .venv/bin/python -m pytest -q tests/integration/test_qdrant.py
.venv/bin/python -m eval.qdrant_benchmark --out work/qdrant-run-01
docker compose stop qdrant
```

The [measured run](eval/scifact-qdrant/threshold-256.json) used 100 seeded SciFact training queries, ten excluded warmups per variant and three interleaved passes with rotating order. Each timing pair gives p50 / p95 in milliseconds across 300 serial samples. The archive includes per-pass statistics. Overlap@10 measures shared passage IDs against NumPy divided by the smaller of ten and the eligible count, averaged over queries. Relevance judgments play no role in this measure. Qdrant exact matched both reference rankings within 0.00001 cosine tolerance before approximate testing. No cutoff ties, empty selections, errors or underfills occurred in the measured run.

| Backend | All 5,183 overlap | Search ms | 80 eligible overlap | Filtered search ms | Full unfiltered request ms |
|---|---:|---:|---:|---:|---:|
| NumPy exact | 100% | 1.50 / 1.81 | 100% | 0.08 / 0.17 | 7.59 / 8.67 |
| Qdrant exact | 100% | 1.60 / 1.99 | 100% | 1.24 / 2.28 | 21.37 / 23.70 |
| Qdrant ef 16 | 93.5% | 1.26 / 1.63 | 100% | 1.25 / 2.15 | — |
| Qdrant ef 64 | 99.1% | 1.27 / 1.51 | 100% | 1.24 / 2.05 | 21.23 / 23.18 |

The builder creates the document keyword index before constructing HNSW with m 16 and construction ef 100. A wider search explores more candidates. Qdrant 1.18.2 recorded 600 unfiltered HNSW searches across the two breadths and 300 unfiltered exact searches. The filter selected the first 80 documents in frozen row order (1.54%). Its 600 default searches registered as `filtered_small_cardinality`, so the filtered measurements carry no HNSW claim. An [earlier 10 KiB threshold](eval/scifact-qdrant/threshold-10.json) yielded just 2.5% filtered overlap at both breadths. The shipped [full-scan threshold](https://qdrant.tech/documentation/manage-data/indexing/) is 256 KiB, with a 64 KiB indexing threshold. Separate builds can produce different graphs.

Search used identical precomputed query vectors. NumPy received the eligible row IDs and performed exact scoring and sorting. Qdrant received document IDs and included client serialization, loopback REST and response checks. Full requests used an in-process FastAPI client with live encoding, readiness checks, search, canonical fetch, context packing and serialization. Median encoding took 3.27–3.33 ms. Qdrant's additional service calls outweighed its small search-time advantage. A local scan was especially cheap on 80 rows. Server-only timing was unavailable.

On a 16 GiB Apple M4 running macOS 26.6.2 on battery with low-power mode off, the fresh Python process took 6.49 s from module startup through input verification and first encoding, with warm OS caches. Query batch size and concurrency were both one. Projection construction through optimizer readiness and verification took 1.85 s. Allocated storage was 20,844 KiB for the collection and 37,104 KiB for the source bundle. Benchmark peak RSS was 805,568,512 bytes. Docker reported 209.6 MiB for the whole service after the run with both collections loaded. These observations describe this workload and machine.

## Reproduce the lexical benchmark

The [frozen SciFact run](eval/scifact-lex/manifest.json) uses SQLite FTS5 over all 5,183 titles and abstracts. It scores **documents** by original ID on a development slice. This development run excluded all 300 test queries.

| Split | Queries | Positive query–document pairs | Recall@10 | nDCG@10 | Failed / empty / underfilled |
|---|---:|---:|---:|---:|---:|
| SciFact train, seed 20261212 | 100 | 110 | 0.8150 | 0.7091 | 0 / 0 / 0 |

The [config](experiments/scifact-lex.json) freezes the query order. Of 809 training IDs, two repeat test text and two repeat earlier training text. Keep the lowest numeric ID per distinct training text after excluding test repeats. Sort the 805 eligible IDs by SHA-256 of `seed:qid` and take the first 100. The benchmark uses the same literal lexical search as the Lab with no document filter.

[Per-query scores](eval/scifact-lex/metrics.tsv) use binary gains. Recall divides the number of distinct judged positives retrieved by all positives for that query. nDCG discounts a hit at rank *r* by `1/log2(r+1)` and divides by the ideal top-ten gain. Both metrics average over queries. Zero-positive queries are reported separately. Empty or failed searches score zero. A failed query also marks the run failed and returns a nonzero exit status. Warmup errors invalidate the run and appear separately in the manifest. They do not change measured scores. Only consume a run whose manifest says `complete`.

### Run twice

From the repository root, install the locked environment and save the [BEIR SciFact archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) locally. Skip the download if the archive is already present. The importer verifies the archive and individual input hashes. See [data and reuse notes](docs/reproduction.md#scifact).

```sh
uv sync --locked --group test
mkdir -p work/phase-b
curl --fail --location https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip -o work/phase-b/scifact.zip
```

With those inputs cached, rebuild and run offline. Each run needs a fresh output directory. To rebuild the index from scratch, move any existing `work/phase-b/scifact-lex` aside first.

```sh
.venv/bin/python -m ingestion.scifact build --input work/phase-b/scifact.zip --out work/phase-b/scifact-lex
.venv/bin/python -m eval.ir run --config experiments/scifact-lex.json --out work/lex-run-01
.venv/bin/python -m eval.ir run --config experiments/scifact-lex.json --out work/lex-run-02
for f in run.trec metrics.tsv queries.jsonl; do
  cmp "work/lex-run-01/$f" "work/lex-run-02/$f"
done
cmp work/lex-run-01/metrics.tsv eval/scifact-lex/metrics.tsv
cmp work/lex-run-01/run.trec eval/scifact-lex/run.trec
```

Compare the manifests' `config_sha256`, `bundle_id`, `code_sha256` and `lock_sha256` between repeated runs. Timings vary. The [TREC run](eval/scifact-lex/run.trec) uses `11 - rank` as its score to preserve the engine's tie order in external readers. Local `queries.jsonl` includes the query text, raw BM25 scores, passage and parent IDs, positive IDs and any errors. Keep it private. The published manifest includes its checksum for local comparison.

An optional independent check uses an isolated environment. The hand-worked example has one of two positives at rank 2, a perfect query and a missing result. Its macro recall is 0.5 and nDCG is 0.462284. The checker also reads the original training judgments and checks all 200 per-query scores and both averages to absolute tolerance `1e-12`.

```sh
uv run --no-project --python 3.13 --with ir-measures==0.4.3 --with pytrec-eval-terrier==0.5.11 python -m eval.check_ir work/lex-run-01
```

### Replay a miss offline

After the frontend build, start `.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000`. Select **BEIR SciFact** in [Retrieval Lab](http://127.0.0.1:8000/lab) and set **Top k** to 10. In another terminal, print the first query with no positive in the top ten and paste its text into the Lab.

```sh
.venv/bin/python -c 'import json; print(next(r["query"] for r in map(json.loads, open("work/lex-run-01/queries.jsonl")) if r["metrics"]["hits"] == 0))'
```

For query `187`, document `17374970` ranked first. The sole judged positive `16855829` was indexed and eligible. It matched when filtered by ID, but was absent even from the unfiltered top 50. Increasing the context budget cannot recover a document missing from the ranking. The judgments are incomplete. An unjudged result scores zero and may still be useful. This slice measures claim-to-document retrieval, with no sentence-level or generated-answer evaluation.

### Local measurements

On an Apple M4 with 16 GiB, macOS 26.6.2, low power mode off, Python 3.13.5 and SQLite 3.47.1, the verified index took 1.26 s to build from the cached archive and occupied 30,029,847 bytes. A fresh Uvicorn process with the synthetic and SciFact bundles reached loopback search readiness in 472 ms, polling every 10 ms with a warm OS cache. The standalone benchmark separately spent 317 ms opening and checking the index and inputs.

After ten excluded warmups, three serial passes in frozen order produced [300 samples](eval/scifact-lex/latency.json). Median latency was **13.35 ms**, p95 **21.96 ms**. Pass medians ranged from 13.11 to 13.50 ms. The monotonic timer covers one in-process lexical search including canonical record lookup, excluding setup, scoring, HTTP and context packing. These observations describe one machine at concurrency one. The same runtime rebuilt identical SQLite bytes. Another SQLite writer version changed the file digest while the document rankings and scores matched.

## Run the comparison demo

The browser runs real local retrieval and citation checks with replayed model responses. For a terminal walkthrough, run `uv run --locked --group ingestion python -m backend.smoke fixture`.

For the browser, use Node 24 and npm. Build the synthetic corpus above first. The comparison service needs its own v1 index.

```sh
uv run --locked --group ingestion python -m backend.indexing build \
  --blocks work/ui-fixture-corpus/blocks.jsonl --out work/ui-fixture-index \
  --embedding fixture --fixture-manifest tests/fixtures/comparisons/sources/manifest.json
npm --prefix frontend ci
npm --prefix frontend run build
NOUS_MODE=fixture uv run --locked uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open the [comparison screen](http://127.0.0.1:8000/), choose two or three papers and select **Compare papers**. Open a claim to inspect its excerpt and source page. Press Escape to return to the claim. See the [API examples](docs/reproduction.md#fixture-api) for failure cases.

## Development

```sh
uv run --locked --group test python -m pytest -q tests
```

The test group includes PDF ingestion and the legacy Gemini provider for offline transport tests. The base Lab and comparison fixture run without the provider group. The optional `parser-pilot`, `local-model` and `qdrant` groups are only needed for their respective experiments. With both synthetic indexes and frontend dependencies ready, run the browser checks on port 8174.

```sh
(cd frontend && npx playwright install chromium)
npm --prefix frontend test
```

With Chrome installed, use `BROWSER_CHANNEL=chrome npm --prefix frontend test` instead. For hot reload, keep the fixture API on port 8000 and run `npm --prefix frontend run dev` in a second terminal.

For the full offline browser suite, prepare both synthetic indexes and the verified SciFact projection first. Keep the model environment active when Playwright starts its server. A plain `uv run` can remove optional groups.

```sh
uv sync --locked --group test --group local-model --group qdrant
.venv/bin/python -m backend.indexing add-dense --from-bundle work/demo-lex --encoder minilm --out work/demo-dense
NOUS_QDRANT_TEST=1 .venv/bin/python -m pytest -q tests
UV_NO_SYNC=1 NOUS_QDRANT_TEST=1 BROWSER_CHANNEL=chrome npm --prefix frontend test
```

## Release checks and scale limits

The [clean replay](eval/scifact-local/replay.json) rebuilt SciFact from the checksummed zip and re-encoded all 5,183 rows. SQLite 3.47.1 wrote different database bytes from the original 3.50.4 build. The bundle digest covers those bytes. The matrix, row map, three ranking files and three score tables matched. An independent check reproduced 1,800 per-query and six aggregate scores. Compare the local UI and export to the **local** manifest, then use the original judgments and frozen rankings to compare builds.

The new dense build took 80.58 s and peaked at 755 MiB process RSS. The dense bundle occupied 37,104 KiB. The app passed a loopback-only stop and restart check. With Qdrant paused, its selected search returned 503 in 3.01 s. Lexical and NumPy requests succeeded, and the Qdrant request succeeded again after resume.

**At 100× scale**, I would measure the unfiltered NumPy scoring and sorting stages separately first. At 518,300 rows the 384-wide float32 matrix alone takes about 759 MiB. Each exact query reads the eligible vectors, materializes scores and sorts the full list. Compare that baseline with partial top-k selection while preserving ties. Selective row indexing copies data, so measure several filter sizes separately.

Startup also hashes files, verifies records and checks an in-memory copy of the FTS index. Measure cold startup and peak RSS before adding workers or loading multiple snapshots. Budget for a second vector copy, payload indexes and graph construction if using Qdrant. Repeat the exact parity, filter selectivity, telemetry, overlap and full request tests at that size. The current timings cannot predict a crossover.

## Scope and results

The local search service supports lexical retrieval, exact dense retrieval, optional Qdrant search and RRF. Search runs without generation or provider keys.

The [frozen comparison benchmark](eval/phase5/final_results.json) measured fixed questions. Only 3 of 20 live comparisons returned valid matrices. The comparison service remains fixture-only. [Reproduction notes](docs/reproduction.md) cover the original scores, later repair checks, offline verification, MiniLM and the parser and provider pilots.
