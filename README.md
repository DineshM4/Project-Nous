# Project Nous

Search scientific passages locally and trace each result to its source. The **Retrieval Lab, v2 command line and search API** accept arbitrary queries over SQLite FTS5 indexes built from pinned PDFs or BEIR SciFact. The **v1 comparison demo** uses four fixed questions and shows the evidence behind each answer.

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

Look for the original document ID, stable passage ID, score, text hash, attribution and source locator. Add `--document-id synthetic-alpha-v1` to restrict the results. Repeat the flag for multiple documents. The filter applies before top-k while BM25 uses corpus-wide statistics. Higher scores rank first, with passage IDs breaking ties.

Terms are literal and joined with OR. Punctuation-only or unmatched queries return no hits. Blank queries and unknown document IDs are errors. Matching builds can reuse an existing output. Choose a fresh directory when inputs change.

## Inspect a search in the browser

After building the quickstart index, use Node 24 and npm to build the browser app.

```sh
npm --prefix frontend ci
npm --prefix frontend run build
uv run --locked uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open [Retrieval Lab](http://127.0.0.1:8000/lab). Search the synthetic papers for **training inference plain text passages** with k = 5 and a 3,200-byte budget. Open the first PDF link with Enter. Change only the budget to 165 bytes and select **Run again**. The same five passages keep their ranks and scores. Only the first fits.

Choose **Research Explorer** and select Alpha to restrict the next search to one paper. Both presets use the same lexical search. The inspector keeps the two latest successful runs in memory and matches passages by ID. **Save run JSON** includes the query and passage text. Check reuse terms before sharing it.

The app lists verified indexes at `/search/catalog` and reports search readiness at `/search/healthz`. The [comparison matrix](http://127.0.0.1:8000/) uses a separate fixture index described below. Search works independently.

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

`POST /search` accepts a registered alias and a query of 1–1,024 characters. Optional settings are `mode` (lexical), `document_ids` (1–100 IDs), `k` (1–50, default 10) and `context_bytes` (13–32,768, default 3,200). An unknown alias, invalid filter, unsupported search mode or invalid budget returns 422. Match the response's `request_id` or `error.request_id` to the server-generated `X-Request-ID` header.

Compare the two ordered `results` lists and the corresponding `context.decisions`. The packer considers whole passages by rank, skips duplicates and continues after a passage exceeds the cap. Each decision includes bytes before selection, the trial envelope size (null for duplicates), and the supplied half-open character span when selected.

The exact UTF-8 byte count applies to the decoded `context.serialized` string, including the JSON envelope, escaping and separators. `supplied_ids` lists passages in that envelope. Generation and citation checks are marked `not_run`. Retrieval time includes the lexical query and canonical lookup. Packing time covers selection and context serialization. Both exclude HTTP transport.

## Reproduce the lexical benchmark

The [frozen SciFact run](eval/scifact-lex/manifest.json) uses SQLite FTS5 over all 5,183 titles and abstracts. It scores **documents** by original ID on a development slice. The 300 test queries remain reserved.

| Split | Queries | Positive query–document pairs | Recall@10 | nDCG@10 | Failed / empty / underfilled |
|---|---:|---:|---:|---:|---:|
| SciFact train, seed 20261212 | 100 | 110 | 0.8150 | 0.7091 | 0 / 0 / 0 |

The [config](experiments/scifact-lex.json) freezes the query order. Of 809 training IDs, two repeat test text and two repeat earlier training text. Keep the lowest numeric ID per distinct training text after excluding test repeats. Sort the 805 eligible IDs by SHA-256 of `seed:qid` and take the first 100. The benchmark uses the same literal lexical search as the Lab with no document filter.

[Per-query scores](eval/scifact-lex/metrics.tsv) use binary gains. Recall divides the number of distinct judged positives retrieved by all positives for that query. nDCG discounts a hit at rank *r* by `1/log2(r+1)` and divides by the ideal top-ten gain. Both metrics average over queries. Zero-positive queries are reported separately. Empty or failed searches score zero. A failed query also marks the run failed and returns a nonzero exit status. Only consume a run whose manifest says `complete`.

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

The test group includes PDF ingestion. The optional `parser-pilot` and `local-model` groups are only needed for their respective experiments. With both synthetic indexes and frontend dependencies ready, run the browser checks on port 8174.

```sh
(cd frontend && npx playwright install chromium)
npm --prefix frontend test
```

With Chrome installed, use `BROWSER_CHANNEL=chrome npm --prefix frontend test` instead. For hot reload, keep the fixture API on port 8000 and run `npm --prefix frontend run dev` in a second terminal.

## Scope and results

Arbitrary search currently uses lexical ranking. The SciFact results above cover a frozen training slice. Local semantic search is still a separate encoder experiment.

The [frozen comparison benchmark](eval/phase5/final_results.json) measured fixed questions. Only 3 of 20 live comparisons returned valid matrices. The comparison service remains fixture-only. [Reproduction notes](docs/reproduction.md) cover the original scores, later repair checks, offline verification, MiniLM and the parser and provider pilots.
