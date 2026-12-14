# Project Nous

Nous is a local search workbench for scientific papers. When a passage goes missing, you can trace what happened. Did the search miss it, did a competing result rank higher, or did it exceed the context budget? Change one setting and compare the two runs in the browser.

[Quickstart](#quickstart) · [Developer guide](docs/developer-guide.md) · [Reproduce the benchmarks](docs/reproduction.md) · [Results](#results)

## How it works

An offline builder turns pinned PDFs or SciFact records into an immutable SQLite index with source locations and text hashes. MiniLM can add an aligned vector matrix. FastAPI, the CLI and the benchmark all call [the same ranker](backend/retrieval.py).

- **Rank.** Use SQLite FTS5 BM25 for literal terms or exact cosine similarity over normalized vectors. Hybrid search combines ranks with reciprocal rank fusion (RRF). The trace shows the raw scores, ranks and contribution of each branch.
- **Pack.** The [context packer](backend/context.py) takes whole passages in rank order and counts the exact UTF-8 bytes of the serialized JSON. A skipped passage leaves room for shorter results.
- **Inspect.** [Retrieval Lab](frontend/src/SearchLab.tsx) links each decision to a source record or PDF page. The API returns the same evidence in JSON. Search uses no generator or provider key.

## Quickstart

Use Python 3.13 with SQLite FTS5, uv 0.13.10 and, for the browser, Node 24 with npm. Run from the repository root in a POSIX shell. The first install needs network access unless the locked packages are cached. The three synthetic PDFs ship with the repository.

### Build and search

```sh
uv sync --locked --group ingestion
manifest=tests/fixtures/comparisons/sources/manifest.json
.venv/bin/python -m ingestion.cli build --manifest "$manifest" --out work/ui-fixture-corpus
.venv/bin/python -m backend.indexing build-lexical \
  --source work/ui-fixture-corpus --fixture-manifest "$manifest" --out work/demo-lex
.venv/bin/python -m backend.retrieval search \
  --bundle work/demo-lex --query "inference time" --top-k 3
```

The index contains 20 passages. Check `results` for ranked text and `context.supplied_ids` for what fit. Add `--document-id synthetic-alpha-v1` to restrict eligibility before ranking.

### Start the app

```sh
npm --prefix frontend ci
npm --prefix frontend run build
.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open **[Retrieval Lab at /lab](http://127.0.0.1:8000/lab)**. The root page serves the separate [comparison demo](#comparison-demo), which needs its own index. Missing optional indexes can produce startup warnings. Check the catalog below to see which ones loaded. After setup, the last command alone restarts the app offline.

### See the difference between ranking and packing

1. Select **Synthetic papers** and search for **training inference plain text passages** with **Top k** set to 5 and **Byte budget** set to 3200. All five results fit in 749 bytes.
2. Open the first result on PDF page 2. Check its revision, native spans and text hash under **Source details**. Use **Run details** to save the JSON.
3. Change only the budget to **165** and select **Run again**. The first passage fits exactly. Adding the second would take 288 bytes. Compare **Previous run** to see that every rank and score stayed the same.
4. Select **Research Explorer** and choose Alpha. The filter changes which passages can compete for a rank. A larger byte budget can only change the selection after ranking.

## Search API

Leave the app running and use a second terminal. This sends the [same initial request](experiments/fixture-context.json) as the walkthrough.

```sh
curl --fail 'http://127.0.0.1:8000/search/healthz?bundle_id=fixture'
curl --fail http://127.0.0.1:8000/search/catalog
curl --fail -H 'Content-Type: application/json' \
  --data-binary @experiments/fixture-context.json http://127.0.0.1:8000/search
```

`POST /search` takes a registered alias in `bundle_id` and a nonblank `query`. The response identifies the exact index digest in `bundle_id` and keeps the alias in `config.bundle_id`. Compare `branches`, `results` and `context.decisions`. Match `request_id` to the `X-Request-ID` header when diagnosing a failure.

Invalid settings return 422. An unavailable registered index or explicitly requested Qdrant service returns 503. Restart after adding or replacing an index. See the [API options and recovery steps](docs/reproduction.md#search-api) or [interactive schema](http://127.0.0.1:8000/docs).

## Choose a workload

| Goal | What to add |
|---|---|
| Inspect real PDF evidence | [Eight pinned revisions](docs/reproduction.md#approved-pdfs) with 57 approved passages |
| Measure document relevance | [BEIR SciFact archive](docs/reproduction.md#scifact) and the [lexical run](docs/reproduction.md#lexical-benchmark) |
| Compare BM25, cosine and RRF | [Pinned MiniLM setup](docs/reproduction.md#offline-minilm-check) and [three-mode replay](docs/reproduction.md#compare-retrieval-modes) |
| Measure approximate search against NumPy | [Local Qdrant](docs/reproduction.md#qdrant) with Docker Compose and the same vectors |
| Run regression checks or edit the UI | [Python, TypeScript and Playwright commands](docs/reproduction.md#development) |

## Results

The [frozen SciFact test](experiments/scifact-test.json) covers 300 queries, 339 positive query–document pairs and 5,183 searchable titles and abstracts. Each mode returned ten documents for every query. The times below cover warm in-process retrieval including query encoding where applicable and final lookup. They exclude startup, HTTP and packing.

| Mode | Recall@10 | nDCG@10 | Median / p95 on Apple M4 |
|---|---:|---:|---:|
| [BM25](eval/scifact-local/test/lexical/manifest.json) | 0.7956 | 0.6683 | 6.27 / 12.72 ms |
| [MiniLM + NumPy](eval/scifact-local/test/dense/manifest.json) | 0.7833 | 0.6451 | 4.78 / 5.53 ms |
| [Hybrid RRF](eval/scifact-local/test/hybrid/manifest.json) | **0.8393** | **0.6957** | 11.04 / 18.22 ms |

Hybrid had the highest averages and the longest median latency. On [query 3](docs/reproduction.md#replay-query-3), fusion moved the judged document from first to second. Recall stayed at 1 while nDCG dropped to 0.6309. MiniLM truncated 3,681 documents at 256 wordpieces. BM25 saw the full text.

In the separate [Qdrant experiment](docs/reproduction.md#neighbor-fidelity-and-latency), unfiltered HNSW at search ef 64 recovered 99.1% of NumPy’s top ten neighbors. Median full request time was 21.23 ms versus 7.59 ms for NumPy. NumPy remains the default. Neighbor agreement measures fidelity to exact search, independently of relevance judgments.

**Reproduce the table.** [Import the pinned archive](docs/reproduction.md#scifact), [install and cache MiniLM](docs/reproduction.md#offline-minilm-check), then [build the dense index and run `eval.ir`](docs/reproduction.md#compare-retrieval-modes). Compare the rankings and per-query metrics with the checked-in files. [Rescore the runs independently](docs/reproduction.md#independent-scoring) to check the averages. Expect timings to vary by machine.

## Comparison demo

The [matrix at /](http://127.0.0.1:8000/) uses four fixed questions and a separate v1 index. After the quickstart, run this with the ingestion group installed, then restart the app.

```sh
.venv/bin/python -m backend.indexing build \
  --blocks work/ui-fixture-corpus/blocks.jsonl --out work/ui-fixture-index \
  --embedding fixture --fixture-manifest tests/fixtures/comparisons/sources/manifest.json
```

Choose two or three papers and select **Compare papers**. Open a citation to inspect its source. The demo retrieves and validates evidence locally and replays model responses. Only 3 of 20 live comparisons produced valid matrices in the [historical benchmark](docs/reproduction.md#held-out-benchmark-and-live-release-blocker). The comparison screen supports fixtures only.

## Operating limits

- Use one local server process and **one offline builder per output directory**. A matching rerun verifies and reuses the output. If another builder wins a rename, leave the published directory intact and retry after it finishes. Use a fresh path for changed inputs.
- Keep raw PDFs, embeddings and text-bearing exports private. Follow the [dataset notices](docs/reproduction.md#data-and-attribution) before redistributing anything. The Lab saves the query and passage text in exported JSON.
- The measured platform was Apple silicon macOS. Linux x86-64 dependencies are locked but unverified here. Windows and hosted deployment are outside the supported setup. This is a small-corpus, loopback tool. Exact search scans eligible vectors. SciFact judgments are incomplete and document-level. They cannot establish support for a generated claim.
