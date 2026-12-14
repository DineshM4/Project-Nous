# Nous developer guide

Start with the [synthetic search](../README.md#quickstart). Keep the response open and follow one `passage_id` from a branch to `results` to `context.decisions`. Those three lists answer different questions. Did a retriever find it? Did it make the final ranking? Did it fit?

## Architecture

```mermaid
flowchart LR
  subgraph Build["Offline build"]
    PDF["Pinned PDFs"] --> P["Approved or fixture blocks"]
    S["SciFact archive"] --> A["Title and abstract records"]
    P --> DB["SQLite passages + FTS5"]
    A --> DB
    DB --> V["Optional MiniLM matrix"]
    V --> Q["Optional Qdrant collection"]
  end
  subgraph Read["Local queries"]
    UI["React Lab"] --> API["FastAPI /search"]
    API --> Rank["retrieval.search"]
    CLI["Search CLI"] --> Rank
    Batch["eval.ir"] --> Rank
    Rank --> Pack["context.pack_ranked"]
    Pack --> Trace["API or CLI trace"]
    Rank --> Score["Document metrics"]
  end
  DB --> Rank
  V --> Rank
  Q --> Rank
  S -->|judgments| Score
```

The ranker reads an immutable snapshot. This makes results reproducible and requires a rebuild when the corpus changes. A query embedding is computed on demand. The evaluation path stops at ranking, so changing the context budget cannot affect Recall@10.

## Repository map and reading order

| Step | Open these files | Question to answer |
|---|---|---|
| 1 | [Example request](../experiments/fixture-context.json) → [backend/app.py](../backend/app.py) → [backend/search.py](../backend/search.py) | How does `create_app` mount `search_router`? Which snapshot does `run_search` use? |
| 2 | [backend/context.py](../backend/context.py) → [backend/retrieval.py](../backend/retrieval.py) | Where does `search_with_context` separate `search` from `pack_ranked`? |
| 3 | [backend/dense.py](../backend/dense.py) and [backend/qdrant_index.py](../backend/qdrant_index.py) | How does `fidelity` compare Qdrant `query` results with `DenseRows.nearest`? |
| 4 | [ingestion/](../ingestion/) → [backend/lexical_index.py](../backend/lexical_index.py) and [backend/indexing.py](../backend/indexing.py) | How do `build_lexical`, `add_dense` and `open_lexical` bind a vector row to its text? |
| 5 | [frontend/src/main.tsx](../frontend/src/main.tsx) → [SearchLab.tsx](../frontend/src/SearchLab.tsx) and [searchApi.ts](../frontend/src/searchApi.ts) | How does `Inspector` send settings and compare the last two valid responses? |
| 6 | [experiments/](../experiments/) → [eval/ir.py](../eval/ir.py) and [eval/qdrant_benchmark.py](../eval/qdrant_benchmark.py) | Which settings, judgments and timing boundaries make two runs comparable? |
| 7 | [tests/test_retrieval.py](../tests/test_retrieval.py), [tests/integration/test_api.py](../tests/integration/test_api.py), [frontend/tests/search.spec.ts](../frontend/tests/search.spec.ts) | Can you predict the ranking, API response and downloaded trace for a changed filter or budget? |

Run tools as `python -m package.module` from the repository root. [Reproduction notes](reproduction.md) give exact commands. Keep raw inputs in `raw/` and generated bundles and runs in `work/`. The checked-in `eval/scifact-*/` directories hold reference results.

## From a document to a row

1. **Verify the input.** For PDFs, [ingest_papers.py](../ingestion/ingest_papers.py) checks the [manifest](../corpus/manifest.json) against pinned files. [normalize_paper](../ingestion/normalize.py) extracts page-local text and preserves native block offsets through normalization and splitting. [approved_blocks](../ingestion/cli.py) checks the permitted block IDs and text hashes for release builds. Fixtures use synthetic sources.
2. **Represent the source honestly.** `build_pdf_lexical` preserves the revision, one-based page, native spans and link. [scifact.py](../ingestion/scifact.py) uses `read_inputs`, `corpus_records` and `judgments` to verify the archive and join each title and abstract with a newline. A dataset locator records the release, record ID and field ranges. The document ID is the parent used by filters and judgments.
3. **Freeze the order.** `build_lexical` sorts by passage ID. `write_database_rows` writes the canonical records and FTS postings. The existing SQLite columns `paper_version_id` and `block_id` mean document and passage ID in v2. The manifest hashes the source inputs, records, row order and files. The passage ID identifies a source unit. Its separate content hash checks the text.
4. **Add vectors if needed.** `add_dense` reads texts in SQLite row order, saves normalized float32 vectors and checks the staged copy before publication. Array position zero corresponds to the **first** ordered passage. Qdrant point IDs use the same zero-based positions. `qdrant_index.build` checks the payloads, vectors and exact probes before publishing readiness. SQLite remains the source for displayed text.

## From a request to evidence

At startup, `search_router` opens and verifies registered bundles. For a `POST /search`, `SearchRequest` validates the JSON and `run_search` resolves `bundle_id` to one of those bundles. Each synchronous request checks file stamps around opening its own read-only connection, so a replaced database cannot silently pair with cached vectors in ordinary operation. `search` validates settings and applies the document filter to **both** branches before truncation.

| Stage | Implementation | Decision to understand |
|---|---|---|
| BM25 | `indexing.lexical_query` and `retrieval.lexical_hits` | Literal terms are ORed. SQLite FTS5 uses corpus-wide statistics even under a filter. Negating its score makes larger values rank first. |
| Embeddings and cosine | `dense.encode` and `DenseRows.nearest` | One query vector per request. With unit vectors, a dot product gives cosine similarity. Exact scoring and full sorting are practical at this size. |
| Local Qdrant service | `retrieval._dense_hits` and `qdrant_index.query` | `qdrant-exact` requests exact search. `qdrant` lets the service choose a graph or scan. Both return IDs and scores against the same eligible documents. |
| Hybrid | `retrieval._fuse` | Sum `1 / (constant + rank)` across lists containing the passage. A missing rank adds zero. This avoids comparing BM25 magnitudes with cosine scores. Native ties use passage ID. |
| Evidence | `retrieval._fetch_passages` and `context.pack_ranked` | Restore final rank order after SQL lookup. Try whole unique passages, counting the JSON envelope, escaping and commas. Continue past an oversized hit. Character spans are half-open. Byte counts use UTF-8. |

`run_search` returns the alias under `config.bundle_id`, the snapshot digest under `bundle_id` and a request ID for diagnostics. The frontend checks the request and catalog in `matches`, the ordering and contributions in `validBranches`, and the sources and serialized selection in `validContext` and `validSource`. `Inspector` ignores aborted responses. A passage in `supplied_ids` was available as context. Search performs no generation or claim verification.

**Separate comparison workflow.** The matrix uses `indexing.open_index`, four stored queries from [embeddings.py](../backend/embeddings.py), `retrieval.retrieve` and round-robin `context.pack_paper`. [evidence.py](../backend/evidence.py) resolves citations against supplied blocks from the same paper. This is why the fixture needs a separate v1 index and why citation validity alone cannot prove support.

## Reading an experiment

- **Relevance.** `eval.ir.validate_inputs` binds the selected split and judgments to the indexed records. `rank_documents` gives each parent credit once. `score` computes Recall@k as positives retrieved divided by all judged positives. Binary nDCG@k adds `1/log2(rank + 1)` for each positive and divides by the ideal gain at k. This benchmark fixes k at 10. `aggregate` averages across queries. Unjudged results earn zero. Zero-positive IDs are reported separately.
- **Latency.** `measure` excludes ten warmups per mode, rotates mode order over three passes and times the ranking call through final lookup. `latency` reports the median and nearest-rank p95. A measured failure earns zero relevance and invalidates the run. Inspect `manifest.json` before reading the scores. [check_ir.py](../eval/check_ir.py) independently rescores TREC output.
- **Fidelity.** `eval.qdrant_benchmark.compare` checks exact parity before approximate runs. `qdrant_index.fidelity` divides shared neighbors by `min(k, eligible count)` and accounts separately for near-ties at the cutoff. Compare pre-encoded lookup and full API latency separately. Search counters distinguish graph use from a selective scan.

## Operating assumptions

Use the loopback interface. The app has no user accounts or access controls. One local Uvicorn process can serve overlapping requests. SQLite connections stay on their worker thread and one lock serializes model inference. Build offline with one writer per output and restart after changing registered snapshots. Qdrant readers and the builder share a local state directory and locks. A stale or unavailable projection fails explicitly. Choose NumPy to continue.

The benchmark covers scientific claims over a small shared corpus. MiniLM sees at most 256 wordpieces. Rankings can change with branch depth, truncation or approximate search. Increasing the byte budget cannot recover a candidate missing from the ranking. Try [query 3](reproduction.md#replay-query-3) to see a case where fusion hurts.
