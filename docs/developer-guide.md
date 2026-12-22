# Nous developer guide

Start with the [synthetic search](../README.md#quickstart). Keep the response open and follow one `passage_id` from a branch to `results` to `context.decisions`. Those three lists answer different questions. Did a retriever find it? Did it make the final ranking? Did it fit?

For installation, use the [local application setup](../README.md#prepare-the-local-application) and [dependency groups](reproduction.md#dependency-groups). The product targets one local user. The embedding migration is closed. The [recovery instructions](reproduction.md#four-encoder-archive) are for custodians of historical research.

## Validation before review

Use [lean CI](reproduction.md#lean-ci) to reproduce the [main branch checks](../.github/workflows/ci.yml). Add deterministic tests to the required suite by default. Keep offline integration tests alongside unit tests. Mark only cases that need additional assets or services with `@pytest.mark.optional` or Playwright’s `{ tag: '@optional' }`. Keep a clear prerequisite check for local runs and document it in [full local validation](reproduction.md#full-local-validation). A runtime skip in either required suite fails CI.

[Shared synthetic fixtures](../tests/synthetic.py) build the three-PDF lexical index and a small word-level token counter. The [lean Playwright server](../frontend/tests/library_server.py) uses a temporary directory, clears provider keys and registers only the synthetic alias. Each browser test gets its own context. Keep browser state changes in page-scoped routes and avoid mutating the shared fixture. Use the full profile to check real tokenizer counts, model inference, private extraction or live projections. Keep private inputs, credentials and saved research traces out of the workflow.

[pytest teardown](../tests/conftest.py) removes each test’s temporary directory even on assertion failure. The optional [private browser cases](../frontend/tests/library.spec.ts) name collections by test ID. Teardown waits for the writer and removes only matching writable collections from the disposable server on port 8175. Playwright sends SIGINT to let the temporary directory close. Forced process termination can bypass teardown. Use a disposable checkout and check for leftovers there after a hard kill.

## Architecture

The [catalog](../ingestion/library.py) tracks mutable collection state. The [snapshot](../backend/snapshot.py) holds one immutable search build. [Library](../backend/collections.py) stages and verifies the build before registering it. A private alias follows the active build, so clients send `expected_bundle_id` to identify the version they saw. On a 409, refresh the catalog and search again. Keep the source, ranking, evidence and citations tied to one response. See the [release rehearsal](reproduction.md#release-readiness) for the restart and failure checks.

[The encoder registry](../backend/dense.py) supplies one CPU embedding path for indexing and search. Sentence Transformers loads one pinned encoder at a time. Both use normalized float32 vectors. Count special tokens, rendered text and any query instruction before inference and reject overflow.

| Encoder for new collections | Pooling and query | Dimensions | Input limit | Structural child / parent profile |
|---|---|---:|---:|---|
| Lightweight · `sentence-transformers/all-MiniLM-L6-v2` (default) | Mean, plain query | 384 | 256 | Short 224 / 768 |
| Balanced · `BAAI/bge-base-en-v1.5` | CLS, retrieval instruction on queries only | 768 | 512 | Shared short 224 / 768 by default, native 384 / 1,152 optional |

`model=bge-base` with `chunk_profile=minilm` uses MiniLM boundaries and BGE-base vectors. Set `chunk_profile=bge-base` for native structure. Other Balanced presets use native boundaries. The evidence budget uses the same MiniLM counter for both. [Profile resolution and fingerprinting](../ingestion/library.py) preserve existing settings on rebuild. The snapshot binds encoder revision, preprocessing, width, boundaries and row order. Never reuse vectors or Qdrant projections across incompatible identities.

BGE-M3 and Qwen3 are retired. Their private collections stay read-only with original PDFs available. Search, writes, rebuilds, projection and deletion are blocked. Cleanup preserves their indexes. To migrate, save the originals and import them into a new collection with an active encoder. Preserve the original index, documents and projection. The API reports `status="retired"` and `read_only=true`. Identify private collections by `bundle_alias == "u_" + id`, including when read-only. Reserve the benchmark label for built-in aliases. See [state and recovery](reproduction.md#collection-recovery). See [bundle migration](reproduction.md#model-aware-paper-comparisons) for built-in collections.

```mermaid
flowchart LR
  subgraph Build["Built-in and private builds"]
    PDF["Pinned PDFs"] --> P["Approved or fixture passages"]
    S["SciFact archive"] --> A["Title and abstract records"]
    P --> DB["SQLite passages + FTS5"]
    A --> DB
    L["Library catalog"] --> D["Private PDF"]
    D --> C["Docling elements and source ranges"]
    C --> B["Profile-specific children and bounded parents"]
    B --> DB
    DB --> V["Optional local embedding matrix"]
    V --> Q["Optional Qdrant collection"]
  end
  subgraph Read["Local queries"]
    UI["Explore and Lab"] --> API["FastAPI /search"]
    API --> Rank["retrieval.search"]
    CLI["Search CLI"] --> Rank
    Batch["eval.ir"] --> Rank
    Rank --> Pack["context.pack_ranked"]
    Pack --> Trace["API or CLI trace"]
    Pack -->|API opt-in| Answer["Google generation and citation validation"]
    Rank --> Score["Document metrics"]
  end
  DB --> Rank
  V --> Rank
  Q --> Rank
  S -->|judgments| Score
```

[Library](../frontend/src/Library.tsx) manages private collections. Explore and Lab share `POST /search`. All entry points start with a 1,024-token budget. Reranking, MMR and generation are off by default.

| Entry point | Initial ranking | k | Expansion |
|---|---|---:|---|
| Explore | Hybrid with exact NumPy if available, otherwise lexical | 5 | Parent |
| Fresh Lab | Lexical | 5 | Flat |
| `POST /search` and CLI `search` | Lexical | 10 | Flat |
| CLI `library search` | Lexical | 5 | Flat |

Explore can transfer a completed run into Lab. The inspector compares the last two successful runs on the same build. A changed alias or build clears that comparison. Compare different segmentations [offline by source intervals](#compare-chunk-profiles-by-source-interval).

The ranker reads an immutable snapshot. Rebuild after changing the corpus. Dense and hybrid queries use the encoder bound to the verified index. SciFact ranking metrics stop before packing. Scientific evidence coverage can change with the context budget.

## Repository map and reading order

| Step | Open these files | Question to answer |
|---|---|---|
| 1 | [Example request](../experiments/fixture-context.json) → [backend/app.py](../backend/app.py) → [backend/search.py](../backend/search.py) | How does `create_app` mount `search_router`? Which snapshot does `run_search` use? |
| 2 | [backend/context.py](../backend/context.py) → [backend/retrieval.py](../backend/retrieval.py) | Where does `search_with_context` separate `search` from `pack_ranked`? |
| 3 | [backend/dense.py](../backend/dense.py) and [backend/qdrant_index.py](../backend/qdrant_index.py) | How does `verify` bind a collection to the matrix? Which returned hits does `query` reject? |
| 4 | [ingestion/](../ingestion/) → [backend/indexing.py](../backend/indexing.py) | How do `build_lexical`, `add_dense` and `open_index` bind a vector row to its text? |
| 5 | [frontend/src/main.tsx](../frontend/src/main.tsx) → [SearchLab.tsx](../frontend/src/SearchLab.tsx) and [searchApi.ts](../frontend/src/searchApi.ts) | How does `Inspector` send settings and compare the last two valid responses? |
| 6 | [experiments/](../experiments/) → [eval/ir.py](../eval/ir.py) and [eval/qdrant_benchmark.py](../eval/qdrant_benchmark.py) | Which settings, judgments and timing boundaries make two runs comparable? |
| 7 | [tests/test_retrieval.py](../tests/test_retrieval.py), [tests/integration/test_api.py](../tests/integration/test_api.py), [frontend/tests/search.spec.ts](../frontend/tests/search.spec.ts) | Can you predict the ranking, API response and downloaded trace for a changed filter or budget? |

From the repository root, use [`.venv/bin/python -m backend.cli`](../backend/cli.py) for fetching, building, verifying and searching. Use [reproduction notes](reproduction.md) for current commands and the [private archive procedure](reproduction.md#four-encoder-archive) for frozen workloads. Keep raw inputs in `raw/` and generated bundles and runs in `work/`. The checked-in `eval/scifact-*/` directories hold reference results.

## From a document to a row

1. **Acquire and normalize.** [Private intake](../ingestion/ingest_papers.py) validates uploads or fetches a bounded arXiv PDF. [Docling](../ingestion/docling_parser.py) extracts private documents offline. [Normalization](../ingestion/elements.py) retains reading order, warnings, sections and physical locations. For curated data, [pdf_records](../ingestion/normalize.py) checks pinned PDFs, assigns IDs before excerpt selection and verifies approved text hashes. [SciFact](../ingestion/scifact.py) joins title and abstract with a newline and retains field offsets and release IDs.
2. **Keep mutable state separate.** [The catalog](../ingestion/library.py) manages `work/library/library.sqlite`, originals under `originals/<collection>/<sha256>.pdf` and build directories under `builds/<collection>/<digest>`. Collections start empty. A membership change invalidates the active digest. Build explicitly after changes. [Collection builds](../backend/collections.py) can reuse a compatible verified extraction, reject partial extraction and stage a complete replacement before activation. Interrupted builds require explicit retry.
3. **Trace a v3 row.** [snapshot.py](../backend/snapshot.py) maps native records and private chunks into `documents`, `sections`, `elements`, `locations`, `parents`, `chunks` and `chunk_spans`. Join `chunks_fts.rowid` to `chunks.rowid`. Follow `passage_id` through ordered spans to element text and locations. Offsets are half-open Unicode code points. Inserted newlines have no physical location. Use the document ID for filtering and judgments, and the parent ID for expansion.
4. **Bind the rows.** `snapshot.finalize` sorts by passage ID and assigns one-based row IDs independently of source ordinals. [indexing.py](../backend/indexing.py) publishes `index.sqlite` and `bundle.json` with logical and file checksums. `add_dense` can split long approved or SciFact records into bounded windows before encoding. In the resulting snapshot, matrix row and Qdrant point zero correspond to SQLite row one. SQLite owns displayed text. The optional projection verifies configuration, count, mapping, payloads and vectors.

## Registration and source access

- **Built-ins.** [Startup registration](../backend/search.py) checks the [six paths](reproduction.md#search-api) for three read-only aliases. Restart after changing a built-in bundle or projection. A retired preferred encoder blocks the alias. A valid dense snapshot without the local model can still serve lexical search.
- **Private collections.** The process holds the catalog lock and registers verified ready builds at startup. The guarded [build and projection endpoints](reproduction.md#collection-api) can register a verified private snapshot immediately under `u_<id>`. A writer lock serializes library operations. Active readers can block changes. Removal invalidates registration before cleanup. Check `GET /collections` for state and `GET /search/catalog` for searchable digests.
- **Failure boundaries.** [Collection diagnostics](../backend/collections.py) translate known intake, model and parser failures into fixed messages. Keep raw exception text out of the private CLI, HTTP errors and catalog. Test new diagnoses with synthetic secrets. The browser maps codes locally. A failed intake or removal restores registration only if the same digest remains active. A failed projection requires independent local verification before NumPy stays available.
- **Search consistency.** Registration verifies checksums. Requests compare file identities before and after ranking and packing, then again after optional generation. This detects ordinary replacements without hashing each PDF on every request. The browser discards stale runs, validates evidence links, private slice ranges and revisions, and labels the last successful run on an ordinary failure. A provider request already sent cannot be recalled.
- **Sources.** [app.py](../backend/app.py) serves allowlisted, hash-checked fixture PDFs. [The collection router](../backend/search.py) checks membership and original bytes before serving `/collections/{key}/documents/{document}/source`. Private `pdf_slices` can have several reported locations. Precision varies. Approved `pdf_page` links point to the pinned arXiv revision and page. SciFact `dataset_record` links expose local fields.

## From a request to evidence

For `POST /search`, `SearchRequest` validates the JSON and `run_search` resolves `bundle_alias`. Send `expected_bundle_id` from the catalog to reject stale requests with 409. Each synchronous request checks file stamps around opening its own read-only connection, so a replaced database cannot silently pair with cached vectors in ordinary operation. `search` validates settings and applies the document filter to **both** branches before each branch cutoff.

| Stage | Implementation | Decision to understand |
|---|---|---|
| BM25 | `indexing.lexical_query` and `retrieval.lexical_hits` | Literal terms are ORed. SQLite FTS5 uses corpus-wide statistics even under a filter. Negating its score makes larger values rank first. |
| Embeddings and cosine | `dense.encode` and `DenseRows.nearest` | One query vector per request. With unit vectors, a dot product gives cosine similarity. Exact scoring and full sorting are practical at this size. |
| Local Qdrant service | `retrieval._dense_hits` and `qdrant_index.query` | `qdrant-exact` requests exact search. `qdrant` lets the service choose a graph or scan. Each request issues one point query. Check IDs, payloads and filters against local rows and recompute each returned cosine within 0.00001. Reject duplicate hits, nonfinite scores and unexpected result counts. |
| Hybrid | `retrieval._fuse` | Sum `1 / (constant + rank)` across lists containing the passage. A missing rank adds zero. This avoids comparing BM25 magnitudes with cosine scores. Native ties use passage ID. Default branch depth is `max(k, 20)` and the RRF constant is 60. |
| Optional reordering | [reranker.py](../backend/reranker.py) and `retrieval.mmr_order` | Cross-encoding scores up to `max(k, 20)` candidates before the final cutoff. MMR changes packing order over the final hits while preserving displayed ranks. |
| Evidence | `retrieval._fetch_passages` and `context.pack_ranked` | Restore final rank order after SQL lookup. Try cores before optional expansion. Merge compatible half-open ranges and count the complete JSON with the pinned tokenizer. Link accepted matches to the final evidence IDs. |

`run_search` returns the alias under `config.bundle_alias`, the snapshot digest under `bundle_id` and a request ID for diagnostics. The frontend checks the request and catalog in `matches`, rank continuity, candidate membership and the presence of fusion contributions in `validBranches`, and the sources and serialized selection in `validContext` and `validSource`. Only the backend calculates scores and breaks ties. `Inspector` ignores aborted responses. Follow `context.decisions[].evidence_id` to a supplied block. `context.supplied_ids` holds passage IDs. The pinned MiniLM tokenizer counts the entire compact JSON envelope, including escaping and special tokens. A missing counter gives ranking-only output.

**Data leaving the application.** Lab's redacted export retains settings, identifiers, timings and counts. Full export contains the question, source details, retrieved text and any answer. Saved report comparisons run in the browser. Opening approved links or importing from arXiv requires a network request. Only an explicit `generate=true` search can ask [answers.py](../backend/answers.py) to send the question and final packed evidence to Gemini. [Generation setup](reproduction.md#optional-generation) covers consent, credentials and failure statuses. The server checks citations against this run's evidence IDs. An ID match cannot establish support for a claim.

### Diagnose a missing fact

Use [the synthetic Lab walkthrough](reproduction.md#five-minute-lab-walkthrough) with one known relevant passage. The [inspector](../frontend/src/SearchLab.tsx) joins IDs already present in the response. It does not rescore candidates or infer relevance.

| Observation | Interpretation |
|---|---|
| Absent from all returned `branches` | Check eligibility, query and depth. Absence alone cannot distinguish a filter from a low score beyond the branch cutoff. |
| Hybrid candidate absent from `results`, reranking off | The fused ordering excluded it at k. A branch rank is local to that list. |
| Reranking on | Look for the candidate in `reranker.movements`. A hybrid branch candidate missing from the movements missed the pool. For a pool member compare `before_rank` with `after_rank`. Positions beyond k do not enter packing. |
| Final hit without `evidence_id` | Inspect the core attempt. Over-budget, duplicate and missing counter have different remedies. A rejected expansion can still leave its core selected. A missing match link alone says nothing about similar text elsewhere in the context. |
| Selected match | Follow `evidence_id` to a supplied block. Several matches can share one block. Only IDs named by `answer.claims[].evidence_ids` are cited. Verify each claim against the text separately. |

### Compare chunk profiles by source interval

Lab compares the last two successful runs by passage ID within one collection and build. Reloading, leaving Lab, switching collections, replacing the build or changing the advertised modes or backends can reset that history. Changing chunk settings can change passage IDs even where the text matches. Compare saved intervals offline. The saved-report viewers do not import these traces.

**Worked development example.** The saved development supplement’s shared and native Balanced runs use the same BGE-base encoder, hybrid retrieval, k 5, flat packing and 1,024 tokens. The table reproduces one element from the first row of `results["hybrid/flat/1024"].rows` in the `evidence-embeddings-v1` files `base-shared-traces.json` and `base-native-traces.json`. The reported ranks and trials come from those saved runs. No archive is needed to follow the arithmetic.

| Profile | Ranked passage ID prefix | Interval on element `4b3f6bb82f…` | Whole envelope before → trial | Decision |
|---|---|---|---|---|
| Shared, 224-token cap | #4 · `3b02f71c6a…` | [999, 1588) | 681 → 903 | Supplied |
| Native, 384-token cap | #5 · `bee5bd3ca2…` | [0, 1588) | 730 → 1,134 | Over budget |

1. Match the same development row, document, original revision, extraction and element using full IDs. The prefixes above are just labels. In the saved builds, join `ranks` to `chunk_spans` by passage ID within each build. Verify the corresponding document inspection before comparing offsets.
2. Intersect half-open ranges on that element. The common length is `min(1588, 1588) − max(999, 0) = 589` Unicode code points. Both rankings include that entire suffix. Native also includes 999 earlier characters on this element. Ignore inserted newlines and keep other elements separate.
3. Repeat for the union of **supplied** intervals per element. Only shared supplies this suffix. Native’s attempt leaves usage at 730. Trial totals count the complete JSON including other elements and special tokens. Both saved rows still covered their required evidence groups. This local difference alone cannot establish answer quality or isolate an encoder effect.

## Embedding decision and historical reports

With hybrid top five, flat packing and 1,024 tokens, shared Balanced completed one more question than MiniLM on each split. Packed group recall rose from 79.2% to 81.7% on development and from 80% to 85% on held-out. MiniLM retained the default for lower CPU latency, memory and indexing cost. Native Balanced's development advantage in complete questions did not persist on held-out. Native BGE-M3 matched shared Balanced's held-out recall at higher cost. Qwen3 found more evidence before packing but lost much of that gain at the smaller budget. There were only 20 answerable questions per split on eight papers.

**Legacy only.** `eval.pilot` and `eval.check_papers` depend on the retired BGE-M3 workflow. Keep both sources unchanged for checksum verification. `eval.native` now exits with the historical source revision. Use the [revision map](reproduction.md#full-paper-development-pilot) for the original runners and [private recovery procedure](reproduction.md#four-encoder-archive) for V2. Lab reads checked Phase 7/7B summaries locally. Its report variant names never select a live encoder. The V2 held-out execution is complete.

### Questions for a walkthrough

- **Why keep exact NumPy?** It runs locally without a service and gives a reference ordering. The [saved comparison](reproduction.md#same-graph-comparison) found no median request latency gain from HNSW at ef 64 on this workload. Agreement with NumPy measures neighbor fidelity. Judged relevance needs a different test.
- **Why can a longer passage hurt?** The [interval example](#compare-chunk-profiles-by-source-interval) has the right text in both rankings. Only the shorter trial fits the remaining budget. More context competes with other evidence.
- **What can the measurements establish?** Finding a paper, covering its required spans and supporting a generated claim are separate outcomes. The saved comparisons measure retrieval and evidence coverage. Assessing answer quality would require a separately authorized review.

## Reading a SciFact experiment

- **Relevance.** `eval.ir.validate_inputs` binds the selected split and judgments to the indexed records. `rank_documents` counts each document once at its best passage rank. `score_queries` computes Recall@k as positives retrieved divided by all judged positives. Binary nDCG@k adds `1/log2(rank + 1)` for each positive and divides by the ideal gain at k. Reciprocal rank uses the first judged positive, or zero for a miss. This benchmark fixes k at 10. `aggregate` averages across queries. Unjudged results earn zero. Zero-positive IDs are reported separately.
- **Latency.** `measure` excludes ten warmups per mode, rotates mode order over three passes and times the ranking call through final lookup. `latency` reports the median and nearest-rank p95. A measured failure earns zero relevance and invalidates the run. Inspect `manifest.json` before reading the scores. [check_ir.py](../eval/check_ir.py) independently rescores TREC output.
- **Fidelity.** `eval.qdrant_benchmark.compare` checks exact parity before approximate runs. `eval.qdrant_benchmark.fidelity` divides shared neighbors by `min(k, eligible count)` and accounts separately for near-ties at the cutoff. Compare pre-encoded lookup and full API latency separately. Only the benchmark samples server counters to distinguish graph use from a selective scan. It reports full projection verification time separately.

## Operating assumptions

Use one loopback Uvicorn process. There is no user isolation. Stop the server before library CLI work. For built-ins, use one offline writer per output and stop the app for Qdrant maintenance. The offline rebuild guidance in [qdrant_index.py](../backend/qdrant_index.py) applies to direct projection management. For private collections, use the guarded API while serving. A standalone CLI search verifies the requested projection in its own process.

A service outage or rejected hit produces an explicit error. NumPy and lexical search remain available. Checking returned hits cannot detect an unreturned point that an external writer changed or removed. Avoid external writers. Follow the [projection recovery steps](reproduction.md#qdrant) for the affected collection.

The benchmark covers scientific claims over a small shared corpus. MiniLM accepts up to 256 input tokens and BGE-base accepts 512 including the query prefix and special tokens. The [chunk profiles](../README.md#preview-chunks-and-their-source-ranges) choose smaller caps. Dense encoding rejects oversized inputs. Rankings can change with segmentation, branch depth or approximate search. Increasing the token budget cannot recover a candidate missing from the ranking. Try [query 3](reproduction.md#replay-query-3) to see a case where fusion hurts.
