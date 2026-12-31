# Developing Project Nous

Start with the [local setup and walkthrough](../../README.md#run-locally). Run commands from the checkout root. A fresh checkout can build the demo from the synthetic PDFs in the test suite.

After hybrid setup, use `nous start` for a detached server logging to `work/nous.log`, or run `./start` from the checkout root for foreground debugging. Use `nous logs` to follow the background log from any directory. [The launcher](../../backend/start.py) holds an advisory lock on `work/.start.lock` through startup and serving. The OS releases it on exit. The library retains its independent owner lock. [The shutdown command](../../backend/stop.py) uses `lsof` to match the library owner with the listener on port 8000 before sending SIGTERM. Run `./stop` with the same Compose settings as `./start`.

## Follow a paper through the app

1. **Import.** [Library](../../ingestion/library.py) saves the original PDF locally, checks for duplicates and records its metadata in the SQLite catalog. Changing the document list takes the previous build out of search until you rebuild.
2. **Build index.** [Collection operations](../../backend/collections.py) use [Docling](../../ingestion/docling_parser.py) to extract text and locations, then [split the text](../../backend/chunking.py) into passages. [Indexing](../../backend/indexing.py) writes the passages, page locations and keyword index to SQLite. Semantic search also stores vectors keyed by passage ID in Qdrant. The registry activates the verified build.
3. [The search route](../../backend/api/search.py) selects a verified build. [Search execution](../../backend/search_service.py) handles optional rewriting and answers. [Retrieval](../../backend/retrieval.py) ranks passages and [context packing](../../backend/context.py) selects the evidence that fits the token budget.
4. [FastAPI](../../backend/app.py) serves the API and the built React app from `frontend/dist/`. Edit `frontend/src/` and run `npm --prefix frontend run build` to refresh the served UI.

The built-in research collection is read-only. Its [offline builder](../../ingestion/normalize.py) uses PyMuPDF to group text on each page of the eight pinned PDFs. Both import paths produce the same searchable SQLite format and use the same Qdrant integration. Explore and Lab query one selected collection at a time. Opening a citation reads the original PDF to highlight the matched text.

Lab labels the API modes `lexical`, `dense` and `hybrid` as Keyword search (BM25), Semantic search (Cosine) and Hybrid search (RRF). The interface uses paper titles, ranks and citation numbers. To trace a passage across runs, open **Search diagnostics → Include private text… → Save full text JSON** and compare the passage IDs and hashes. The file contains the original search response, including private text.

MiniLM is the default encoder. BGE-base supports shared short passages and native boundaries. Keep retired BGE-M3 and Qwen collections read-only. Follow the [migration and recovery steps](../operations/migration-and-recovery.md) before changing existing indexes.

## Where to make a change

| Task | Start here |
| --- | --- |
| Change a request or response | [Python schemas](../../backend/api/schemas.py) and [browser clients](../../frontend/src/api/). Check [cross-field validation](../../frontend/src/api/validation.ts) when changing results or citations. |
| Handle HTTP errors or privacy headers | [Error responses](../../backend/api/errors.py) and [middleware](../../backend/api/middleware.py). Search logs use the `backend.search` logger and omit the question and evidence. |
| Change import, inspection or rebuild behavior | [Collection routes](../../backend/api/collections.py) call [collection operations](../../backend/collections.py). [Library](../../frontend/src/Library.tsx) uses the [library client](../../frontend/src/api/library.ts). |
| Update a tab guide | [Guide](../../frontend/src/Guide.tsx) contains the walkthroughs, Lab exercise and glossary. [Search labels](../../frontend/src/search/labels.ts) supplies the method descriptions shared by Settings and the glossary. [Header](../../frontend/src/main.tsx) selects the guide for the current tab. |
| Update a search control or result | [SearchLab](../../frontend/src/search/SearchLab.tsx) connects [SearchForm](../../frontend/src/search/SearchForm.tsx) and [SearchResults](../../frontend/src/search/SearchResults.tsx). [Source](../../frontend/src/search/Source.tsx) renders citations. |
| Handle catalog changes or interrupted searches | [useCatalog](../../frontend/src/search/useCatalog.ts) refreshes visible tabs. [useSearch](../../frontend/src/search/useSearch.ts) cancels obsolete requests and keeps the last two successful runs for a build. |

Each app creates one [bundle registry](../../backend/registry.py). Hold `registry.read(alias)` throughout search execution, including optional generation. A library writer must detach the build before replacing it. If readers are active, the operation returns HTTP 409. Keep model inference and disk access outside the reader lock.

The demo and the tests share [one manifest](../../tests/fixtures/search/manifest.json) and its three PDFs. [Ingestion](../../ingestion/ingest_papers.py) defines the relative paths. The app checks each requested PDF against its manifest hash, and the browser validates citations against the same manifest. Moving a file can invalidate existing source links and index identities.

## Local data

Follow [Build the optional research collections](../operations/research-collections.md) to prepare the local paper and SciFact indexes.

| Path | Contents |
| --- | --- |
| `work/library/` | Private catalog, originals and collection builds |
| `work/demo-lex/`, `work/demo-dense/` | Example search indexes |
| `work/papers-full-lex/`, `work/papers-full-dense/` | Full-text paper indexes for Explore and Lab |
| `work/phase-b/scifact-lex/`, `work/scifact-dense/` | SciFact title and abstract indexes |
| `raw/phase0/`, `raw/phase1/` | PDFs referenced by the [paper manifest](../../corpus/manifest.json) |
| `eval/` | Versioned evaluation results including the [frozen SciFact study](../../eval/scifact-local/test) |

The Qdrant volume and model cache live outside the source tree. Preserve the volume, matching SQLite builds and document originals together. Avoid bulk deletion of ignored files.

## Testing and evaluation

[GitHub Actions](../../.github/workflows/checks.yml) checks pull requests and pushes to `main`. It installs the locked Python test group, runs pytest with model downloads disabled, and type-checks and builds the frontend. Tests that require optional assets or services can skip. Run Playwright and the full integration suite locally before releasing changes to retrieval, imports or model behavior.

Use the isolated checkout procedure in the [README](../../README.md#local-tests). Run Python tests under `tests/` and Playwright tests under `frontend/tests/`. Use an empty test library and a disposable Qdrant service on a separate port for live tests. Keep scratch files in a task-specific temporary directory.

For changes to the API or browser clients, compare the OpenAPI schema and run the [API tests](../../tests/integration/test_api.py), [collection tests](../../tests/test_collections.py) and [browser suite](../../frontend/tests/). The browser test command type-checks and builds the UI first. Check Library, Explore and Lab at both mobile and desktop widths.

For retrieval comparisons, record the corpus, chunk boundaries, encoder, mode, top k and token budget. Compare ranked hits separately from passages supplied to the answer model. A retrieved passage can fall outside the context budget. Historical SciFact scores used one vector per title and abstract, so comparisons with current chunked builds need a new baseline.
