# Project Nous

**Why did a search miss the evidence?** Nous is a local search app for scientific papers. Import a PDF, ask a question and follow a result back to the page. In Retrieval Lab you can see which passages each retriever found, how their ranks changed and which ones fit the evidence budget.

| [Explore a collection](docs/explore.png) | [Compare two searches in Retrieval Lab](docs/compare.png) |
|---|---|
| ![Explore shows Approved papers, All papers and three example queries](docs/explore.png) | ![Lab compares two of five passages selected at 160 tokens with all five selected at 1,024 tokens](docs/compare.png) |

[Run locally](#run-locally) and [try the demo](#try-it) with the included synthetic PDFs. The Explore screenshot shows the optional [Approved papers collection](docs/operations/research-collections.md). Local search needs no API key.

## How it works

1. **Library** accepts text PDFs and arXiv links. [Docling extraction](ingestion/docling_parser.py) preserves page locations. The [chunker](backend/chunking.py) creates searchable passages and larger parent sections. You can compare fixed, sliding, structure-aware and semantic boundaries.
2. **Indexing** verifies an [SQLite snapshot](backend/snapshot.py) with FTS5 postings. Each dense build streams normalized vectors to one versioned local Qdrant collection. SQLite remains authoritative for text, passage relationships, metadata and source locations. MiniLM is the default CPU encoder. BGE-base supports shared short passages or its own longer boundaries.
3. **Explore** uses [reciprocal rank fusion](backend/retrieval.py) to combine BM25 and cosine similarity rankings when local vectors are available. Otherwise it uses BM25 alone. The [evidence packer](backend/context.py) starts with the top five matches, merges overlapping passages and adds surrounding text within a 1,024-token budget.
4. **Retrieval Lab** compares two runs on the same build. The [React interface](frontend/src/search/SearchLab.tsx) calls [FastAPI](backend/api/search.py). The API and [CLI](backend/cli.py) share one Python search implementation. You can inspect reranking, export a trace and open the original PDF.

## Run locally

Use **Python 3.13 with SQLite FTS5, uv 0.13.10 and Node 24 with npm**. Tested on Apple silicon macOS. Run from the repository root. The first install needs network access for packages and model files unless cached. Dense search, hybrid search and MMR require Docker with Compose and the pinned Qdrant client. Plain BM25 needs neither. No research data or API key is required.

If you need uv, install the pinned version in a dedicated environment. Repeat the `export` line in each new terminal where you use uv.

```sh
python3.13 -m venv "$HOME/.local/share/nous-uv"
"$HOME/.local/share/nous-uv/bin/python" -m pip install uv==0.13.10
export PATH="$HOME/.local/share/nous-uv/bin:$PATH"
uv --version
```

From the repository root, install the dependencies and build the frontend.

```sh
uv sync --locked --python 3.13.5 --group ingestion --group local-model --group qdrant
.venv/bin/python -c "import sqlite3; sqlite3.connect(':memory:').execute('CREATE VIRTUAL TABLE smoke USING fts5(text)')"
npm --prefix frontend ci
npm --prefix frontend run build
```

Download and verify the pinned MiniLM and Docling files once (about 390 MB combined, excluding packages and optional models). To include Balanced and optional reranking, add `bge-base rerank` after `minilm` on the first line. Use the same Hugging Face cache when running the app. For a custom cache, set `HF_HUB_CACHE` before downloading and serving so Docling can find the same files.

```sh
.venv/bin/python - minilm <<'PY'
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download
from backend import dense, reranker
from ingestion.contracts import checksum
from ingestion.docling_parser import ASSETS

def cache(repo, revision, files):
    for name, expected in files.items():
        path = hf_hub_download(repo, name, revision=revision)
        if checksum(Path(path)) != expected:
            raise ValueError(f"Checksum mismatch for {repo}/{name}")
    print(repo, "verified")

for key in sys.argv[1:]:
    spec = reranker.SPEC if key == "rerank" else dense.PROFILES[key]
    cache(spec["model"], spec["revision"], dense.MODEL_FILES[spec["key"]])
for model, revision, files in ASSETS:
    cache("docling-project/" + model, revision, files)
PY
```

On macOS, **start Docker Desktop** and wait for the engine to be ready before running `docker compose`. For lexical-only search, skip Docker and follow the instructions below.

For a fresh setup, start [Qdrant 1.18.2](compose.yaml), build the included three-PDF example and start one local server. The service binds only to loopback and keeps its data in the Compose volume. If port 6333 is occupied, choose an unused port and a new project with its own volume, for example `export NOUS_QDRANT_PORT=16437 COMPOSE_PROJECT_NAME=nous-isolated` in every shell. Check the endpoint before writing. On subsequent starts, start the same service and repeat the export and server commands. If you have existing v3 dense indexes, follow [migration and recovery](docs/operations/migration-and-recovery.md) before starting the new app.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
docker compose up -d qdrant
docker compose port qdrant 6333
curl --noproxy '*' --retry 15 --retry-all-errors --retry-delay 1 -fsS "http://127.0.0.1:${NOUS_QDRANT_PORT:-6333}/readyz"
.venv/bin/python -m backend.cli build fixture --out work/demo-lex
.venv/bin/python -m backend.cli add-dense --from-bundle work/demo-lex --out work/demo-dense
.venv/bin/python -m backend.cli verify --bundle work/demo-dense
.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open [Nous](http://127.0.0.1:8000/). The [API explorer](http://127.0.0.1:8000/docs) and `.venv/bin/python -m backend.cli --help` list the available operations. Stop the server before using the Library CLI.

For **lexical only**, omit the Qdrant group, Docker steps, `add-dense` and dense verification. Build `work/demo-lex` and start the same app. Choose **Lexical only** for private collections. A dense build keeps its own SQLite passage boundaries even when the vector service is offline. Explore shows BM25 when only lexical search is available. An explicit dense, hybrid or MMR request fails until verification succeeds. Refresh Library after recovery. Lab and Explore refresh capabilities automatically.

Dense and hybrid default to `qdrant-exact` (cosine). Use `--dense-backend qdrant` for approximate search. Hybrid combines exactly BM25 and one dense list. For example, run `.venv/bin/python -m backend.cli search --bundle work/demo-dense --mode hybrid --top-k 5 --query 'training inference plain text passages'`.

## Try it

### Compare MMR before and after the cutoff

In **Lab**, choose **Hybrid** and open **Settings**. Set **Reranking** to **MiniLM cross-encoder**, **Top k** to 5 and **MMR weight** to 0.5. Run a query twice, changing only **MMR pool**.

- **Blank** keeps the first five cross-encoder matches. MMR orders them for context packing.
- **10** lets MMR select and order five passages from the first ten cross-encoder matches. Only those five enter packing. **Run details** shows the original cross-encoder ranks and scores alongside the final selection.

The pool must exceed Top k and can be at most 20. If fewer passages are available, MMR uses all available candidates. With a pool set, **MMR relevance** defaults to **Query cosine similarity**. Choose **Cross-encoder score** to use the MiniLM logits, scaled from 0 to 1 within the pool. Equal scores tie on relevance. Both modes penalize the highest cosine similarity to an already selected passage. Higher MMR weights favor relevance. The token budget still limits what fits.

For the same comparison in the CLI, add `--rerank --mmr-lambda 0.5` to the hybrid example above, then repeat with `--mmr-pool 10`. Add `--mmr-relevance cross_encoder` for the third run. The equivalent search API fields are `mmr_pool` and `mmr_relevance` (`cosine` or `cross_encoder`).

### Why was a passage omitted?

Nous opens in **Lab**. You can follow along in the **Lab guide** in the header. Choose **Synthetic papers**, **All papers** and **Lexical · BM25**. Open **Settings** and keep **Top k** at 5, **Evidence expansion** at **Matches only** and **Token budget** at 1,024.

1. Select the example `training inference plain text passages` to run it. All five matches fit in 372 tokens. At rank 3, open the PDF at page 1 to verify that Alpha retrieves passages of 100 words.
2. In **Settings**, change only **Token budget** to 160 and choose **Run again**. The ranking stays the same. Two passages fit in 152 tokens. Open **Source details** on rank 3 to see why it was omitted.
3. Expand **Previous run** to check what changed. Each bar uses that run’s own limit. **Supplied evidence** shows the text that fit. Lab compares the last two successful runs on the same index build.

To see how ranking affects the result, restore the budget to 1,024, switch to **Hybrid RRF** and run at **Top k** 5, then 2. Open **Run details** to find Alpha in both candidate lists. Its combined rank falls below the cutoff, so it never reaches the budget check.

### Search a PDF in Library and Explore

1. In **Library**, choose **New collection**, name it *Reading list* and select **Create collection**. Built-in collections are read-only.
2. Choose **Import paper**, select [synthetic.pdf](tests/fixtures/corpus/synthetic.pdf) and click **Import PDF**. The same dialog accepts an arXiv link. [See the collection before indexing](docs/library.png).
3. Use **Inspect structure** to check the extracted text. Keep the default **Index settings** and choose **Build index**. When the index is ready, select **Explore collection**.
4. Search for `When does the fixture retrieve a passage?` and open the private PDF at page 1. Choose **Inspect in Lab** to examine the same search without rerunning it.

If you have **Approved papers**, select it in **Explore**, leave **All papers** selected and click **Why does RETRO precompute its nearest neighbors?** The first Hybrid result on the approved index points to page 4. Example queries use the current paper filter. Private collections accept your own queries.

### Optional Gemini features

**Query rewriting starts off in Explore and Lab.** To enable it, expand the search settings below the Explore search box or open **Settings** in Lab and select **Query rewriting**. Clear the checkbox to return to local search. Switching views or collections resets the checkbox. **Inspect in Lab** preserves the completed run and its retrieval query without sending a new request.

On submission, rewriting sends only your question to Gemini. Keep sensitive information off the free tier. Nous waits up to three seconds for one attempt and searches with the original question if rewriting fails. Check **Gemini query details** in Explore or **Run details** in Lab to see which query was used. Rewriting adds latency and can lower the rank of relevant passages.

To use either Gemini feature, add `--group provider` to the setup sync command and set `GEMINI_API_KEY` in the server environment before starting Nous. The standard startup command does not load `.env` automatically. A key alone enables neither external operation.

## What the experiments showed

On 300 queries in the [frozen SciFact run](eval/scifact-local/test), hybrid search had the strongest average results. This older study ranked one vector per title and abstract and truncated long inputs. Current indexes split long records, so these scores describe the historical experiment.

| Retrieval | Recall@10 | nDCG@10 |
|---|---:|---:|
| BM25 | 0.7956 | 0.6683 |
| MiniLM | 0.7833 | 0.6451 |
| Hybrid | **0.8393** | **0.6957** |

In a separate eight-paper study, MiniLM supplied all required evidence for 14 of 20 answerable held-out questions. Shared-boundary BGE-base covered 15, with median CPU latency rising from 10.1 to 24.2 ms on an Apple M4. Both used hybrid top five, flat packing and 1,024 tokens. The small gain and higher cost led to MiniLM as the default. These measurements assess retrieval and evidence coverage. A citation can point to a real passage that fails to support a claim.

## Local tests

Run tests from a separate checkout with an empty `work/` directory. Cache the pinned MiniLM files as shown above. Sync all desired groups together. The browser suite uses installed Chrome, temporary private libraries and the built-in indexes. Use `BROWSER_CHANNEL=chromium` if you installed Playwright’s full Chromium instead.

```sh
unset GEMINI_API_KEY GOOGLE_API_KEY GOOGLE_APPLICATION_CREDENTIALS
unset NOUS_QDRANT_TEST NOUS_PRIVATE_TEST NOUS_RERANK_TEST
uv sync --locked --python 3.13.5 --group ingestion --group local-model --group test --group qdrant --group provider
npm --prefix frontend ci
.venv/bin/python -m backend.cli build fixture --out work/demo-lex
.venv/bin/python -m pytest -q -rs
npm --prefix frontend test
```

The provider tests use mocks. The private PDF test needs cached Docling and both encoders. Reranking needs the cached cross-encoder. The **live** suites require a disposable project, an explicit unused test port other than 6333, and separate v4 fixture, papers and SciFact bundles. Never use the production endpoint for tests. The private browser test writes temporary synthetic data.

```sh
export NOUS_QDRANT_PORT=16443 COMPOSE_PROJECT_NAME=nous-test
docker compose up -d qdrant &&
  test "$(docker compose port qdrant 6333)" = "127.0.0.1:$NOUS_QDRANT_PORT" &&
  curl --noproxy '*' --retry 15 --retry-all-errors --retry-delay 1 -fsS "http://127.0.0.1:$NOUS_QDRANT_PORT/readyz"
```

Continue only after the test endpoint is ready. Use the [demo build](#run-locally) and [research collection instructions](docs/operations/research-collections.md) to build `demo-dense`, `papers-dense` and `scifact-dense` under `work/` on that endpoint. Reuse the lexical demo from the previous step and keep the API stopped. The following checks run in a subshell so an endpoint or bundle mismatch stops the run and the test flags stay local.

```sh
(
  set -eu
  test "$COMPOSE_PROJECT_NAME" = nous-test
  test "$(docker compose port qdrant 6333)" = "127.0.0.1:$NOUS_QDRANT_PORT"
  for bundle in demo-dense papers-dense scifact-dense; do
    .venv/bin/python -m backend.cli verify --bundle "work/$bundle"
  done
  export NOUS_QDRANT_TEST=1 NOUS_PRIVATE_TEST=1 NOUS_RERANK_TEST=1
  .venv/bin/python -m pytest -q -rs
  npm --prefix frontend test -- --workers=1
)
```

## Limits and privacy

- One local user, one server, no authentication. Keep `work/`, `raw/` and full exports private. Back up originals before removing documents. A missing model requires restoring the cache and restarting before retrying a build.
- Import supports selectable text up to 32 MiB and 100 pages. OCR is disabled. Allow at least 3 GiB free memory for Docling. Check reading order and tables against the PDF.
- For a redacted export, open **Run details** and choose **Save run JSON (redacted)**. **Include private text…** exposes a separate full export containing the original question, retrieval query and retrieved text.
- [Gemini answers](backend/answers.py) require separate consent. **Send to Google and answer** reuses the retrieval query without another rewrite and sends the original question and selected evidence, including any private passages, to Google. The PDF stays local.
- The [paper manifest](corpus/manifest.json) records sources and reuse permissions. SciFact (Wadden et al., 2020) was distributed through BEIR (Thakur et al., 2021). Review the [dataset notices](https://github.com/allenai/scifact/blob/master/LICENSE.md) before redistributing data.

## Developer documentation

- [Developer guide](docs/development/guide.md) maps the code, data directories and tests.
- [Research collections](docs/operations/research-collections.md) explains how to build Approved Papers and SciFact.
- [Migration and recovery](docs/operations/migration-and-recovery.md) covers backups, v3 dense indexes and rollback.
