# Nous · Search and inspect scientific papers

**Why did a search miss the evidence?** Nous lets researchers ask questions about local collections of scientific PDFs and follow each match back to the original page. In Retrieval Lab, you can see which passages each retriever found, how their ranks changed, and which ones fit the model’s token budget.

[![Retrieval Lab shows two BM25 runs for the same question with five ranked passages each](docs/compare.png)](docs/compare.png)

**Retrieval Lab** · Lowering the budget from 1,024 to 160 tokens left the ranking unchanged, but only two of the five passages still fit. [Reproduce this comparison](#try-it)

| Library | Explore |
|:---|:---|
| [![Reading list with one imported PDF marked Needs indexing](docs/library.png)](docs/library.png) | [![Hybrid search across Approved papers with three example questions](docs/explore.png)](docs/explore.png) |
| Import a PDF into a private collection, inspect its text, then build the search index. | Search all [Approved papers](docs/operations/research-collections.md) or narrow the results to one paper. |

## How it works

**React, TypeScript and Vite** power the interface. **FastAPI** serves the built app and exposes the same Python retrieval engine as the [CLI](backend/cli.py).

1. **From PDF to index.** [Docling](ingestion/docling_parser.py) extracts text and page locations from imported PDFs. The [chunker](backend/chunking.py) splits the text into passages. SQLite stores each passage alongside its section and page references. For semantic search, MiniLM encodes passages on the CPU and [Qdrant](backend/qdrant_index.py) stores their vectors in a separate collection for each index build.
2. **From question to ranked results.** The [React client](frontend/src/search/SearchLab.tsx) sends a question to [FastAPI](backend/api/search.py). SQLite FTS5 ranks keyword matches with BM25. Qdrant ranks semantic matches by cosine similarity. [Hybrid search](backend/retrieval.py) uses reciprocal rank fusion to combine the two lists by position, so their scores can use different scales.
3. **From results to evidence.** The [evidence packer](backend/context.py) merges overlapping text and counts tokens before adding each passage. The API returns the ranking, source locations and selection decisions. Lab compares two runs on the same index so you can distinguish a low rank from a passage that exceeded the budget.

## Run locally

The demo uses three included PDFs and downloads the MiniLM tokenizer to count tokens. It skips the model weights. **No API key, Docker service or preconfigured environment variables are required.** For your own PDFs or hybrid search, follow [Optional features](#optional-features) after the demo.

Use Python 3.13 with SQLite FTS5, [uv](https://docs.astral.sh/uv/) **0.13.10**, and Node.js 24 with npm. Tested on Apple silicon macOS. The first setup needs network access unless dependencies and the tokenizer are cached.

<details>
<summary>Install the pinned version of uv if needed</summary>

Repeat the export in each new terminal.

```sh
python3.13 -m venv "$HOME/.local/share/nous-uv"
"$HOME/.local/share/nous-uv/bin/python" -m pip install uv==0.13.10
export PATH="$HOME/.local/share/nous-uv/bin:$PATH"
uv --version
```

</details>

```sh
git clone https://github.com/DineshM4/Project-Nous.git
cd Project-Nous
uv sync --locked --python 3.13.5 --group curated --group intake --group chunking
npm --prefix frontend ci
npm --prefix frontend run build
.venv/bin/python - <<'PY'
from huggingface_hub import hf_hub_download
from backend.dense import MINILM
hf_hub_download(MINILM["model"], "tokenizer.json", revision=MINILM["tokenizer_revision"])
PY
.venv/bin/python -m backend.cli build fixture --out work/demo-lex
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open [Nous](http://127.0.0.1:8000/). To restart, run the last two lines from the repository root. `HF_HUB_OFFLINE=1` uses cached files and `TOKENIZERS_PARALLELISM=false` disables parallel tokenization. For optional [Gemini features](#optional-features), set `GEMINI_API_KEY` in the server shell before startup.

### Manage an existing hybrid setup

Use these commands after completing **Import your own PDFs and enable hybrid search** under [Optional features](#optional-features). For the Docker-free demo, use the restart instructions above.

**One-time setup.** Link the [launcher](nous) to a directory on your `PATH`. On a Mac with Homebrew in `/opt/homebrew`, run this from the repository root. Skip the link step if `nous --help` already works for this checkout.

```sh
ln -s "$PWD/nous" /opt/homebrew/bin/nous
nous --help
```

You can now run these commands from any terminal. Without the link, use `./nous` from the repository root, for example `./nous start`.

| Command | What it does |
| --- | --- |
| `nous start` | Opens Docker Desktop on macOS if needed, waits for Qdrant to be ready, then starts the backend in the background. Reuses a running Nous server to prevent duplicates. |
| `nous restart` | Runs `nous stop` followed by `nous start`. This briefly interrupts the backend and this project’s Qdrant container, then brings both back up in the background. If shutdown fails, startup is skipped. |
| `nous status` | Reports whether the backend and Docker engine are running and whether Qdrant is ready. Leaves all services unchanged. |
| `nous logs` | Shows the last 50 lines of `work/nous.log` and streams new backend messages. Press Ctrl+C to exit the viewer while Nous keeps running. |
| `nous stop` | Gracefully stops the backend and stops only the selected Compose project's Qdrant container. Docker Desktop and other containers keep running. The Qdrant data volume is preserved. |

After `nous start` or `nous restart` reports [http://127.0.0.1:8000](http://127.0.0.1:8000), you can close the terminal. If you previously started Nous in the foreground with `./start` or Uvicorn, press Ctrl+C in that terminal before switching to background mode.

If you set `NOUS_QDRANT_PORT` or `COMPOSE_PROJECT_NAME` during setup, use the same values in each terminal. Other checkouts sharing that Qdrant container lose access while it is stopped.

## Try it

In **Lab**, select **Synthetic papers**, **All papers** and **Lexical · BM25**. Under **Settings**, set **Top k** to 5 and **Evidence expansion** to **Matches only**.

1. Set **Token budget** to **1,024** and select the example `training inference plain text passages`. All five matches fit in **372 tokens**. Open the third match on page 1 to check the passage length reported by Alpha.
2. Change only the budget to **160** and choose **Run again**. Two matches fit in **152 tokens**.
3. Expand **Previous run** and check **Source details** on the third match. Its rank stayed the same, but the passage exceeded the remaining budget.

## Engineering trade-offs

**Why keep two search indexes?** SQLite retains the passages and page links even when Qdrant is unavailable. Explore can still offer BM25. Explicit hybrid and dense requests fail until the vector index passes verification, so a comparison cannot silently switch algorithms.

**Why default to MiniLM?** In a study of eight papers, hybrid search with MiniLM found all the evidence needed for 14 of 20 held-out questions with known answers. BGE-base with the same passage boundaries covered 15, but median CPU latency rose from **10.1 to 24.2 ms** on an Apple M4. Both runs used five matches and a 1,024-token budget with no expansion. Nous defaults to MiniLM to keep local searches responsive.

**Does hybrid ranking help?** Across 300 queries in the [archived SciFact experiment](eval/scifact-local/test), hybrid search had the highest recall and ranking quality. That experiment truncated long title–abstract pairs to one vector per record. Current builds split long records, so these figures apply to the archived run.

| Retrieval | Recall@10 | nDCG@10 |
|---|---:|---:|
| BM25 | 0.7956 | 0.6683 |
| MiniLM | 0.7833 | 0.6451 |
| Hybrid | **0.8393** | **0.6957** |

## Optional features

<details>
<summary>Import your own PDFs and enable hybrid search</summary>

Stop the server and run these commands from the repository root after the demo. Library imports use Docling. Hybrid search also requires Docker with Compose. For lexical imports only, omit `--group qdrant` and skip the Docker and dense index steps. Choose **Lexical only** when creating an index.

```sh
unset HF_HUB_OFFLINE
uv sync --locked --python 3.13.5 --group ingestion --group local-model --group qdrant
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

Start Docker Desktop on macOS and wait for the engine. [Qdrant](compose.yaml) binds to loopback and persists data in a Compose volume. If port 6333 is occupied, set `export NOUS_QDRANT_PORT=16437 COMPOSE_PROJECT_NAME=nous-isolated` with an unused port in every shell. For existing v3 indexes, follow [migration and recovery](docs/operations/migration-and-recovery.md) first.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
docker compose up -d qdrant &&
  test "$(docker compose port qdrant 6333)" = "127.0.0.1:${NOUS_QDRANT_PORT:-6333}" &&
  curl --noproxy '*' --retry 15 --retry-all-errors --retry-delay 1 -fsS "http://127.0.0.1:${NOUS_QDRANT_PORT:-6333}/readyz"
```

Once the endpoint is ready, reuse the demo index. Build and verify the dense index once.

```sh
.venv/bin/python -m backend.cli add-dense --from-bundle work/demo-lex --out work/demo-dense
.venv/bin/python -m backend.cli verify --bundle work/demo-dense
./nous start
```

Open [Nous](http://127.0.0.1:8000/) when the server is ready. For subsequent starts, use the [Nous commands](#manage-an-existing-hybrid-setup) from any directory. You only need to build the demo indexes once.

Dense and hybrid default to `qdrant-exact` (cosine). Use `--dense-backend qdrant` for approximate search. For example, run `.venv/bin/python -m backend.cli search --bundle work/demo-dense --mode hybrid --top-k 5 --query 'training inference plain text passages'`.

### Search a PDF in Library and Explore

1. In **Library**, choose **New collection**, name it *Reading list* and select **Create collection**. Built-in collections are read-only.
2. Choose **Import paper**, select [synthetic.pdf](tests/fixtures/corpus/synthetic.pdf) and click **Import PDF**. The same dialog accepts an arXiv link.
3. Use **Inspect structure** to check the extracted text. Under **Index settings**, choose **Lexical only** if you skipped Qdrant. Select **Build index**. When the index is ready, select **Explore collection**.
4. Search for `When does the fixture retrieve a passage?` and open the private PDF at page 1. Choose **Inspect in Lab** to examine the same search without rerunning it.

If you have **Approved papers**, select it in **Explore**, leave **All papers** selected and click **Why does RETRO precompute its nearest neighbors?** The first Hybrid result on the approved index points to page 4. Example queries use the current paper filter. Private collections accept your own queries.

</details>

<details>
<summary>Compare relevance and diversity with maximal marginal relevance (MMR)</summary>

Use the hybrid setup above and include `rerank` in the model download. MMR balances relevance against similarity to passages already selected.

In **Lab**, choose **Hybrid** and open **Settings**. Set **Reranking** to **MiniLM cross-encoder**, **Top k** to 5 and **MMR weight** to 0.5. Run a query twice, changing only **MMR pool**.

- **Blank** keeps the first five cross-encoder matches. MMR orders them for context packing.
- **10** lets MMR select and order five passages from the first ten cross-encoder matches. Only those five enter packing. **Run details** shows the original cross-encoder ranks and scores alongside the final selection.

The pool must exceed Top k and can be at most 20. If fewer passages are available, MMR uses all available candidates. With a pool set, **MMR relevance** defaults to **Query cosine similarity**. Choose **Cross-encoder score** to use the MiniLM logits, scaled from 0 to 1 within the pool. Equal scores tie on relevance. Both modes penalize the highest cosine similarity to an already selected passage. Higher MMR weights favor relevance. The token budget still limits what fits.

For the same comparison in the CLI, add `--rerank --mmr-lambda 0.5` to the hybrid CLI example in the setup section, then repeat with `--mmr-pool 10`. Add `--mmr-relevance cross_encoder` for the third run. The equivalent search API fields are `mmr_pool` and `mmr_relevance` (`cosine` or `cross_encoder`).

</details>

<details>
<summary>Enable Gemini query rewriting or answers</summary>

To use either feature, add `--group provider` to the full sync command above. Set `GEMINI_API_KEY` in the server environment before restarting. Nous does not load `.env` automatically. Setting a key leaves both features off until you opt in.

**Query rewriting is off by default in Explore and Lab.** To enable it, expand the search settings below the Explore search box or open **Settings** in Lab and select **Query rewriting**. Clear the checkbox to return to local search. Switching views or collections resets the checkbox. **Inspect in Lab** preserves the completed run and its retrieval query without sending a new request.

On submission, rewriting sends only your question to Gemini. Keep sensitive information off the free tier. Nous waits up to three seconds for one attempt and searches with the original question if rewriting fails. Check **Gemini query details** in Explore or **Run details** in Lab to see which query was used. Rewriting adds latency and can lower the rank of relevant passages.

[Gemini answers](backend/answers.py) require separate consent. **Send to Google and answer** reuses the retrieval query without another rewrite and sends the original question and selected evidence, including any private passages, to Google. The PDF stays local.

</details>

## Local tests

<details>
<summary>Run Python, browser and live integration tests</summary>

Run tests from a separate checkout with an empty `work/` directory. Follow the full model download instructions under Optional features for MiniLM. Sync all desired groups together. The browser suite uses installed Chrome, temporary private libraries and the built-in indexes. Use `BROWSER_CHANNEL=chromium` if you installed Playwright’s full Chromium instead.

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

Continue only after the test endpoint is ready. Use the dense build under Optional features and [research collection instructions](docs/operations/research-collections.md) to build `demo-dense`, `papers-dense` and `scifact-dense` under `work/` on that endpoint. Reuse the lexical demo from the previous step and keep the API stopped. The following checks run in a subshell so an endpoint or bundle mismatch stops the run and the test flags stay local.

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

</details>

## Limits and privacy

- **Local access.** Nous is a single-user app without authentication. Keep the server on `127.0.0.1`. Private PDFs and their indexes live under `work/library/`, with vectors in a separate Qdrant volume. Back up both together and keep `work/` and `raw/` private.
- **PDF imports.** Use PDFs with selectable text, up to 32 MiB and 100 pages each. Docling requires at least 3 GiB of available memory to start. OCR is disabled. Check tables and reading order against the original before relying on a passage.
- **Network access.** Local search works offline once the required files are cached. Importing an arXiv link fetches the paper from arXiv. Optional Gemini rewriting sends Google your question. Choosing **Send to Google and answer** also shares selected passages, which may contain private text. The PDF stays local.
- **Sharing results.** Under **Run details**, choose **Save run JSON (redacted)** to share settings, timings and counts without the question or passage text. **Include private text…** lets you export the full run, including the question, retrieval query and retrieved passages.

## Developer documentation

With the demo running, open the [interactive API docs](http://127.0.0.1:8000/docs) or run the same [sample query](tests/fixtures/search/walkthrough.json) from a second terminal in the repository root.

```sh
curl -fsS http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  --data-binary @tests/fixtures/search/walkthrough.json
```

Compare `results` with `context.supplied_ids` to see which ranked passages reached the evidence set. For this request, all five fit and `context.used_tokens` is **372**.

| Task | Where to start |
|---|---|
| Trace a request from the browser to the index | [Developer guide](docs/development/guide.md#follow-a-paper-through-the-app) · [API schemas](backend/api/schemas.py) · [Search service](backend/search_service.py) |
| Verify a ranking or UI change | [Local tests](#local-tests) · [Retrieval tests](tests/test_retrieval.py) · [Browser walkthrough](frontend/tests/search.spec.ts) · [CI checks](.github/workflows/checks.yml) |
| Build the optional research indexes | [Approved papers and SciFact setup](docs/operations/research-collections.md) · [Archived evaluation](eval/scifact-local/test) |
| Back up or migrate an index | [Local data layout](docs/development/guide.md#local-data) · [Migration, verification and rollback](docs/operations/migration-and-recovery.md) |

Before redistributing research data, check the [paper manifest](corpus/manifest.json) for reuse permissions and the [SciFact notices](https://github.com/allenai/scifact/blob/master/LICENSE.md). The SciFact dataset (Wadden et al., 2020) was distributed through BEIR (Thakur et al., 2021).
