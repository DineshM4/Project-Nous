# Nous · Search and inspect scientific papers

Nous helps researchers search scientific PDFs locally, verify matches on the original page, and see which passages fit within an AI model’s token budget.

[![Retrieval Lab compares five selected passages at 1,024 tokens with two at 160 tokens](docs/compare.png)](docs/compare.png)

**Same query, same five results, different evidence.** Lowering the budget from 1,024 to 160 tokens leaves room for two passages. Retrieval Lab shows where the other three were dropped.

[Run locally](#run-locally) · [Reproduce this comparison](#try-it) · [Explore screenshot](docs/explore.png) · [Library screenshot](docs/library.png)

## How it works

**React, TypeScript and Vite** power the interface. **FastAPI** serves the built app and exposes the same Python search engine as the [CLI](backend/cli.py). **SQLite FTS5** handles keyword search and **Qdrant** adds optional vector search.

1. **Import and index.** [Docling](ingestion/docling_parser.py) extracts text and page locations from imported PDFs. The [chunker](backend/chunking.py) splits text into passages. SQLite stores the text, section relationships and page references. For semantic search, MiniLM encodes passages on the CPU and each index build gets a separate Qdrant collection.
2. **Rank passages.** The [React client](frontend/src/search/SearchLab.tsx) sends a question to [FastAPI](backend/api/search.py). [Hybrid search](backend/retrieval.py) combines BM25 keyword ranks and cosine similarity ranks using reciprocal rank fusion. This lets both lists contribute without comparing their raw scores.
3. **Select evidence.** The [evidence packer](backend/context.py) merges overlapping text and checks what fits the token budget. Retrieval Lab shows the ranks, selection decisions and source links for two runs on the same index, so you can tell whether a passage ranked too low or ran out of space.

## Run locally

The three included PDFs are enough to reproduce the screenshot. **No API key, Docker service or environment file is required.** The demo downloads the MiniLM tokenizer to count tokens. It skips the model weights.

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

Open [Nous](http://127.0.0.1:8000/) or the [API docs](http://127.0.0.1:8000/docs). To restart, run the last two lines from the repository root. They keep Hugging Face offline after setup and disable tokenizer parallelism. Keep the server on localhost because it has no authentication.

## Try it

In **Lab**, select **Synthetic papers**, **All papers** and **Lexical · BM25**. Under **Settings**, set **Top k** to 5 and **Evidence expansion** to **Matches only**.

1. Set **Token budget** to **1,024** and select the example `training inference plain text passages`. All five matches fit in **372 tokens**. Open the third match on page 1 to check the passage length reported by Alpha.
2. Change only the budget to **160** and choose **Run again**. Two matches fit in **152 tokens**.
3. Expand **Previous run** and check **Source details** on the third match. Its rank stayed the same, but the passage exceeded the remaining budget.

## Engineering trade-offs

**Why keep two search indexes?** SQLite retains the passages and page links even when Qdrant is unavailable. Explore can still offer BM25. Explicit hybrid and dense requests fail until the vector index passes verification, so a comparison cannot silently switch algorithms.

**Why default to MiniLM?** In an eight-paper study, hybrid search with MiniLM supplied all required evidence for 14 of 20 held-out answerable questions. BGE-base with the same passage boundaries covered 15, but median CPU latency rose from **10.1 to 24.2 ms** on an Apple M4. Both runs used five matches and a 1,024-token budget with no expansion. The extra question came at more than twice the latency.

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

Once the endpoint is ready, reuse the demo index. Build and verify the dense index once. On subsequent starts, bring up the same service and repeat the export and server commands.

```sh
.venv/bin/python -m backend.cli add-dense --from-bundle work/demo-lex --out work/demo-dense
.venv/bin/python -m backend.cli verify --bundle work/demo-dense
.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Dense and hybrid default to `qdrant-exact` (cosine). Use `--dense-backend qdrant` for approximate search. For example, run `.venv/bin/python -m backend.cli search --bundle work/demo-dense --mode hybrid --top-k 5 --query 'training inference plain text passages'`.

### Search a PDF in Library and Explore

1. In **Library**, choose **New collection**, name it *Reading list* and select **Create collection**. Built-in collections are read-only.
2. Choose **Import paper**, select [synthetic.pdf](tests/fixtures/corpus/synthetic.pdf) and click **Import PDF**. The same dialog accepts an arXiv link. [See the collection before indexing](docs/library.png).
3. Use **Inspect structure** to check the extracted text. Keep the default **Index settings** and choose **Build index**. When the index is ready, select **Explore collection**.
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

- One local user, one server, no authentication. Keep `work/`, `raw/` and full exports private. Back up originals before removing documents. A missing model requires restoring the cache and restarting before retrying a build.
- Import supports selectable text up to 32 MiB and 100 pages. OCR is disabled. Allow at least 3 GiB free memory for Docling. Check reading order and tables against the PDF.
- For a redacted export, open **Run details** and choose **Save run JSON (redacted)**. **Include private text…** exposes a separate full export containing the original question, retrieval query and retrieved text.
- The [paper manifest](corpus/manifest.json) records sources and reuse permissions. SciFact (Wadden et al., 2020) was distributed through BEIR (Thakur et al., 2021). Review the [dataset notices](https://github.com/allenai/scifact/blob/master/LICENSE.md) before redistributing data.

## Developer documentation

- [Developer guide](docs/development/guide.md) maps the code, data directories and tests.
- [Research collections](docs/operations/research-collections.md) explains how to build Approved Papers and SciFact.
- [Migration and recovery](docs/operations/migration-and-recovery.md) covers backups, v3 dense indexes and rollback.
