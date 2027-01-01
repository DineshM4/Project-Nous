# Nous setup and evaluation

Start with the [three-PDF demo](../../README.md#run-locally). Run commands from the repository root. Stop the server before installing dependencies or building indexes.

[Import PDFs](#import-pdfs-and-enable-hybrid-search) · [Gemini](#enable-gemini) · [Screenshots](#reproduce-the-screenshots) · [MMR](#compare-relevance-and-diversity) · [CLI](#manage-an-existing-hybrid-setup) · [Tests](#local-tests) · [SciFact](#reproduce-the-scifact-benchmark) · [API](#inspect-a-search-response)

## Import PDFs and enable hybrid search

Stop the server and run these commands from the repository root after the demo. Library imports use Docling. Hybrid search also requires Docker with Compose. For lexical imports only, omit `--group qdrant`. After the model download, skip Docker and the dense build. Restart with the last two lines of the [local demo](../../README.md#run-locally) and choose **Lexical only** when creating an index.

```sh
unset HF_HUB_OFFLINE
uv sync --locked --python 3.13.5 --group ingestion --group local-model --group qdrant
```

### Cache the models

Download and verify the pinned MiniLM and Docling files once (about 390 MB combined, excluding packages and optional models). For the SciFact benchmark, add `rerank` after `minilm` on the first line. To also install the Balanced encoder, add `bge-base`. Use the same Hugging Face cache when running the app. For a custom cache, set `HF_HUB_CACHE` before downloading and serving so Docling can find the same files.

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

### Start Qdrant

Start Docker Desktop on macOS and wait for the engine. [Qdrant](../../compose.yaml) binds to loopback and persists data in a Compose volume. If port 6333 is occupied, set `export NOUS_QDRANT_PORT=16437 COMPOSE_PROJECT_NAME=nous-isolated` with an unused port in every shell. For existing v3 indexes, follow [migration and recovery](migration-and-recovery.md) first.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
docker compose up -d qdrant &&
  test "$(docker compose port qdrant 6333)" = "127.0.0.1:${NOUS_QDRANT_PORT:-6333}" &&
  curl --noproxy '*' --retry 15 --retry-all-errors --retry-delay 1 -fsS "http://127.0.0.1:${NOUS_QDRANT_PORT:-6333}/readyz"
```

### Add vector search to the demo

Once the endpoint is ready, reuse the demo index. Build and verify the dense index once.

```sh
.venv/bin/python -m backend.cli add-dense --from-bundle work/demo-lex --out work/demo-dense
.venv/bin/python -m backend.cli verify --bundle work/demo-dense
./nous start
```

Open [Nous](http://127.0.0.1:8000/) when the server is ready. For subsequent starts, run `./nous start` from the repository root or follow [Manage an existing hybrid setup](#manage-an-existing-hybrid-setup) to use `nous` from any directory. You only need to build the demo indexes once.

Dense and hybrid default to `qdrant-exact` (cosine). Use `--dense-backend qdrant` for approximate search. For example, run `.venv/bin/python -m backend.cli search --bundle work/demo-dense --mode hybrid --top-k 5 --query 'training inference plain text passages'`.

### Search a PDF in Library and Explore

1. In **Library**, choose **New collection**, name it *Reading list* and select **Create collection**. Built-in collections are read-only.
2. Choose **Import paper**, select [synthetic.pdf](../../tests/fixtures/corpus/synthetic.pdf) and click **Import PDF**. The same dialog accepts an arXiv link.
3. Use **Inspect structure** to check the extracted text. Under **Index settings**, choose **Lexical only** if you skipped Qdrant. Select **Build index**. When the index is ready, select **Explore collection**. After adding or removing a paper, build the index again. **All papers** searches the selected collection.
4. Search for `When does the fixture retrieve a passage?` and open the private PDF at page 1. Choose **Inspect in Lab** to examine the same search without rerunning it.

Example queries use the current paper filter. Private collections accept your own queries.

## Enable Gemini

### Demo

Stop the demo server with Ctrl+C. From the repository root, install the provider alongside the demo dependencies. Enter the key at the hidden prompt so it stays out of your shell history.

```sh
uv sync --locked --python 3.13.5 --group curated --group intake --group chunking --group provider
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python -c 'import getpass, os, uvicorn
os.environ["GEMINI_API_KEY"] = getpass.getpass("Gemini API key: ")
uvicorn.run("backend.app:app", host="127.0.0.1", port=8000)'
```

**When Gemini is on, Explore sends your question and selected passages to Google automatically.** This includes passages from private collections. The PDF stays local. For a persistent key or a hybrid installation, see the next section.

### Hybrid installation

Add `--group provider` to the [hybrid setup](#import-pdfs-and-enable-hybrid-search) sync command. Include all required groups each time you run `uv sync`. Set `GEMINI_API_KEY` in the server environment. The `nous` and `./start` launchers also read that setting from the repository’s ignored `.env` file. Shell values take precedence, including an empty value to disable Gemini. Direct Uvicorn launches use the shell environment unless you specify `--env-file .env`.

**Explore requests an answer automatically** when the key and SDK are present. It sends your question and the selected text, including private passages, to Google. The PDF stays local. The server checks that every cited passage was supplied to Gemini. Verify the claim against the linked text. If a quota, timeout or invalid response prevents an answer, Explore explains what happened and shows a local match when available.

**Query rewriting is available only in Lab.** Open **Settings** and select **Query rewriting** to enable it. Switching views or collections clears consent. Explore retrieves passages locally with fixed settings and uses the original question. **Inspect in Lab** opens the completed search without rerunning it.

On submission, rewriting sends only your question to Gemini. Keep sensitive information off the free tier. Nous waits up to three seconds for one attempt and searches with the original question if rewriting fails. Check **Search diagnostics** in Lab to see which query was used. Rewriting adds latency and can lower the rank of relevant passages.

In Lab, [Gemini answers](../../backend/answers.py) are optional. **Send to Google and answer** reuses the retrieval query without another rewrite and sends the original question and selected evidence, including any private passages, to Google. The PDF stays local.

## Reproduce the screenshots

To reproduce the screenshots, [build the full research collection](research-collections.md#full-research-papers) with MiniLM and [enable Gemini](#enable-gemini) for the generated answer. When installed, **AI research papers** opens by default in Explore and Lab. Both search the same index of 1,500 passages across eight PDFs. The keyword-only build has 1,331 passages because it skips the extra splits needed by MiniLM.

1. In **Explore**, keep **All papers** selected and choose **Why does RETRO precompute its nearest neighbors?**
2. Select the citation to open page 4. The answer and PDF share the screen equally on desktop and stack on narrow screens. Close the reader with **×** or Escape.
3. Choose **Inspect in Lab** to examine the completed search without rerunning it. Open **Search diagnostics** to compare the keyword and semantic rankings.

**All papers** covers the selected collection. Choosing a title narrows the search to one paper. If the evidence is insufficient, **Search all papers** retries the same question across that collection. The optional **Science abstracts** collection shows SciFact titles and abstracts without PDF links.

### Reproduce the budget comparison

Choose **Keyword search (BM25)** for names and exact terms, **Semantic search (Cosine)** for similar ideas in different words, or **Hybrid search (RRF)** to combine both rankings. For a hybrid result, open **Match details** to see where the passage ranked in each search.

The [Lab screenshot](../compare.png) uses a keyword search with “before training” added to the question. You can repeat it without a Gemini key on the full MiniLM index.

1. In **Lab**, select **AI research papers**, **All papers** and **Keyword search (BM25)**. Under **Settings**, set **Top k** to 5, **Evidence expansion** to **Matches only** and **Token budget** to **1,024**. Leave rewriting and reranking off.
2. Run **Why does RETRO precompute its nearest neighbors before training?** All five matches fit in **955 tokens**.
3. Lower the budget to **384** and choose **Run again**. The passage on page 4 uses **239 tokens**. Open **Match details** on the next match to see why it exceeded the remaining budget. Compare the two budget bars, then open **Evidence for AI** to read the passage that fit.

To check coverage beyond the main text, select the RETRO paper and search for `Sharing embeddings`. The result opens the appendix on page 30.

## Compare relevance and diversity

Use the [hybrid setup](#import-pdfs-and-enable-hybrid-search) and include `rerank` in the model download. Maximal marginal relevance (MMR) balances relevance against similarity to passages already selected.

In **Lab**, choose **Hybrid search (RRF)** and open **Settings**. Only this mode shows **MMR pool** and **MMR relevance**. Set **Reranking** to **MiniLM cross-encoder**, **Top k** to 5 and **Relevance vs. diversity (MMR)** to 0.5. These settings enable **MMR pool**. Enter a valid pool size to enable **MMR relevance**. Run a query twice, changing only **MMR pool**.

- **Blank** keeps the first five cross-encoder matches. MMR orders them for context packing.
- **10** lets MMR select and order five passages from the first ten cross-encoder matches. Only those five enter packing. Open **Search diagnostics** to compare the original cross-encoder ranks and scores with the final selection.

The pool must exceed Top k and can be at most 20. If fewer passages are available, MMR uses all available candidates. With a pool set, **MMR relevance** defaults to **Query cosine similarity**. Choose **Cross-encoder score** to use the MiniLM logits, scaled from 0 to 1 within the pool. Equal scores tie on relevance. Both modes penalize the highest cosine similarity to an already selected passage. Higher values favor relevance and lower values favor variety. Leave the field blank to disable MMR. The token budget still limits what fits.

For the same comparison in the CLI, add `--rerank --mmr-lambda 0.5` to the hybrid CLI example in the setup section, then repeat with `--mmr-pool 10`. Add `--mmr-relevance cross_encoder` for the third run. The equivalent search API fields are `mmr_pool` and `mmr_relevance` (`cosine` or `cross_encoder`).

## Manage an existing hybrid setup

Use these commands after completing [the hybrid setup](#import-pdfs-and-enable-hybrid-search). For the Docker-free demo, use the [demo restart instructions](../../README.md#run-locally).

**One-time setup.** Link the [launcher](../../nous) to a directory on your `PATH`. On a Mac with Homebrew in `/opt/homebrew`, run this from the repository root. Skip the link step if `nous --help` already works for this checkout.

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

## Local tests

Run tests from a separate checkout with an empty `work/` directory. The browser suite uses installed Chrome, temporary private libraries and the built-in indexes. Use `BROWSER_CHANNEL=chromium` if you installed Playwright’s full Chromium instead.

```sh
unset GEMINI_API_KEY GOOGLE_API_KEY GOOGLE_APPLICATION_CREDENTIALS HF_HUB_OFFLINE
unset NOUS_QDRANT_TEST NOUS_PRIVATE_TEST NOUS_RERANK_TEST
uv sync --locked --python 3.13.5 --group ingestion --group local-model --group test --group qdrant --group provider
npm --prefix frontend ci
```

[Cache the models](#cache-the-models), including `bge-base rerank` for the full live suite. Then run the offline checks.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python -m backend.cli build fixture --out work/demo-lex
.venv/bin/python -m pytest -q -rs
npm --prefix frontend test
```

### Start a disposable test instance

The provider tests use mocks. The private PDF test needs cached Docling and both encoders. Reranking needs the cached cross-encoder. The **live** suites require Docker with Compose, a disposable project, an explicit unused test port other than 6333, and separate v4 fixture, papers and SciFact bundles. Never use the production endpoint for tests. The private browser test writes temporary synthetic data.

```sh
export NOUS_QDRANT_PORT=16443 COMPOSE_PROJECT_NAME=nous-test
docker compose up -d qdrant &&
  test "$(docker compose port qdrant 6333)" = "127.0.0.1:$NOUS_QDRANT_PORT" &&
  curl --noproxy '*' --retry 15 --retry-all-errors --retry-delay 1 -fsS "http://127.0.0.1:$NOUS_QDRANT_PORT/readyz"
```

Continue only after the test endpoint is ready. Run the two `backend.cli` commands in [Add vector search to the demo](#add-vector-search-to-the-demo) without launching the server. Run `unset HF_HUB_OFFLINE` if downloads are needed. Use the [research collection instructions](research-collections.md) to build `papers-full-dense` and `scifact-dense` under `work/` on that endpoint. Reuse the lexical demo from the previous step and keep the API stopped. The following checks run in a subshell so an endpoint or bundle mismatch stops the run and the test flags stay local.

```sh
(
  set -eu
  test "$COMPOSE_PROJECT_NAME" = nous-test
  test "$(docker compose port qdrant 6333)" = "127.0.0.1:$NOUS_QDRANT_PORT"
  for bundle in demo-dense papers-full-dense scifact-dense; do
    .venv/bin/python -m backend.cli verify --bundle "work/$bundle"
  done
  export NOUS_QDRANT_TEST=1 NOUS_PRIVATE_TEST=1 NOUS_RERANK_TEST=1
  .venv/bin/python -m pytest -q -rs
  npm --prefix frontend test -- --workers=1
)
```

## Reproduce the SciFact benchmark

Use a separate checkout of [the measured revision](https://github.com/DineshM4/Project-Nous/tree/d89bf36e243866c67dfca9c6428dac9d32d09a1c) and the [README prerequisites](../../README.md#run-locally). Keep this guide open while working in the separate checkout. The API and frontend can stay off.

1. Run `unset HF_HUB_OFFLINE`, then `uv sync --locked --python 3.13.5 --group ingestion --group local-model --group qdrant`. [Cache MiniLM and the reranker](#cache-the-models) with `minilm rerank` on the first line.
2. [Start a disposable test instance](#start-a-disposable-test-instance). Run just the Docker block with an unused port and project name. Keep its environment variables in this shell.
3. [Build SciFact](research-collections.md#scifact) from the pinned ZIP, then run the [dense build](research-collections.md#dense-and-hybrid-search) for SciFact only. Keep the archive at `work/phase-b/scifact.zip`.
4. Run this scorer from the repository root. It uses all 300 test queries, 339 positive judgments and the same 10,473 passages in each run. It keeps the first occurrence of each paper, even if fewer than 10 papers appear in the top 20 passages.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python - <<'PY'
import os
from pathlib import Path
from statistics import mean
from backend import indexing, qdrant_index, retrieval
from ingestion import scifact

if int(os.environ["NOUS_QDRANT_PORT"]) == 6333:
    raise SystemExit("Use the disposable test port.")
files = scifact.read_inputs(Path("work/phase-b/scifact.zip"))
papers, _ = scifact.corpus_records(files["corpus.jsonl"])
queries, labels, _ = scifact.judgments(files, papers)
gold = labels["test"]
assert len(gold) == 300 and sum(map(len, gold.values())) == 339

hybrid = dict(mode="hybrid", component_depth=20, rrf_constant=60)
methods = {
    "BM25": dict(mode="lexical"),
    "MiniLM": dict(mode="dense"),
    "Hybrid": hybrid,
    "Hybrid + cross-encoder": dict(hybrid, rerank=True),
}
with indexing.open_index("work/scifact-dense") as index:
    assert index.manifest["passage_count"] == 10473
    qdrant_index.verify(index, full=True)
    for name, options in methods.items():
        scores = []
        for qid, relevant in gold.items():
            result = retrieval.search(index, queries[qid], top_k=20, **options)
            ranked = list(dict.fromkeys(hit["document_id"] for hit in result["results"]))[:10]
            scores.append(len(relevant.intersection(ranked)) / len(relevant))
        print(f"{name}: {mean(scores):.2%}")
PY
```

Compare the four values with the [benchmark table](../../README.md#scifact-benchmark). The warning about repeated train queries concerns training data. This comparison uses only the test split. Stop the disposable instance from the same shell with `docker compose -p "$COMPOSE_PROJECT_NAME" stop qdrant`.

<details>
<summary>Archived SciFact results for whole records</summary>

The [earlier experiment](../../eval/scifact-local/test) used one vector per title and abstract, truncating long inputs. The passage index splits long records, so each experiment has its own BM25 baseline.

| Retrieval | Recall@10 | nDCG@10 |
|---|---:|---:|
| BM25 | 0.7956 | 0.6683 |
| MiniLM | 0.7833 | 0.6451 |
| Hybrid | **0.8393** | **0.6957** |

</details>

## Inspect a search response

With the demo running, open the [interactive API docs](http://127.0.0.1:8000/docs) or run the same [sample query](../../tests/fixtures/search/walkthrough.json) from a second terminal in the repository root.

```sh
curl -fsS http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  --data-binary @tests/fixtures/search/walkthrough.json
```

Compare `results` with `context.supplied_ids` to see which ranked passages reached the evidence set. For this request, all five fit and `context.used_tokens` is **372**.

| Task | Where to start |
|---|---|
| Update the tab guides and navigation | [Guide content](../../frontend/src/Guide.tsx) · [Header](../../frontend/src/main.tsx) · [Layout](../../frontend/src/style.css) |
| Trace a request from the browser to the index | [Developer guide](../development/guide.md#follow-a-paper-through-the-app) · [API schemas](../../backend/api/schemas.py) · [Search service](../../backend/search_service.py) |
| Follow a citation into the split reader | [Explore answers](../../frontend/src/search/ExploreResult.tsx) · [PDF links](../../frontend/src/search/Source.tsx) · [Highlight endpoint](../../backend/api/passages.py) |
| Verify a ranking or UI change | [Local tests](#local-tests) · [Retrieval tests](../../tests/test_retrieval.py) · [Browser walkthrough](../../frontend/tests/search.spec.ts) · [CI checks](../../.github/workflows/checks.yml) |
| Build the optional research indexes | [Full PDFs and SciFact setup](research-collections.md) · [Archived evaluation](../../eval/scifact-local/test) |
| Back up or migrate an index | [Local data layout](../development/guide.md#local-data) · [Migration, verification and rollback](migration-and-recovery.md) |
