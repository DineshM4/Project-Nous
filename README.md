# Nous · Search scientific papers and verify answers

**Why did a search miss the evidence?** Nous helps researchers search scientific PDFs locally, ask questions and check answers against highlighted passages on the original pages. Retrieval Lab shows which passages each method found, how their ranks changed and which ones fit the model’s token budget.

[![Explore shows Gemini’s answer beside the highlighted passage on page 4 of the RETRO paper](docs/explore.png)](docs/explore.png)

**Explore** · Why does RETRO precompute its nearest neighbors? Looking them up during training would slow it down. Select Gemini’s citation to check the explanation on page 4 without leaving the answer.

| Library | Retrieval Lab |
|:---|:---|
| [![Library lists all eight research papers and offers an Explore collection button](docs/library.png)](docs/library.png) | [![Retrieval Lab compares five selected passages at 1,024 tokens with one at 384 tokens](docs/compare.png)](docs/compare.png) |
| Choose **Explore collection** to search all eight papers across 203 pages, including appendices. | The same five matches kept their ranks. Lowering the budget from 1,024 to 384 tokens left room for only the first passage. |

*Explore and Retrieval Lab show excerpts from Borgeaud et al., [Improving language models by retrieving from trillions of tokens](https://arxiv.org/abs/2112.04426v3) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Nous added the highlight in Explore.*

[Run locally](#run-locally) · [Try it](#try-it) · [Engineering trade-offs](#engineering-trade-offs) · [Limits and privacy](#limits-and-privacy)

## How it works

**React, TypeScript and Vite** power the interface. **FastAPI** serves the built app and exposes the same Python retrieval engine as the [CLI](backend/cli.py).

1. **Build the index.** Import saves the PDF and its catalog entry. **Build index** uses [Docling](ingestion/docling_parser.py) to extract text and page locations, then [splits the text into passages](backend/chunking.py). The eight research papers use [PyMuPDF](ingestion/normalize.py) during setup. Both paths store passages and page references in SQLite. For semantic search, MiniLM encodes each passage on the CPU and [Qdrant](backend/qdrant_index.py) stores its vector.
2. **Rank the matches.** [FastAPI](backend/api/search.py) queries the selected collection. SQLite FTS5 ranks keyword matches with BM25. Qdrant ranks semantic matches by cosine similarity. [Hybrid search](backend/retrieval.py) combines the two rankings using reciprocal rank fusion.
3. **Select evidence.** Explore returns up to five matches. The [evidence packer](backend/context.py) selects what fits within 1,024 tokens. When configured, [Gemini](backend/answers.py) receives the question and selected passages. Nous checks that citations point to supplied passages. Without Gemini, Explore quotes a local match.
4. **Verify the source.** The [split reader](frontend/src/PdfReader.tsx) opens the cited page. [PyMuPDF](backend/api/passages.py) locates the text in the recorded page regions and adds a highlight in memory. The original PDF stays unchanged.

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

Open [Nous](http://127.0.0.1:8000/). To restart, run the last two lines from the repository root. `HF_HUB_OFFLINE=1` uses cached files and `TOKENIZERS_PARALLELISM=false` disables parallel tokenization. For [automatic Gemini answers](#optional-features), install the provider dependencies and configure a key. Otherwise Explore returns local quotes.

<details>
<summary>Enable automatic Gemini answers for the demo</summary>

Stop the demo server with Ctrl+C. From the repository root, install the provider alongside the demo dependencies. Enter the key at the hidden prompt so it stays out of your shell history.

```sh
uv sync --locked --python 3.13.5 --group curated --group intake --group chunking --group provider
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python -c 'import getpass, os, uvicorn
os.environ["GEMINI_API_KEY"] = getpass.getpass("Gemini API key: ")
uvicorn.run("backend.app:app", host="127.0.0.1", port=8000)'
```

**When Gemini is on, Explore sends your question and selected passages to Google automatically.** This includes passages from private collections. The PDF stays local. For a persistent key or a hybrid installation, see [Optional features](#optional-features).

</details>

## Try it

Each tab has a **guide** in the upper right. Open it for a walkthrough, then press Escape to return to your work. The **Lab guide** walks you through comparing two searches. Open **Lab glossary** beside it for one-sentence explanations of the search methods and results. Expand **Search settings** to see how each control affects the search, including what query rewriting sends to Gemini and how to enable the MMR options. **Advanced terms** covers RRF, cross-encoder reranking and MMR.

### Check a citation in Explore

**With the demo**, choose **How long are the passages Alpha retrieves?** Open page 1 to check the answer of 100 words. This works without a Gemini key.

To reproduce the screenshots, [build the full research collection](docs/operations/research-collections.md#full-research-papers) with MiniLM and [enable Gemini](#optional-features) for the generated answer. When installed, **AI research papers** opens by default in Explore and Lab. Both search the same index of 1,500 passages across eight PDFs. The keyword-only build has 1,331 passages because it skips the extra splits needed by MiniLM.

1. In **Explore**, keep **All papers** selected and choose **Why does RETRO precompute its nearest neighbors?**
2. Select the citation to open page 4. The answer and PDF share the screen equally on desktop and stack on narrow screens. Close the reader with **×** or Escape.
3. Choose **Inspect in Lab** to examine the completed search without rerunning it. Open **Search diagnostics** to compare the keyword and semantic rankings.

**All papers** covers the selected collection. Choosing a title narrows the search to one paper. If the evidence is insufficient, **Search all papers** retries the same question across that collection. The optional **Science abstracts** collection shows SciFact titles and abstracts without PDF links.

### Reproduce the budget comparison

Choose **Keyword search (BM25)** for names and exact terms, **Semantic search (Cosine)** for similar ideas in different words, or **Hybrid search (RRF)** to combine both rankings. For a hybrid result, open **Match details** to see where the passage ranked in each search.

The Lab screenshot uses a keyword search with “before training” added to the question. You can repeat it without a Gemini key on the full MiniLM index.

1. In **Lab**, select **AI research papers**, **All papers** and **Keyword search (BM25)**. Under **Settings**, set **Top k** to 5, **Evidence expansion** to **Matches only** and **Token budget** to **1,024**. Leave rewriting and reranking off.
2. Run **Why does RETRO precompute its nearest neighbors before training?** All five matches fit in **955 tokens**.
3. Lower the budget to **384** and choose **Run again**. The passage on page 4 uses **239 tokens**. Open **Match details** on the next match to see why it exceeded the remaining budget. Compare the two budget bars, then open **Evidence for AI** to read the passage that fit.

To check coverage beyond the main text, select the RETRO paper and search for `Sharing embeddings`. The result opens the appendix on page 30.

## Engineering trade-offs

**Why index every page?** A fixed set of excerpts made early retrieval experiments repeatable, but a question about an omitted section could never succeed. The [full-text builder](backend/indexing.py) checks every page of the eight pinned PDFs. The old excerpt indexes are [archived](docs/operations/research-collections.md#previous-excerpt-indexes). Existing installations can rebuild from cached PDFs.

**When should a PDF stay unmarked?** The same phrase can appear twice on a page, and text extraction can change spacing or ligatures. Nous normalizes the text and looks for a unique match in the recorded region. If it cannot locate the passage reliably, the reader opens the page without guessing where to highlight.

**Why keep two search indexes?** SQLite retains the passages and page links even when Qdrant is unavailable. Explore can still offer BM25. Explicit hybrid and dense requests fail until the vector index passes verification, so a comparison cannot silently switch algorithms.

**Why default to MiniLM?** In an evaluation on curated excerpts from eight papers, hybrid search with MiniLM found all the evidence needed for 14 of 20 held-out questions with known answers. BGE-base with the same passage boundaries covered 15, but median CPU latency rose from **10.1 to 24.2 ms** on an Apple M4. Both runs used five matches and a 1,024-token budget with no expansion. Nous defaults to MiniLM to keep local searches responsive.

**Does hybrid ranking help?** Across 300 queries in the [archived SciFact experiment](eval/scifact-local/test), hybrid search had the highest recall and ranking quality. That experiment truncated long title–abstract pairs to one vector per record. Current builds split long records, so these figures apply to the archived run.

| Retrieval | Recall@10 | nDCG@10 |
|---|---:|---:|
| BM25 | 0.7956 | 0.6683 |
| MiniLM | 0.7833 | 0.6451 |
| Hybrid | **0.8393** | **0.6957** |

## Optional features

<details>
<summary>Manage an existing hybrid setup with the Nous CLI</summary>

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

</details>

<details>
<summary>Import your own PDFs and enable hybrid search</summary>

Stop the server and run these commands from the repository root after the demo. Library imports use Docling. Hybrid search also requires Docker with Compose. For lexical imports only, omit `--group qdrant`. After the model download, skip Docker and the dense build. Restart with the last two lines of the [local demo](#run-locally) and choose **Lexical only** when creating an index.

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

Open [Nous](http://127.0.0.1:8000/) when the server is ready. For subsequent starts, run `./nous start` from the repository root or follow **Manage an existing hybrid setup** under [Optional features](#optional-features) to use `nous` from any directory. You only need to build the demo indexes once.

Dense and hybrid default to `qdrant-exact` (cosine). Use `--dense-backend qdrant` for approximate search. For example, run `.venv/bin/python -m backend.cli search --bundle work/demo-dense --mode hybrid --top-k 5 --query 'training inference plain text passages'`.

### Search a PDF in Library and Explore

1. In **Library**, choose **New collection**, name it *Reading list* and select **Create collection**. Built-in collections are read-only.
2. Choose **Import paper**, select [synthetic.pdf](tests/fixtures/corpus/synthetic.pdf) and click **Import PDF**. The same dialog accepts an arXiv link.
3. Use **Inspect structure** to check the extracted text. Under **Index settings**, choose **Lexical only** if you skipped Qdrant. Select **Build index**. When the index is ready, select **Explore collection**. After adding or removing a paper, build the index again. **All papers** searches the selected collection.
4. Search for `When does the fixture retrieve a passage?` and open the private PDF at page 1. Choose **Inspect in Lab** to examine the same search without rerunning it.

Example queries use the current paper filter. Private collections accept your own queries.

</details>

<details>
<summary>Compare relevance and diversity with maximal marginal relevance (MMR)</summary>

Use the hybrid setup above and include `rerank` in the model download. MMR balances relevance against similarity to passages already selected.

In **Lab**, choose **Hybrid search (RRF)** and open **Settings**. Only this mode shows **MMR pool** and **MMR relevance**. Set **Reranking** to **MiniLM cross-encoder**, **Top k** to 5 and **Relevance vs. diversity (MMR)** to 0.5. These settings enable **MMR pool**. Enter a valid pool size to enable **MMR relevance**. Run a query twice, changing only **MMR pool**.

- **Blank** keeps the first five cross-encoder matches. MMR orders them for context packing.
- **10** lets MMR select and order five passages from the first ten cross-encoder matches. Only those five enter packing. Open **Search diagnostics** to compare the original cross-encoder ranks and scores with the final selection.

The pool must exceed Top k and can be at most 20. If fewer passages are available, MMR uses all available candidates. With a pool set, **MMR relevance** defaults to **Query cosine similarity**. Choose **Cross-encoder score** to use the MiniLM logits, scaled from 0 to 1 within the pool. Equal scores tie on relevance. Both modes penalize the highest cosine similarity to an already selected passage. Higher values favor relevance and lower values favor variety. Leave the field blank to disable MMR. The token budget still limits what fits.

For the same comparison in the CLI, add `--rerank --mmr-lambda 0.5` to the hybrid CLI example in the setup section, then repeat with `--mmr-pool 10`. Add `--mmr-relevance cross_encoder` for the third run. The equivalent search API fields are `mmr_pool` and `mmr_relevance` (`cosine` or `cross_encoder`).

</details>

<details>
<summary>Enable Gemini query rewriting or answers</summary>

Add `--group provider` to the full sync command above. Set `GEMINI_API_KEY` in the server environment. The `nous` and `./start` launchers also read that setting from the repository’s ignored `.env` file. Shell values take precedence, including an empty value to disable Gemini. Direct Uvicorn launches use the shell environment unless you specify `--env-file .env`.

**Explore requests an answer automatically** when the key and SDK are present. It sends your question and the selected text, including private passages, to Google. The PDF stays local. The server checks that every cited passage was supplied to Gemini. Verify the claim against the linked text. If a quota, timeout or invalid response prevents an answer, Explore explains what happened and shows a local match when available.

**Query rewriting is available only in Lab.** Open **Settings** and select **Query rewriting** to enable it. Switching views or collections clears consent. Explore retrieves passages locally with fixed settings and uses the original question. **Inspect in Lab** opens the completed search without rerunning it.

On submission, rewriting sends only your question to Gemini. Keep sensitive information off the free tier. Nous waits up to three seconds for one attempt and searches with the original question if rewriting fails. Check **Search diagnostics** in Lab to see which query was used. Rewriting adds latency and can lower the rank of relevant passages.

In Lab, [Gemini answers](backend/answers.py) are optional. **Send to Google and answer** reuses the retrieval query without another rewrite and sends the original question and selected evidence, including any private passages, to Google. The PDF stays local.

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

Continue only after the test endpoint is ready. Use the dense build under Optional features and [research collection instructions](docs/operations/research-collections.md) to build `demo-dense`, `papers-full-dense` and `scifact-dense` under `work/` on that endpoint. Reuse the lexical demo from the previous step and keep the API stopped. The following checks run in a subshell so an endpoint or bundle mismatch stops the run and the test flags stay local.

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

</details>

## Limits and privacy

- **Citation accuracy.** A valid citation confirms that Gemini received the passage. Check the highlighted wording to see whether it supports the claim.
- **Local access.** Nous is a single-user app without authentication. Keep the server on `127.0.0.1`. Private PDFs and their indexes live under `work/library/`, with vectors in a separate Qdrant volume. Back up both together and keep `work/` and `raw/` private.
- **PDF imports.** Use PDFs with selectable text, up to 32 MiB and 100 pages each. Docling requires at least 3 GiB of available memory to start. OCR is disabled. Check tables and reading order against the original before relying on a passage.
- **Network access.** Importing an arXiv link fetches the paper from arXiv. When the Gemini notice appears below the search box, Explore automatically sends Google your question and selected passages, including private text. For offline searches, use Lab with rewriting off and skip **Send to Google and answer**. The PDF stays local.
- **Sharing results.** Under **Search diagnostics**, choose **Save run JSON (redacted)** to share settings, timings and counts without the question or passage text. **Include private text…** lets you export the full run, including the question, retrieval query, retrieved passages, internal IDs and hashes.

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
| Update the tab guides and navigation | [Guide content](frontend/src/Guide.tsx) · [Header](frontend/src/main.tsx) · [Layout](frontend/src/style.css) |
| Trace a request from the browser to the index | [Developer guide](docs/development/guide.md#follow-a-paper-through-the-app) · [API schemas](backend/api/schemas.py) · [Search service](backend/search_service.py) |
| Follow a citation into the split reader | [Explore answers](frontend/src/search/ExploreResult.tsx) · [PDF links](frontend/src/search/Source.tsx) · [Highlight endpoint](backend/api/passages.py) |
| Verify a ranking or UI change | [Local tests](#local-tests) · [Retrieval tests](tests/test_retrieval.py) · [Browser walkthrough](frontend/tests/search.spec.ts) · [CI checks](.github/workflows/checks.yml) |
| Build the optional research indexes | [Full PDFs and SciFact setup](docs/operations/research-collections.md) · [Archived evaluation](eval/scifact-local/test) |
| Back up or migrate an index | [Local data layout](docs/development/guide.md#local-data) · [Migration, verification and rollback](docs/operations/migration-and-recovery.md) |

Before redistributing research data, check the [paper manifest](corpus/manifest.json) for reuse permissions and the [SciFact notices](https://github.com/allenai/scifact/blob/master/LICENSE.md). The SciFact dataset (Wadden et al., 2020) was distributed through BEIR (Thakur et al., 2021).
