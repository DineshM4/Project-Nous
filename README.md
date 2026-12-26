# Project Nous

**Why did a search miss the evidence?** Nous is a local search app for scientific papers. Import a PDF, ask a question and follow a result back to the page. In Retrieval Lab you can see which passages each retriever found, how their ranks changed and which ones fit the evidence budget.

| [Explore a collection](docs/explore.png) | [Compare two searches in Retrieval Lab](docs/compare.png) |
|---|---|
| ![Explore shows Approved papers, All papers and three example queries](docs/explore.png) | ![Lab compares two of five passages selected at 160 tokens with all five selected at 1,024 tokens](docs/compare.png) |

The [walkthrough](#try-it) uses the included synthetic PDFs. The Explore screenshot shows the optional Approved papers collection. Local search needs no API key.

## How it works

1. **Library** accepts text PDFs and arXiv links. [Docling extraction](ingestion/docling_parser.py) preserves page locations. The [chunker](backend/chunking.py) creates searchable passages and larger parent sections. You can compare fixed, sliding, structure-aware and semantic boundaries.
2. **Indexing** verifies an [SQLite snapshot](backend/snapshot.py) with FTS5 postings and, for dense search, normalized vectors. MiniLM is the default CPU encoder. BGE-base supports shared short passages or its own longer boundaries.
3. **Explore** uses [reciprocal rank fusion](backend/retrieval.py) to combine BM25 and cosine similarity rankings when local vectors are available. Otherwise it uses BM25 alone. The [evidence packer](backend/context.py) starts with the top five matches, merges overlapping passages and adds surrounding text within a 1,024-token budget.
4. **Retrieval Lab** compares two runs on the same build. The [React interface](frontend/src/SearchLab.tsx) calls [FastAPI](backend/search.py). The API and [CLI](backend/cli.py) share one Python search implementation. You can inspect reranking, export a trace and open the original PDF.

## Run locally

Use **Python 3.13 with SQLite FTS5, uv 0.13.10 and Node 24 with npm**. Tested on Apple silicon macOS. Run from the repository root. The first install needs network access for packages and model files unless cached. No Docker, research data or API key is required.

```sh
uv sync --locked --python 3.13.5 --group ingestion --group local-model
.venv/bin/python -c "import sqlite3; sqlite3.connect(':memory:').execute('CREATE VIRTUAL TABLE smoke USING fts5(text)')"
npm --prefix frontend ci
npm --prefix frontend run build
```

Download and verify the pinned MiniLM and Docling files once. To include Balanced and optional reranking, add `bge-base rerank` after `minilm` on the first line. Use the same Hugging Face cache when running the app.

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

Build the included three-PDF example and start one local server. On subsequent starts, repeat only the export and server command.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python -m backend.cli build fixture --out work/demo-lex
.venv/bin/python -m backend.cli add-dense --from-bundle work/demo-lex --out work/demo-dense
.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open [Nous](http://127.0.0.1:8000/). The [API explorer](http://127.0.0.1:8000/docs) and `.venv/bin/python -m backend.cli --help` list the available operations. Stop the server before using the Library CLI.

## Try it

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

After setup, sync all desired groups together. The browser suite uses installed Chrome, temporary private libraries and the built-in indexes. Use `BROWSER_CHANNEL=chromium` if you installed Playwright’s full Chromium instead.

```sh
uv sync --locked --python 3.13.5 --group ingestion --group local-model --group test
.venv/bin/python -m pytest -q -rs
npm --prefix frontend test
```

Set `NOUS_PRIVATE_TEST=1` for the real PDF round trip with both encoders and `NOUS_RERANK_TEST=1` for the cached cross-encoder. Some optional tests require approved-paper or SciFact indexes, a local Qdrant service or the provider SDK. The provider tests use mocks.

## Limits and privacy

- One local user, one server, no authentication. Keep `work/`, `raw/` and full exports private. Back up originals before removing documents. A missing model requires restoring the cache and restarting before retrying a build.
- Import supports selectable text up to 32 MiB and 100 pages. OCR is disabled. Allow at least 3 GiB free memory for Docling. Check reading order and tables against the PDF.
- For a redacted export, open **Run details** and choose **Save run JSON (redacted)**. **Include private text…** exposes a separate full export containing the original question, retrieval query and retrieved text.
- [Qdrant](compose.yaml) is optional with `--group qdrant`. [Gemini answers](backend/answers.py) require separate consent. **Send to Google and answer** reuses the retrieval query without another rewrite and sends the original question and selected evidence, including any private passages, to Google. The PDF stays local.
- The [paper manifest](corpus/manifest.json) records sources and reuse permissions. SciFact (Wadden et al., 2020) was distributed through BEIR (Thakur et al., 2021). Review the [dataset notices](https://github.com/allenai/scifact/blob/master/LICENSE.md) before redistributing data.
