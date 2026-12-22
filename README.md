# Project Nous

**Why did a search miss the evidence?** Nous is a local search app for scientific papers. Import a PDF, ask a question and follow a result back to the page. In Retrieval Lab you can see which passages each retriever found, how their ranks changed and which ones fit the evidence budget.

| [Explore a PDF](docs/explore.png) | [Compare two searches in Retrieval Lab](docs/compare.png) |
|---|---|
| ![Explore shows a passage from a synthetic paper and a link to page 1](docs/explore.png) | ![Lab shows five ranked matches, two selected and 152 of 160 tokens used](docs/compare.png) |

Both screenshots use synthetic papers. No generation service is involved.

## How it works

1. **Library** accepts text PDFs and arXiv links. [Docling extraction](ingestion/docling_parser.py) preserves page locations. The [chunker](backend/chunking.py) creates searchable passages and larger parent sections. You can compare fixed, sliding, structure-aware and semantic boundaries.
2. **Indexing** verifies an [SQLite snapshot](backend/snapshot.py) with FTS5 postings and, for dense search, normalized vectors. MiniLM is the default CPU encoder. BGE-base supports shared short passages or its own longer boundaries.
3. **Explore** uses [BM25, cosine similarity or reciprocal rank fusion](backend/retrieval.py). Exact NumPy search needs no database server. The [evidence packer](backend/context.py) tries ranked passages first, merges overlapping source ranges and adds surrounding text when it fits.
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

- **Find a fact.** In Lab choose Synthetic papers, Hybrid RRF, all papers, Top k 5 and Matches only. Search `training inference plain text passages`. At 1,024 tokens all five fit. Rank 3 says Alpha retrieves passages of 100 words. Open page 1 to check it.
- **Isolate a packing failure.** Lower the budget to 160. The ranks stay the same, but only two passages fit. Rank 3 is omitted. Restore 1,024 and run again.
- **Isolate a ranking failure.** Lower Top k to 2. The Alpha passage still appears in both candidate lists under Run details. Fusion leaves it below the cutoff, so the packer never sees it.
- **Follow a private source.** In Library create a collection, import [synthetic.pdf](tests/fixtures/corpus/synthetic.pdf) and build the index. In Explore ask `When does the fixture retrieve a passage?` Open the PDF link, then choose **Inspect in Lab**.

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
- [Qdrant](compose.yaml) is optional with `--group qdrant`. [Gemini answers](backend/answers.py) require `--group provider` and `GEMINI_API_KEY` on the server. Opting in sends the question and selected evidence to Google. Local search works without generation.
- The [paper manifest](corpus/manifest.json) records sources and reuse permissions. SciFact (Wadden et al., 2020) was distributed through BEIR (Thakur et al., 2021). Review the [dataset notices](https://github.com/allenai/scifact/blob/master/LICENSE.md) before redistributing data.
