# Nous · Search scientific papers and verify answers

**Why did a search miss the evidence?** Nous helps researchers search scientific PDFs locally, ask questions and check answers against highlighted passages on the original pages. Retrieval Lab shows which passages each method found, how their ranks changed and which ones fit the model’s token budget.

[![Explore shows Gemini’s answer beside the highlighted passage on page 4 of the RETRO paper](docs/explore.png)](docs/explore.png)

**Explore** · Why does RETRO precompute its nearest neighbors? Looking them up during training would slow it down. Select Gemini’s citation to check the explanation on page 4 without leaving the answer.

| Library | Retrieval Lab |
|:---|:---|
| [![Library lists all eight research papers and offers an Explore collection button](docs/library.png)](docs/library.png) | [![Retrieval Lab compares five selected passages at 1,024 tokens with one at 384 tokens](docs/compare.png)](docs/compare.png) |
| Choose **Explore collection** to search all eight papers across 203 pages, including appendices. | The same five matches kept their ranks. Lowering the budget from 1,024 to 384 tokens left room for only the first passage. |

*Explore and Retrieval Lab show excerpts from Borgeaud et al., [Improving language models by retrieving from trillions of tokens](https://arxiv.org/abs/2112.04426v3) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Nous added the highlight in Explore.*

[Run locally](#run-locally) · [Try it](#try-it) · [Engineering trade-offs](#engineering-trade-offs) · [SciFact benchmark](#scifact-benchmark) · [Limits and privacy](#limits-and-privacy)

## How it works

**React, TypeScript and Vite** power the interface. **FastAPI** serves the built app and exposes the same Python retrieval engine as the [CLI](backend/cli.py).

1. **Build the index.** Import saves the PDF and its catalog entry. **Build index** uses [Docling](ingestion/docling_parser.py) to extract text and page locations, then [splits the text into passages](backend/chunking.py). The eight research papers use [PyMuPDF](ingestion/normalize.py) during setup. Both paths store passages and page references in SQLite. For semantic search, MiniLM encodes each passage on the CPU and [Qdrant](backend/qdrant_index.py) stores its vector.
2. **Rank the matches.** [FastAPI](backend/api/search.py) queries the selected collection. SQLite FTS5 ranks keyword matches with BM25. Qdrant ranks semantic matches by cosine similarity. [Hybrid search](backend/retrieval.py) combines the two rankings using reciprocal rank fusion.
3. **Select evidence.** Explore returns up to five matches. The [evidence packer](backend/context.py) selects what fits within 1,024 tokens. When configured, [Gemini](backend/answers.py) receives the question and selected passages. Nous checks that citations point to supplied passages. Without Gemini, Explore quotes a local match.
4. **Verify the source.** The [split reader](frontend/src/PdfReader.tsx) opens the cited page. [PyMuPDF](backend/api/passages.py) locates the text in the recorded page regions and adds a highlight in memory. The original PDF stays unchanged.

## SciFact benchmark

**Hybrid search with reranking improved Recall@10 by 9.6% relative to BM25** across 300 SciFact test queries. The four methods searched the same 10,473 passages from 5,183 scientific papers.

| Retrieval method | Recall@10 | Gain over BM25 (percentage points) |
|---|---:|---:|
| BM25 | 76.32% | — |
| MiniLM cosine search | 82.30% | +5.98 |
| Hybrid (reciprocal rank fusion) | 83.31% | +6.99 |
| Hybrid + MiniLM cross-encoder | **83.61%** | **+7.29** |

Hybrid search alone gained **6.99 percentage points** over BM25. Reranking the top 20 candidates added **0.30 points**. The benchmark measures retrieval before answer generation.

[Reproduce the benchmark](docs/operations/local-setup.md#reproduce-the-scifact-benchmark) · [Tested revision](https://github.com/DineshM4/Project-Nous/tree/d89bf36e243866c67dfca9c6428dac9d32d09a1c)

<details>
<summary>How the scores were calculated</summary>

Hybrid search combined the top 20 BM25 results and the top 20 MiniLM results using reciprocal rank fusion (k = 60). Qdrant used exact cosine similarity. Only the last run used the MiniLM cross-encoder.

For each query, the scorer kept the first 10 distinct papers in the top 20 passages. It measured the fraction of labeled relevant papers in that list, then averaged the fractions across all 300 queries. All runs used the original questions.

</details>

## What Retrieval Lab reveals

A passage can rank first and still exceed the token budget. Open **Inspect in Lab** from Explore to see the original search without rerunning it. Change one setting and compare the two runs on the same index.

| Question | What to inspect |
|---|---|
| Which search found this passage? | Open **Match details** on a hybrid result to see its keyword and semantic ranks. |
| Why did a passage leave the top five? | Use **Search diagnostics** to follow rank changes after fusion, reranking and the final cutoff. |
| Why did a match drop out of the evidence? | Check **Match details** for duplicate text, overlap or a budget overrun. **Evidence for AI** shows what fit. |

To test whether similar passages crowd out other sources, [adjust maximal marginal relevance (MMR)](docs/operations/local-setup.md#compare-relevance-and-diversity). Lab can reorder the top five passages or select five from a larger set of candidates.

## Architecture

Both search methods return passage IDs. Lab uses those IDs to track rank changes across runs, and Explore uses them to open the cited PDF page.

```mermaid
flowchart TD
    API["Hybrid query · FastAPI"] --> K["SQLite FTS5 · BM25"]
    API --> V["MiniLM + Qdrant · cosine"]
    K --> F["Reciprocal rank fusion"]
    V --> F
    F --> R["Rerank if enabled, keep top k"]
    R --> P["Apply the token budget"]
    P --> L["Lab · inspect selections"]
    P --> A["Explore · quote or answer"]
    A --> PDF["PDF · cited passage"]
```

| Component | Technology and purpose |
|---|---|
| Interface | React, TypeScript and Vite for the [search controls](frontend/src/search/SearchForm.tsx), run comparisons and PDF reader. |
| API and CLI | FastAPI and the Python CLI share the [retrieval engine](backend/retrieval.py) and [context selection](backend/context.py). |
| PDF processing | Docling extracts the structure of imported PDFs. PyMuPDF locates cited text on the page and highlights it in memory. |
| Storage and search | SQLite stores text, page locations and the keyword index. Qdrant runs in Docker and stores the vectors for each index build. |
| Models | MiniLM embeds passages and queries locally. An optional cross-encoder scores query–passage pairs. The Gemini API can generate cited answers. |

## Engineering trade-offs

**Keep rankings comparable.** [Lab](frontend/src/search/SearchResults.tsx) clears the previous comparison when a collection is rebuilt or switched. If Qdrant goes offline, keyword search stays available. Lab reports an error for hybrid requests so users can tell which method actually ran.

**Choose an encoder for local use.** In a separate CPU test on excerpts from eight papers, hybrid search with MiniLM retrieved all required evidence for 14 of 20 held-out questions. BGE-base covered one more, but median search latency rose from 10.1 to 24.2 ms on an Apple M4. Nous defaults to MiniLM to keep searches responsive.

**Avoid misleading highlights.** A phrase can occur twice on one page. The [highlight endpoint](backend/api/passages.py) uses the recorded page region to find a unique match. If it cannot, the reader opens the page without marking either occurrence.

## Run locally

The demo includes three synthetic PDFs. It runs keyword search and shows local quotes without Docker, model weights or an API key. The initial install downloads dependencies and a tokenizer for counting tokens.

Use Python 3.13 with SQLite FTS5, [uv](https://docs.astral.sh/uv/) 0.13.10 and Node.js 24 with npm. Tested on Apple silicon macOS.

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

Open [Nous](http://127.0.0.1:8000/). Stop the server with Ctrl+C. To restart, run the last two lines from the repository root.

## Try it

1. In **Explore**, select **Alpha · Demo paper** and choose **How long are the passages Alpha retrieves?** Open page 1 to verify the answer, **100 words**.
2. In **Lab**, select **Demo papers**, **All papers** and **Keyword search (BM25)**. Search for `training inference plain text passages` with **Top k** set to 5, **Evidence expansion** set to **Matches only** and **Token budget** set to **1,024**. All five matches fit in 372 tokens.
3. Change only **Token budget** to **160** and choose **Run again**. The same five passages keep their ranks, but only two fit. Open **Match details** on the third passage. Adding it would bring the total to 224 tokens.
4. Restore the budget to **1,024** and lower **Top k** to **2**. Run the search again. This time the third passage drops out of the ranking before the budget check.

[Try the same query through the API](docs/operations/local-setup.md#inspect-a-search-response) · [Recreate the RETRO screenshots](docs/operations/local-setup.md#reproduce-the-screenshots)

## Optional features

- [Import PDFs or arXiv papers and enable hybrid search](docs/operations/local-setup.md#import-pdfs-and-enable-hybrid-search) with Docling, MiniLM and Qdrant. [Manage the server](docs/operations/local-setup.md#manage-an-existing-hybrid-setup) with the Nous CLI.
- [Build the research collections](docs/operations/research-collections.md) for the eight full papers shown above or the SciFact abstracts.
- [Enable Gemini](docs/operations/local-setup.md#enable-gemini) for cited answers or optional query rewriting in Lab.

## Limits and privacy

- **Citations.** Nous checks that every citation points to a passage Gemini received. Read the linked text to judge whether it supports the claim.
- **PDFs.** Imports require selectable text. OCR is disabled. The per-file limits are 32 MiB and 100 pages. Docling needs at least 3 GiB of available memory to start.
- **Local use.** This single-user app has no authentication. Keep it on `127.0.0.1`. Keep `work/` and `raw/` private. Back up [local files and Qdrant data](docs/operations/migration-and-recovery.md) together.
- **External requests.** When Gemini is enabled, Explore automatically sends Google the question and selected text, including passages from private collections. The PDF stays local. In Lab, rewriting sends the question and requesting an answer also sends evidence. Importing an arXiv link contacts arXiv.
- **Exports.** Use **Save run JSON (redacted)** to share settings, timings and counts. A full export includes the query and retrieved text.

## Local tests

The [test guide](docs/operations/local-setup.md#local-tests) covers pytest, Playwright and live retrieval checks with an isolated Qdrant instance. The [browser tests](frontend/tests/search.spec.ts) check the budget comparison above, including the exact passages selected in each run.

[Developer guide](docs/development/guide.md) · [Interactive API docs](http://127.0.0.1:8000/docs) · [CI checks](.github/workflows/checks.yml)

Before redistributing research data, check the [paper manifest](corpus/manifest.json) for reuse permissions and the [SciFact notices](https://github.com/allenai/scifact/blob/master/LICENSE.md). The SciFact dataset (Wadden et al., 2020) was distributed through BEIR (Thakur et al., 2021).
