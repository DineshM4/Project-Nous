# Project Nous

Nous is a local search workbench for scientific papers. When a passage goes missing, you can trace what happened. Did the search miss it, did a competing result rank higher, or did it exceed the context budget? Change one setting and compare the two runs in the browser.

[Quickstart](#quickstart) · [Five-minute walkthrough](docs/reproduction.md#five-minute-lab-walkthrough) · [Developer guide](docs/developer-guide.md) · [Operating and reproduction notes](docs/reproduction.md) · [Results](#results) · [Release readiness](docs/reproduction.md#release-readiness)

## How it works

Library imports private PDFs and builds a local index on request. Offline builders handle pinned excerpts, synthetic PDFs and SciFact records. All use immutable SQLite v3 snapshots with source locations and text hashes. MiniLM or BGE-base can add an aligned vector matrix. FastAPI, the CLI and the benchmark all call [the same ranker](backend/retrieval.py).

- **Rank.** Use SQLite FTS5 BM25 for literal terms or exact cosine similarity over normalized vectors. Hybrid search combines ranks with reciprocal rank fusion (RRF). The trace shows the raw scores, ranks and contribution of each branch.
- **Pack.** The [context packer](backend/context.py) tries the ranked matches before adding any surrounding text. It merges overlapping source ranges and counts the complete evidence JSON with a pinned MiniLM tokenizer.
- **Inspect.** [Retrieval Lab](frontend/src/SearchLab.tsx) links each decision to a source record or PDF page. The API returns the same evidence in JSON. You can inspect the retrieved evidence without an API key.

## Quickstart

Use **Python 3.13 with SQLite FTS5, uv 0.13.10 and Node 24 with npm**. Run from the repository root in a POSIX shell. The [reference installation](docs/reproduction.md#release-readiness) used Python 3.13.5, Node 24.18.0 and npm 11.16.0 on Apple silicon macOS. Check `uv --version`, `node --version` and `npm --version` before syncing. Use one server on loopback. There are no user accounts.

This path prepares Lab, Explore and Library with the included synthetic PDFs, local Docling extraction and the default Lightweight encoder. It needs package registries and Hugging Face on first use unless cached. Leave generation credentials unset. Docker, Qdrant, BGE-base, the reranker, research datasets and the private archive are optional.

**Upgrading?** First [check the six built-in paths](docs/reproduction.md#migrating-to-schema-v3) and [preserve retired collections](#build-and-search-a-private-collection). Keep verified v3 indexes. Never replace an original, relabel old vectors or edit a manifest to force compatibility.

### Prepare the local application

```sh
uv sync --locked --python 3.13.5 --group ingestion --group local-model
.venv/bin/python -c "import sqlite3; sqlite3.connect(':memory:').execute('CREATE VIRTUAL TABLE smoke USING fts5(text)'); print(sqlite3.sqlite_version)"
npm --prefix frontend ci
npm --prefix frontend run build
```

Keep all desired groups in **one** locked sync. A later plain sync or `uv run` can remove optional packages. Use the project interpreter below. See the [dependency table](docs/reproduction.md#dependency-groups) for smaller profiles and optional groups.

Cache the exact [encoder files](backend/encoder_files.json) and [Docling layout and fast table assets](ingestion/docling_parser.py) once, before setting offline mode. Use the default cache or set the same absolute `HF_HUB_CACHE` for download, CLI and server. To include Balanced, change the first line to `.venv/bin/python - minilm bge-base <<'PYTHON'`.

```sh
.venv/bin/python - minilm <<'PYTHON'
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download
from backend.dense import PROFILES
from ingestion.contracts import checksum
from ingestion.docling_parser import ASSETS

def cache(repo, revision, files):
    for name, expected in files.items():
        path = hf_hub_download(repo, name, revision=revision)
        if checksum(Path(path)) != expected:
            raise ValueError(f"Checksum mismatch for {repo}/{name}")
    print(repo, revision, "verified")

for key in sys.argv[1:]:
    spec = PROFILES[key]
    cache(spec["model"], spec["revision"], spec["files"])
for model, revision, files in ASSETS:
    cache("docling-project/" + model, revision, files)
PYTHON
```

MiniLM includes the evidence counter. Docling checks the files before conversion. It runs on CPU in five-page ranges with OCR disabled. Allow at least 3 GiB available memory to start a range. See [asset pins and recovery](docs/reproduction.md#offline-minilm-check).

### Build and search

```sh
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python -m backend.cli build fixture --out work/demo-lex
.venv/bin/python -m backend.cli verify --bundle work/demo-lex
.venv/bin/python -m backend.cli search \
  --bundle work/demo-lex --query "inference time" --top-k 3
```

Expect 20 passages from three PDFs. Check `results` for ranked text, `context.supplied_ids` for accepted matches and `context.evidence` for final blocks. Missing counter assets leave rankings with `counter_unavailable`. To restrict eligibility before ranking, add `--document-id synthetic-alpha-v1`. Use `.venv/bin/python -m backend.cli --help` for the command list.

### Start the app

```sh
.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open [Nous](http://127.0.0.1:8000/). Lab starts with lexical retrieval. The fixture above is lexical even with model files cached. For hybrid search, build a private collection in Library or add [fixture vectors](docs/reproduction.md#offline-minilm-check) with the app stopped. For an offline restart, restore the same cache and offline variables and run only the server command. Stop it with Ctrl+C before using the library CLI.

### See the difference between ranking and packing

Use the [five-minute Lab walkthrough](docs/reproduction.md#five-minute-lab-walkthrough) to trace one fact through the pipeline. Leave generation off.

1. In **Synthetic papers**, search `training inference plain text passages` with lexical retrieval, all papers, Top k **5**, **Matches only**, reranking off and **1,024** tokens. All five matches fit in 372 tokens. Rank 3 says Alpha retrieves passages of 100 words. Check page 1 and find **Supplied in block [3]**.
2. Change only the budget to **83**. The first match fits exactly. Rank 3 remains, but its trial needs 155 tokens. **Previous run** shows the same ranking. This is a packing failure.
3. Restore **1,024** and run again. Then change only **Top k** to **2**. Alpha’s passage leaves the ranking. With [MiniLM fixture vectors](docs/reproduction.md#offline-minilm-check), repeat the 5 → 2 comparison in Hybrid RRF to see the same candidate in both lists below the fused cutoff. Extra tokens cannot bring it back.

Lab compares two runs on one build. See the [worked interval comparison](docs/developer-guide.md#compare-chunk-profiles-by-source-interval) for a saved example across builds.

## Inspect a private paper from the CLI

After the [application setup](#prepare-the-local-application), use the included synthetic PDF or a permitted paper. Replace `COLLECTION_ID` and `DOCUMENT_ID` below with the values returned by create and import. The private library keeps originals and membership under `work/library/`. Private collections are separate from the built-in indexes. A new member marks its collection `dirty` until you build it. Stop the server before using the library CLI. The CLI prints JSON with `id` on creation and `member.document_id` on import.

```sh
.venv/bin/python -m backend.cli library create "Reading"
.venv/bin/python -m backend.cli library import COLLECTION_ID --pdf tests/fixtures/corpus/synthetic.pdf
.venv/bin/python -m backend.cli library members COLLECTION_ID
.venv/bin/python -m backend.cli library inspect COLLECTION_ID DOCUMENT_ID
```

For arXiv, replace `--pdf tests/fixtures/corpus/synthetic.pdf` with `--arxiv https://arxiv.org/abs/2403.14403v2`. Imports accept one unencrypted text PDF up to 32 MiB and 100 pages. Duplicate bytes reuse the existing member in that collection. Use `library list` to find collection IDs and `library remove COLLECTION_ID --document DOCUMENT_ID` to detach a paper and queue its private copy for deletion. Omitting `--document` removes the entire collection. Keep your own source copies.

Inspection prints stored elements for a verified ready build. Before indexing it runs Docling offline in five-page ranges. Keep that output private. Review warnings and physical pages before relying on the reading order. Only `normalized_span` refers to the displayed text. The end offset is exclusive.

### Preview chunks and their source ranges

The preview runs on one private document. It uses the collection’s preset unless you choose one for this run. It leaves the catalog and search indexes unchanged. Each invocation rechecks the original and runs Docling, so allow time for conversion.

Preview uses the collection’s tokenizer. Override it with `--profile` and a key from the table below. Fixed, sliding and structural previews load only the tokenizer assets. MiniLM and BGE-base each use their pinned `tokenizer.json`. Semantic preview also needs the boundary model weights.

```sh
.venv/bin/python -m backend.cli library chunks COLLECTION_ID DOCUMENT_ID --preset structure
```

| Preset | Boundary rule |
|---|---|
| `fixed` | Fill each window up to the input cap. |
| `sliding` | Reuse up to the profile’s overlap in content tokens per window. Change this with `--overlap`. |
| `structure` | Prefer intact paragraphs, adjacent captions and table rows within a section. |
| `semantic` | Compare adjacent units with the profile’s encoder. Preview a different one with `--boundary-model`. Split below the threshold (0.65 for both encoders) after at least 64 content tokens. Override with `--threshold` and `--minimum`. |

| Profile and model card | Tokenizer | Pooling | Dimensions | Encoder maximum | Child cap | Overlap | Parent cap |
|---|---|---|---:|---:|---:|---:|---:|
| [`minilm`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | BERT WordPiece | Mean | 384 | 256 | 224 | 32 | 768 |
| [`bge-base`](https://huggingface.co/BAAI/bge-base-en-v1.5) | BERT WordPiece | CLS | 768 | 512 | 384 | 48 | 1,152 |

Child caps include tokenizer specials and any metadata rendered into the text, such as the SciFact title and newline. Private PDF metadata stays separate. Parent caps count content only. Structural BGE-base collections default to the shared MiniLM tokenizer and 224/768 child/parent limits. The 384/1,152 BGE-base profile is optional.

Sentence Transformers loads one embedding model at a time on CPU and returns L2-normalized float32 vectors. BGE-base uses its English retrieval instruction on queries. MiniLM uses plain queries. No model adds a passage instruction. The encoder checks the complete input before inference and rejects overflow. The optional reranker has its own 512-token **pair** limit.

Preview accepts `--limit`, `--parent-limit` and `--no-hierarchy`. Each child records half-open character ranges into inspected elements. Exclusions and parser range boundaries break continuity. Parents cover up to four children, counting overlap once. Preview JSON includes private text, forced splits, short semantic chunks, the number of units embedded and inference time. Search still packs at most 1,024 **MiniLM reference tokens** by default, including the JSON envelope.

### Build and search a private collection

Stop the app before running library commands. Both the CLI and the server take exclusive ownership of the same catalog. Build the collection explicitly after changing its membership. New collections use structure-aware chunks and **Lightweight (MiniLM)**. **Balanced (BGE-base)** uses the same short passages by default. For its native boundaries choose **Native · 384 tokens** in Library or pass `--chunk-profile bge-base` to `library create` or `library build`. The API accepts `chunk_profile` with `minilm` or `bge-base`. Other presets use the selected encoder’s native profile. A rebuild with no settings retains the collection’s current selection, including older native BGE-base collections. **Lexical only** (`--model lexical`) uses MiniLM boundaries. Only semantic chunking needs embedding weights for lexical builds. Missing encoder assets fail the build. Existing collections keep their settings and verified snapshots until you explicitly rebuild or change membership. Library shows the active tokenizer and caps. The following example explicitly selects lexical-only indexing.

```sh
.venv/bin/python -m backend.cli library build COLLECTION_ID --preset structure --model lexical
.venv/bin/python -m backend.cli library search COLLECTION_ID --query "retrieval timing"
```

For the default dense build, omit `--model lexical` on a new Lightweight collection or pass `--model minilm` to switch an existing one. Use `--mode hybrid` on the search command to use both branches. For Balanced, include `bge-base` in the [asset step](#prepare-the-local-application) before running `.venv/bin/python -m backend.cli library build COLLECTION_ID --model bge-base`. Both encoders need the MiniLM tokenizer for evidence packing.

**Choosing an encoder.** Keep Lightweight for lower CPU cost. Choose shared Balanced when packing more complete evidence is worth the extra latency. In the [saved study](docs/developer-guide.md#embedding-decision-and-historical-reports), hybrid top five with flat packing and 1,024 tokens covered all required evidence for 14 of 20 answerable held-out questions with MiniLM and 15 with shared BGE-base. Mean group recall was 80% and 85% respectively. Median latency was 10.1 and 24.2 ms on one Apple M4. Native Balanced completed 16 on development and 14 on held-out. It changes segmentation as well as the inputs to ranking and packing. Eight papers and 20 answerable questions per split give limited evidence about other collections.

**Retired collections.** The API reports `status="retired"` and `read_only=true`. The stored digest identifies the preserved build. It does not authorize search. BGE-M3 and Qwen3 collections stay on disk with their original encoder and become read-only. They cannot be searched, modified or rebuilt in place. In Library, open and save the original PDFs, create a separate collection with either active encoder, import the PDFs, build the new index and verify its citations. Enable Qdrant on the new build if needed. Keep the old directory and projection intact. For CLI migration, stop the server, run `library list` and `library members OLD_ID`, and use the stored PDFs under `work/library/originals/OLD_ID/` or your source copies. The example assumes Balanced is cached. Replace `NEW_ID` with the new collection’s `id`.

```sh
.venv/bin/python -m backend.cli library create "Migrated papers" --model bge-base
.venv/bin/python -m backend.cli library import NEW_ID --pdf /path/to/original.pdf
# Repeat the import for each PDF.
.venv/bin/python -m backend.cli library build NEW_ID
.venv/bin/python -m backend.cli library search NEW_ID --query "retrieval timing" --mode hybrid
```

After CLI work, start the server to see the ready collection under its display name. A private alias `u_<collection-id>` follows the active build. The bundle digest binds the source, settings and file checksums. The logical checksums verify the ordered records, source slices and vector assignments independently of the file bytes. An encoder-only experiment on one lexical snapshot preserves passage IDs. A different tokenizer or boundary configuration changes them. [Compare the two experiments](docs/reproduction.md#model-aware-paper-comparisons) by source range. Dense queries use the stored embedding encoder, even when its chunk tokenizer differs.

With the server running, send JSON such as `{"preset":"fixed","model":"minilm"}` to `POST /collections/COLLECTION_ID/build` for a synchronous rebuild. Send `{}` to retry the last valid settings, including after a failed build. The server registers the verified result immediately. The Lab checks the catalog when you return to the tab, every two seconds while visible, and on a stale search response. It clears results for a changed or removed build. Use `GET /search/catalog` for the current digest and include it as `expected_bundle_id` in a search to reject stale requests. After an interruption, refresh Library and check membership before repeating an import. Retry failed builds explicitly. Removal invalidates the build before cleanup. See [recovery by symptom](docs/reproduction.md#collection-recovery) for parser limits, missing files, failed projections and stale searches.

NumPy works without Docker. To enable [local Qdrant](docs/reproduction.md#qdrant), include `--group qdrant` in the sync, start the service and run `library project COLLECTION_ID` with the app stopped, or send `{}` to `POST /collections/COLLECTION_ID/projection` while it runs. Use `--repair` or `{"repair":true}` only to rebuild an owned projection. If cleanup is pending, restore the local service and run `.venv/bin/python -m backend.cli library cleanup` with the app stopped.

## Search API

Leave the app running and use a second terminal. This sends the [same initial request](experiments/fixture-context.json) as the walkthrough.

```sh
curl --fail 'http://127.0.0.1:8000/search/healthz?bundle_alias=fixture'
curl --fail http://127.0.0.1:8000/search/catalog
curl --fail -H 'Content-Type: application/json' \
  --data-binary @experiments/fixture-context.json http://127.0.0.1:8000/search
```

`POST /search` takes a registered `bundle_alias` such as `fixture` and a nonblank `query`. The response identifies the exact index digest in `bundle_id` and keeps the alias in `config.bundle_alias`. Older clients must update their request field and use the aliases in [the catalog](docs/reproduction.md#search-api). Compare `branches`, `results` and `context.evidence`. Each entry in `context.decisions` traces the trials for a ranked match and links it to the final evidence ID when supplied. Match `request_id` to the `X-Request-ID` header when diagnosing a failure.

Invalid settings return 422. An unavailable built-in index or requested Qdrant service can return 503. Restart after adding or replacing a built-in index. A stale digest or retired alias returns 409. Refresh the catalog before retrying. See the [API options and recovery steps](docs/reproduction.md#search-api) or [interactive schema](http://127.0.0.1:8000/docs).

The example leaves `generate` off and returns `answer: null`. Explore can rerun a search with **Send to Google and answer**. This transfers the question and packed evidence, including any private text, to Gemini. See [optional generation](docs/reproduction.md#optional-generation) for server-only credentials, the request and failure cases. The [collection API](docs/reproduction.md#collection-api) covers private builds, source access and recovery.

## Choose a workload

After building the optional datasets, use **Collection** to switch between **Approved papers** (57 excerpts from eight papers) and **BEIR SciFact** (5,183 titles and abstracts). **Paper** narrows a PDF search to one revision. SciFact results open local dataset records. Neither collection offers a comprehensive full-text search. Approved PDF links open arXiv and need a connection.

| Goal | What to add |
|---|---|
| Inspect real PDF evidence | [Eight pinned revisions](docs/reproduction.md#approved-pdfs) with 57 approved source excerpts |
| Measure document relevance | [BEIR SciFact archive](docs/reproduction.md#scifact) and the [lexical run](docs/reproduction.md#lexical-benchmark) |
| Compare BM25, cosine and RRF | [Pinned MiniLM setup](docs/reproduction.md#offline-minilm-check) and [three-mode replay](docs/reproduction.md#compare-retrieval-modes) |
| Measure approximate search against NumPy | [Local Qdrant](docs/reproduction.md#qdrant) with Docker Compose and the same vectors |
| Run regression checks or edit the UI | [Python, TypeScript and Playwright commands](docs/reproduction.md#development) |

## Results

These historical results use one vector per record. Replay them at commit `3b4cc03`. Current dense builds split long records into bounded passages and reject truncation. Their metrics belong in separate runs.

The [frozen SciFact test](experiments/scifact-test.json) covers 300 queries, 339 positive query–document pairs and 5,183 searchable titles and abstracts. Each mode returned ten documents for every query. The times below cover warm in-process retrieval including query encoding where applicable and final lookup. They exclude startup, HTTP and packing.

| Mode | Recall@10 | nDCG@10 | Median / p95 on Apple M4 |
|---|---:|---:|---:|
| [BM25](eval/scifact-local/test/lexical/manifest.json) | 0.7956 | 0.6683 | 6.27 / 12.72 ms |
| [MiniLM + NumPy](eval/scifact-local/test/dense/manifest.json) | 0.7833 | 0.6451 | 4.78 / 5.53 ms |
| [Hybrid RRF](eval/scifact-local/test/hybrid/manifest.json) | **0.8393** | **0.6957** | 11.04 / 18.22 ms |

Hybrid had the highest averages and the longest median latency. On [query 3](docs/reproduction.md#replay-query-3), fusion moved the judged document from first to second. Recall stayed at 1 while nDCG dropped to 0.6309. MiniLM truncated 3,681 documents at 256 wordpieces. BM25 saw the full text.

The server verifies a Qdrant projection at registration and makes one point query for each search using that backend. In a [same-graph comparison](docs/reproduction.md#same-graph-comparison), HNSW at ef 64 recovered 98.9% of NumPy’s top ten neighbors. Median full request time was 7.58 ms versus 7.00 ms for NumPy. NumPy remains the default. Neighbor overlap measures agreement with exact search, independently of relevance judgments.

**Reproduce the table.** Follow the [historical replay instructions](docs/reproduction.md#historical-replay) for `3b4cc03`. Use the [v3 comparison](docs/reproduction.md#compare-retrieval-modes) for new measurements. The two builds rank different passages, so their scores and timings can differ.

## Operating limits

- Use text PDFs within the [import limits](docs/reproduction.md#collection-recovery). Check extracted reading order, tables and page references before relying on an answer. Scans requiring OCR are outside the tested workflow. Keep independent copies of originals. Removing a member can delete its stored PDF.
- Treat a citation as a link to inspect. A valid evidence ID alone cannot prove the claim. Leave generation off to keep questions and evidence local. [Optional generation](docs/reproduction.md#optional-generation) sends them to Google.

- Use one local server process and **one offline builder per output directory**. A matching rerun verifies and reuses the output. If another builder wins a rename, leave the published directory intact and retry after it finishes. Use a fresh path for changed inputs.
- For built-in indexes, stop the app before [building or replacing a dedicated Qdrant collection](docs/reproduction.md#qdrant). Keep the collection unchanged while serving. Restart to recheck the full projection.
- Keep raw PDFs, embeddings and text-bearing exports private. Follow the [dataset notices](docs/reproduction.md#data-and-attribution) before redistributing anything. Lab’s redacted export omits the query, document filter, passages and answer but keeps identifiers, settings, counts and timings. **Include private text… → Save full text JSON** saves the complete run. Treat full exports, CLI output and API responses as private.
- The measured platform was Apple silicon macOS. The lean suite passed on GitHub’s Ubuntu x86-64 runner. The full Linux model and extraction path remains unverified. Windows and hosted deployment are outside the supported setup. This is a small-corpus, loopback tool. Exact search scans eligible vectors. SciFact judgments are incomplete and document-level. They cannot establish support for a generated claim.
