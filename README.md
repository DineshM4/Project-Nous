# Project Nous

Nous is a local search workbench for scientific papers. When a passage goes missing, you can trace what happened. Did the search miss it, did a competing result rank higher, or did it exceed the context budget? Change one setting and compare the two runs in the browser.

[Quickstart](#quickstart) · [Five-minute walkthrough](docs/reproduction.md#five-minute-lab-walkthrough) · [Developer guide](docs/developer-guide.md) · [Reproduce the benchmarks](docs/reproduction.md) · [Results](#results)

## How it works

An offline builder turns pinned PDFs or SciFact records into an immutable SQLite index with source locations and text hashes. MiniLM or BGE-base can add an aligned vector matrix. FastAPI, the CLI and the benchmark all call [the same ranker](backend/retrieval.py).

- **Rank.** Use SQLite FTS5 BM25 for literal terms or exact cosine similarity over normalized vectors. Hybrid search combines ranks with reciprocal rank fusion (RRF). The trace shows the raw scores, ranks and contribution of each branch.
- **Pack.** The [context packer](backend/context.py) tries the ranked matches before adding any surrounding text. It merges overlapping source ranges and counts the complete evidence JSON with a pinned MiniLM tokenizer.
- **Inspect.** [Retrieval Lab](frontend/src/SearchLab.tsx) links each decision to a source record or PDF page. The API returns the same evidence in JSON. You can inspect the retrieved evidence without an API key.

## Quickstart

Use Python 3.13 with SQLite FTS5, uv 0.13.10 and, for the browser, Node 24 with npm. Run from the repository root in a POSIX shell. The first install needs network access unless the locked packages are cached. The three synthetic PDFs ship with the repository.

### Build and search

**Upgrading from v2?** Check the six index paths in [DEFAULT_BUNDLES](backend/search.py) for the synthetic fixture, approved papers and SciFact. Keep verified v3 indexes. With the app stopped, archive older directories and rebuild only the affected indexes from pinned inputs at fresh paths. Regenerate any Qdrant projections for the new dense bundles. Keep historical runs for replay at their original commits.

```sh
uv sync --locked --group curated
# Fetch once for evidence packing. Lexical ranking also works without it.
.venv/bin/hf download sentence-transformers/all-MiniLM-L6-v2 tokenizer.json \
  --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
.venv/bin/python -m backend.cli build fixture --out work/demo-lex
.venv/bin/python -m backend.cli search \
  --bundle work/demo-lex --query "inference time" --top-k 3
```

One command reads the three pinned PDFs and builds a verified index of 20 passages. Use `.venv/bin/python -m backend.cli --help` to list the commands. Check `results` for ranked text, `context.supplied_ids` for accepted matches and `context.evidence` for the final blocks. Without the pinned tokenizer, the CLI and Lab show rankings with `counter_unavailable`. Add `--document-id synthetic-alpha-v1` to restrict eligibility before ranking.

### Start the app

```sh
npm --prefix frontend ci
npm --prefix frontend run build
.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open **[Retrieval Lab](http://127.0.0.1:8000/)**. Each available collection appears once. The **Retrieval mode** menu shows the methods available for that collection. After setup, the last command alone restarts the app offline.

### See the difference between ranking and packing

1. Select **Synthetic papers** and search for **training inference plain text passages** with **Top k** set to 5 and **Token budget** set to 1024. Leave expansion and reranking off. All five matches fit in 372 tokens.
2. Open the first result on PDF page 2. Check its revision, native spans and text hash under **Source details**. Use **Run details** to save the JSON.
3. Change only the budget to **83** and select **Run again**. The first passage fits exactly. Adding the second would take 152 tokens. Compare **Previous run** to see that every rank and score stayed the same.
4. Under **Paper**, choose the Alpha paper and run again. The passage previously ranked third moves to first. The filter changes which passages can compete for a rank. A larger token budget can only change the selection after ranking.

## Inspect a private paper from the CLI

The private library keeps originals and membership under `work/library/`. Private collections are separate from the built-in indexes. A new member marks its collection `dirty` until you build it. Stop the server before using the library CLI. The CLI prints JSON. Use the returned `id` and `member.document_id` for the next commands.

```sh
uv sync --locked --group ingestion
.venv/bin/python -m backend.cli library create "Reading"
.venv/bin/python -m backend.cli library import COLLECTION_ID --pdf paper.pdf
.venv/bin/python -m backend.cli library members COLLECTION_ID
.venv/bin/python -m backend.cli library inspect COLLECTION_ID DOCUMENT_ID
```

For arXiv, replace `--pdf paper.pdf` with `--arxiv https://arxiv.org/abs/2403.14403v2`. Imports accept one unencrypted text PDF up to 32 MiB and 100 pages. Duplicate bytes reuse the existing member in that collection. Use `library list` to find collection IDs and `library remove COLLECTION_ID --document DOCUMENT_ID` to detach a paper and delete its private copy.

Inspection prints stored elements for a verified ready build. Before indexing it runs Docling offline in five-page ranges. Keep that output private. Review warnings and physical pages before relying on the reading order. Only `normalized_span` refers to the displayed text. The end offset is exclusive.

If the two model snapshots are missing, download the [pinned assets](ingestion/docling_parser.py) once into the default Hugging Face cache or set `HF_HUB_CACHE` for both download and inspection.

```sh
.venv/bin/hf download docling-project/docling-layout-heron --revision 8f39ad3c0b4c58e9c2d2c84a38465abf757272d8 config.json preprocessor_config.json model.safetensors
.venv/bin/hf download docling-project/docling-models --revision fc0f2d45e2218ea24bce5045f58a389aed16dc23 --include 'model_artifacts/tableformer/fast/*'
```

### Preview chunks and their source ranges

The preview runs on one private document. It uses the collection’s preset unless you choose one for this run. It leaves the catalog and search indexes unchanged. Each invocation rechecks the original and runs Docling, so allow time for conversion.

Preview uses the collection’s tokenizer. Override it with `--profile` and a key from the table below. Fixed, sliding and structural previews load only the tokenizer assets. MiniLM and BGE-base each use their pinned `tokenizer.json`. Semantic preview also needs the boundary model weights.

```sh
uv sync --locked --group ingestion --group local-model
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

Stop the app before running library commands. Both the CLI and the server take exclusive ownership of the same catalog. Build the collection explicitly after changing its membership. New collections use structure-aware chunks and **Lightweight (MiniLM)**. **Balanced (BGE-base)** uses the same short passages by default. For its native boundaries choose **Native · 384 tokens** in Library or pass `--chunk-profile bge-base` to `library create` or `library build`. The API accepts `chunk_profile` with `minilm` or `bge-base`. Other presets use the selected encoder’s native profile. A rebuild with no settings retains the collection’s current selection, including older native BGE-base collections. **Lexical only** (`--model lexical`) uses MiniLM boundaries. Only semantic chunking needs embedding weights for lexical builds. Missing encoder assets fail the build. Existing collections keep their settings and verified snapshots until you explicitly rebuild or change membership. Library shows the active tokenizer and caps.

```sh
.venv/bin/python -m backend.cli library build COLLECTION_ID --preset structure --model lexical
.venv/bin/python -m backend.cli library search COLLECTION_ID --query "retrieval timing"
```

For MiniLM use the [offline setup](docs/reproduction.md#offline-minilm-check). For BGE-base also cache its [pinned snapshot](backend/dense.py) once before enabling offline mode. Both models need the MiniLM tokenizer for packing.

```sh
uv sync --locked --group ingestion --group local-model
.venv/bin/python - bge-base <<'PYTHON'
import sys
from huggingface_hub import snapshot_download
from backend.dense import PROFILES
spec = PROFILES[sys.argv[1]]
snapshot_download(spec["model"], revision=spec["revision"], allow_patterns=list(spec["files"]))
PYTHON
HF_HUB_OFFLINE=1 .venv/bin/python -m backend.cli library build COLLECTION_ID --model bge-base
```

**Retired collections.** BGE-M3 and Qwen3 collections stay on disk with their original encoder and become read-only. They cannot be searched, modified or rebuilt in place. In Library, open and save the original PDFs, create a separate collection with either active encoder, import the PDFs, build the new index and verify its citations. Enable Qdrant on the new build if needed. Keep the old directory and projection intact. For CLI migration, stop the server, run `library list` and `library members OLD_ID`, and use the stored PDFs under `work/library/originals/OLD_ID/` or your source copies.

```sh
.venv/bin/python -m backend.cli library create "Migrated papers" --model bge-base
.venv/bin/python -m backend.cli library import NEW_ID --pdf /path/to/original.pdf
# Repeat the import for each PDF.
.venv/bin/python -m backend.cli library build NEW_ID
.venv/bin/python -m backend.cli library search NEW_ID --query "retrieval timing" --mode hybrid
```

Restart the Lab to see a ready collection under its display name. A private alias `u_<collection-id>` follows the active build. The bundle digest binds the source, settings and file checksums. The logical checksums verify the ordered records, source slices and vector assignments independently of the file bytes. An encoder-only experiment on one lexical snapshot preserves passage IDs. A different tokenizer or boundary configuration changes them. Compare different segmentations by source range. Queries must use the same encoder and tokenizer as the stored rows.

With the server running, send JSON such as `{"preset":"fixed","model":"minilm"}` to `POST /collections/COLLECTION_ID/build` for a synchronous rebuild. Send `{}` to retry the last valid settings, including after a failed build. The server registers the verified result immediately. The Lab checks the catalog when you return to the tab, every two seconds while visible, and on a stale search response. It clears results for a changed or removed build. Use `GET /search/catalog` for the current digest and include it as `expected_bundle_id` in a search to reject stale requests. Failed or interrupted builds require a retry. Removal invalidates the build before cleanup.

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

Invalid settings return 422. An unavailable registered index or explicitly requested Qdrant service returns 503. Restart after adding or replacing a built-in index. A stale digest returns 409. Refresh the catalog before retrying. See the [API options and recovery steps](docs/reproduction.md#search-api) or [interactive schema](http://127.0.0.1:8000/docs).

## Choose a workload

Use **Collection** to switch between **Approved papers** (57 excerpts from eight papers) and **BEIR SciFact** (5,183 titles and abstracts). **Paper** narrows a PDF search to one revision. SciFact results open local dataset records. Neither collection offers a comprehensive full-text search. Approved PDF links open arXiv and need a connection.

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

The Lab verifies the full Qdrant collection at startup, then makes one service request per search. In a [same-graph comparison](docs/reproduction.md#same-graph-comparison), HNSW at ef 64 recovered 98.9% of NumPy’s top ten neighbors. Median full request time was 7.58 ms versus 7.00 ms for NumPy. NumPy remains the default. Neighbor overlap measures agreement with exact search, independently of relevance judgments.

**Reproduce the table.** Use the original code and instructions at `3b4cc03`. Use the [v3 comparison](docs/reproduction.md#compare-retrieval-modes) for new measurements. The two builds rank different passages, so their scores and timings can differ.

## Operating limits

- Use one local server process and **one offline builder per output directory**. A matching rerun verifies and reuses the output. If another builder wins a rename, leave the published directory intact and retry after it finishes. Use a fresh path for changed inputs.
- For built-in indexes, stop the app before [building or replacing a dedicated Qdrant collection](docs/reproduction.md#qdrant). Keep the collection unchanged while serving. Restart to recheck the full projection.
- Keep raw PDFs, embeddings and text-bearing exports private. Follow the [dataset notices](docs/reproduction.md#data-and-attribution) before redistributing anything. The default Lab export is redacted. Full exports contain the query and passage text.
- The measured platform was Apple silicon macOS. Linux x86-64 dependencies are locked but unverified here. Windows and hosted deployment are outside the supported setup. This is a small-corpus, loopback tool. Exact search scans eligible vectors. SciFact judgments are incomplete and document-level. They cannot establish support for a generated claim.
