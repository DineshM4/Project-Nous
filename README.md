# Project Nous

**Why did a search miss the evidence?** Nous is a local search app for scientific papers. Import a PDF, ask a question and follow a result back to the page. In Retrieval Lab you can see which passages each retriever found, how their ranks changed and which ones fit the evidence budget.

| [Explore a collection](docs/explore.png) | [Compare two searches in Retrieval Lab](docs/compare.png) |
|---|---|
| ![Explore shows Approved papers, All papers and three example queries](docs/explore.png) | ![Lab compares two of five passages selected at 160 tokens with all five selected at 1,024 tokens](docs/compare.png) |

The [walkthrough](#try-it) uses the included synthetic PDFs. The Explore screenshot shows the optional Approved papers collection. Local search needs no API key.

## How it works

1. **Library** accepts text PDFs and arXiv links. [Docling extraction](ingestion/docling_parser.py) preserves page locations. The [chunker](backend/chunking.py) creates searchable passages and larger parent sections. You can compare fixed, sliding, structure-aware and semantic boundaries.
2. **Indexing** verifies an [SQLite snapshot](backend/snapshot.py) with FTS5 postings. Each dense build streams normalized vectors to one versioned local Qdrant collection. SQLite remains authoritative for text, passage relationships, metadata and source locations. MiniLM is the default CPU encoder. BGE-base supports shared short passages or its own longer boundaries.
3. **Explore** uses [reciprocal rank fusion](backend/retrieval.py) to combine BM25 and cosine similarity rankings when local vectors are available. Otherwise it uses BM25 alone. The [evidence packer](backend/context.py) starts with the top five matches, merges overlapping passages and adds surrounding text within a 1,024-token budget.
4. **Retrieval Lab** compares two runs on the same build. The [React interface](frontend/src/SearchLab.tsx) calls [FastAPI](backend/search.py). The API and [CLI](backend/cli.py) share one Python search implementation. You can inspect reranking, export a trace and open the original PDF.

## Run locally

Use **Python 3.13 with SQLite FTS5, uv 0.13.10 and Node 24 with npm**. Tested on Apple silicon macOS. Run from the repository root. The first install needs network access for packages and model files unless cached. Dense search, hybrid search and MMR require Docker with Compose and the pinned Qdrant client. Plain BM25 needs neither. No research data or API key is required.

```sh
uv sync --locked --python 3.13.5 --group ingestion --group local-model --group qdrant
.venv/bin/python -c "import sqlite3; sqlite3.connect(':memory:').execute('CREATE VIRTUAL TABLE smoke USING fts5(text)')"
npm --prefix frontend ci
npm --prefix frontend run build
```

Download and verify the pinned MiniLM and Docling files once. To include Balanced and optional reranking, add `bge-base rerank` after `minilm` on the first line. Use the same Hugging Face cache when running the app. For a custom cache, set `HF_HUB_CACHE` before downloading and serving so Docling can find the same files.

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

For a fresh setup, start [Qdrant 1.18.2](compose.yaml), build the included three-PDF example and start one local server. The service binds only to loopback and keeps its data in the Compose volume. If port 6333 is occupied, choose an unused port and a new project with its own volume, for example `export NOUS_QDRANT_PORT=16437 COMPOSE_PROJECT_NAME=nous-isolated` in every shell. Check the endpoint before writing. On subsequent starts, start the same service and repeat the export and server commands. Existing v3 dense indexes need the offline migration below.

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

Dense and hybrid default to `qdrant-exact` (cosine). Use `--dense-backend qdrant` for approximate search. Hybrid combines exactly BM25 and one dense list. MMR fetches only final candidates and changes packing order. For example, run `.venv/bin/python -m backend.cli search --bundle work/demo-dense --mode hybrid --top-k 5 --query 'training inference plain text passages'`.

## Migrate and restore offline

Keep the previous code and data together. Stop the API and CLI writers before copying anything. Record the revision, settings, active digests, membership, Qdrant project, volume and port. Copy the whole library (including hidden files, catalog, builds and originals), built-in indexes, source files and manifests to a protected directory outside `work/`. Include every legacy `documents.npy`. Check file hashes and SQLite integrity on the copy. Keep private paths, IDs and CLI output local.

To back up the matching Qdrant data, stop **only your own** Compose service. With `COMPOSE_PROJECT_NAME` set to that project and `backup` set to a fresh protected directory, run `docker compose stop qdrant`, then `docker cp "$(docker compose ps -aq qdrant):/qdrant/storage/." "$backup/qdrant"`. Verify the copy before restarting the same service. For recovery, use the same pinned image with a fresh project, empty volume and unused loopback port. Run `docker compose create qdrant`, copy the backup into that stopped container with `docker cp "$backup/qdrant/." "$(docker compose ps -aq qdrant):/qdrant/storage"`, then start it and verify each matching build. If no verified backup exists, explicitly rebuild from intact sources into a new destination. Keep the old volume.

### Built-in collections

Work in a **separate checkout** with empty target paths. Set `legacy` to the absolute path of the protected previous checkout. Start the intended Qdrant service and verify its port as above. Use the same source, target and endpoint on retries.

```sh
bundle=demo-dense
.venv/bin/python -m backend.cli migrate --bundle "$legacy/work/$bundle" --out "work/$bundle" --dry-run
.venv/bin/python -m backend.cli migrate --bundle "$legacy/work/$bundle" --out "work/$bundle"
.venv/bin/python -m backend.cli verify --bundle "work/$bundle"
.venv/bin/python -m backend.cli search --bundle "work/$bundle" --mode hybrid --query 'training inference plain text passages'
```

Repeat individually with `papers-dense` and `scifact-dense` if present. Lexical v3 indexes need no conversion. A dry run validates the source and reports its digest, rollback location, destination, owner and expected points. Import transfers the checked vectors in batches without running the encoder. A directory rename publishes the verified target. A retry checks an existing target against the legacy rows or restarts its journaled incomplete upload. Stop on an ownership conflict. Keep the journal and both copies for investigation.

For an **existing installation**, stop all writers, record each active digest and first verify a separate complete backup with the previous code. For each built-in, preserve its original directory intact in a fresh protected location on the same filesystem. Check that the original digest and files still match and that the app’s canonical destination is now vacant. Run the same commands above with the preserved directory as the source and the canonical path as the destination. The destination path contributes to the build identity. Keep it fixed across retries.

If interrupted, keep the app stopped. Inspect the protected source, destination, journal and exact Qdrant owner before retrying. If a destination already exists, verify it and repeat the dry run. Preserve conflicting or failed resources separately. Restart Qdrant with its original volume, verify the active digest in `/search/healthz` and compare lexical, dense and hybrid evidence before proceeding to the next collection.

### Private collections

Set `root` to the offline **copy** of the library and `key` to one collection ID. The app uses `work/library` in its own checkout. The dry run opens the catalog read-only. Migration changes the active digest in that copy only after verification. Resolve pending settings first. If a killed writer left an interrupted catalog, use `library --root "$root" list` on the stopped copy to run normal startup recovery, then repeat the dry run. Retired models remain read-only and keep their original PDFs.

```sh
.venv/bin/python -m backend.cli library --root "$root" migrate "$key" --dry-run
.venv/bin/python -m backend.cli library --root "$root" migrate "$key"
.venv/bin/python -m backend.cli library --root "$root" verify "$key"
.venv/bin/python -m backend.cli library --root "$root" search "$key" --mode hybrid --query 'retrieval timing'
```

Compare counts, settings, membership, rankings and citations before enabling access. Restart Qdrant with the same volume, start a new API process, check `/search/healthz` and repeat searches. A missing collection or failed integrity check disables vector modes. Correct the service or restore a verified copy. Retry deferred cleanup with `library --root "$root" cleanup` only after reviewing detached resources.

### Rollback

Stop writers and reconcile any later imports, removals and settings changes. Never reintroduce a removed document. For a migrated private collection, run the rollback from the new checkout on the offline copy at `root`. Set `legacy_root` to a separate, reconciled copy of the complete pre-v4 library for the old CLI. Verify the restored digest, membership, originals and settings agree before querying it.

```sh
.venv/bin/python -m backend.cli library --root "$root" rollback "$key"
# Check the two offline copies before continuing.
(cd "$legacy" && .venv/bin/python -m backend.cli library --root "$legacy_root" search "$key" --mode hybrid --query 'retrieval timing')
```

Use absolute paths. **Never run the previous app or CLI on a mixed v3/v4 catalog.** Even a search opens the catalog and runs startup recovery. The old cleanup cannot recognize protected v4 rollback builds. For full rollback, keep the v4 copy untouched and restore the complete pre-v4 catalog, matching directories and originals after reconciling every collection.

The rollback verifies the legacy snapshot, vector file, current members and originals before restoring its pointer. If checks fail, keep access disabled and reconcile or rebuild. For a built-in, switch back offline to the previous checkout with its original directory and run `(cd "$legacy" && .venv/bin/python -m backend.cli verify --bundle "work/$bundle")`. Use the compatible code and reconciled catalog together. Repeat the dry run, import and verification before returning to the new version. Retain protected builds, original files and backups until separately approved for cleanup.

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

Continue only after the test endpoint is ready. Build or migrate `demo-dense`, `papers-dense` and `scifact-dense` under `work/` on that endpoint. The following checks run in a subshell so an endpoint or bundle mismatch stops the run and the test flags stay local.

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
