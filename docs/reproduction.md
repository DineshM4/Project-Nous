# Reproduction notes

[Quickstart](../README.md#quickstart) · [Developer guide](developer-guide.md) · [Development](#development) · [Search API](#search-api) · [PDFs](#approved-pdfs) · [SciFact](#scifact) · [MiniLM](#offline-minilm-check) · [Qdrant](#qdrant) · [Comparison](#fixture-api)

Run from the repository root. Use **fresh evaluation output directories**. Matching index builds can be repeated. Keep one offline writer per output, let a competing builder finish before retrying, and restart the app after changing registered bundles. Keep inputs and generated results in ignored `raw/` and `work/` directories.

## Development

The reference setup used macOS 26.6.2 arm64, CPython 3.13.5, SQLite 3.47.1 with FTS5, uv 0.13.10, Node 24.18.0 and npm 11.16.0. Use the checked-in locks. Each `uv sync` selects its listed groups. A plain `uv run` can remove optional packages. Use `.venv/bin/python` after syncing the profile you need.

```sh
uv sync --locked --group test
.venv/bin/python -m pytest -q -rs tests
```

The test group includes PDF ingestion and offline provider tests. For browser checks, complete the [quickstart](../README.md#quickstart) and [comparison index](../README.md#comparison-demo) first. Playwright builds the frontend and starts its own loopback server on port 8174. Use installed Chrome as below, or run `(cd frontend && npx playwright install chromium)` once and omit `BROWSER_CHANNEL=chrome`.

```sh
UV_NO_SYNC=1 BROWSER_CHANNEL=chrome npm --prefix frontend test
```

For hot reload, keep the [combined app](../README.md#start-the-app) on port 8000 and run `npm --prefix frontend run dev` in a second terminal. [Vite](../frontend/vite.config.ts) proxies search, comparisons, papers and fixture PDF requests. The optional MiniLM browser test needs [fixture vectors](#offline-minilm-check). The [Qdrant checks](#qdrant) require a real verified service.

## Search API

The combined app serves `/lab`, the comparison screen at `/` and the API. `GET /search/healthz` checks search indexes, while `GET /healthz` checks the v1 comparison fixture. To run search alone, stop the combined app and use `.venv/bin/python -m uvicorn backend.search:app --host 127.0.0.1 --port 8000`. On that app `GET /healthz` checks search. Both search health routes accept `?bundle_id=fixture` to check one alias.

| Corpus | Lexical alias → directory | Dense alias → directory |
|---|---|---|
| Synthetic | `fixture` → `work/demo-lex` | `fixture-dense` → `work/demo-dense` |
| Approved PDFs | `papers-local` → `work/phase-b/papers-lex` | `papers-dense` → `work/papers-dense` |
| SciFact | `scifact` → `work/phase-b/scifact-lex` | `scifact-dense` → `work/scifact-dense` |

`GET /search/catalog` lists available modes and backends. Send `POST /search` with [a JSON request](../experiments/fixture-context.json).

| Field | Meaning and limits |
|---|---|
| `bundle_id`, `query` | Registered alias and 1–1,024 trimmed characters. Lexical search joins literal terms with OR. Punctuation-only queries produce no lexical hits. |
| `document_ids` | Omit for all documents or supply 1–100 known IDs. Repeat `--document-id` on the CLI. |
| `mode`, `dense_backend` | `lexical` by default. For `dense` or `hybrid`, use `numpy` (default), `qdrant-exact` or `qdrant`. Omit the backend for lexical search. |
| `k`, `context_bytes` | Return 1–50 hits (default 10). Allow 13–32,768 bytes including the JSON envelope (default 3,200). |
| `component_depth`, `rrf_constant` | Hybrid only. Each branch returns k–100 candidates (default the larger of k and 20). The constant is 1–1,000 (default 60). |

`results` can be empty, or hits can be present while `context.supplied_ids` is empty. `trial_bytes` measures the attempted envelope. `used_bytes` counts the decoded `context.serialized` string in UTF-8. Retrieval includes the stage timings and final lookup. Packing measures selection and serialization. Both exclude HTTP and rendering. Generation and citation validation are `not_run`.

**Troubleshooting.** For 422 check aliases, filters, mode and bounds. For 503 check the requested alias, run `.venv/bin/python -m backend.indexing verify --bundle work/demo-lex` with the relevant directory and restart. A changed bundle requires a verified replacement. A missing model may leave a dense bundle available for lexical use only. If the API works but `/lab` returns 503, rebuild frontend assets and restart.

## Data and attribution

- **PDFs.** [corpus/manifest.json](../corpus/manifest.json) records versioned sources, pins, authors, change notices, reuse decisions and license evidence, including the separate TeaRAG notice. Retain them with excerpts. Keep original PDFs and full extractions private. Review [PyMuPDF licensing](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright) before packaging the parser.
- **SciFact** (Wadden et al., 2020), distributed through **BEIR** (Thakur et al., 2021). The [upstream notices](https://github.com/allenai/scifact/blob/master/LICENSE.md) reference CC BY 4.0 for claims and annotations and ODC-By 1.0 for the abstract database. The [BEIR mirror](https://huggingface.co/datasets/BeIR/scifact) and [AllenAI dataset card](https://huggingface.co/datasets/allenai/scifact) list different terms. Use the pinned archive locally and review terms before redistributing text, vectors or traces.

## Approved PDFs

The first command checks the cached PDFs. On a fresh machine, omit `--offline` for that command to acquire them from the exact URLs in [the manifest](../corpus/manifest.json). The separate `ingestion.cli build` command always uses local data.

```sh
uv sync --locked --group ingestion
.venv/bin/python -m ingestion.ingest_papers --manifest corpus/manifest.json --offline
.venv/bin/python -m ingestion.cli build --manifest corpus/manifest.json --out work/phase1-release --release
.venv/bin/python -m ingestion.cli verify --bundle work/phase1-release --release
```

The bundle contains a manifest snapshot, `blocks.jsonl` and `report.json`. Release verification rechecks the approved IDs and text hashes against the pinned inputs. For private full extraction, omit `--release` and use a separate directory. Keep original PDFs and full extractions outside distribution.

Build the paper-search index from the verified release. Supply `--data-root` if the pinned PDFs and matching repository manifest live in a different checkout. For synthetic PDFs, use a fixture corpus as the source and its checked-in `--fixture-manifest`.

```sh
.venv/bin/python -m backend.indexing build-lexical --source work/phase1-release --out work/phase-b/papers-lex
.venv/bin/python -m backend.retrieval search --bundle work/phase-b/papers-lex --query "retrofit frozen language model" --document-id 2112.04426v3 --top-k 1
```

The paper locator preserves the PDF revision, one-based physical page and native block spans. Comparison citations use character offsets in normalized text.

## SciFact

Download the [BEIR archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) once. Skip the download if cached. The importer checks the archive and member hashes. It also accepts an extracted directory, but the frozen experiments expect this zip path.

```sh
mkdir -p work/phase-b
curl --fail --location https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip \
  -o work/phase-b/scifact.zip
```

```sh
uv sync --locked
.venv/bin/python -m ingestion.scifact build --input work/phase-b/scifact.zip --out work/phase-b/scifact-lex
.venv/bin/python -m backend.indexing verify --bundle work/phase-b/scifact-lex
.venv/bin/python -m backend.retrieval search --bundle work/phase-b/scifact-lex --query "cell growth" --top-k 3
```

### Lexical benchmark

[Training selection](../experiments/scifact-lex.json) covers 100 queries and 110 positives over all 5,183 documents. Of 809 train IDs, `871` and `1291` repeat the text of test IDs `870` and `1292` respectively. The warning about them is expected. Keep the lowest train ID per distinct remaining query (duplicates 85/86 and 89/90). Sort the 805 eligible IDs by SHA-256 of `seed:qid`, using seed 20261212. Test IDs stay out of tuning.

```sh
.venv/bin/python -m eval.ir run --config experiments/scifact-lex.json --out work/lex-run-01
.venv/bin/python -m eval.ir run --config experiments/scifact-lex.json --out work/lex-run-02
(
  set -e
  for file in run.trec metrics.tsv queries.jsonl; do
    cmp "work/lex-run-01/$file" "work/lex-run-02/$file"
  done
  cmp work/lex-run-01/metrics.tsv eval/scifact-lex/metrics.tsv
  cmp work/lex-run-01/run.trec eval/scifact-lex/run.trec
)
```

Expect silent comparisons, Recall@10 **0.8150** and nDCG@10 **0.7091**. Use only complete manifests. Compare config, bundle, code and lock hashes across repetitions. The [original standalone run](../eval/scifact-lex/manifest.json) measured 13.35 / 21.96 ms p50 / p95 across [300 samples](../eval/scifact-lex/latency.json). Treat timings as host-specific.

**Replay a miss.** Print the first query with zero hits on judged positives. With the app restarted, paste it into **BEIR SciFact** in the Lab with k set to 10.

```sh
.venv/bin/python -c 'import json; print(next(r["query"] for r in map(json.loads, open("work/lex-run-01/queries.jsonl")) if r["metrics"]["hits"] == 0))'
```

For ID 187, `17374970` ranked first. The sole judged positive `16855829` was eligible and matched under a document filter, but missed the unfiltered top 50. A larger context budget cannot repair this ranking.

## Offline MiniLM check

For the small offline check, build `work/demo-lex` with the [synthetic quickstart](../README.md#quickstart) before installing the model group. For SciFact alone, skip the synthetic build and fixture check.

From the repository root, install the optional CPU model group using Python 3.13 and uv 0.13.10. The Linux x86-64 lock selects the official PyTorch CPU wheel.

```sh
uv sync --locked --group local-model
```

For a machine with an empty Hugging Face cache, fetch the pinned snapshot files once. Skip this step if that revision is already cached.

```sh
.venv/bin/hf download sentence-transformers/all-MiniLM-L6-v2 \
  --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
  model.safetensors config.json config_sentence_transformers.json modules.json \
  sentence_bert_config.json 1_Pooling/config.json tokenizer.json tokenizer_config.json \
  special_tokens_map.json vocab.txt
```

Set these variables for offline model work, including the SciFact runs below.

```sh
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

For the optional fixture check, run the builder and query in separate processes.

```sh
.venv/bin/python -m backend.indexing add-dense --from-bundle work/demo-lex --out work/demo-dense
.venv/bin/python -m backend.retrieval search --bundle work/demo-dense --mode dense \
  --query "When does a model retrieve evidence during inference?" --top-k 3
.venv/bin/python -m backend.indexing verify --bundle work/demo-dense
```

Use a fresh output directory for a first build. The second process encodes a new question and returns three ranked passages. Verification rechecks the saved matrix checksum, 384-dimensional float32 shape and finite unit-length rows. The same bundle also works with `--mode hybrid`.

## Compare retrieval modes

Build [SciFact](#scifact) first, then follow [MiniLM setup](#offline-minilm-check) in the same shell. Use the frozen [training](../experiments/scifact-hybrid.json) and [test](../experiments/scifact-test.json) configs. Keep the depth at 20 and RRF constant at 60. Omit `--compare` to run only the configured mode. A [dense-only config](../experiments/scifact-dense.json) is also available.

```sh
.venv/bin/python -m backend.indexing add-dense --from-bundle work/phase-b/scifact-lex --out work/scifact-dense
.venv/bin/python -m backend.indexing verify --bundle work/scifact-dense
.venv/bin/python -m eval.ir run --compare --config experiments/scifact-hybrid.json --out work/local-train
.venv/bin/python -m eval.ir run --compare --config experiments/scifact-test.json --out work/local-test
(
  set -e
  for split in train test; do
    for mode in lexical dense hybrid; do
      for file in metrics.tsv run.trec; do
        cmp "work/local-$split/$mode/$file" "eval/scifact-local/$split/$mode/$file"
      done
    done
  done
)
```

| [Frozen runs](../eval/scifact-local) | Train Recall@10 / nDCG@10 | Test Recall@10 / nDCG@10 |
|---|---:|---:|
| Lexical | 0.8150 / 0.7091 | 0.7956 / 0.6683 |
| Dense | 0.8250 / 0.7269 | 0.7833 / 0.6451 |
| Hybrid | 0.8850 / 0.7700 | 0.8393 / 0.6957 |

The test split has 300 queries and 339 positives. Train and test selections share 37 judged documents but no exact query text. Treat subsequent test replays as regressions. After ten excluded warmups per mode, three serial passes rotate mode order for each pass. Expect 300 train and 900 test samples per mode. The [clean replay](../eval/scifact-local/replay.json) recorded different SQLite bytes between 3.47.1 and 3.50.4 with the same row map, matrix, rankings and scores. Compare UI digests with your local manifest.

### Independent scoring

[check_ir.py](../eval/check_ir.py) verifies the toy fixture and the chosen run against the original split with absolute tolerance `1e-12`. Substitute `work/lex-run-01` or any mode directory. TREC scores use `11 - rank` to preserve ordering. Local `queries.jsonl` keeps query text and original scores. The check requires a separate cached or downloadable environment.

```sh
uv run --no-project --python 3.13 --with ir-measures==0.4.3 --with pytrec-eval-terrier==0.5.11 \
  python -m eval.check_ir work/local-test/hybrid
```

### Replay query 3

Restart the [combined app](../README.md#start-the-app) with the model group active. From another terminal print the claim, then paste it into **BEIR SciFact + MiniLM**. Compare **Lexical** and **Hybrid RRF** with NumPy, k 10, depth 20 and constant 60.

```sh
.venv/bin/python -c 'import json; print(next(r["query"] for r in map(json.loads, open("work/local-test/hybrid/queries.jsonl")) if r["qid"] == "3"))'
```

Judged document `14717500` scored `1/61 + 1/63 = 0.032266` from ranks 1 and 3. Document `2739854` scored `1/62 + 1/61 = 0.032522` from ranks 2 and 1. The judged hit dropped to second even though it was first lexically. Recall stayed at 1 and nDCG fell from 1 to 0.6309.

## Qdrant

Use a verified `work/scifact-dense` and the offline model settings above. Docker Compose binds the [pinned image](../compose.yaml) to loopback port 6333. Its named volume survives a stop. Build from the same checkout as the server with one writer per collection.

```sh
uv sync --locked --group test --group local-model --group qdrant
docker compose up -d qdrant
.venv/bin/python -m backend.qdrant_index build --bundle work/scifact-dense
.venv/bin/python -m backend.retrieval search --bundle work/scifact-dense --mode dense \
  --dense-backend qdrant-exact --query "cell growth"
```

Restart the app and select **BEIR SciFact + MiniLM**, **Dense** or **Hybrid RRF**, then choose the backend. Retry an interrupted build with the same command. For a stale publication append `--rebuild` to withdraw readiness and replay the canonical vectors. The catalog hides an unavailable projection. Explicit Qdrant requests fail with 503. Select NumPy to continue.

### Neighbor fidelity and latency

The opt-in test creates and removes an isolated collection. Run the [benchmark](../experiments/qdrant.json) on an otherwise idle service. For full browser coverage also prepare both [synthetic indexes](../README.md#comparison-demo), the optional [fixture vectors](#offline-minilm-check), frontend assets and Chrome.

```sh
NOUS_QDRANT_TEST=1 .venv/bin/python -m pytest -q tests/integration/test_qdrant.py
.venv/bin/python -m eval.qdrant_benchmark --config experiments/qdrant.json --out work/qdrant-run-01
UV_NO_SYNC=1 NOUS_QDRANT_TEST=1 BROWSER_CHANNEL=chrome npm --prefix frontend test
docker compose stop qdrant
```

Check `summary.json` for completion, publication, workload, version and sample hashes. The [archived experiment](../eval/scifact-qdrant/threshold-256.json) predates the current completion checks. It used 100 train queries, ten warmups per variant and 300 serial samples per variant. Each pair is p50 / p95. Qdrant exact matched NumPy within 0.00001 on both workloads. There were no cutoff ties, errors or underfills.

| Backend | All 5,183 overlap | Search ms | 80 eligible overlap | Filtered search ms | Full unfiltered request ms |
|---|---:|---:|---:|---:|---:|
| NumPy exact | 100% | 1.50 / 1.81 | 100% | 0.08 / 0.17 | 7.59 / 8.67 |
| Qdrant exact | 100% | 1.60 / 1.99 | 100% | 1.24 / 2.28 | 21.37 / 23.70 |
| Qdrant ef 16 | 93.5% | 1.26 / 1.63 | 100% | 1.25 / 2.15 | — |
| Qdrant ef 64 | 99.1% | 1.27 / 1.51 | 100% | 1.24 / 2.05 | 21.23 / 23.18 |

Lookup used identical precomputed vectors and included serialization and loopback REST for Qdrant. Full requests included encoding, readiness, retrieval, fetch, packing and response serialization through FastAPI TestClient. The additional service calls outweighed the small lookup advantage. Server-only timing was unavailable.

Qdrant 1.18.2 used HNSW m 16, construction ef 100, a 64 KiB indexing threshold and a 256 KiB full-scan threshold. Counters showed 600 unfiltered HNSW searches across the two breadths. The first 80 documents in frozen row order selected 1.54% of the corpus. All 600 filtered default searches used `filtered_small_cardinality`. The [earlier 10 KiB threshold](../eval/scifact-qdrant/threshold-10.json) yielded only 2.5% filtered overlap. Independent graph builds can differ.

## Fixture API

Start the local service using the [comparison demo instructions](../README.md#comparison-demo). In another terminal, try the following requests.

```sh
curl --fail http://127.0.0.1:8000/healthz
curl --fail http://127.0.0.1:8000/papers
curl -i http://127.0.0.1:8000/comparisons -H 'Content-Type: application/json' \
  -d '{"paper_version_ids":["synthetic-alpha-v1","synthetic-beta-v1"]}'
```

Each response carries a server-generated `X-Request-ID` and `X-Nous-Mode: fixture`. The complete example returns four supported cells per selected paper. Set `NOUS_FIXTURE_EXAMPLE=abstention` or `NOUS_FIXTURE_EXAMPLE=invalid-citation` when starting the service to exercise missing evidence or a 502 validation error. All three examples use local retrieval and citation validation without credentials.

A fixture index must match the canonical manifest for all three papers or the original two-paper selection. If readiness returns 503 after a fixture change, preserve the old build elsewhere and rebuild the corpus and index at the documented paths. The default index path is `work/ui-fixture-index`. Existing two-paper setups can still use `work/comparison-fixture-index` when the default is absent.

Run the two fixture evaluations without a provider key using the same index. Choose new output paths on rerun.

```sh
.venv/bin/python -m eval.run retrieval --split fixture --bundle work/ui-fixture-index --out work/fixture-retrieval
.venv/bin/python -m eval.run comparison --split fixture --bundle work/ui-fixture-index --out work/fixture-comparison
```

## Fixed-query comparison

The offline walkthrough rebuilds a temporary index, checks a supplied citation and demonstrates withholding, an invalid reference and a simulated timeout. It uses a deterministic 64-dimensional fixture encoder.

```sh
uv run --locked --group ingestion python -m backend.smoke fixture
```

The real v1 release uses 768-dimensional Gemini embeddings and four stored query vectors. Reuse the original `work/phase2-release` for historical measurements. A fresh build requires the approved PDF release above and **sends text to Gemini**. It prompts for a Free-project key in a terminal. Only run it with permission to send the approved passages. A new provider build may yield different vectors.

```sh
uv run --locked --group ingestion --group provider python -m backend.indexing build \
  --blocks work/phase1-release/blocks.jsonl --out work/phase2-release --embedding gemini
```

With the release index already present, verification, inspection and development scoring work offline. `eval.cases` checks both splits. Use its worksheet for an independent review. Change `--mode` to `lexical` or `hybrid` for the other fixed-query rankings.

```sh
uv run --locked python -m backend.indexing verify --bundle work/phase2-release --embedding gemini
uv run --locked python -m backend.retrieval inspect --bundle work/phase2-release \
  --paper-id 2112.04426v3 --dimension retrieval_timing --mode dense
uv run --locked python -m eval.cases --worksheet development --out work/development-review.json
uv run --locked python -m eval.run retrieval --split dev --bundle work/phase2-release --out work/dev-new
```

Use a fresh output directory for each run. This replaces the old `eval.score_context` command. Read `summary.json` for totals and `records.jsonl` for per-paper scores. Each dimension reports groups in its ranking, those retained from that ranking after packing, and those supplied by any dimension. Keep the records private because they include passage text.

Dense supplied complete evidence for 12 of 16 development tasks and became the comparison default. To make **one live generation request** with an approved Free-project key, run the following command in a terminal.

```sh
uv run --locked --group ingestion --group provider python -m backend.smoke live
```

The command verifies the pinned sources, prompts for the Free-project Gemini key with input hidden, and submits approved RETRO and Self-RAG passages. It writes a redacted report under `work/phase3-smoke/` with the supplied IDs and spans, outcome, timing, and available token usage. A failed comparison exits with a nonzero status.

## Held-out benchmark and live release blocker

On four held-out papers, dense and hybrid supplied complete evidence for 9 of 15 answerable tasks each. Lexical supplied 7. Only 13 of 20 gold groups had an approved passage in the index. All three modes found those 13 in the top five.

The [frozen benchmark](../eval/phase5/final_results.json) blocked live release. Gemini returned valid matrices for only **3 of 20** requests. All eight triples failed. Only one shared case yielded claims to grade. Labels and judgments were AI-reviewed. See the [sampling design](../eval/phase5/development_decision.json) for limitations.

With the original private `phase5-final/` and `phase5-review/` directories in `work/`, check scores and sample coverage offline.

```sh
uv run --locked python -m eval.verify_final --work work
```

To reproduce the original execution, use revision `ef65eea` and matching private inputs. Preserve the [retrieval](../eval/phase5/final_retrieval.json) and [comparison](../eval/phase5/final_comparison.json) freezes. The runner checks code and configuration hashes.

### Live generation repair

A development triple hit the 1,600-token output cap. The revised prompt and 3,200-token reserve within the 16,384-unit total produced four complete matrices on exposed cases. The [repair checks](../eval/phase5/generation_repair.json) leave the original held-out scores unchanged. The cause of four earlier provider failures remains unknown.

With the original pinned PDFs, verified release bundles, and approved Free-project key, run the two development comparisons from the repository root. If the private data is in another checkout, pass its repository root with `--data-root`.

```sh
uv run --locked --group ingestion --group provider python -m backend.smoke live-check --data-root /path/to/Project-Nous
```

## Historical references

The pre-C [cleanup report](https://github.com/DineshM4/Project-Nous/blob/69460d716524cbb2559a229c3b9d6a0cc538e9bd/CLEANUP_REPORT.md), [earlier measurements](https://github.com/DineshM4/Project-Nous/blob/69460d716524cbb2559a229c3b9d6a0cc538e9bd/README.md) and [retired two-document MiniLM probe results](https://github.com/DineshM4/Project-Nous/blob/69460d716524cbb2559a229c3b9d6a0cc538e9bd/docs/reproduction.md#historical-two-document-probe) are preserved in Git. For current commands, omit the former `--offline` on `ingestion.cli build`, `--encoder minilm` on `backend.indexing add-dense` and `--top-k 5` on `eval.run retrieval`. Acquisition still supports `--offline`. Search and inspect still accept `--top-k`.

## Historical parser and provider pilots

Current PDF builds use PyMuPDF. The [pilot manifest](phase0/pilot-manifest.json), [parser measurements](phase0/parser-runs.json), [spot checks](phase0/parser-spotchecks.json), [offline provider checks](phase0/provider-offline-checks.json) and [original SDK requirements](phase0/provider-pilot-requirements.txt) preserve the Phase 0 evidence.

The retired pilot scripts and their lock are available at `a1289bbdc3c09bcb4dde57046329ae6da12ed53e`. From the repository root, export that revision to a separate directory and run its mock provider check with Python 3.13 and uv 0.13.10. This check sends no provider requests.

```sh
history_dir=$(mktemp -d)
git archive a1289bbdc3c09bcb4dde57046329ae6da12ed53e | tar -x -C "$history_dir"
(cd "$history_dir" && uv run --locked --group provider python scripts/phase0/provider_probe.py --self-test --output work/provider-check)
```

For the parser experiments, follow the exported `docs/reproduction.md` in that directory. Supply the pinned PDFs under `raw/phase0/` separately. Docling needs macOS ARM64, cached model files and the historical process supervisor with batches of at most ten pages. Keep the recorded run names for the spot checks.

The same revision contains the earlier `docs/archive/parse_and_chunk.py` and requirements. That chunker expects legacy JSON and a LangChain splitter absent from the archived requirements. Its environment is incomplete. For the earlier LaTeX-first acquisition helpers, use revision `d7ea766` with its own lock.
