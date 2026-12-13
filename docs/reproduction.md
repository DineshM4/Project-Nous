# Reproduction notes

Run commands from the repository root with the toolchain in the [README](../README.md). Keep downloaded inputs, generated indexes, worksheets and text-bearing results in ignored local directories. Each experiment below is independent unless a prerequisite is specified.

## SciFact

Build a v2 lexical bundle from the official BEIR SciFact zip or its extracted `scifact/` directory. The importer checks pinned SHA-256 values for the input files, validates train/test judgments and records their counts. Store the downloaded dataset, indexes and text-bearing results under the ignored `work/` directory. Use this dataset locally for benchmarking. [BEIR SciFact archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) · [Upstream notices](https://github.com/allenai/scifact/blob/master/LICENSE.md)

```sh
uv run --locked python -m ingestion.scifact build --input work/phase-b/scifact.zip --out work/phase-b/scifact-lex
uv run --locked python -m backend.indexing verify --bundle work/phase-b/scifact-lex
uv run --locked python -m backend.retrieval search --bundle work/phase-b/scifact-lex --query "cell growth" --top-k 3
```

**Keep test queries out of tuning.** The pinned archive has 809 train and 300 test query IDs. Train IDs `871` and `1291` repeat the exact text of test IDs `870` and `1292`, respectively, and share judged documents. The importer warns about these train IDs and preserves the official counts. Exclude both from development selection. Within train, `85`/`86` and `89`/`90` also repeat text.

Each passage joins title and abstract with a newline. Its locator stores half-open Unicode character ranges for each field. Judgments refer to the original document ID. Import counts alone say nothing about ranking quality.

## Approved PDFs

The first command checks the cached PDFs. On a fresh machine, omit `--offline` for that command to acquire them from the exact URLs in [the manifest](../corpus/manifest.json). Subsequent steps use local data.

```sh
uv run --locked --group ingestion python -m ingestion.ingest_papers --manifest corpus/manifest.json --offline
uv run --locked --group ingestion python -m ingestion.cli build --manifest corpus/manifest.json --out work/phase1-release --offline --release
uv run --locked --group ingestion python -m ingestion.cli verify --bundle work/phase1-release --release
```

The bundle contains a manifest snapshot, `blocks.jsonl` and `report.json`. Release verification rechecks the approved IDs and text hashes against the pinned inputs. For private full extraction, omit `--release` and use a separate directory. Keep original PDFs and full extractions outside distribution.

Build the paper-search bundle from a verified Phase 1 release. Supply `--data-root` if the pinned PDFs and matching repository manifest live in a different checkout. For synthetic PDFs, use a Phase 1 fixture bundle as the source and its checked-in `--fixture-manifest`.

```sh
uv run --locked --group ingestion python -m backend.indexing build-lexical --source work/phase1-release --out work/phase-b/papers-lex
uv run --locked python -m backend.retrieval search --bundle work/phase-b/papers-lex --query "retrofit frozen language model" --document-id 2112.04426v3 --top-k 1
```

The paper locator preserves the PDF revision, one-based physical page and native block spans. Comparison citations use character offsets in normalized text.

## Fixture API

Start the local service using the [comparison demo instructions](../README.md#run-the-comparison-demo). In another terminal, try the following requests.

```sh
curl --fail http://localhost:8000/healthz
curl --fail http://localhost:8000/papers
curl -i http://localhost:8000/comparisons -H 'Content-Type: application/json' \
  -d '{"paper_version_ids":["synthetic-alpha-v1","synthetic-beta-v1"]}'
```

Each response carries a server-generated `X-Request-ID` and `X-Nous-Mode: fixture`. The complete example returns four supported cells per selected paper. Set `NOUS_FIXTURE_EXAMPLE=abstention` or `NOUS_FIXTURE_EXAMPLE=invalid-citation` when starting the service to exercise missing evidence or a 502 validation error. All three examples use local retrieval and citation validation without credentials.

A fixture index must match the canonical manifest for all three papers or the original two-paper selection. If readiness returns 503 after a fixture change, preserve the old build elsewhere and rebuild the corpus and index at the documented paths. The default index path is `work/ui-fixture-index`. Existing two-paper setups can still use `work/comparison-fixture-index` when the default is absent.

For focused checks run `uv run --locked --group test python -m pytest -q tests/test_api.py tests/integration/test_api.py`. The [browser suite](../frontend/tests/) also exercises same-origin reload, late responses, error states and keyboard navigation.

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

With the release index already present, verification, inspection and development scoring work offline. Change `--mode` to `lexical` or `hybrid` for the other fixed-query rankings.

```sh
uv run --locked python -m backend.indexing verify --bundle work/phase2-release --embedding gemini
uv run --locked python -m backend.retrieval inspect --bundle work/phase2-release \
  --paper-id 2112.04426v3 --dimension retrieval_timing --mode dense
uv run --locked python -m eval.score_context --bundle work/phase2-release
```

Dense supplied complete evidence for 12 of 16 development tasks and became the comparison default. To make **one live generation request** with an approved Free-project key, run the following command in a terminal.

```sh
uv run --locked --group ingestion --group provider python -m backend.smoke live
```

The command verifies the pinned sources, prompts for the Free-project Gemini key with input hidden, and submits approved RETRO and Self-RAG passages. It writes a redacted report under `work/phase3-smoke/` with the supplied IDs and spans, outcome, timing, and available token usage. A failed comparison exits with a nonzero status.

## Held-out benchmark and live release blocker

On four held-out papers, dense retrieval supplied all labeled evidence for 9 of 15 answerable tasks, tied with hybrid and ahead of lexical at 7/15. All three modes found 13 of 20 gold groups in the top five. The full normalized extraction contained all 20, and the approved release index contained a labeled alternative for 13.

**The frozen benchmark blocked live release at commit `614165f`.** Only 3 of 20 Gemini comparisons produced valid matrices (2/10 lexical, 1/10 dense). All eight three-paper attempts failed. Thirteen invalid outputs reported 1,581–1,584 candidate tokens under a 1,600-token cap. Four provider failures had unknown usage. The records do not establish the underlying causes.

The paired sample contained 16 cell positions per variant. Twelve per variant were lost to request errors. One shared case yielded all six graded claims. Five had full citation support, one was partially supported, and both variants answered one of six source-absent positions with a valid abstention. Both selected synthesis cases failed under both modes. Source labels and claim judgments were AI-reviewed. [Measured results, grading verdicts and open blocker](../eval/phase5/final_results.json) · [Development selection and sampling design](../eval/phase5/development_decision.json)

With the original private artifacts, `uv run --locked python -m eval.verify_final --work /path/to/work` checks the frozen configurations, scores and sampled claim coverage offline.

The offline verifier expects `phase5-final/` and `phase5-review/` under the supplied work directory. It audits saved artifacts. Re-executing the original experiment requires the frozen code at `ef65eea` and the matching private inputs. The runner checks implementation and configuration hashes. Use a fresh output directory for any new run and keep both [retrieval](../eval/phase5/final_retrieval.json) and [comparison](../eval/phase5/final_comparison.json) freezes unchanged.

### Live generation repair

Gemini returned `MAX_TOKENS` when the original three-paper development request ran out of its 1,600-token allowance. The service now reserves up to 3,200 output tokens and asks for one short answer per dimension. It still checks the serialized SDK request plus the output reserve against the 16,384-unit limit and makes one attempt per comparison. Diagnostics retain the finish category or HTTP status when available. The public error envelope carries the request ID.

The repaired dense configuration returned complete eight- and twelve-cell matrices on the development pair and triple and on two previously failing, exposed benchmark cases. All 45 citation references across the four repaired responses resolved to supplied same-paper evidence. The original four generic provider failures did not recur and lack enough diagnostic data for attribution. The original benchmark scores remain the held-out measurement. [Before/after results](../eval/phase5/generation_repair.json)

With the original pinned PDFs, verified release bundles, and approved Free-project key, run the two development comparisons from the repository root. If the private data is in another checkout, pass its repository root with `--data-root`.

```sh
uv run --locked --group ingestion --group provider python -m backend.smoke live-check --data-root /path/to/Project-Nous
```

## Offline MiniLM check

From the repository root, install the optional CPU model group using Python 3.13 and uv 0.13.10. It shares the existing NumPy, torch and Transformers pins with the macOS parser pilot. The model group skips Docling and torchvision. The optional provider group supplies the Gemini SDK for legacy live commands. The Linux x86-64 lock selects the official PyTorch CPU wheel.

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

Run the commands below in one shell. The first Python process encodes two documents and exits. The second loads the pinned encoder again, encodes a new question and scores the saved vectors. Set a fresh output directory each time. Both runs check for finite, 384-dimensional, unit-length float32 vectors.

```sh
probe_dir=$(mktemp -d)
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
.venv/bin/python scripts/minilm_smoke.py "$probe_dir/documents.npy"
.venv/bin/python scripts/minilm_smoke.py "$probe_dir/documents.npy" \
  --query 'Which passage describes how to find useful excerpts for a reader’s question?'
```

On December 11, 2026 the baseline at `81dc07b` passed all 219 Python tests and rebuilt the keyless eight-cell fixture. The first Alpha citation matched characters [0, 62) of the canonical block and the text on physical PDF page 1. That passage ranked first for the timing question in both lexical and fixture-dense search.

The local-model check used macOS 26.6.2 ARM64, CPython 3.13.7, Sentence Transformers 6.3.0, torch 2.13.0, Transformers 5.8.1 and NumPy 2.5.1. The weights had SHA-256 `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`. The fresh query scored the search and bread passages 0.4918 and −0.0256 respectively. The persisted document matrix was identical before and after the query. The measured processes also rejected Python socket connections, DNS resolution and datagram sends.

| One observed run, local cached weights | Document process | Fresh query process |
|---|---:|---:|
| Wall time including imports and exit | 6.480 s | 5.842 s |
| Model constructor after imports | 0.093 s | 0.059 s |
| Encode, vector check and file I/O | 0.125 s | 0.016 s |
| Peak process RSS | 446.4 MiB | 469.1 MiB |

OS caches were warm. These timings describe one smoke run. The Linux x86-64 CPython 3.13 CPU package set passed a locked install dry run. Linux inference and application hosting remain unverified.

## Historical parser and provider pilots

[Phase 0 scripts](../scripts/phase0/) reproduce isolated experiments. See the [pilot manifest](phase0/pilot-manifest.json), [parser measurements](phase0/parser-runs.json), [spot checks](phase0/parser-spotchecks.json) and [offline provider checks](phase0/provider-offline-checks.json). The parser pilot uses its own optional dependency group. Docling pins apply on macOS ARM64. Running the Docling worker also requires cached model files. The provider self-test uses a mock transport.

```sh
uv run --locked --group provider python scripts/phase0/provider_probe.py --self-test --output work/provider-check
uv run --locked --group parser-pilot python scripts/phase0/parser_probe.py \
  --parser pymupdf --paper 2112.04426v3 --output parsed/phase0/nous-pymupdf-2112.04426v3-full-1
```

Use new output directories, the pilot PDFs under `raw/phase0/` and the recorded run names. After preparing the full set of parser outputs, run `uv run --locked --group parser-pilot python scripts/phase0/review_parser_probe.py --runs-root parsed/phase0 --output work/parser-spotchecks.json`. Run Docling in supervised batches of at most ten pages. The [provider requirements](phase0/provider-pilot-requirements.txt) record the original SDK environment.

The [archived chunker and requirements](archive/) describe an earlier design. The unversioned files in `raw/legacy/` are historical. For the former LaTeX-first acquisition helpers and their nine mocked tests, use revision `d7ea766` with its own lock. Current builds use pinned PDFs and PyMuPDF.
