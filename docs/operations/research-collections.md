# Build the optional research collections

The [synthetic demo](../../README.md#try-it) runs without either dataset. Approved Papers lets you inspect passages from eight papers. SciFact lets you search scientific claims against titles and abstracts.

Run commands from the repository root after [local setup](../../README.md#run-locally). Stop the API before building. Start in a separate checkout with empty output paths. If you already have a v3 dense index, use [migration and recovery](migration-and-recovery.md). Keep downloaded inputs and generated bundles local.

## Approved Papers

The [paper manifest](../../corpus/manifest.json) pins the PDF revisions and the blocks approved for reuse. Fetch the originals once, then check the cache and build the lexical index.

```sh
.venv/bin/python -m backend.cli fetch-papers
.venv/bin/python -m backend.cli fetch-papers --offline
.venv/bin/python -m backend.cli build papers --out work/phase-b/papers-lex
.venv/bin/python -m backend.cli verify --bundle work/phase-b/papers-lex
```

If the PDFs are already in `raw/`, start with the offline check. If a pin fails, check the revision and file contents before continuing. The builder verifies the approved text again during extraction.

## SciFact

Use the [BEIR distribution](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) of SciFact. The [reader](../../ingestion/scifact.py) checks the ZIP digest and each required input before indexing. Review the [dataset notices](https://github.com/allenai/scifact/blob/master/LICENSE.md) before redistribution.

```sh
mkdir -p work/phase-b
curl -fL --retry 3 --output work/phase-b/scifact.zip https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
.venv/bin/python -m backend.cli build scifact --input work/phase-b/scifact.zip --out work/phase-b/scifact-lex
.venv/bin/python -m backend.cli verify --bundle work/phase-b/scifact-lex
```

Skip the download if the archive is already present. You can also pass the extracted directory containing `corpus.jsonl`, `queries.jsonl` and `qrels/` to `--input`. For lexical search alone, restart the API now.

## Dense and hybrid search

Cache the pinned MiniLM files and start Qdrant as described in [Run locally](../../README.md#run-locally). Confirm that the port belongs to the intended Compose project. For tests, use the [disposable Qdrant setup](../../README.md#local-tests) and keep its environment variables set in this shell. Run only the pair of commands for each collection you built.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python -m backend.cli add-dense --from-bundle work/phase-b/papers-lex --out work/papers-dense
.venv/bin/python -m backend.cli verify --bundle work/papers-dense
.venv/bin/python -m backend.cli add-dense --from-bundle work/phase-b/scifact-lex --out work/scifact-dense
.venv/bin/python -m backend.cli verify --bundle work/scifact-dense
```

Restart the API with the same Qdrant settings. Check [search health](http://127.0.0.1:8000/search/healthz) for `papers` or `scifact`, then select the collection in Explore. Both collections enable the [browser comparison](../../frontend/tests/search.spec.ts) of approved excerpts and SciFact records. The full live suite also needs the dense synthetic demo, Docling, BGE-base and the reranker.

Current dense builds split long inputs. The [historical SciFact results](../../eval/scifact-local/test) used whole records and serve as a record of that earlier experiment.
