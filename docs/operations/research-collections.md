# Build the optional research collections

The [synthetic demo](../../README.md#try-it) runs without either dataset. Explore and Retrieval Lab search the full text of eight research PDFs by default when the collection is installed. SciFact lets you search scientific claims against titles and abstracts.

Run commands from the repository root after [local setup](../../README.md#run-locally). Stop the API before building. Start in a separate checkout with empty output paths. If you already have a v3 dense index, use [migration and recovery](migration-and-recovery.md). Keep downloaded inputs and generated bundles local.

## Full research papers

The [paper manifest](../../corpus/manifest.json) pins the eight PDF revisions. The full-text build uses the extractable text on all 203 pages, including appendices. Each result retains its original page and text locations. Scanned images without a text layer are outside this index.

**Upgrading from an excerpt index?** Keep the old files. Start with the offline check if the PDFs are already in `raw/`. The new paths below let the full-text and evaluation indexes coexist.

```sh
.venv/bin/python -m backend.cli fetch-papers
.venv/bin/python -m backend.cli fetch-papers --offline
.venv/bin/python -m backend.cli build papers --out work/papers-full-lex
.venv/bin/python -m backend.cli verify --bundle work/papers-full-lex
```

If a pin fails, check the revision and file contents before continuing. Restart the API for keyword search or continue to [dense and hybrid search](#dense-and-hybrid-search). The app loads the full-text dense index first and falls back to the full-text lexical index. Explore and Lab use the same active index.

## Previous excerpt indexes

The old 57-excerpt benchmark is archived. Nous rejects those indexes, including when given their paths on the command line. Build from the pinned PDFs above to cover the full papers. Previously reported results describe the earlier benchmark. Keep full-text indexes and unredacted exports local.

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
.venv/bin/python -m backend.cli add-dense --from-bundle work/papers-full-lex --out work/papers-full-dense
.venv/bin/python -m backend.cli verify --bundle work/papers-full-dense
.venv/bin/python -m backend.cli add-dense --from-bundle work/phase-b/scifact-lex --out work/scifact-dense
.venv/bin/python -m backend.cli verify --bundle work/scifact-dense
```

Restart the API with the same Qdrant settings. Check [search health](http://127.0.0.1:8000/search/healthz) for `papers` or `scifact`, then select the collection in Explore. Both collections enable the [browser comparison](../../frontend/tests/search.spec.ts) of full papers and SciFact records. The full live suite also needs the dense synthetic demo, Docling, BGE-base and the reranker.

Current dense builds split long inputs. The [historical SciFact results](../../eval/scifact-local/test) used whole records and serve as a record of that earlier experiment.
