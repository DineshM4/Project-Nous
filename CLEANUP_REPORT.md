# Repository cleanup before Phase C

**Ready for Phase C.** The existing v1 comparison and v2 search paths passed their regression checks. No Phase C features were added. The baseline was `d7ea766a69a574979dd76bcab692a9c2069a7fd7`. Work took place on an isolated branch to preserve edits in other checkouts.

## What changed

- **Fixture integrity.** `backend/app.py` accepted a self-consistent index with matching paper IDs even when its source titles differed from those served. The API now compares the verified bundle digest against the expected manifest for either supported selection. Ingestion and the API share `CorpusManifest.snapshot_bytes()` in `ingestion/contracts.py`. Moving `stable_json` there keeps the API independent of PDF parsing and preserves the original bytes.
- **Retired acquisition.** Removed `fetch_raw`, `download_file`, the personal user agent and unused archive, logging and converter imports from `ingestion/ingest_papers.py`. The manifest CLI uses pinned PDFs. The only callers left were in `tests/ingestion/test_legacy_ingest.py`, the sole deleted file. Its nine tests and mock helpers covered unversioned lookup, LaTeX archives and Docling fallback. The active download, TLS fallback, pin and normalization checks remain.
- **Dependencies and pilots.** Removed `arxiv==4.0.1` from the dependency groups and lock. No other package was removed or upgraded. Tests now include the shared PyMuPDF and Requests ingestion group. The optional `parser-pilot` group retains Docling, its core and parse packages, psutil and the torch, torchvision and Transformers pins. The local-model group is unchanged. Removed a stale parser comment and a redundant provider report rewrite in `scripts/phase0/`. The mock probe already saves the report.
- **Navigation.** The [README](README.md) starts with local arbitrary search and distinguishes the fixed comparison demo. [Reproduction notes](docs/reproduction.md) retain data preparation, benchmark limitations, repair results and pilot instructions. Only those new notes and this report gained Markdown ignore exceptions. The source layout and public entry points stay in place.

## Size and tests

Physical lines include comments and blanks in tracked Python, TypeScript, TSX, CSS and HTML. The counts exclude generated files, lockfiles, data, manifests and prose.

| Scope | Before | After | Change |
|---|---:|---:|---:|
| Application and other tools | 3,920 | 3,816 | −104 |
| Phase 0 scripts and archived code | 782 | 780 | −2 |
| Python and browser tests | 2,648 | 2,491 | −157 |
| **Total** | **7,350** | **7,087** | **−263** |

**Python 3.13.7** ran the full suite before and after. All 244 baseline cases passed. All 238 remaining and new cases passed in a clean locked test environment. Both runs emitted five SWIG deprecation warnings. The change is 244 − 9 retired + 2 fixture cases + 1 lexical parity case.

## Verification

| Check | Observed result |
|---|---|
| Fixture regression in `tests/integration/test_api.py` | Both changed-title cases returned 200 before the fix. Now `/healthz`, `/papers` and `/comparisons` return typed 503 errors before generation. Both saved valid indexes still yielded healthy responses and 8 or 12 cells. Existing bundle checks and PDF byte checks remain in force. |
| Quickstart and offline smoke | Rebuilt both fixture formats and ran the README search in a fresh environment. The eight-cell smoke reproduced its citation, abstention, invalid citation and timeout. The Phase 0 mock provider self-test passed. |
| Real bundles | Rebuilt 5,183 SciFact documents and 57 approved PDF passages. Both SQLite files and both bundle manifests matched the saved v2 builds byte for byte. Across v1 and v2 all 57 passage IDs, parent IDs, texts, hashes, pages, revisions, spans and links matched, as did attribution and reuse metadata for all eight papers. |
| Lexical parity | Identical ordered top-five IDs and scores on all 32 paper/question combinations. A permanent synthetic check in `tests/test_retrieval.py` covers three papers and four questions. This measures equivalence only. |
| Historical results | `python -m eval.verify_final` verified the saved configurations, scores and sampled coverage. Both frozen implementation maps and scoring hashes match revision `ef65eea`. No benchmark artifact, frozen hash or result changed. |
| Tooling and browser | Offline lock check and both optional group dry runs succeeded. Frontend build and all 13 Playwright tests passed in Chrome using the existing locked frontend dependencies. |

## Remaining risks and next step

- External scripts importing the removed helpers need the old checkout and lock at `d7ea766`. Parser users must select `parser-pilot`. Rebuild stale fixture indexes if readiness fails. The original two-paper path remains supported.
- Checks ran locally on macOS. Optional Docling and MiniLM execution and Linux hosting were outside this cleanup. Live calls were unnecessary for offline verification and would send data to a provider. The original live benchmark blocker remains.
- Keep both formats and their shared lexical ranking. Fixed vectors and historical comparisons still depend on v1. Leave packing, generation and evaluation contracts intact. Start Phase C separately with the planned retrieval trace and budget checks. Defer UI and relevance work to their scheduled phases.
