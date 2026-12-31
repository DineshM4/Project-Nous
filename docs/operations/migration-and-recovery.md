# Migrate and restore offline

Use this guide for an existing v3 dense index or a protected rollback copy. For a fresh installation, follow [Run locally](../../README.md#run-locally). Run commands from the repository root with the [pinned Qdrant service](../../compose.yaml) and the matching Python environment.

## Back up before migration

Keep the previous code and data together. Stop the API and CLI writers before copying anything. Record the revision, settings, active digests, membership, Qdrant project, volume and port. Copy the whole library (including hidden files, catalog, builds and originals), built-in indexes, source files and manifests to a protected directory outside `work/`. Include every legacy `documents.npy`. Check file hashes and SQLite integrity on the copy. Keep private paths, IDs and CLI output local.

To back up the matching Qdrant data, stop **only your own** Compose service. With `COMPOSE_PROJECT_NAME` set to that project and `backup` set to a fresh protected directory, run `docker compose stop qdrant`, then `docker cp "$(docker compose ps -aq qdrant):/qdrant/storage/." "$backup/qdrant"`. Verify the copy before restarting the same service. For recovery, use the same pinned image with a fresh project, empty volume and unused loopback port. Run `docker compose create qdrant`, copy the backup into that stopped container with `docker cp "$backup/qdrant/." "$(docker compose ps -aq qdrant):/qdrant/storage"`, then start it and verify each matching build. If no verified backup exists, explicitly rebuild from intact sources into a new destination. Keep the old volume.

## Built-in collections

Work in a **separate checkout** with empty target paths. Set `legacy` to the absolute path of the protected previous checkout. Start the intended Qdrant service and verify its port as above. Use the same source, target and endpoint on retries.

```sh
bundle=demo-dense
.venv/bin/python -m backend.cli migrate --bundle "$legacy/work/$bundle" --out "work/$bundle" --dry-run
.venv/bin/python -m backend.cli migrate --bundle "$legacy/work/$bundle" --out "work/$bundle"
.venv/bin/python -m backend.cli verify --bundle "work/$bundle"
.venv/bin/python -m backend.cli search --bundle "work/$bundle" --mode hybrid --query 'training inference plain text passages'
```

Repeat with `scifact-dense` if present. For the eight papers, [build a full-text index](research-collections.md#full-research-papers) from the original PDFs. The retired excerpt indexes cannot supply the missing pages. Supported lexical v3 indexes need no conversion. A dry run validates the source and reports its digest, rollback location, destination, owner and expected points. Import transfers the checked vectors in batches without running the encoder. A directory rename publishes the verified target. A retry checks an existing target against the legacy rows or restarts its journaled incomplete upload. Stop on an ownership conflict. Keep the journal and both copies for investigation.

For an **existing installation**, stop all writers, record each active digest and first verify a separate complete backup with the previous code. For each built-in, preserve its original directory intact in a fresh protected location on the same filesystem. Check that the original digest and files still match and that the app’s canonical destination is now vacant. Run the same commands above with the preserved directory as the source and the canonical path as the destination. The destination path contributes to the build identity. Keep it fixed across retries.

If interrupted, keep the app stopped. Inspect the protected source, destination, journal and exact Qdrant owner before retrying. If a destination already exists, verify it and repeat the dry run. Preserve conflicting or failed resources separately. Restart Qdrant with its original volume, verify the active digest in `/search/healthz` and compare lexical, dense and hybrid evidence before proceeding to the next collection.

## Private collections

Set `root` to the offline **copy** of the library and `key` to one collection ID. The app uses `work/library` in its own checkout. The dry run opens the catalog read-only. Migration changes the active digest in that copy only after verification. Resolve pending settings first. If a killed writer left an interrupted catalog, use `library --root "$root" list` on the stopped copy to run normal startup recovery, then repeat the dry run. Retired models remain read-only and keep their original PDFs.

```sh
.venv/bin/python -m backend.cli library --root "$root" migrate "$key" --dry-run
.venv/bin/python -m backend.cli library --root "$root" migrate "$key"
.venv/bin/python -m backend.cli library --root "$root" verify "$key"
.venv/bin/python -m backend.cli library --root "$root" search "$key" --mode hybrid --query 'retrieval timing'
```

Compare counts, settings, membership, rankings and citations before enabling access. Restart Qdrant with the same volume, start a new API process, check `/search/healthz` and repeat searches. A missing collection or failed integrity check disables vector modes. Correct the service or restore a verified copy. Retry deferred cleanup with `library --root "$root" cleanup` only after reviewing detached resources.

## Rollback

Stop writers and reconcile any later imports, removals and settings changes. Never reintroduce a removed document. For a migrated private collection, run the rollback from the new checkout on the offline copy at `root`. Set `legacy_root` to a separate, reconciled copy of the complete pre-v4 library for the old CLI. Verify the restored digest, membership, originals and settings agree before querying it.

```sh
.venv/bin/python -m backend.cli library --root "$root" rollback "$key"
# Check the two offline copies before continuing.
(cd "$legacy" && .venv/bin/python -m backend.cli library --root "$legacy_root" search "$key" --mode hybrid --query 'retrieval timing')
```

Use absolute paths. **Never run the previous app or CLI on a mixed v3/v4 catalog.** Even a search opens the catalog and runs startup recovery. The old cleanup cannot recognize protected v4 rollback builds. For full rollback, keep the v4 copy untouched and restore the complete pre-v4 catalog, matching directories and originals after reconciling every collection.

The rollback verifies the legacy snapshot, vector file, current members and originals before restoring its pointer. If checks fail, keep access disabled and reconcile or rebuild. For a built-in, switch back offline to the previous checkout with its original directory and run `(cd "$legacy" && .venv/bin/python -m backend.cli verify --bundle "work/$bundle")`. Use the compatible code and reconciled catalog together. Repeat the dry run, import and verification before returning to the new version. Retain protected builds, original files and backups until separately approved for cleanup.
