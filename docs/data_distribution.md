# Downloading and publishing prepared data

The dataset is attached to the private GitHub repository's
[data-2026-09-19-v1 release](https://github.com/is-ada/10718-CWZZ-project/releases/tag/data-2026-09-19-v1).
Code, documentation, quality reports, and a complete checksum manifest live in Git.
Large binary tables live in the release, under the same repository access controls.

GitHub supports release attachments below 2 GiB each, without a total-release or
download-bandwidth limit; see [GitHub's release documentation](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases).
This snapshot uses 24 data bundles plus `manifest.json` and `SHA256SUMS`. No Git LFS
installation, external storage account, or storage credentials are required.

| Bundle | Contents | Needed for |
|---|---|---|
| `cwzz-features-YYYY.tar.gz`, 2016–2026 | Monthly booking and travel-day features, separate labels | Non-ML and ML baselines using the prepared reference snapshots |
| `cwzz-history-YYYY.tar.gz`, 2015–2026 | Cleaned flight/weather Parquet and their processing reports | Recomputing features at selected booking times |
| `cwzz-metadata.tar.gz` | Airport mapping, feature schema, LLM examples, booking-query example and CSV preview | Both profiles |
| `manifest.json` | Per-bundle and per-file sizes, SHA-256 digests, relative paths, source snapshot identifiers | Integrity and reproducibility |
| `SHA256SUMS` | Checksums of all data bundles and the release manifest | Manual attachment verification |

There are 9,554 restored files, covering all of `data/processed/` and `data/interim/`:
63,052,725 flights and 49,422,311 weather observations. Compressed download size is
13.21 GiB; restored size is 13.35 GiB. Parquet is already compressed, so the outer
gzip archive primarily groups files for distribution. Original BTS ZIPs and NOAA
CSVs can be reproduced from the publisher URLs and are not mirrored in this release.
Local logs and the machine-specific DuckDB catalog are not included.

After setting up Python as described in README:

```bash
python scripts/download_prepared_data.py
python scripts/download_prepared_data.py --verify-only
```

The downloader authenticates using `GH_TOKEN` / `GITHUB_TOKEN` when supplied,
otherwise the configured Git HTTPS credential helper. The credential must have
read access to this private repository; a fine-grained token needs repository
Contents read permission. An SSH key alone is not an HTTPS API credential.
No token belongs in the manifest, command arguments, tracked files, or release notes.
For a public fork/release, authentication is optional.

The default `--profile all` restores every prepared table and rebuilds
`data/flight_delay.duckdb`. A smaller fixed-snapshot installation is available:

```bash
python scripts/download_prepared_data.py --profile models
python scripts/download_prepared_data.py --profile models --verify-only
```

`models` includes all yearly feature/label bundles and metadata, but not history.
It supports `load_dataset` and `iter_batches`; `build_booking_dataset` requires
the `all` profile. Run the default command later to add the missing history.
The full catalog contains the normalized-flight, weather, airports, labels,
feature, and joined-dataset views. The smaller profile creates the three views
required by the fixed-snapshot loaders.

Downloads use a temporary cache under `data/.release-cache/`, resume byte ranges
when supported, verify the archive digest, reject unexpected archive members,
then check every extracted file against the committed manifest. Completed files
are installed atomically. Correct existing files are reused; modified files are
not overwritten. Use `--data-dir /path/to/a/new/dataset` when keeping another
snapshot. The cache archive is removed after extraction unless `--keep-archives`
is specified. At least 16 GiB free space is recommended for the complete snapshot.

The manifest committed at
[`data/releases/data-2026-09-19-v1.json`](../data/releases/data-2026-09-19-v1.json)
is the integrity reference. The release attachment has identical bytes. To pin an
experiment, record the repository commit, data release tag, and booking-query
configuration. Restoring files does not change the availability assumptions or
leakage controls documented in the data guide.

Maintainers can create another snapshot with these commands, substituting a new
tag and updating the default release constant for a new default dataset:

```bash
python scripts/package_data_release.py --tag data-YYYY-MM-DD-vN
python scripts/publish_data_release.py --tag data-YYYY-MM-DD-vN
# Commit and push the code and data/releases/<tag>.json to origin/main.
python scripts/publish_data_release.py --tag data-YYYY-MM-DD-vN --publish
```

The first publishing command creates or resumes a draft and verifies GitHub's
SHA-256 digest for every uploaded asset. The final command publishes only after
the complete inventory matches and the local commit is on `origin/main`.
Published snapshots are not overwritten. Source processing must finish before
packaging; source changes during packaging cause an error.
