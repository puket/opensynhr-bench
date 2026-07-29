# Generation Manifest and Reproducibility Evidence

## Purpose

Issue #8 adds a deterministic, schema-validated manifest for every generated
OpenSynHR-Bench dataset instance. The manifest binds a named dataset instance
to its configuration bundle, canonical Parquet files, row counts, benchmark
version, generator version, scenario, edition, root seed, and notice-buffer
policy.

## Canonical output

The default mini workflow creates:

- `generation_manifest.json`
- `generation_manifest_verification.json`

The manifest conforms to
`schemas/generation_manifest.schema.json`. The verification report is a
machine-readable reproducibility artifact.

## Determinism rules

1. `created_at` is fixed in the manifest configuration, rather than read from
   the system clock.
2. Configuration paths are normalized to POSIX form and sorted.
3. Each configuration file is hashed with SHA-256.
4. The aggregate `config_sha256` is the SHA-256 of a canonical JSON mapping
   from normalized configuration path to file hash.
5. Dataset filenames are normalized and sorted.
6. Row counts are read from Parquet metadata.
7. JSON outputs use sorted keys, stable indentation, UTF-8, and one terminal
   newline.

These rules make identical inputs produce byte-identical manifest and
verification files across repeated executions.

## Dataset files covered by the mini manifest

- `employee_master.parquet`
- `employment_episode.parquet`
- `organization_history.parquet`
- `attendance_daily.parquet`
- `separation_events.parquet`
- `employee_month_features.parquet`
- `official_splits.parquet`

Generated summary JSON files are informative diagnostics. The canonical
reproducibility boundary is the configuration bundle and the seven Parquet
products listed above.

## Create the manifest

Run from the repository root:

```powershell
opensynhr create-generation-manifest `
  --dataset-dir data/generated/S01-mini-seed20260728 `
  --config configs/generator/generation_manifest_mini.yaml `
  --repo-root . `
  --output data/generated/S01-mini-seed20260728/generation_manifest.json
```

## Verify the manifest

```powershell
opensynhr verify-generation-manifest `
  --manifest data/generated/S01-mini-seed20260728/generation_manifest.json `
  --dataset-dir data/generated/S01-mini-seed20260728 `
  --config configs/generator/generation_manifest_mini.yaml `
  --repo-root . `
  --report data/generated/S01-mini-seed20260728/generation_manifest_verification.json
```

A successful report contains:

```json
{
  "verified": true,
  "schema_valid": true,
  "metadata_match": true,
  "config_sha256_match": true,
  "file_sha256_match": true,
  "row_counts_match": true
}
```

The verification command returns exit code `0` when all checks pass and exit
code `2` when a mismatch is detected.

## Repeated-run evidence

Generate and verify the same dataset twice from the same locked configuration
bundle. The SHA-256 hashes of the canonical Parquet files, manifest, and
verification report must match. A configuration edit or data-file mutation
must cause verification to fail.

## Release use

Before a public benchmark release:

1. freeze the configuration bundle;
2. create the canonical manifest;
3. verify it on an independent machine;
4. record the manifest SHA-256 in the release notes;
5. archive the manifest and verification evidence with the dataset release.
