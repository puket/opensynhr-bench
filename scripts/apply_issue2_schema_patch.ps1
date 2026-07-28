[CmdletBinding()]
param(
    [string]$Repository = "pmeesad/opensynhr-bench",
    [string]$Branch = "docs/2-lock-canonical-schemas"
)

$ErrorActionPreference = "Stop"
$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path -Path $PSScriptRoot -ChildPath ".."))
Set-Location -LiteralPath $RepoRoot

if (-not (Test-Path -LiteralPath (Join-Path $RepoRoot ".git"))) {
    throw "Not a Git repository: $RepoRoot"
}

$visibility = (& gh repo view $Repository --json visibility --jq .visibility).Trim()
if ($LASTEXITCODE -ne 0 -or $visibility -ne "PRIVATE") {
    throw "Safety check failed: $Repository must exist and remain PRIVATE."
}

git status --porcelain
if ($LASTEXITCODE -ne 0) {
    throw "Unable to inspect Git status."
}

# The patch files must be copied into the repository before running this script.
git switch main
git pull origin main
git switch -c $Branch
if ($LASTEXITCODE -ne 0) {
    throw "Unable to create branch $Branch. It may already exist."
}

$paths = @(
    "docs/data_contracts.md",
    "docs/temporal_availability_rules.md",
    "docs/separation_taxonomy.md",
    "docs/schema_lock_record.md",
    "docs/decision_log_issue2_append.md",
    "src/opensynhr/contracts.py",
    "schemas",
    "tests/schema/test_canonical_contracts.py",
    "tests/temporal/test_temporal_contracts.py",
    "scripts/apply_issue2_schema_patch.ps1",
    "ISSUE2_PATCH_README_TH.md",
    "ISSUE2_PATCH_MANIFEST.sha256.json"
)

foreach ($path in $paths) {
    if (Test-Path -LiteralPath (Join-Path $RepoRoot $path)) {
        git add -- $path
        if ($LASTEXITCODE -ne 0) {
            throw "Unable to stage $path"
        }
    }
}

python -m pytest tests/schema/test_canonical_contracts.py tests/temporal/test_temporal_contracts.py
if ($LASTEXITCODE -ne 0) {
    throw "Schema or temporal contract tests failed."
}

git commit -m "docs(schema): lock canonical contracts and temporal rules"
if ($LASTEXITCODE -ne 0) {
    throw "Commit failed."
}

git push -u origin $Branch
if ($LASTEXITCODE -ne 0) {
    throw "Push failed."
}

$body = @"
## Summary

Defines and tests the canonical pre-alpha data contracts for OpenSynHR-Bench.

## Changes

- separates synthetic persons from employment episodes
- defines canonical grains, keys, and null semantics
- establishes `effective_start`, exclusive `effective_end`, and `recorded_at`
- defines as-of availability and 90-day label rules
- defines separation and competing-event taxonomy
- adds a formal temporal leakage blacklist
- adds official split and generation manifest schemas
- adds schema and temporal contract tests

## Approval action before merge

Append decisions D-009 through D-014 from
`docs/decision_log_issue2_append.md` into `docs/decision_log.md`,
then update `docs/schema_lock_record.md`.

Closes #2
"@

gh pr create `
    --repo $Repository `
    --base main `
    --head $Branch `
    --title "docs(schema): lock canonical schemas and temporal rules" `
    --body $body

if ($LASTEXITCODE -ne 0) {
    throw "Pull request creation failed."
}

gh pr view --repo $Repository --web
