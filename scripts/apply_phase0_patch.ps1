[CmdletBinding()]
param(
    [string]$Repository = "pmeesad/opensynhr-bench",
    [string]$StudentGitHub = ""
)

$ErrorActionPreference = "Stop"

# Resolve the repository root from this script's own location.
# This avoids encoding problems from parsing `git rev-parse` output
# when the Windows path contains Thai characters.
$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path -Path $PSScriptRoot -ChildPath ".."))
Set-Location -LiteralPath $RepoRoot

if (-not (Test-Path -LiteralPath (Join-Path $RepoRoot ".git"))) {
    throw "The parent directory of this script is not a Git repository: $RepoRoot"
}

if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
    throw "GitHub CLI (gh) is required."
}

$visibility = (& gh repo view $Repository --json visibility --jq .visibility).Trim()
if ($LASTEXITCODE -ne 0) {
    throw "Unable to read repository information for $Repository."
}
if ($visibility -ne "PRIVATE") {
    throw "Safety check failed: $Repository is not PRIVATE."
}

Write-Host "Repository root: $RepoRoot" -ForegroundColor Cyan
Write-Host "Remote target:   $Repository (PRIVATE)" -ForegroundColor Cyan

# Add only the Phase 0 governance patch files.
$PatchPaths = @(
    ".github/CODEOWNERS",
    ".github/ISSUE_TEMPLATE",
    ".github/pull_request_template.md",
    "docs/collaboration_workflow.md",
    "docs/decision_log.md",
    "docs/phase1_workplan.md",
    "scripts/configure_private_repo.ps1",
    "scripts/apply_phase0_patch.ps1",
    "PATCH_MANIFEST.sha256.json",
    "PHASE0_PATCH_README_TH.md"
)

foreach ($path in $PatchPaths) {
    if (Test-Path -LiteralPath (Join-Path $RepoRoot $path)) {
        & git add -- $path
        if ($LASTEXITCODE -ne 0) {
            throw "Unable to stage: $path"
        }
    }
}

$staged = (& git diff --cached --name-only)
if ($LASTEXITCODE -ne 0) {
    throw "Unable to inspect staged files."
}

if ($staged) {
    & git commit -m "chore(governance): add collaboration controls and phase 1 plan"
    if ($LASTEXITCODE -ne 0) {
        throw "Git commit failed."
    }

    & git push origin main
    if ($LASTEXITCODE -ne 0) {
        throw "Push failed."
    }
}
else {
    Write-Host "No new Phase 0 patch changes to commit." -ForegroundColor DarkGray
}

$params = @{
    Repository = $Repository
}
if ($StudentGitHub.Trim()) {
    $params.StudentGitHub = $StudentGitHub
}

& (Join-Path $RepoRoot "scripts\configure_private_repo.ps1") @params
if ($LASTEXITCODE -ne 0) {
    throw "Repository configuration script failed."
}
