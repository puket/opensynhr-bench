[CmdletBinding()]
param(
    [string]$Owner = "pmeesad",
    [string]$RepoName = "opensynhr-bench",
    [string]$Description = "Open temporal synthetic HR benchmark for attrition, drift, fairness, and explainability",
    [switch]$UseExistingRepository
)

$ErrorActionPreference = "Stop"

function Require-Command {
    param([Parameter(Mandatory=$true)][string]$Name, [string]$InstallHint)
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "$Name is not installed. $InstallHint"
    }
}

Require-Command -Name "git" -InstallHint "Install Git for Windows: winget install --id Git.Git -e"
Require-Command -Name "gh" -InstallHint "Install GitHub CLI: winget install --id GitHub.cli -e"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

Write-Host "Project: $ProjectRoot" -ForegroundColor Cyan
Write-Host "Target:  $Owner/$RepoName (PRIVATE)" -ForegroundColor Cyan

# Authenticate through GitHub's browser flow. Do not paste a token into this script.
& gh auth status --hostname github.com *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Opening GitHub browser authentication..." -ForegroundColor Yellow
    & gh auth login --hostname github.com --web --git-protocol https
    if ($LASTEXITCODE -ne 0) { throw "GitHub authentication failed." }
}
& gh auth setup-git --hostname github.com

# Make sure the authenticated account is the intended owner when using a personal repository.
$AuthenticatedUser = (& gh api user --jq .login).Trim()
Write-Host "Authenticated GitHub account: $AuthenticatedUser" -ForegroundColor Green
if ($Owner -eq "pmeesad" -and $AuthenticatedUser -ne $Owner) {
    $answer = Read-Host "Authenticated account is not '$Owner'. Continue and create under '$Owner'? (yes/no)"
    if ($answer -ne "yes") { throw "Stopped before repository creation." }
}

# Initialize local git history only when needed.
if (-not (Test-Path ".git")) {
    & git init -b main
    & git config user.name "$Owner"
    if (-not (& git config user.email)) {
        $email = Read-Host "Enter the email address to record in the initial Git commit"
        & git config user.email $email
    }
    & git add .
    & git commit -m "chore: establish OpenSynHR-Bench specification v0.1 draft"
}

$FullName = "$Owner/$RepoName"
& gh repo view $FullName *> $null
$RepoExists = ($LASTEXITCODE -eq 0)

if ($RepoExists -and -not $UseExistingRepository) {
    throw "Repository $FullName already exists. Review it first, then rerun with -UseExistingRepository only if it is the correct empty/private repository."
}

if (-not $RepoExists) {
    Write-Host "Creating private GitHub repository and pushing main..." -ForegroundColor Yellow
    & gh repo create $FullName --private --description $Description --source . --remote origin --push
    if ($LASTEXITCODE -ne 0) { throw "Repository creation or push failed." }
} else {
    $visibility = (& gh repo view $FullName --json visibility --jq .visibility).Trim()
    if ($visibility -ne "PRIVATE") {
        throw "Existing repository is $visibility, not PRIVATE. No files were pushed."
    }
    if (-not (& git remote get-url origin 2>$null)) {
        & git remote add origin "https://github.com/$FullName.git"
    }
    & git push -u origin main
}

Write-Host "Verifying repository..." -ForegroundColor Yellow
& gh repo view $FullName --json nameWithOwner,visibility,url,defaultBranchRef --jq '{name: .nameWithOwner, visibility: .visibility, url: .url, defaultBranch: .defaultBranchRef.name}'

$RepoUrl = "https://github.com/$FullName"
Write-Host "Completed. Repository is private: $RepoUrl" -ForegroundColor Green
Start-Process $RepoUrl
