[CmdletBinding()]
param(
    [string]$Repository = "pmeesad/opensynhr-bench",
    [string]$StudentGitHub = "",
    [switch]$SkipProtection,
    [switch]$SkipIssues
)

$ErrorActionPreference = "Stop"

function Invoke-Gh {
    param([Parameter(ValueFromRemainingArguments=$true)][string[]]$Arguments)
    & gh @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "GitHub CLI command failed: gh $($Arguments -join ' ')"
    }
}

function Ensure-Label {
    param(
        [string]$Name,
        [string]$Color,
        [string]$Description
    )

    & gh label create $Name --repo $Repository --color $Color --description $Description --force
    if ($LASTEXITCODE -ne 0) {
        throw "Unable to create/update label: $Name"
    }
}

if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
    throw "GitHub CLI (gh) is required."
}

$repo = & gh repo view $Repository --json visibility,viewerCanAdminister,nameWithOwner | ConvertFrom-Json
if ($repo.visibility -ne "PRIVATE") {
    throw "Safety check failed: $Repository is not PRIVATE."
}
if (-not $repo.viewerCanAdminister) {
    throw "The authenticated account does not have admin permission on $Repository."
}

Write-Host "Configuring $Repository..." -ForegroundColor Cyan

# Repository-level settings
Invoke-Gh repo edit $Repository `
    --enable-issues=true `
    --enable-projects=true `
    --enable-wiki=false `
    --enable-discussions=false `
    --enable-squash-merge=true `
    --enable-merge-commit=false `
    --enable-rebase-merge=false `
    --delete-branch-on-merge `
    --allow-update-branch `
    --add-topic synthetic-data `
    --add-topic temporal-machine-learning `
    --add-topic employee-attrition `
    --add-topic responsible-ai `
    --add-topic benchmark `
    --add-topic data-science

# Labels
$labels = @(
    @{Name="phase:0"; Color="8250DF"; Description="Repository foundation and governance"},
    @{Name="phase:1"; Color="1D76DB"; Description="Generator MVP"},
    @{Name="phase:2"; Color="0E8A16"; Description="Feature mart and labels"},
    @{Name="phase:3"; Color="FBCA04"; Description="Scenarios and quality gates"},
    @{Name="phase:4"; Color="D93F0B"; Description="Baselines and evaluation"},
    @{Name="priority:p0"; Color="B60205"; Description="Critical prerequisite"},
    @{Name="priority:p1"; Color="D93F0B"; Description="High priority"},
    @{Name="priority:p2"; Color="FBCA04"; Description="Normal priority"},
    @{Name="type:research-task"; Color="5319E7"; Description="Research or implementation task"},
    @{Name="type:benchmark-change"; Color="B60205"; Description="Change to benchmark meaning or compatibility"},
    @{Name="type:bug"; Color="D73A4A"; Description="Reproducible defect"},
    @{Name="type:documentation"; Color="0075CA"; Description="Documentation"},
    @{Name="type:test"; Color="0E8A16"; Description="Test or validation"},
    @{Name="needs:review"; Color="FBCA04"; Description="Requires methodological review"},
    @{Name="status:planned"; Color="C5DEF5"; Description="Planned and not started"},
    @{Name="status:in-progress"; Color="1D76DB"; Description="Currently being implemented"},
    @{Name="status:blocked"; Color="B60205"; Description="Blocked by a dependency"},
    @{Name="status:triage"; Color="E4E669"; Description="Needs classification"}
)

foreach ($label in $labels) {
    Ensure-Label -Name $label.Name -Color $label.Color -Description $label.Description
}

# Optional collaborator invitation
if ($StudentGitHub.Trim()) {
    Write-Host "Inviting collaborator: $StudentGitHub" -ForegroundColor Yellow
    & gh api `
        --method PUT `
        -H "Accept: application/vnd.github+json" `
        "repos/$Repository/collaborators/$StudentGitHub" `
        -f permission="push"

    if ($LASTEXITCODE -ne 0) {
        throw "Unable to invite collaborator $StudentGitHub."
    }
}

# Branch protection. This may require GitHub Pro for a private personal repository.
if (-not $SkipProtection) {
    Write-Host "Attempting to protect main..." -ForegroundColor Yellow

    $protection = @{
        required_status_checks = $null
        enforce_admins = $false
        required_pull_request_reviews = @{
            dismiss_stale_reviews = $true
            require_code_owner_reviews = $true
            required_approving_review_count = 1
            require_last_push_approval = $false
        }
        restrictions = $null
        required_linear_history = $true
        allow_force_pushes = $false
        allow_deletions = $false
        block_creations = $false
        required_conversation_resolution = $true
        lock_branch = $false
        allow_fork_syncing = $false
    } | ConvertTo-Json -Depth 6

    $tempFile = Join-Path $env:TEMP "opensynhr-main-protection.json"
    $protection | Set-Content -Path $tempFile -Encoding utf8

    $oldErrorAction = $ErrorActionPreference
    $ErrorActionPreference = "SilentlyContinue"
    & gh api `
        --method PUT `
        -H "Accept: application/vnd.github+json" `
        "repos/$Repository/branches/main/protection" `
        --input $tempFile
    $protectionExit = $LASTEXITCODE
    $ErrorActionPreference = $oldErrorAction
    Remove-Item $tempFile -ErrorAction SilentlyContinue

    if ($protectionExit -ne 0) {
        Write-Warning "Branch protection was not enabled. A private personal repository may require GitHub Pro. Continue with PR workflow voluntarily, or configure Settings > Rules > Rulesets in the web UI."
    }
    else {
        Write-Host "main branch protection enabled." -ForegroundColor Green
    }
}

if (-not $SkipIssues) {
    $issueDefinitions = @(
        @{
            Title="[P0] Review and approve Benchmark Charter v0.1"
            Labels="phase:0,priority:p0,needs:review,type:documentation,status:planned"
            Body=@"
## Objective
Review and formally approve the benchmark scope, non-goals, unit of analysis, 90-day target, split policy, metrics, and release principles.

## Acceptance criteria
- [ ] All unresolved comments are recorded
- [ ] Decision Log is updated
- [ ] Charter status is changed from draft to approved v0.1
- [ ] Advisor and independent reviewer are identified

## Output
Approved `docs/benchmark_charter.md` and corresponding decision-log entries.
"@
        },
        @{
            Title="[P0] Lock canonical schemas and temporal availability rules"
            Labels="phase:1,priority:p0,type:research-task,needs:review,status:planned"
            Body=@"
## Objective
Finalize table contracts, primary/foreign keys, null rules, date semantics, and as-of availability rules.

## Acceptance criteria
- [ ] `effective_at` and `recorded_at` semantics are documented
- [ ] Primary and foreign keys are fixed
- [ ] Separation reason taxonomy is defined
- [ ] Schema tests cover required fields and types
- [ ] No real identifiers are permitted

## Output
Reviewed schemas and data dictionary.
"@
        },
        @{
            Title="[P0] Implement synthetic population and employment episode generator"
            Labels="phase:1,priority:p0,type:research-task,status:planned"
            Body=@"
## Objective
Generate deterministic synthetic persons and one or more valid employment episodes.

## Acceptance criteria
- [ ] Same config and seed produce identical output
- [ ] Employment episodes do not overlap for the same synthetic person
- [ ] Hire, end, and optional rehire dates are valid
- [ ] Mini edition produces the configured population size
- [ ] Unit tests pass

## Output
Generator module, tests, and documentation.
"@
        },
        @{
            Title="[P1] Implement effective-dated organization history"
            Labels="phase:1,priority:p1,type:research-task,status:planned"
            Body=@"
## Objective
Generate department, line, level, salary band, shift, and supervisor histories with business-effective and record-availability timestamps.

## Acceptance criteria
- [ ] History intervals are non-overlapping
- [ ] Every episode has a valid state at eligible reference dates
- [ ] Late-recorded updates exist for as-of validation
- [ ] Foreign-key and temporal tests pass
"@
        },
        @{
            Title="[P1] Implement attendance and work-behavior generator"
            Labels="phase:1,priority:p1,type:research-task,status:planned"
            Body=@"
## Objective
Generate scheduled hours, actual hours, overtime, lateness, early leave, absence, and shift behavior.

## Acceptance criteria
- [ ] Values obey configured constraints
- [ ] Daily rows fall within active employment episodes
- [ ] Scenario configuration controls seasonality and workload
- [ ] Statistical validation report is produced
"@
        },
        @{
            Title="[P1] Implement separation and competing-event generator"
            Labels="phase:1,priority:p1,type:research-task,needs:review,status:planned"
            Body=@"
## Objective
Generate voluntary resignations, notice dates, terminations, retirements, contract ends, and transfers.

## Acceptance criteria
- [ ] Notice date precedes last working date when applicable
- [ ] Event availability timestamps support leakage tests
- [ ] Reason mapping is documented
- [ ] Target event rate remains within scenario tolerance
"@
        },
        @{
            Title="[P1] Build employee-month feature mart and 90-day labels"
            Labels="phase:2,priority:p1,type:research-task,needs:review,status:planned"
            Body=@"
## Objective
Create month-end feature rows using valid as-of joins, 1/3/6-month windows, follow-up completeness, competing-event handling, and proactive-prediction eligibility.

## Acceptance criteria
- [ ] One row per episode and reference month
- [ ] No clean feature uses information after the reference date
- [ ] Post-notice rows are excluded from proactive prediction
- [ ] Official split field follows the locked split manifest
- [ ] Temporal leakage tests pass
"@
        },
        @{
            Title="[P1] Add deterministic manifest and reproducibility test"
            Labels="phase:1,priority:p1,type:test,status:planned"
            Body=@"
## Objective
Record configuration, seed, software version, row counts, and file checksums for each generated dataset.

## Acceptance criteria
- [ ] Manifest is machine-readable
- [ ] Repeated Mini generation has identical checksums
- [ ] CI verifies reproducibility
- [ ] Non-deterministic fields are excluded or normalized
"@
        }
    )

    foreach ($issue in $issueDefinitions) {
        # Avoid duplicate issue creation by exact title.
        $count = & gh issue list --repo $Repository --state all --search "`"$($issue.Title)`" in:title" --json title --jq "map(select(.title == `"$($issue.Title)`")) | length"
        if ([int]$count -eq 0) {
            & gh issue create `
                --repo $Repository `
                --title $issue.Title `
                --body $issue.Body `
                --label $issue.Labels

            if ($LASTEXITCODE -ne 0) {
                throw "Unable to create issue: $($issue.Title)"
            }
        }
        else {
            Write-Host "Issue already exists: $($issue.Title)" -ForegroundColor DarkGray
        }
    }
}

Write-Host ""
Write-Host "Repository configuration complete." -ForegroundColor Green
& gh repo view $Repository --json nameWithOwner,visibility,url,hasIssuesEnabled,hasProjectsEnabled,mergeCommitAllowed,rebaseMergeAllowed,squashMergeAllowed,deleteBranchOnMerge
