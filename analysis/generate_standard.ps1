# สร้าง dataset S01-standard-seed20260728 (20,000 คน / 51 เดือน) ครบ 6 ขั้น + verify
# วิธีใช้ (PowerShell ที่รากของ repo):   .\analysis\generate_standard.ps1
# ไม่กระทบ data/S01-mini/ และไม่แก้ configs/generator/*_mini.yaml

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$cli = Join-Path $root ".venv\Scripts\opensynhr.exe"
$out = Join-Path $root "data\S01-standard"
$env:PYTHONIOENCODING = "utf-8"

if (-not (Test-Path $cli)) { throw "not found: $cli" }
New-Item -ItemType Directory -Force $out | Out-Null

function Step($n, $title, $cmd) {
    Write-Host ""
    Write-Host ("=== [{0}/7] {1} ===" -f $n, $title) -ForegroundColor Cyan
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "step '$title' failed (exit $LASTEXITCODE)" }
    Write-Host ("--- done in {0:N1} s" -f $sw.Elapsed.TotalSeconds) -ForegroundColor DarkGray
}

Step 1 "population (20,000 people)" {
    & $cli generate-population --config configs/generator/population_standard.yaml --output-dir data/S01-standard
}
Step 2 "organization history" {
    & $cli generate-organization-history --episodes data/S01-standard/employment_episode.parquet `
        --config configs/generator/organization_history_standard.yaml --output-dir data/S01-standard
}
Step 3 "attendance daily (biggest step, ~16M rows)" {
    & $cli generate-attendance --episodes data/S01-standard/employment_episode.parquet `
        --organization-history data/S01-standard/organization_history.parquet `
        --config configs/generator/attendance_standard.yaml --output-dir data/S01-standard
}
Step 4 "separation events" {
    & $cli generate-separations --episodes data/S01-standard/employment_episode.parquet `
        --attendance data/S01-standard/attendance_daily.parquet `
        --config configs/generator/separation_standard.yaml --output-dir data/S01-standard
}
Step 5 "feature mart + official splits" {
    & $cli build-feature-mart --episodes data/S01-standard/employment_episode.parquet `
        --attendance data/S01-standard/attendance_daily.parquet `
        --organization-history data/S01-standard/organization_history.parquet `
        --separations data/S01-standard/separation_events.parquet `
        --config configs/generator/feature_mart_standard.yaml --output-dir data/S01-standard
}
Step 6 "generation manifest" {
    & $cli create-generation-manifest --dataset-dir data/S01-standard `
        --config configs/generator/generation_manifest_standard.yaml --repo-root . `
        --output data/S01-standard/generation_manifest.json
}
Step 7 "verify manifest" {
    & $cli verify-generation-manifest --manifest data/S01-standard/generation_manifest.json `
        --dataset-dir data/S01-standard --config configs/generator/generation_manifest_standard.yaml `
        --repo-root . --report data/S01-standard/verification_report.json
}

Write-Host ""
Write-Host "S01-standard generated -> data/S01-standard/" -ForegroundColor Green
Get-ChildItem data\S01-standard | Select-Object Name, @{n = "MB"; e = { [math]::Round($_.Length / 1MB, 1) } } | Format-Table
