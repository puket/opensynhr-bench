# รัน pipeline วิเคราะห์ทั้งหมดตามลำดับ (reproducible — seed คงที่ ได้ผลเดิมทุกครั้ง)
# วิธีใช้ (PowerShell ที่รากของ repo):   .\analysis\run_all.ps1
# ไม่ต้อง activate venv ก่อน — script เรียก python ใน .venv โดยตรง
#
# ลำดับ:
#   0) verify manifest ของ dataset (ไม่ generate ใหม่)
#   1) 01_feasibility_audit.py        -> audit tables/figures, Go/No-Go เบื้องต้น
#   2) 02_baseline_models.py          -> 4 tree models, metrics train+validation (test ยังล็อก)
#   3) 03_bootstrap_ci_validation.py  -> cluster bootstrap CI, Top-K, Go/No-Go 4 เกณฑ์ (proposal 7.1.3)
# output ทั้งหมด: reports/progress_2026-09-19/

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot          # รากของ repo (โฟลเดอร์แม่ของ analysis/)
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
$cli = Join-Path $root ".venv\Scripts\opensynhr.exe"
$env:PYTHONIOENCODING = "utf-8"                    # ให้ console แสดงภาษาไทยได้

if (-not (Test-Path $py)) { throw "ไม่พบ .venv — สร้างก่อนด้วย: python -m venv .venv; .\.venv\Scripts\python.exe -m pip install -e . matplotlib xgboost" }

function Step($title, $cmd) {
    Write-Host ""
    Write-Host "=== $title ===" -ForegroundColor Cyan
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "ขั้น '$title' ล้มเหลว (exit $LASTEXITCODE) — หยุด pipeline" }
    Write-Host ("--- เสร็จใน {0:N1} วินาที" -f $sw.Elapsed.TotalSeconds) -ForegroundColor DarkGray
}

Step "0) verify generation manifest" {
    & $cli verify-generation-manifest `
        --manifest data/S01-mini/generation_manifest.json `
        --dataset-dir data/S01-mini `
        --config configs/generator/generation_manifest_mini.yaml `
        --repo-root . `
        --report data/S01-mini/verification_report.json
}
Step "1) feasibility audit"          { & $py analysis/01_feasibility_audit.py }
Step "2) baseline tree models"       { & $py analysis/02_baseline_models.py }
Step "3) bootstrap CI + Top-K + Go/No-Go" { & $py analysis/03_bootstrap_ci_validation.py }

Write-Host ""
Write-Host "pipeline เสร็จสมบูรณ์ -> reports/progress_2026-09-19/" -ForegroundColor Green
