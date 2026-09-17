# analysis/ — Reproducible analysis pipeline (IS: Voluntary Attrition Risk)

สคริปต์วิเคราะห์ของผู้วิจัย (คณินณัฏฐ์ ภู่เกตุ) แยกจาก `src/` ของ benchmark — **ไม่แก้ไขซอร์สโค้ดหรือไฟล์ตั้งค่าของ benchmark**
ทุกสคริปต์โหลดข้อมูลผ่าน evaluation API ของ benchmark (verify manifest + กรอง eligibility อัตโนมัติ) และใช้ seed คงที่ (20260729) → รันซ้ำได้ผลเดิมทุกครั้ง

## วิธีรัน

**ทางลัด (รันทั้งหมดตามลำดับ):**
```powershell
.\analysis\run_all.ps1
```

**ทีละขั้น (ต้อง activate venv ก่อน หรือใช้ `.\.venv\Scripts\python.exe` แทน `python`):**
```powershell
.\.venv\Scripts\Activate.ps1
python analysis\01_feasibility_audit.py
python analysis\02_baseline_models.py
python analysis\03_bootstrap_ci_validation.py
```

## สภาพแวดล้อม
Python 3.12 · venv ที่ `.venv/` · `pip install -e .` (ติดตั้ง benchmark package + numpy/pandas/pyarrow/scikit-learn) · เพิ่ม `matplotlib`, `xgboost`
Dataset: `data/S01-mini/` (instance `S01-mini-seed20260728`) สร้างด้วย generator CLI 6 ขั้น (ดู CLAUDE.md หมวด 5) — ไม่ต้องสร้างใหม่ ใช้ `verify-generation-manifest` ตรวจแทน

## สคริปต์

| ไฟล์ | ทำอะไร | Input | Output (ใน `reports/progress_2026-09-19/`) |
|---|---|---|---|
| `01_feasibility_audit.py` | นับแถว/positives ต่อ split, missing rate, distribution แยก split, feature-vs-label + leakage screen (**train เท่านั้น**), positive rate รายเดือน | `data/S01-mini/*.parquet` ผ่าน benchmark API | `table_split_summary.csv`, `table_missing_rate_pct.csv`, `table_feature_distribution_by_split.csv`, `table_train_feature_vs_label.csv`, `table_monthly_prevalence.csv`, `audit_summary.json`, `figures/fig_*.png` (5) |
| `02_baseline_models.py` | preprocessing ของ benchmark (fit บน train) → Decision Tree / Random Forest / HistGradientBoosting (param ตาม contract) + XGBoost (param เทียบ HistGB) → metrics **train + validation เท่านั้น**, threshold เลือกบน validation, ECE, feature importance | เหมือนข้อ 1 + `configs/evaluation/manufacturing_attrition_v1.yaml` | `table_model_metrics_train_validation.csv`, `table_feature_importance.csv`, `table_preprocessing_fitted_on_train.csv`, `model_results.json`, `predictions_train_validation.parquet`, `figures/fig_pr_curve_validation.png` ฯลฯ (4) |
| `03_bootstrap_ci_validation.py` | cluster bootstrap 1,000 รอบ (จัดกลุ่มตาม episode) → 95% CI ของ PR-AUC/ROC-AUC; Precision/Recall@Top-K 5/10/20% ต่อเดือน + Lift; เกณฑ์ Go/No-Go 4 ข้อตาม proposal 7.1.3 | `predictions_train_validation.parquet`, `table_monthly_prevalence.csv`, `audit_summary.json` (จากข้อ 1-2) | `table_bootstrap_ci_validation.csv`, `table_topk_validation.csv`, `go_no_go_proposal_7_1_3.json` |

## กติกาที่สคริปต์บังคับตัวเอง (ตาม proposal 7.3.5 / 7.5 และ benchmark contract)
- Temporal split ตาม `official_splits.parquet` เท่านั้น — ไม่มีการสุ่มแบ่ง
- preprocessing / โมเดล fit บน **train** เท่านั้น; threshold และ Top-K เลือกบน **validation**
- **ไม่มีสคริปต์ใดคำนวณ metric บน test** — `02` เรียก `_score_split` ทีละ split (train, validation) แทน wrapper ที่ score test อัตโนมัติ
- ไม่แก้ `configs/evaluation/*.yaml` — การเลือกเฉพาะ 4 tree models ทำในหน่วยความจำ (`EvaluationModelsConfig` ที่กรองแล้ว)

## หมายเหตุ
- ผลลัพธ์รอบแรก (param ตาม contract, ยังไม่ปรับจูน) อยู่ในรายงาน `reports/progress_2026-09-19/IS_progress_report_2026-09-19.docx` และ `dashboard.html`
- ขั้นถัดไป (กิจกรรมที่ 4-5 ของ proposal): `tuning_grid.yaml` + time-aware CV ภายใน train + experiment log ใน `experiments/`
