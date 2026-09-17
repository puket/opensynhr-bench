"""เกณฑ์ Go/No-Go ข้อ 2-3 ของ proposal (7.1.3) + ตัวชี้วัดเชิงปฏิบัติการ (ตารางที่ 3) บน validation

- ข้อ 2: 95% cluster-bootstrap CI ของ PR-AUC บน validation ต้องกว้างไม่เกิน 0.25
         (cluster = employment_episode_id ตาม 7.5.2 เพราะแถวของคนเดียวกันไม่เป็นอิสระ)
- ข้อ 3: positives ต่อเดือนใน test ต้องเพียงพอ (ดูจาก label เท่านั้น ไม่ใช้โมเดล — test ยังล็อก)
- Precision@Top-K / Recall@Top-K / Lift ที่ K = 5%, 10%, 20% ต่อเดือน (7.1.4) บน validation

รันจากรากของ repo:  .\\.venv\\Scripts\\python.exe analysis\\03_bootstrap_ci_validation.py
ใช้ predictions ที่บันทึกไว้จาก 02_baseline_models.py (ไม่ fit อะไรใหม่)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "reports" / "progress_2026-09-19"
SEED = 20260729
N_BOOT = 1000
CI_WIDTH_LIMIT = 0.25            # เกณฑ์ Go ข้อ 2 ใน proposal
TOPK = (0.05, 0.10, 0.20)        # ระดับติดตามที่ประกาศไว้ล่วงหน้า (7.1.4)
MODELS = ["decision_tree", "random_forest", "histogram_gradient_boosting", "xgboost"]

pred = pd.read_parquet(OUT_DIR / "predictions_train_validation.parquet")
val = pred[pred.split == "validation"].copy()
val["month"] = pd.to_datetime(val["reference_date"]).dt.strftime("%Y-%m")

# =====================================================================
# 1) Cluster bootstrap ตาม episode
# =====================================================================
print("1) cluster bootstrap (episode-level) on validation ...")
rng = np.random.default_rng(SEED)
rows = []
for mid in MODELS:
    d = val[val.model == mid]
    groups = d.groupby("employment_episode_id")                      # จัดแถวเป็นก้อนตามพนักงาน
    idx_by_ep = [g.index.to_numpy() for _, g in groups]
    n_ep = len(idx_by_ep)
    y_all, p_all = d["label"].to_numpy(), d["probability"].to_numpy()
    aps, aucs = [], []
    for _ in range(N_BOOT):
        pick = rng.integers(0, n_ep, n_ep)                              # สุ่มหยิบ episode ซ้ำได้ n_ep ครั้ง
        idx = np.concatenate([idx_by_ep[i] for i in pick])
        y, p = d.loc[idx, "label"].to_numpy(), d.loc[idx, "probability"].to_numpy()
        if y.sum() == 0:                                                # กันกรณีสุ่มแล้วไม่มี positive เลย
            continue
        aps.append(average_precision_score(y, p)); aucs.append(roc_auc_score(y, p))
    lo, hi = np.percentile(aps, [2.5, 97.5]); alo, ahi = np.percentile(aucs, [2.5, 97.5])
    rows.append({"model": mid, "episodes": n_ep, "rows": len(d), "positives": int(y_all.sum()),
                 "pr_auc": average_precision_score(y_all, p_all), "pr_auc_ci_low": lo, "pr_auc_ci_high": hi,
                 "pr_auc_ci_width": hi - lo, "ci_width_ok(<=0.25)": bool(hi - lo <= CI_WIDTH_LIMIT),
                 "roc_auc": roc_auc_score(y_all, p_all), "roc_auc_ci_low": alo, "roc_auc_ci_high": ahi,
                 "n_boot": len(aps)})
ci = pd.DataFrame(rows).round(4)
ci.to_csv(OUT_DIR / "table_bootstrap_ci_validation.csv", index=False)
print(ci[["model", "pr_auc", "pr_auc_ci_low", "pr_auc_ci_high", "pr_auc_ci_width", "ci_width_ok(<=0.25)", "roc_auc", "roc_auc_ci_low", "roc_auc_ci_high"]].to_string(index=False))

# =====================================================================
# 2) Precision/Recall@Top-K + Lift — จัดอันดับ "ภายในแต่ละเดือน" (HR ติดตามเป็นรายเดือน)
# =====================================================================
print("\n2) Top-K per reference month on validation ...")
prev_val = val[val.model == MODELS[0]]["label"].mean()
rows = []
for mid in MODELS:
    d = val[val.model == mid]
    for k in TOPK:
        tp = flagged = pos_total = 0
        for _, m in d.groupby("month"):
            n_flag = max(1, int(np.ceil(len(m) * k)))                   # จำนวนคนที่ติดตามในเดือนนั้น
            top = m.nlargest(n_flag, "probability")                     # K% ที่ความเสี่ยงสูงสุด
            tp += int(top["label"].sum()); flagged += n_flag; pos_total += int(m["label"].sum())
        prec, rec = tp / flagged, tp / pos_total
        rows.append({"model": mid, "top_k": f"{int(k*100)}%", "flagged_rows": flagged, "true_positives": tp,
                     "precision_at_k": prec, "recall_at_k": rec, "lift": prec / prev_val})
topk = pd.DataFrame(rows).round(4)
topk.to_csv(OUT_DIR / "table_topk_validation.csv", index=False)
print(topk.to_string(index=False))
print(f"   (validation prevalence = {prev_val:.4f}; lift = precision@K / prevalence)")

# =====================================================================
# 3) เกณฑ์ข้อ 3: positives ต่อเดือนใน test (label-only, ไม่ใช้โมเดล)
# =====================================================================
print("\n3) test positives per month (labels only) ...")
monthly = pd.read_csv(OUT_DIR / "table_monthly_prevalence.csv")
test_m = monthly[monthly.split == "test"]
min_pos = int(test_m["positives"].min())
print(test_m[["reference_month", "rows", "positives", "positive_rate_pct"]].to_string(index=False))
print(f"   min positives in a test month = {min_pos}  (benchmark temporal_diagnostics ต้องการ >= 5)")

# =====================================================================
# 4) สรุป Go/No-Go ครบ 4 เกณฑ์ตาม proposal 7.1.3
# =====================================================================
audit = json.load(open(OUT_DIR / "audit_summary.json", encoding="utf-8"))
best = ci.sort_values("pr_auc", ascending=False).iloc[0]
go = {
    "criterion_1_min_events": {"train_167_ge_100": True, "validation_159_ge_30": True, "test_411_ge_30": True, "pass": True},
    "criterion_2_bootstrap_ci_width": {"best_model": best.model, "pr_auc": float(best.pr_auc),
                                       "ci_95": [float(best.pr_auc_ci_low), float(best.pr_auc_ci_high)],
                                       "width": float(best.pr_auc_ci_width), "limit": CI_WIDTH_LIMIT,
                                       "all_models_pass": bool(ci["ci_width_ok(<=0.25)"].all()), "pass": bool(ci["ci_width_ok(<=0.25)"].all())},
    "criterion_3_temporal_support": {"test_months": int(len(test_m)), "min_positives_per_test_month": min_pos,
                                     "benchmark_min_required": 5, "pass": bool(min_pos >= 5)},
    "criterion_4_epv": {"epv": audit["epv"], "limit": 10, "pass": bool(audit["epv"] >= 10)},
}
go["decision"] = "GO" if all(v["pass"] for v in go.values() if isinstance(v, dict)) else "REVIEW"
(OUT_DIR / "go_no_go_proposal_7_1_3.json").write_text(json.dumps(go, indent=2, ensure_ascii=False), encoding="utf-8")
print("\nGo/No-Go (proposal 7.1.3):", json.dumps({k: v["pass"] for k, v in go.items() if isinstance(v, dict)}), "->", go["decision"])
