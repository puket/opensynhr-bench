"""เปรียบเทียบลำดับขั้นตอน 2 แบบ: "แบ่งก่อนแล้ว SMOTE" กับ "SMOTE ก่อนแล้วแบ่ง"

วัตถุประสงค์
    ใช้ข้อมูลชุดเดียวกัน ฟีเจอร์ชุดเดียวกัน แบบจำลองชุดเดียวกัน ต่างกันเพียงลำดับขั้นตอน
    เพื่อแสดงว่าลำดับขั้นตอนมีผลต่อค่าตัวชี้วัดมากเพียงใด และเพราะเหตุใด

    แบบ ก (ใช้จริงในงานวิจัยนี้) — แบ่งชุดตาม official_split ของ benchmark ก่อน
                                   แล้วทำ SMOTE เฉพาะในชุดฝึก
                                   ตามโครงร่างหัวข้อ 7.3.6 และ random_row_split_allowed: false

    แบบ ข (เพื่อการเปรียบเทียบเท่านั้น) — ทิ้งคอลัมน์ official_split
                                          รวมทุกแถวแล้วทำ SMOTE ก่อน
                                          จากนั้นสุ่มแบ่ง 70 : 30

นอกจากค่าตัวชี้วัด สคริปต์นี้ยังวัด "ปริมาณข้อมูลรั่วไหล" ของแบบ ข ด้วย 2 ตัวชี้วัด
    1) สัดส่วนแถวสังเคราะห์ที่หลุดเข้าไปอยู่ในชุดวัดผล
    2) ระยะทางจากแต่ละแถวในชุดวัดผลไปยังแถวที่ใกล้ที่สุดในชุดฝึก

รันจากรากของ repo:  .\\.venv\\Scripts\\python.exe analysis\\13_split_order_comparison.py
ไม่แตะชุด test ของ benchmark ในทุกกรณี
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, log_loss, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "reports" / "smote_2026-12-01"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20260729
GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)
FEATURES = ["available_history_days", "available_history_months", "tenure_months",
            "overtime_hours_1m", "overtime_hours_3m", "overtime_hours_6m",
            "absence_days_1m", "absence_days_3m", "absence_days_6m",
            "shift_rotation_3m", "months_since_promotion"]
NAME = {"decision_tree": "Decision Tree", "random_forest": "Random Forest",
        "histogram_gradient_boosting": "HistGradientBoosting", "xgboost": "XGBoost"}
PARAMS = {
    "decision_tree": {"max_depth": 6, "min_samples_leaf": 100},
    "random_forest": {"n_estimators": 200, "max_depth": 4, "min_samples_leaf": 60},
    "histogram_gradient_boosting": {"max_iter": 100, "max_depth": 4,
                                    "learning_rate": 0.03, "min_samples_leaf": 50},
    "xgboost": {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.03},
}

print("=" * 78)
print("เปรียบเทียบลำดับขั้นตอน: แบ่งก่อนแล้ว SMOTE  กับ  SMOTE ก่อนแล้วแบ่ง")
print("=" * 78)

raw = pd.read_parquet(REPO / "data/S01-mini/employee_month_features.parquet")
ok = (raw.complete_followup_90d & raw.proactive_prediction_eligible
      & ~raw.competing_event_90d & raw.voluntary_attrition_90d.notna())
df = raw[ok & raw.official_split.isin(["train", "validation"])].copy()
tr = df[df.official_split == "train"].reset_index(drop=True)
va = df[df.official_split == "validation"].reset_index(drop=True)


def prep(fit_df, apply_dfs):
    """เติมค่าสูญหายด้วยมัธยฐาน แล้วปรับสเกล โดยเรียนรู้ค่าสถิติจาก fit_df เท่านั้น"""
    med = fit_df[FEATURES].median()
    a = fit_df[FEATURES].fillna(med).to_numpy(float)
    mu, sd = a.mean(0), np.where(a.std(0) == 0, 1.0, a.std(0))
    return [((d[FEATURES].fillna(med).to_numpy(float)) - mu) / sd for d in apply_dfs]


def build(mid):
    p = dict(PARAMS[mid])
    if mid == "decision_tree":
        return DecisionTreeClassifier(random_state=SEED, **p)
    if mid == "random_forest":
        return RandomForestClassifier(random_state=SEED, n_jobs=1, **p)
    if mid == "histogram_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=SEED, **p)
    return XGBClassifier(random_state=SEED, n_jobs=1, tree_method="hist", eval_metric="aucpr", **p)


def smote(X, y):
    return SMOTE(sampling_strategy=1.0, k_neighbors=5, random_state=SEED).fit_resample(X, y)


def evaluate(y, p):
    f1s = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in GRID]
    thr = float(GRID[int(np.argmax(f1s))])
    yhat = (p >= thr).astype(int)
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "precision": precision_score(y, yhat, zero_division=0), "recall": recall_score(y, yhat),
            "f1": max(f1s),
            "mcc": max(matthews_corrcoef(y, (p >= t).astype(int)) for t in GRID),
            "balanced_accuracy": max(balanced_accuracy_score(y, (p >= t).astype(int)) for t in GRID),
            "accuracy": float((yhat == y).mean()),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, np.clip(p, 1e-9, 1 - 1e-9)),
            "threshold": thr}


def calibrate_oof(mid, Xf, yf, use_smote: bool):
    """ตัวปรับเทียบ fit บน out-of-fold ของแถวจริงเท่านั้น (โครงร่าง 7.5.1)"""
    oof = np.zeros(len(yf))
    for fit_i, hold_i in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xf, yf):
        Xa, ya = (smote(Xf[fit_i], yf[fit_i]) if use_smote else (Xf[fit_i], yf[fit_i]))
        oof[hold_i] = build(mid).fit(Xa, ya).predict_proba(Xf[hold_i])[:, 1]
    return IsotonicRegression(out_of_bounds="clip").fit(oof, yf)


# =====================================================================
# แบบ ก — แบ่งตาม official_split ก่อน แล้ว SMOTE เฉพาะชุดฝึก
# =====================================================================
print("\n" + "-" * 78)
print("แบบ ก  แบ่งชุดตาม official_split ก่อน แล้วทำ SMOTE เฉพาะในชุดฝึก (ใช้จริง)")
print("-" * 78)

Xtr_a, Xva_a = prep(tr, [tr, va])
ytr_a = tr.voluntary_attrition_90d.to_numpy(int)
yva_a = va.voluntary_attrition_90d.to_numpy(int)
Xtr_a_sm, ytr_a_sm = smote(Xtr_a, ytr_a)
n_syn_a = len(ytr_a_sm) - len(ytr_a)
print(f"ชุดฝึก   {len(ytr_a):,} แถว (คลาส 1 = {ytr_a.sum():,}) -> หลัง SMOTE {len(ytr_a_sm):,} แถว "
      f"สังเคราะห์เพิ่ม {n_syn_a:,}")
print(f"ชุดวัดผล {len(yva_a):,} แถว (คลาส 1 = {yva_a.sum():,} คิดเป็น {yva_a.mean() * 100:.2f}%) "
      f"แถวสังเคราะห์ในชุดวัดผล = 0")

rows_a = []
for mid in NAME:
    cal = calibrate_oof(mid, Xtr_a, ytr_a, use_smote=True)
    p = cal.predict(build(mid).fit(Xtr_a_sm, ytr_a_sm).predict_proba(Xva_a)[:, 1])
    r = evaluate(yva_a, p)
    rows_a.append({"แบบจำลอง": NAME[mid], "ลำดับขั้นตอน": "ก. แบ่งก่อนแล้ว SMOTE",
                   **{k: round(v, 5) for k, v in r.items()}})
    print(f"   {NAME[mid]:<22} PR-AUC {r['pr_auc']:.4f}  ROC-AUC {r['roc_auc']:.4f}  "
          f"F1 {r['f1']:.4f}  Accuracy {r['accuracy']:.4f}")

# =====================================================================
# แบบ ข — ทิ้ง official_split รวมทุกแถว SMOTE ก่อน แล้วสุ่มแบ่ง 70:30
# =====================================================================
print("\n" + "-" * 78)
print("แบบ ข  ทิ้ง official_split รวมทุกแถวแล้ว SMOTE ก่อน จากนั้นสุ่มแบ่ง 70 : 30")
print("-" * 78)
print("*** ทำเพื่อเปรียบเทียบเท่านั้น ไม่ใช่ผลการวิจัย เพราะขัดกับโครงร่าง 7.3.6 ***")

all_df = pd.concat([tr, va], ignore_index=True)
(X_all,) = prep(all_df, [all_df])
y_all = all_df.voluntary_attrition_90d.to_numpy(int)
X_res, y_res = smote(X_all, y_all)
n_real = len(y_all)
is_syn = np.zeros(len(y_res), dtype=bool)
is_syn[n_real:] = True          # imblearn คืนแถวต้นฉบับก่อน แล้วต่อท้ายด้วยแถวสังเคราะห์
assert np.allclose(X_res[:n_real], X_all), "ลำดับแถวที่ imblearn คืนไม่ตรงกับที่คาด"

Xb_tr, Xb_te, yb_tr, yb_te, syn_tr, syn_te = train_test_split(
    X_res, y_res, is_syn, test_size=0.3, random_state=SEED, stratify=y_res)
print(f"รวมทุกแถว {n_real:,} -> หลัง SMOTE {len(y_res):,} แถว (สังเคราะห์ {is_syn.sum():,})")
print(f"สุ่มแบ่ง -> ชุดฝึก {len(yb_tr):,} แถว  ชุดวัดผล {len(yb_te):,} แถว "
      f"(คลาส 1 = {yb_te.mean() * 100:.1f}%)")
print(f"แถวสังเคราะห์ที่หลุดเข้าไปอยู่ในชุดวัดผล = {syn_te.sum():,} แถว "
      f"คิดเป็น {syn_te.mean() * 100:.1f}% ของชุดวัดผล")

rows_b = []
for mid in NAME:
    cal = calibrate_oof(mid, Xb_tr, yb_tr, use_smote=False)
    p = cal.predict(build(mid).fit(Xb_tr, yb_tr).predict_proba(Xb_te)[:, 1])
    r = evaluate(yb_te, p)
    rows_b.append({"แบบจำลอง": NAME[mid], "ลำดับขั้นตอน": "ข. SMOTE ก่อนแล้วแบ่ง",
                   **{k: round(v, 5) for k, v in r.items()}})
    print(f"   {NAME[mid]:<22} PR-AUC {r['pr_auc']:.4f}  ROC-AUC {r['roc_auc']:.4f}  "
          f"F1 {r['f1']:.4f}  Accuracy {r['accuracy']:.4f}")

both = pd.DataFrame(rows_a + rows_b)
both.to_csv(OUT / "07_split_order_comparison.csv", index=False, encoding="utf-8-sig")

# =====================================================================
# วัดปริมาณข้อมูลรั่วไหล — ระยะไปยังแถวที่ใกล้ที่สุดในชุดฝึก
# =====================================================================
print("\n" + "-" * 78)
print("วัดข้อมูลรั่วไหล — ระยะทางจากแต่ละแถวในชุดวัดผล ไปยังแถวที่ใกล้ที่สุดในชุดฝึก")
print("-" * 78)

leak = []
for tag, Xfit, Xeval in [("ก. แบ่งก่อนแล้ว SMOTE", Xtr_a_sm, Xva_a),
                         ("ข. SMOTE ก่อนแล้วแบ่ง", Xb_tr, Xb_te)]:
    d, _ = NearestNeighbors(n_neighbors=1).fit(Xfit).kneighbors(Xeval)
    d = d.ravel()
    leak.append({"ลำดับขั้นตอน": tag, "แถวในชุดวัดผล": len(d),
                 "ระยะมัธยฐาน": round(float(np.median(d)), 5),
                 "เปอร์เซ็นไทล์ที่ 10": round(float(np.percentile(d, 10)), 5),
                 "แถวที่ระยะ < 0.01 (%)": round(float((d < 0.01).mean() * 100), 2),
                 "แถวที่ระยะ < 0.001 (%)": round(float((d < 0.001).mean() * 100), 2)})
    print(f"   {tag:<24} มัธยฐาน {np.median(d):.5f}   "
          f"ใกล้มากจนเกือบซ้ำ (<0.01) {(d < 0.01).mean() * 100:.2f}%")
pd.DataFrame(leak).to_csv(OUT / "08_leakage_distance.csv", index=False, encoding="utf-8-sig")

summary = {
    "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "dataset": "S01-mini-seed20260728", "seed": SEED, "benchmark_test_touched": False,
    "pipeline_a": {
        "name": "แบ่งชุดตาม official_split ก่อน แล้ว SMOTE เฉพาะชุดฝึก",
        "compliant_with": ["โครงร่าง 7.3.6", "random_row_split_allowed: false"],
        "train_rows_before": int(len(ytr_a)), "train_rows_after_smote": int(len(ytr_a_sm)),
        "synthetic_rows_added": int(n_syn_a),
        "eval_rows": int(len(yva_a)), "eval_positive_rate": round(float(yva_a.mean()), 5),
        "synthetic_rows_in_eval": 0, "results": rows_a},
    "pipeline_b": {
        "name": "ทิ้ง official_split รวมทุกแถวแล้ว SMOTE ก่อน จากนั้นสุ่มแบ่ง 70:30",
        "violates": ["โครงร่าง 7.3.6", "random_row_split_allowed: false"],
        "rows_before": int(n_real), "rows_after_smote": int(len(y_res)),
        "synthetic_rows_added": int(is_syn.sum()),
        "eval_rows": int(len(yb_te)), "eval_positive_rate": round(float(yb_te.mean()), 5),
        "synthetic_rows_in_eval": int(syn_te.sum()),
        "synthetic_share_of_eval": round(float(syn_te.mean()), 5), "results": rows_b},
    "leakage_distance": leak,
}
(OUT / "07_split_order_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                 encoding="utf-8")
print("\nบันทึก -> reports/smote_2026-12-01/07_*, 08_*")
print("ชุด test ของ benchmark ไม่ถูกเปิดใช้")
