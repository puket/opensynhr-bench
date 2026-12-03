"""ดำเนินการตามข้อเสนอแนะอาจารย์ที่ปรึกษา 1 ธันวาคม 2569 — ชุด S01-mini / 11 ฟีเจอร์ / 4 แบบจำลอง

ข้อเสนอแนะที่ได้รับ
    1) ใช้ชุดข้อมูล mini
    2) ตรวจสอบการทำความสะอาดข้อมูล ด้วยการเติมข้อมูลสูญหายในฟีเจอร์ที่ใช้
    3) ข้อมูลคลาส 0 กับคลาส 1 ไม่สมดุล
    4) แก้ด้วย SMOTE ให้จำนวนคลาส 0 และคลาส 1 เท่ากัน
    5) ใช้อัลกอริทึม 4 ตัวเดิม
    6) ใช้ฟีเจอร์ 11 ตัวของ benchmark

สิ่งที่สคริปต์นี้ทำ 4 ส่วน
    ส่วนที่ 1  ตรวจข้อมูลสูญหาย และเปรียบเทียบวิธีเติม 4 แบบ
    ส่วนที่ 2  SMOTE ให้คลาสเท่ากัน 1:1 เฉพาะในชุดฝึก แล้ววัดผลบน validation ตามสัดส่วนจริง
               (เป็นวิธีที่ถูกต้องตามโครงร่างหัวข้อ 7.3.6)
    ส่วนที่ 3  เทียบ 3 แนวทางจัดการความไม่สมดุล: ไม่ปรับ / ถ่วงน้ำหนักคลาส / SMOTE
    ส่วนที่ 4  การวินิจฉัย: ถ้าทำ SMOTE ก่อนแบ่งข้อมูล ตัวเลขจะเป็นอย่างไร
               ส่วนนี้ทำเพื่อ "แสดงให้เห็น" เท่านั้น ไม่ใช่ผลที่รายงานเป็นผลการวิจัย

รันจากรากของ repo:  .\\.venv\\Scripts\\python.exe analysis\\12_smote_mini.py
ไม่แตะชุด test ในทุกส่วน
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
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, log_loss, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "S01-mini"
OUT = REPO / "reports" / "smote_2026-12-01"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20260729
GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)

FEATURES = ["available_history_days", "available_history_months", "tenure_months",
            "overtime_hours_1m", "overtime_hours_3m", "overtime_hours_6m",
            "absence_days_1m", "absence_days_3m", "absence_days_6m",
            "shift_rotation_3m", "months_since_promotion"]
LABEL, SPLIT = "voluntary_attrition_90d", "official_split"
NAME = {"decision_tree": "Decision Tree", "random_forest": "Random Forest",
        "histogram_gradient_boosting": "HistGradientBoosting", "xgboost": "XGBoost"}
# พารามิเตอร์ที่เลือกไว้แล้วในรอบ R1 (ไม่จูนใหม่ เพื่อให้เทียบกับผลเดิมได้)
PARAMS = {
    "decision_tree": {"max_depth": 6, "min_samples_leaf": 100},
    "random_forest": {"n_estimators": 200, "max_depth": 4, "min_samples_leaf": 60},
    "histogram_gradient_boosting": {"max_iter": 100, "max_depth": 4,
                                    "learning_rate": 0.03, "min_samples_leaf": 50},
    "xgboost": {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.03},
}

print("=" * 78)
print("ดำเนินการตามข้อเสนอแนะอาจารย์ที่ปรึกษา 1 ธ.ค. 2569 — ชุด S01-mini")
print("=" * 78)

# =====================================================================
# โหลดข้อมูลและคัดแถวตามเกณฑ์ของ benchmark
# =====================================================================
raw = pd.read_parquet(DATA / "employee_month_features.parquet")
eligible = (raw.complete_followup_90d & raw.proactive_prediction_eligible
            & ~raw.competing_event_90d & raw[LABEL].notna())
df = raw[eligible & raw[SPLIT].isin(["train", "validation"])].copy()
df["month"] = pd.to_datetime(df.reference_date).dt.strftime("%Y-%m")

tr = df[df[SPLIT] == "train"].reset_index(drop=True)
va = df[df[SPLIT] == "validation"].reset_index(drop=True)
ytr = tr[LABEL].to_numpy(int)
yva = va[LABEL].to_numpy(int)
print(f"\nชุดฝึก        {len(tr):,} แถว   คลาส 0 = {(ytr == 0).sum():,}   คลาส 1 = {ytr.sum():,}"
      f"   ({ytr.mean() * 100:.2f}%)")
print(f"ชุด validation {len(va):,} แถว   คลาส 0 = {(yva == 0).sum():,}   คลาส 1 = {yva.sum():,}"
      f"   ({yva.mean() * 100:.2f}%)")
print("ชุด test       ยังไม่เปิดใช้")

# =====================================================================
# ส่วนที่ 1 — ตรวจข้อมูลสูญหาย และเปรียบเทียบวิธีเติม
# =====================================================================
print("\n" + "-" * 78)
print("ส่วนที่ 1  การทำความสะอาดข้อมูล — ตรวจข้อมูลสูญหายของฟีเจอร์ทั้ง 11 ตัว")
print("-" * 78)

miss = pd.DataFrame({
    "ฟีเจอร์": FEATURES,
    "สูญหายในชุดฝึก": [int(tr[f].isna().sum()) for f in FEATURES],
    "ร้อยละ (ฝึก)": [round(tr[f].isna().mean() * 100, 2) for f in FEATURES],
    "สูญหายใน validation": [int(va[f].isna().sum()) for f in FEATURES],
    "ร้อยละ (validation)": [round(va[f].isna().mean() * 100, 2) for f in FEATURES],
})
miss.to_csv(OUT / "01_missing_audit.csv", index=False, encoding="utf-8-sig")
print(miss.to_string(index=False))
has_missing = [f for f in FEATURES if tr[f].isna().any()]
print(f"\nฟีเจอร์ที่มีข้อมูลสูญหาย: {len(has_missing)} จาก {len(FEATURES)} ตัว -> {has_missing}")


def impute(method: str, fit_df: pd.DataFrame, apply_dfs: list[pd.DataFrame]):
    """เติมข้อมูลสูญหาย โดยเรียนรู้ค่าสถิติจาก fit_df เท่านั้น (กันข้อมูลรั่ว)"""
    cols = list(FEATURES)
    if method == "drop":
        cols = [c for c in FEATURES if c not in has_missing]
        return [d[cols].to_numpy(float) for d in apply_dfs], cols

    stat = {}
    for c in has_missing:
        if method in ("median", "median_flag"):
            v = fit_df[c].median()
            stat[c] = 0.0 if pd.isna(v) else float(v)
        elif method == "zero":
            stat[c] = 0.0

    out = []
    for d in apply_dfs:
        x = d[cols].copy()
        for c in has_missing:
            if method == "tenure":            # ไม่เคยเลื่อนตำแหน่ง = นับตั้งแต่เริ่มงาน
                x[c] = x[c].fillna(d["tenure_months"])
            else:
                x[c] = x[c].fillna(stat[c])
        if method == "median_flag":           # เพิ่มคอลัมน์ธงบอกว่าเดิมเป็นค่าว่าง
            for c in has_missing:
                x[f"{c}__missing"] = d[c].isna().astype(float)
        out.append(x.to_numpy(float))
    names = cols + ([f"{c}__missing" for c in has_missing] if method == "median_flag" else [])
    return out, names


def scale(fit_X, *apply_X):
    mu, sd = fit_X.mean(0), fit_X.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    return [(a - mu) / sd for a in (fit_X, *apply_X)]


def build(mid: str, pos_weight: float | None = None, weighted: bool = False):
    p = dict(PARAMS[mid])
    cw = "balanced" if weighted else None
    if mid == "decision_tree":
        return DecisionTreeClassifier(random_state=SEED, class_weight=cw, **p)
    if mid == "random_forest":
        return RandomForestClassifier(random_state=SEED, n_jobs=1, class_weight=cw, **p)
    if mid == "histogram_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=SEED, class_weight=cw, **p)
    return XGBClassifier(random_state=SEED, n_jobs=1, tree_method="hist", eval_metric="aucpr",
                         scale_pos_weight=(pos_weight if weighted else 1), **p)


def evaluate(y, p) -> dict:
    f1s = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in GRID]
    thr = float(GRID[int(np.argmax(f1s))])
    yhat = (p >= thr).astype(int)
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat), "f1": max(f1s),
            "mcc": max(matthews_corrcoef(y, (p >= t).astype(int)) for t in GRID),
            "balanced_accuracy": max(balanced_accuracy_score(y, (p >= t).astype(int)) for t in GRID),
            "brier": brier_score_loss(y, p),
            "log_loss": log_loss(y, np.clip(p, 1e-9, 1 - 1e-9)),
            "threshold": thr, "alert_rate": float(yhat.mean())}


# เปรียบเทียบวิธีเติมข้อมูลสูญหาย (ใช้ HistGB เป็นตัวแทน วัดบน validation)
print("\nเปรียบเทียบวิธีเติมข้อมูลสูญหาย (แบบจำลอง HistGradientBoosting, วัดบน validation)")
imp_rows = []
METHODS = [("median", "เติมด้วยค่ามัธยฐานของชุดฝึก"),
           ("median_flag", "เติมด้วยมัธยฐาน + เพิ่มธงบอกว่าเดิมว่าง"),
           ("tenure", "เติมด้วยอายุงาน (ไม่เคยเลื่อน = นับแต่เริ่มงาน)"),
           ("zero", "เติมด้วย 0"),
           ("drop", "ตัดฟีเจอร์ที่มีค่าว่างออก (เหลือ 10 ตัว)")]
for m, desc in METHODS:
    (Xt, Xv), cols = impute(m, tr, [tr, va])
    Xt_s, Xv_s = scale(Xt, Xv)
    est = build("histogram_gradient_boosting").fit(Xt_s, ytr)
    r = evaluate(yva, est.predict_proba(Xv_s)[:, 1])
    imp_rows.append({"วิธีเติม": desc, "จำนวนฟีเจอร์": len(cols),
                     "PR-AUC": round(r["pr_auc"], 5), "ROC-AUC": round(r["roc_auc"], 4),
                     "MCC": round(r["mcc"], 4), "Balanced Acc": round(r["balanced_accuracy"], 4)})
    print(f"   {desc:<48} ฟีเจอร์ {len(cols):>2}  PR-AUC {r['pr_auc']:.5f}  ROC-AUC {r['roc_auc']:.4f}")
pd.DataFrame(imp_rows).to_csv(OUT / "02_imputation_comparison.csv", index=False, encoding="utf-8-sig")

IMPUTE = "median"          # วิธีที่ใช้ต่อในส่วนที่ 2-4 (ตรงกับ pipeline ของ benchmark)
(Xtr_r, Xva_r), COLS = impute(IMPUTE, tr, [tr, va])
Xtr, Xva = scale(Xtr_r, Xva_r)
print(f"\nส่วนถัดไปใช้วิธี '{IMPUTE}' ซึ่งตรงกับ pipeline มาตรฐานของ benchmark")

# =====================================================================
# ส่วนที่ 2 — SMOTE ให้คลาสเท่ากัน 1:1 เฉพาะในชุดฝึก
# =====================================================================
print("\n" + "-" * 78)
print("ส่วนที่ 2  SMOTE ปรับให้คลาส 0 และคลาส 1 มีจำนวนเท่ากัน (เฉพาะในชุดฝึก)")
print("-" * 78)

sm = SMOTE(sampling_strategy=1.0, k_neighbors=5, random_state=SEED)
Xtr_sm, ytr_sm = sm.fit_resample(Xtr, ytr)
print(f"ก่อน SMOTE   คลาส 0 = {(ytr == 0).sum():,}   คลาส 1 = {ytr.sum():,}   "
      f"อัตราส่วน 1 : {(ytr == 0).sum() / ytr.sum():.1f}")
print(f"หลัง SMOTE   คลาส 0 = {(ytr_sm == 0).sum():,}   คลาส 1 = {ytr_sm.sum():,}   อัตราส่วน 1 : 1")
print(f"สังเคราะห์ตัวอย่างคลาส 1 เพิ่ม {ytr_sm.sum() - ytr.sum():,} แถว")
print("ชุด validation คงสัดส่วนตามธรรมชาติ ไม่ถูก resample (ตามโครงร่างหัวข้อ 7.3.6)")

smote_rows, proba_smote = [], {}
for mid in NAME:
    est = build(mid).fit(Xtr_sm, ytr_sm)
    p = est.predict_proba(Xva)[:, 1]
    proba_smote[mid] = p
    r = evaluate(yva, p)
    smote_rows.append({"แบบจำลอง": NAME[mid], **{k: round(v, 5) for k, v in r.items()}})
    print(f"   {NAME[mid]:<22} PR-AUC {r['pr_auc']:.4f}  ROC-AUC {r['roc_auc']:.4f}  "
          f"F1 {r['f1']:.4f}  MCC {r['mcc']:.4f}  BalAcc {r['balanced_accuracy']:.4f}")
pd.DataFrame(smote_rows).to_csv(OUT / "03_smote_validation.csv", index=False, encoding="utf-8-sig")

# =====================================================================
# ส่วนที่ 3 — เทียบ 3 แนวทางจัดการความไม่สมดุล
# =====================================================================
print("\n" + "-" * 78)
print("ส่วนที่ 3  เปรียบเทียบ 3 แนวทาง (ตอบ RQ2 ของโครงร่าง)")
print("-" * 78)

pos_w = float((ytr == 0).sum() / ytr.sum())
compare = []
for mid in NAME:
    for tag, (X, y, wt) in {
        "ไม่ปรับสมดุล": (Xtr, ytr, False),
        "ถ่วงน้ำหนักคลาส": (Xtr, ytr, True),
        "SMOTE 1:1": (Xtr_sm, ytr_sm, False),
    }.items():
        est = build(mid, pos_weight=pos_w, weighted=wt).fit(X, y)
        r = evaluate(yva, est.predict_proba(Xva)[:, 1])
        compare.append({"แบบจำลอง": NAME[mid], "แนวทาง": tag,
                        **{k: round(v, 5) for k, v in r.items()}})
cmp_df = pd.DataFrame(compare)
cmp_df.to_csv(OUT / "04_imbalance_comparison.csv", index=False, encoding="utf-8-sig")
print(cmp_df.pivot(index="แบบจำลอง", columns="แนวทาง", values="pr_auc").to_string())
print(f"\nระดับเดาสุ่ม (prevalence ของ validation) = {yva.mean():.4f}")

# =====================================================================
# ส่วนที่ 3.5 — ปรับเทียบค่าความน่าจะเป็น (โครงร่างหัวข้อ 7.5.1)
# =====================================================================
print("\n" + "-" * 78)
print("ส่วนที่ 3.5  ปรับเทียบค่าความน่าจะเป็นด้วย Isotonic บน out-of-fold ของชุดฝึก")
print("-" * 78)
print("เหตุผล: การถ่วงน้ำหนักคลาสและ SMOTE ทำให้ค่าความน่าจะเป็นสูงเกินจริง Brier Score จึงแย่ลงมาก")
print("        ตารางที่ 3 ลำดับ 3 ใช้ Brier/Log loss เป็นเกณฑ์กำกับ จึงต้องปรับเทียบก่อนรายงาน")
print("ข้อควรระวัง: ตัวปรับเทียบต้อง fit บนแถวจริงเท่านั้น ห้าม fit บนแถวสังเคราะห์")
print("            มิฉะนั้นจะเรียนรู้อัตราฐาน 50% แทนที่จะเป็น 2.4% ตามความเป็นจริง")

from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold

OOF_FOLDS = 5
skf = StratifiedKFold(n_splits=OOF_FOLDS, shuffle=True, random_state=SEED)

cal_rows = []
for mid in NAME:
    for tag, mode in [("ไม่ปรับสมดุล", "none"), ("ถ่วงน้ำหนักคลาส", "weight"), ("SMOTE 1:1", "smote")]:
        # 1) สร้าง out-of-fold predictions บน "แถวจริง" ของชุดฝึกเท่านั้น
        oof = np.zeros(len(ytr))
        for fit_idx, hold_idx in skf.split(Xtr, ytr):
            Xf, yf = Xtr[fit_idx], ytr[fit_idx]
            if mode == "smote":                       # SMOTE ภายใน fit fold เท่านั้น
                Xf, yf = SMOTE(sampling_strategy=1.0, k_neighbors=5,
                               random_state=SEED).fit_resample(Xf, yf)
            w = float((ytr[fit_idx] == 0).sum() / max((ytr[fit_idx] == 1).sum(), 1))
            est = build(mid, pos_weight=w, weighted=(mode == "weight")).fit(Xf, yf)
            oof[hold_idx] = est.predict_proba(Xtr[hold_idx])[:, 1]   # ทำนายแถวจริงที่กันไว้

        # 2) fit ตัวปรับเทียบบน out-of-fold ของแถวจริง (อัตราฐานจึงเป็น 2.4% ตามจริง)
        cal = IsotonicRegression(out_of_bounds="clip").fit(oof, ytr)

        # 3) fit แบบจำลองสุดท้ายบน train เต็ม แล้วปรับเทียบผลบน validation
        Xf, yf = (Xtr_sm, ytr_sm) if mode == "smote" else (Xtr, ytr)
        est = build(mid, pos_weight=pos_w, weighted=(mode == "weight")).fit(Xf, yf)
        p_raw = est.predict_proba(Xva)[:, 1]
        p_cal = cal.predict(p_raw)

        r_raw, r_cal = evaluate(yva, p_raw), evaluate(yva, p_cal)
        cal_rows.append({"แบบจำลอง": NAME[mid], "แนวทาง": tag,
                         "PR-AUC ก่อนปรับเทียบ": round(r_raw["pr_auc"], 5),
                         "PR-AUC หลังปรับเทียบ": round(r_cal["pr_auc"], 5),
                         "Brier ก่อนปรับเทียบ": round(r_raw["brier"], 5),
                         "Brier หลังปรับเทียบ": round(r_cal["brier"], 5),
                         "Log loss หลังปรับเทียบ": round(r_cal["log_loss"], 5),
                         "ROC-AUC": round(r_cal["roc_auc"], 4),
                         "MCC": round(r_cal["mcc"], 4),
                         "Balanced Acc": round(r_cal["balanced_accuracy"], 4),
                         "F1": round(r_cal["f1"], 4),
                         "Recall": round(r_cal["recall"], 4),
                         "Precision": round(r_cal["precision"], 4),
                         "threshold": r_cal["threshold"]})
        print(f"   {NAME[mid]:<22} {tag:<16} Brier {r_raw['brier']:.4f} -> {r_cal['brier']:.4f}   "
              f"PR-AUC {r_raw['pr_auc']:.4f} -> {r_cal['pr_auc']:.4f}")
cal_df = pd.DataFrame(cal_rows)
cal_df.to_csv(OUT / "06_calibrated_comparison.csv", index=False, encoding="utf-8-sig")

# =====================================================================
# ส่วนที่ 4 — การวินิจฉัย: SMOTE ก่อนแบ่งข้อมูล (ไม่ใช่ผลที่รายงาน)
# =====================================================================
print("\n" + "-" * 78)
print("ส่วนที่ 4  การวินิจฉัย — ถ้าทำ SMOTE ก่อนแบ่งข้อมูล ตัวเลขจะเป็นอย่างไร")
print("-" * 78)
print("*** ส่วนนี้ทำเพื่อแสดงผลกระทบของข้อมูลรั่วไหลเท่านั้น ไม่ใช่ผลการวิจัยที่รายงาน ***")

X_all = np.vstack([Xtr, Xva])
y_all = np.concatenate([ytr, yva])
X_lk, y_lk = SMOTE(sampling_strategy=1.0, k_neighbors=5, random_state=SEED).fit_resample(X_all, y_all)
Xa, Xb, ya, yb = train_test_split(X_lk, y_lk, test_size=0.3, random_state=SEED, stratify=y_lk)
print(f"รวมทุกแถวแล้วทำ SMOTE ก่อน จากนั้นสุ่มแบ่ง 70/30 -> ชุดวัดผลมี {len(yb):,} แถว "
      f"คลาส 1 = {yb.mean() * 100:.1f}%")

leak_rows = []
for mid in NAME:
    est = build(mid).fit(Xa, ya)
    r = evaluate(yb, est.predict_proba(Xb)[:, 1])
    leak_rows.append({"แบบจำลอง": NAME[mid], **{k: round(v, 5) for k, v in r.items()}})
    print(f"   {NAME[mid]:<22} PR-AUC {r['pr_auc']:.4f}  ROC-AUC {r['roc_auc']:.4f}  "
          f"F1 {r['f1']:.4f}  Precision {r['precision']:.4f}  Recall {r['recall']:.4f}")
pd.DataFrame(leak_rows).to_csv(OUT / "05_diagnostic_smote_before_split.csv",
                               index=False, encoding="utf-8-sig")

print("\nเหตุผลที่ตัวเลขในส่วนที่ 4 สูงกว่าส่วนที่ 2 มาก มี 2 ข้อ")
print("  1) SMOTE สร้างแถวสังเคราะห์จากเพื่อนบ้าน แถวสังเคราะห์กับแถวต้นฉบับจึงคล้ายกันมาก")
print("     เมื่อสุ่มแบ่งหลัง SMOTE แถวคู่นี้จะกระจายไปอยู่ทั้งชุดฝึกและชุดวัดผล = ข้อมูลรั่วไหล")
print("  2) ชุดวัดผลมีคลาส 1 ถึง 50% ไม่ใช่ 2.4% ตามความเป็นจริง ฐานของ PR-AUC จึงเป็น 0.5 ไม่ใช่ 0.024")
print("  นอกจากนี้การสุ่มแบ่งแถวยังขัดกับ random_row_split_allowed: false ของ benchmark")

# =====================================================================
summary = {
    "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "dataset": "S01-mini-seed20260728", "seed": SEED, "features": FEATURES,
    "models": list(NAME.values()), "imputation_used": IMPUTE, "test_touched": False,
    "advisor_instructions_2026_12_01": [
        "ใช้ชุด mini", "ตรวจการทำความสะอาดข้อมูลและเติมค่าสูญหาย",
        "แก้ความไม่สมดุลด้วย SMOTE ให้คลาสเท่ากัน", "ใช้ 4 อัลกอริทึมเดิม", "ใช้ 11 ฟีเจอร์ของ benchmark"],
    "missing_audit": miss.to_dict(orient="records"),
    "imputation_comparison": imp_rows,
    "class_balance": {"train_before": {"0": int((ytr == 0).sum()), "1": int(ytr.sum())},
                      "train_after_smote": {"0": int((ytr_sm == 0).sum()), "1": int(ytr_sm.sum())},
                      "validation_untouched": {"0": int((yva == 0).sum()), "1": int(yva.sum())}},
    "smote_validation": smote_rows,
    "imbalance_comparison": compare,
    "calibrated_comparison": cal_rows,
    "calibration_note": ("ปรับเทียบด้วย Isotonic ที่ fit บน out-of-fold ของแถวจริงในชุดฝึกเท่านั้น "
                         f"({OOF_FOLDS} fold) โดย SMOTE ทำภายใน fit fold ของแต่ละรอบ "
                         "เพื่อไม่ให้ตัวปรับเทียบเรียนรู้อัตราฐาน 50% จากแถวสังเคราะห์"),
    "diagnostic_smote_before_split": leak_rows,
    "diagnostic_note": ("ส่วนที่ 4 เป็นการสาธิตผลของข้อมูลรั่วไหล ไม่ใช่ผลการวิจัย "
                        "เพราะ SMOTE ก่อนแบ่งทำให้แถวสังเคราะห์ปรากฏทั้งสองฝั่ง "
                        "และชุดวัดผลไม่คงสัดส่วนคลาสตามธรรมชาติ"),
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nบันทึกผลทั้งหมด -> reports/smote_2026-12-01/")
print("ชุด test ไม่ถูกเปิดใช้ในทุกขั้นตอน")
