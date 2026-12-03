"""FS1 — Feature Study รอบที่ 1 (การสำรวจฟีเจอร์ ไม่ใช่รอบการปรับจูน R)

สถานะ: EXPLORATORY — เป็นหลักฐานประกอบการขออนุมัติขยาย approved features เท่านั้น
       ยังไม่ใช่ผลการวิจัยที่รายงานได้ จนกว่าอาจารย์ที่ปรึกษาจะอนุมัติแก้ evaluation configuration

รันจากรากของ repo:
    .\\.venv\\Scripts\\python.exe analysis\\06_feature_study.py

เหตุผลของการทดลองนี้ (ตรวจสอบได้จากซอร์สโค้ดของ benchmark):
    src/opensynhr/generator/separation.py คำนวณ is_late = (late_minutes > 0)
    และ configs/generator/separation_mini.yaml ตั้ง voluntary_late: 0.80
    -> generator ใช้ "การมาสาย" กำหนดโอกาสลาออกโดยสมัครใจจริง
       แต่ approved features มีเฉพาะ absence และ overtime ไม่มีฟีเจอร์การมาสาย

สิ่งที่ทำ
    A) สร้างฟีเจอร์ใหม่จาก attendance_daily ด้วย "กฎกัน leakage เดียวกับ contract"
       (ใช้เฉพาะแถวที่ work_month <= reference_month และ recorded_at month <= reference_month)
    B) สร้างฟีเจอร์จากตารางที่ไม่เคยถูกใช้ (อายุ ระยะทาง เงินเดือน แผนก ประเภทแรงงาน)
       เพื่อ "ทดสอบสมมติฐานว่าง" — คาดว่าไม่ช่วย เพราะ generator ไม่ได้ใช้ฟิลด์เหล่านี้
    C) วัดด้วย Time-aware CV ภายใน train เป็นหลัก แตะ validation ครั้งเดียวตอนสรุป

ไม่แตะ: tuning_grid.yaml, experiments/runs.csv, best_candidates_R1.json, champion เดิม, ชุด test
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "S01-mini"
OUT = REPO / "experiments" / "feature_study"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20260729
STATUS = "exploratory — pending advisor approval, not a reported result"

CONTRACT = ["available_history_days", "available_history_months", "tenure_months",
            "overtime_hours_1m", "overtime_hours_3m", "overtime_hours_6m",
            "absence_days_1m", "absence_days_3m", "absence_days_6m",
            "shift_rotation_3m", "months_since_promotion"]

print(f"[FS1] {STATUS}\n")

# =====================================================================
# A) ฟีเจอร์ใหม่จาก attendance_daily — ใช้กฎกัน leakage เดียวกับ feature_mart.py
# =====================================================================
print("A) สร้างฟีเจอร์การมาสาย / กลับก่อน จาก attendance_daily ...")
att = pd.read_parquet(DATA / "attendance_daily.parquet")
att["work_date"] = pd.to_datetime(att["work_date"])
# เดือนลำดับ (ordinal) แบบเดียวกับ _month_ordinal ของ benchmark
att["work_month"] = att["work_date"].dt.year * 12 + att["work_date"].dt.month
att["available_month"] = att["recorded_at"].dt.year * 12 + att["recorded_at"].dt.month
att["late_days"] = (att["late_minutes"] > 0).astype("int16")          # ตรงกับ is_late ของ generator
att["early_leave_days"] = (att["early_leave_minutes"] > 0).astype("int16")

monthly = (att.groupby(["employment_episode_id", "work_month", "available_month"], as_index=False, sort=True)
             .agg(late_days=("late_days", "sum"), late_minutes=("late_minutes", "sum"),
                  early_leave_days=("early_leave_days", "sum"), worked_days=("work_date", "size")))
by_ep = {e: (g["work_month"].to_numpy(np.int32), g["available_month"].to_numpy(np.int32),
             g["late_days"].to_numpy(float), g["late_minutes"].to_numpy(float),
             g["early_leave_days"].to_numpy(float), g["worked_days"].to_numpy(float))
         for e, g in monthly.groupby("employment_episode_id", sort=False)}

fm = pd.read_parquet(DATA / "employee_month_features.parquet")
fm["reference_date"] = pd.to_datetime(fm["reference_date"])
fm["ref_month"] = fm["reference_date"].dt.year * 12 + fm["reference_date"].dt.month

NEW_ATT = []
rows = []
for r in fm.itertuples():
    d = by_ep.get(r.employment_episode_id)
    f = {}
    if d is None:
        for m in (1, 3, 6):
            f[f"late_days_{m}m"] = 0.0; f[f"late_minutes_{m}m"] = 0.0
        f["early_leave_days_3m"] = 0.0; f["late_rate_3m"] = 0.0
    else:
        wm, am, ld, lm, el, wd = d
        avail = (wm <= r.ref_month) & (am <= r.ref_month)        # กฎกัน leakage เดียวกับ contract
        for m in (1, 3, 6):
            w = avail & (wm >= r.ref_month - m + 1)
            f[f"late_days_{m}m"] = float(ld[w].sum())
            f[f"late_minutes_{m}m"] = float(lm[w].sum())
        w3 = avail & (wm >= r.ref_month - 2)
        f["early_leave_days_3m"] = float(el[w3].sum())
        wdays = float(wd[w3].sum())
        f["late_rate_3m"] = float(ld[w3].sum() / wdays) if wdays > 0 else 0.0   # ตรงกับ late_rate ของ generator
    rows.append(f)
NEW_ATT = list(rows[0])
fm = pd.concat([fm.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
print(f"   เพิ่ม {len(NEW_ATT)} ฟีเจอร์: {', '.join(NEW_ATT)}")

# =====================================================================
# B) ฟีเจอร์จากตารางที่ไม่เคยถูกใช้ (กลุ่มควบคุม — คาดว่าไม่ช่วย)
# =====================================================================
print("B) สร้างฟีเจอร์จากตารางที่ไม่เคยถูกใช้ (อายุ ระยะทาง เงินเดือน แผนก) ...")
epi = pd.read_parquet(DATA / "employment_episode.parquet")
emp = pd.read_parquet(DATA / "employee_master.parquet")
org = pd.read_parquet(DATA / "organization_history.parquet")
base = epi.merge(emp, on="synthetic_person_id", how="left")
fm = fm.merge(base[["employment_episode_id", "synthetic_person_id", "birth_year",
                    "distance_band", "education_level", "contract_type", "labor_type"]],
              on="employment_episode_id", how="left")
fm["age_years"] = fm["reference_date"].dt.year - fm["birth_year"]
DIST = {"LT_5KM": 1, "KM_5_15": 2, "KM_15_30": 3, "GT_30KM": 4, "UNKNOWN": 0}
EDU = {"PRIMARY": 1, "LOWER_SECONDARY": 2, "UPPER_SECONDARY": 3, "VOCATIONAL": 4, "BACHELOR": 5, "UNKNOWN": 0}
fm["distance_rank"] = fm["distance_band"].map(DIST).fillna(0)
fm["education_rank"] = fm["education_level"].map(EDU).fillna(0)
fm["is_fixed_term"] = (fm["contract_type"] == "FIXED_TERM").astype(int)
fm["is_direct_labor"] = (fm["labor_type"] == "DIRECT").astype(int)

# สถานะองค์กร ณ reference date (ใช้ recorded_at <= reference_date เหมือน contract)
org["effective_start"] = pd.to_datetime(org["effective_start"]).dt.tz_localize(None)
org["recorded_at"] = pd.to_datetime(org["recorded_at"]).dt.tz_localize(None)
SAL = {f"S{i}": i for i in range(1, 7)}
JOB = {f"J{i}": i for i in range(1, 6)}
org = org.sort_values("effective_start")
o_by_ep = {e: g for e, g in org.groupby("employment_episode_id", sort=False)}
sal, job, dept = [], [], []
for r in fm.itertuples():
    g = o_by_ep.get(r.employment_episode_id)
    if g is None:
        sal.append(0); job.append(0); dept.append("NA"); continue
    v = g[(g.effective_start <= r.reference_date) & (g.recorded_at <= r.reference_date)]
    if v.empty:
        sal.append(0); job.append(0); dept.append("NA")
    else:
        last = v.iloc[-1]
        sal.append(SAL.get(last.salary_band, 0)); job.append(JOB.get(last.job_level, 0)); dept.append(last.department_code)
fm["salary_rank"] = sal
fm["job_level_rank"] = job
fm["dept_is_direct"] = pd.Series(dept).isin(["MFG", "QA", "WHS"]).astype(int).to_numpy()
NEW_CTRL = ["age_years", "distance_rank", "education_rank", "is_fixed_term",
            "is_direct_labor", "salary_rank", "job_level_rank", "dept_is_direct"]
print(f"   เพิ่ม {len(NEW_CTRL)} ฟีเจอร์: {', '.join(NEW_CTRL)}")

# =====================================================================
# เตรียมชุดข้อมูลตาม eligibility เดียวกับ contract
# =====================================================================
el = (fm["voluntary_attrition_90d"].notna() & fm["complete_followup_90d"]
      & fm["proactive_prediction_eligible"] & ~fm["competing_event_90d"])
sup = fm[el & fm["official_split"].isin(["train", "validation"])].copy()
sup["y"] = sup["voluntary_attrition_90d"].astype(int)
tr = sup[sup.official_split == "train"].copy()
va = sup[sup.official_split == "validation"].copy()
tr["mo"] = tr["ref_month"].rank(method="dense").astype(int)
print(f"\n   train {len(tr)} แถว / {tr.y.sum()} positives | validation {len(va)} แถว / {va.y.sum()} positives")

# =====================================================================
# 1) Univariate screening บน train เท่านั้น
# =====================================================================
print("\n1) ความสามารถจำแนกของฟีเจอร์เดี่ยว (train เท่านั้น)")
uni = []
for f in CONTRACT + NEW_ATT + NEW_CTRL:
    v = tr[f].astype(float).fillna(tr[f].astype(float).median())
    if v.nunique() < 2:
        continue
    auc = roc_auc_score(tr.y, v)
    uni.append({"feature": f, "กลุ่ม": "contract" if f in CONTRACT else ("ใหม่: การมาสาย" if f in NEW_ATT else "ใหม่: ตารางอื่น"),
                "auc": auc, "auc_strength": max(auc, 1 - auc), "ap": average_precision_score(tr.y, v)})
uni = pd.DataFrame(uni).sort_values("auc_strength", ascending=False)
uni.round(4).to_csv(OUT / "fs1_univariate.csv", index=False, encoding="utf-8-sig")
print(uni.head(14).round(4).to_string(index=False))

# =====================================================================
# 2) Time-aware CV ภายใน train — เทียบชุดฟีเจอร์ (ใช้ champion params ของ R1)
# =====================================================================
print("\n2) Time-aware CV ภายใน train (fold + embargo เดียวกับ R1) — champion params ของ R1")
best = json.load(open(REPO / "experiments" / "best_candidates_R1.json", encoding="utf-8"))["best_candidates"]["xgboost"]["params"]
n_months = int(tr["mo"].max())
FOLDS = []
for i in range(3):
    se = n_months - (2 - i) * 3
    ss = se - 2
    fe = ss - 4
    FOLDS.append((fe, ss, se))


def prep(a, b):
    med = np.nanmedian(a, axis=0); med = np.where(np.isnan(med), 0.0, med)
    A, B = np.where(np.isnan(a), med, a), np.where(np.isnan(b), med, b)
    mu, sd = A.mean(0), np.where(A.std(0) == 0, 1.0, A.std(0))
    return (A - mu) / sd, (B - mu) / sd


def cv_score(feats):
    out = []
    for fe, ss, se in FOLDS:
        m1 = tr["mo"] <= fe
        m2 = (tr["mo"] >= ss) & (tr["mo"] <= se)
        Xf, Xs = prep(tr.loc[m1, feats].astype(float).to_numpy(), tr.loc[m2, feats].astype(float).to_numpy())
        yf, ys = tr.loc[m1, "y"].to_numpy(), tr.loc[m2, "y"].to_numpy()
        p = dict(best); p["scale_pos_weight"] = float((yf == 0).sum() / max((yf == 1).sum(), 1))
        e = XGBClassifier(random_state=SEED, n_jobs=1, tree_method="hist", eval_metric="aucpr", **p).fit(Xf, yf)
        out.append(average_precision_score(ys, e.predict_proba(Xs)[:, 1]))
    return float(np.mean(out)), float(np.std(out)), out


SETS = {
    "A. contract 11 ตัว (ของเดิม)": CONTRACT,
    "B. contract + การมาสาย": CONTRACT + NEW_ATT,
    "C. contract + ตารางอื่น (อายุ/ระยะทาง/เงินเดือน)": CONTRACT + NEW_CTRL,
    "D. contract + ทั้งหมด": CONTRACT + NEW_ATT + NEW_CTRL,
    "E. การมาสายอย่างเดียว": NEW_ATT,
}
res = []
for name, feats in SETS.items():
    m, s, folds = cv_score(feats)
    res.append({"ชุดฟีเจอร์": name, "จำนวนฟีเจอร์": len(feats), "mean CV PR-AUC": m, "std": s,
                "fold1": folds[0], "fold2": folds[1], "fold3": folds[2]})
    print(f"   {name:<48} {len(feats):>2} ตัว  mean={m:.4f} (±{s:.4f})")
cv = pd.DataFrame(res)
cv.round(5).to_csv(OUT / "fs1_cv_feature_sets.csv", index=False, encoding="utf-8-sig")
baseline = cv.iloc[0]["mean CV PR-AUC"]
cv["เทียบของเดิม"] = cv["mean CV PR-AUC"] - baseline

# =====================================================================
# 3) ยืนยันบน validation ครั้งเดียว (ชุด A กับ B เท่านั้น เพื่อไม่ให้ validation สึกหรอ)
# =====================================================================
print("\n3) ยืนยันบน validation ครั้งเดียว (เฉพาะชุด A และ B)")
val = []
for name in ["A. contract 11 ตัว (ของเดิม)", "B. contract + การมาสาย"]:
    feats = SETS[name]
    Xt, Xv = prep(tr[feats].astype(float).to_numpy(), va[feats].astype(float).to_numpy())
    p = dict(best); p["scale_pos_weight"] = float((tr.y == 0).sum() / (tr.y == 1).sum())
    e = XGBClassifier(random_state=SEED, n_jobs=1, tree_method="hist", eval_metric="aucpr", **p).fit(Xt, tr.y.to_numpy())
    pr = e.predict_proba(Xv)[:, 1]
    ap, auc = average_precision_score(va.y, pr), roc_auc_score(va.y, pr)
    val.append({"ชุดฟีเจอร์": name, "PR-AUC (validation)": ap, "ROC-AUC": auc})
    print(f"   {name:<48} PR-AUC={ap:.4f}  ROC-AUC={auc:.4f}")
prev = float(va.y.mean())
print(f"   {'เกณฑ์เดาสุ่ม (prevalence)':<48} PR-AUC={prev:.4f}  ROC-AUC=0.5000")
pd.DataFrame(val).round(5).to_csv(OUT / "fs1_validation.csv", index=False, encoding="utf-8-sig")

summary = {
    "study_id": "FS1", "status": STATUS, "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "seed": SEED, "test_touched": False,
    "rationale": "generator separation.py uses is_late=(late_minutes>0) with voluntary_late=0.80 but approved features contain no lateness feature",
    "new_attendance_features": NEW_ATT, "new_control_features": NEW_CTRL,
    "cv_feature_sets": cv.round(5).to_dict(orient="records"),
    "validation_single_check": val, "validation_prevalence": round(prev, 4),
    "top_univariate": uni.head(10).round(4).to_dict(orient="records"),
}
(OUT / "fs1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nบันทึก -> experiments/feature_study/ (fs1_summary.json + 3 CSV)")
print("ไม่ได้แตะ runs.csv / best_candidates_R1.json / tuning_grid.yaml / ชุด test")
