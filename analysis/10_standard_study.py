"""การศึกษาบนชุด S01-standard (20,000 คน / 51 เดือน) ตามที่อาจารย์ที่ปรึกษาแนะนำให้ลองชุดใหญ่กว่า mini

ส่วนที่ 1  Baseline — 4 แบบจำลอง ฟีเจอร์ตาม contract 11 ตัว + ตัวชี้วัดครบตารางที่ 3
ส่วนที่ 2  FS2 — ทดสอบฟีเจอร์เพิ่มเติม 24 ตัว (การมาสาย / ประเภทการลา / เงินเดือน / บุคคล-องค์กร)
ส่วนที่ 3  Feature Selection — เทียบ 4 ชุดฟีเจอร์

รันจากรากของ repo:
    .\\.venv\\Scripts\\python.exe analysis\\10_standard_study.py

ไม่แตะชุด test · ใช้ evaluation config สำหรับ standard (เพิ่มไฟล์ใหม่ ไม่แก้ของเดิม)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, log_loss, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "S01-standard"
OUT = REPO / "reports" / "standard_2026-11-29"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20260729
GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)
NAME = {"decision_tree": "Decision Tree", "random_forest": "Random Forest",
        "histogram_gradient_boosting": "HistGradientBoosting", "xgboost": "XGBoost"}
CONTRACT = ["available_history_days", "available_history_months", "tenure_months",
            "overtime_hours_1m", "overtime_hours_3m", "overtime_hours_6m",
            "absence_days_1m", "absence_days_3m", "absence_days_6m",
            "shift_rotation_3m", "months_since_promotion"]
params_R1 = json.load(open(REPO / "experiments/best_candidates_R1.json", encoding="utf-8"))["best_candidates"]

print("การศึกษาบนชุด S01-standard\n")

# =====================================================================
# โหลดข้อมูล + สร้างฟีเจอร์เพิ่มเติม
# =====================================================================
fm = pd.read_parquet(DATA / "employee_month_features.parquet")
fm["reference_date"] = pd.to_datetime(fm["reference_date"])
fm["ref_month"] = fm["reference_date"].dt.year * 12 + fm["reference_date"].dt.month

print("สร้างฟีเจอร์เพิ่มเติมจาก attendance_daily (ใช้กฎกัน leakage เดียวกับ contract) ...")
att = pd.read_parquet(DATA / "attendance_daily.parquet")
att["work_date"] = pd.to_datetime(att["work_date"])
att["work_month"] = att["work_date"].dt.year * 12 + att["work_date"].dt.month
att["avail_month"] = att["recorded_at"].dt.year * 12 + att["recorded_at"].dt.month
att["late_d"] = (att["late_minutes"] > 0).astype("int16")
att["early_d"] = (att["early_leave_minutes"] > 0).astype("int16")
for code in ("SICK", "PERSONAL", "UNPAID", "ABSENT"):
    att[f"c_{code}"] = (att["absence_code"] == code).astype("int16")
att["any_abs"] = att["absence_code"].notna().astype("int16")

monthly = (att.groupby(["employment_episode_id", "work_month", "avail_month"], as_index=False, sort=True)
           .agg(late_d=("late_d", "sum"), late_min=("late_minutes", "sum"), early_d=("early_d", "sum"),
                sick=("c_SICK", "sum"), personal=("c_PERSONAL", "sum"), unpaid=("c_UNPAID", "sum"),
                nocall=("c_ABSENT", "sum"), anyabs=("any_abs", "sum"), wdays=("work_date", "size")))
cols = ["late_d", "late_min", "early_d", "sick", "personal", "unpaid", "nocall", "anyabs", "wdays"]
by_ep = {e: (g["work_month"].to_numpy(np.int32), g["avail_month"].to_numpy(np.int32),
             {c: g[c].to_numpy(float) for c in cols}) for e, g in monthly.groupby("employment_episode_id", sort=False)}

LATE = ["late_days_1m", "late_days_3m", "late_days_6m", "late_minutes_3m", "late_rate_3m", "early_leave_days_3m"]
LEAVE = ["sick_days_3m", "personal_days_3m", "unpaid_days_3m", "nocall_days_3m", "sick_ratio_3m", "nocall_ratio_3m"]
rows = []
for r in fm.itertuples():
    d = by_ep.get(r.employment_episode_id)
    f = dict.fromkeys(LATE + LEAVE, 0.0)
    if d is not None:
        wm, am, v = d
        av = (wm <= r.ref_month) & (am <= r.ref_month)
        for m, key in ((1, "1m"), (3, "3m"), (6, "6m")):
            w = av & (wm >= r.ref_month - m + 1)
            if f"late_days_{key}" in f:
                f[f"late_days_{key}"] = v["late_d"][w].sum()
        w3 = av & (wm >= r.ref_month - 2)
        wd = v["wdays"][w3].sum()
        ab = v["anyabs"][w3].sum()
        f["late_minutes_3m"] = v["late_min"][w3].sum()
        f["late_rate_3m"] = v["late_d"][w3].sum() / wd if wd else 0.0
        f["early_leave_days_3m"] = v["early_d"][w3].sum()
        f["sick_days_3m"] = v["sick"][w3].sum()
        f["personal_days_3m"] = v["personal"][w3].sum()
        f["unpaid_days_3m"] = v["unpaid"][w3].sum()
        f["nocall_days_3m"] = v["nocall"][w3].sum()
        f["sick_ratio_3m"] = v["sick"][w3].sum() / ab if ab else 0.0
        f["nocall_ratio_3m"] = v["nocall"][w3].sum() / ab if ab else 0.0
    rows.append(f)
fm = pd.concat([fm.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
print(f"   การมาสาย {len(LATE)} ตัว · ประเภทการลา {len(LEAVE)} ตัว")

print("สร้างฟีเจอร์จาก employee_master / employment_episode / organization_history ...")
epi = pd.read_parquet(DATA / "employment_episode.parquet")
emp = pd.read_parquet(DATA / "employee_master.parquet")
org = pd.read_parquet(DATA / "organization_history.parquet")
base = epi.merge(emp, on="synthetic_person_id", how="left")
fm = fm.merge(base[["employment_episode_id", "birth_year", "distance_band", "education_level",
                    "contract_type", "labor_type"]], on="employment_episode_id", how="left")
fm["age_years"] = fm["reference_date"].dt.year - fm["birth_year"]
fm["distance_rank"] = fm["distance_band"].map({"LT_5KM": 1, "KM_5_15": 2, "KM_15_30": 3, "GT_30KM": 4}).fillna(0)
fm["education_rank"] = fm["education_level"].map(
    {"PRIMARY": 1, "LOWER_SECONDARY": 2, "UPPER_SECONDARY": 3, "VOCATIONAL": 4, "BACHELOR": 5}).fillna(0)
fm["is_fixed_term"] = (fm["contract_type"] == "FIXED_TERM").astype(int)
fm["is_direct_labor"] = (fm["labor_type"] == "DIRECT").astype(int)

org["effective_start"] = pd.to_datetime(org["effective_start"]).dt.tz_localize(None)
org["recorded_at"] = pd.to_datetime(org["recorded_at"]).dt.tz_localize(None)
SAL = {f"S{i}": i for i in range(1, 7)}
JOB = {f"J{i}": i for i in range(1, 6)}
org["sal_n"] = org["salary_band"].map(SAL).fillna(0).astype(float)
org["job_n"] = org["job_level"].map(JOB).fillna(0).astype(float)
org = org.sort_values(["employment_episode_id", "effective_start"])
# แปลงเป็น numpy ต่อ episode (แต่ละ episode มีไม่เกิน 5 แถว) -- เร็วกว่ากรอง DataFrame ทีละแถวมาก
o_np = {e: (g["effective_start"].to_numpy("datetime64[ns]"), g["recorded_at"].to_numpy("datetime64[ns]"),
            g["sal_n"].to_numpy(), g["job_n"].to_numpy())
        for e, g in org.groupby("employment_episode_id", sort=False)}
ref_ns = fm["reference_date"].to_numpy("datetime64[ns]")
n = len(fm)
sal = np.zeros(n); job = np.zeros(n); msal = np.full(n, np.nan); nsal = np.zeros(n)
eps = fm["employment_episode_id"].to_numpy()
DAY = np.timedelta64(1, "D")
for i in range(n):
    d = o_np.get(eps[i])
    if d is None:
        continue
    st, rc, sb, jb = d
    m = (st <= ref_ns[i]) & (rc <= ref_ns[i])
    if not m.any():
        continue
    sb_v, jb_v, st_v = sb[m], jb[m], st[m]
    sal[i] = sb_v[-1]; job[i] = jb_v[-1]
    if len(sb_v) > 1:
        ch = np.nonzero(np.diff(sb_v) != 0)[0]
        if len(ch):
            msal[i] = (ref_ns[i] - st_v[ch[-1] + 1]) / DAY / 30.4375
            nsal[i] = int(((st_v[1:] > ref_ns[i] - 365 * DAY) & (np.diff(sb_v) != 0)).sum())
fm["salary_rank"] = sal
fm["job_level_rank"] = job
fm["months_since_salary_change"] = msal
fm["salary_changes_12m"] = nsal
PERSON = ["age_years", "distance_rank", "education_rank", "is_fixed_term", "is_direct_labor"]
SALARY = ["salary_rank", "job_level_rank", "months_since_salary_change", "salary_changes_12m"]
print(f"   เงินเดือน/ตำแหน่ง {len(SALARY)} ตัว · บุคคล-องค์กร {len(PERSON)} ตัว")
NEW_ALL = LATE + LEAVE + SALARY + PERSON
print(f"   รวมฟีเจอร์เพิ่มเติม {len(NEW_ALL)} ตัว\n")

# =====================================================================
# แบ่งชุดตาม contract eligibility
# =====================================================================
el = (fm["voluntary_attrition_90d"].notna() & fm["complete_followup_90d"]
      & fm["proactive_prediction_eligible"] & ~fm["competing_event_90d"])
sup = fm[el].copy()
sup["y"] = sup["voluntary_attrition_90d"].astype(int)
tr = sup[sup.official_split == "train"].copy()
va = sup[sup.official_split == "validation"].copy()
tr["mo"] = tr["ref_month"].rank(method="dense").astype(int)
va_month = va["reference_date"].dt.strftime("%Y-%m").to_numpy()
prev = float(va.y.mean())
print(f"train {len(tr):,}/{tr.y.sum()} pos | validation {len(va):,}/{va.y.sum()} pos (prevalence {prev:.4f})\n")


def prep(a, b):
    med = np.nanmedian(a, 0); med = np.where(np.isnan(med), 0.0, med)
    A, B = np.where(np.isnan(a), med, a), np.where(np.isnan(b), med, b)
    mu, s = A.mean(0), np.where(A.std(0) == 0, 1.0, A.std(0))
    return (A - mu) / s, (B - mu) / s


def build(mid, p, yt):
    p = dict(p)
    if mid == "decision_tree":
        return DecisionTreeClassifier(random_state=SEED, **p)
    if mid == "random_forest":
        return RandomForestClassifier(random_state=SEED, n_jobs=1, **p)
    if mid == "histogram_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=SEED, **p)
    if p.get("scale_pos_weight") == "balanced":
        p["scale_pos_weight"] = float((yt == 0).sum() / max((yt == 1).sum(), 1))
    return XGBClassifier(random_state=SEED, n_jobs=1, tree_method="hist", eval_metric="aucpr", **p)


# =====================================================================
# ส่วนที่ 1 — Baseline 4 แบบจำลอง + ตัวชี้วัดครบตารางที่ 3
# =====================================================================
print("ส่วนที่ 1 — Baseline (contract 11 ฟีเจอร์, พารามิเตอร์จาก R1) + calibrate ก่อนเทียบ")
Xt, Xv = prep(tr[CONTRACT].astype(float).to_numpy(), va[CONTRACT].astype(float).to_numpy())
ytr, yva = tr.y.to_numpy(), va.y.to_numpy()
n_mo = int(tr["mo"].max())
res, proba = [], {}
for mid, info in params_R1.items():
    est = build(mid, info["params"], ytr).fit(Xt, ytr)
    p_raw = est.predict_proba(Xv)[:, 1]
    oof = np.zeros(len(ytr)); has = np.zeros(len(ytr), bool)
    for cut in range(6, n_mo - 6, 3):
        f = tr["mo"].to_numpy() <= cut
        s = (tr["mo"].to_numpy() > cut + 3) & (tr["mo"].to_numpy() <= cut + 6)
        if s.sum() == 0 or ytr[f].sum() < 10:
            continue
        e = build(mid, info["params"], ytr[f]).fit(Xt[f], ytr[f])
        oof[s] = e.predict_proba(Xt[s])[:, 1]; has[s] = True
    p = IsotonicRegression(out_of_bounds="clip").fit(oof[has], ytr[has]).predict(p_raw) if has.any() else p_raw
    proba[mid] = p
    f1s = [f1_score(yva, (p >= t).astype(int), zero_division=0) for t in GRID]
    bas = [balanced_accuracy_score(yva, (p >= t).astype(int)) for t in GRID]
    mcs = [matthews_corrcoef(yva, (p >= t).astype(int)) for t in GRID]
    tf = GRID[int(np.argmax(f1s))]
    res.append({"model": mid, "pr_auc": average_precision_score(yva, p), "roc_auc": roc_auc_score(yva, p),
                "balanced_accuracy": max(bas), "mcc": max(mcs), "f1": max(f1s),
                "precision": precision_score(yva, (p >= tf).astype(int), zero_division=0),
                "recall": recall_score(yva, (p >= tf).astype(int)),
                "brier": brier_score_loss(yva, p), "log_loss": log_loss(yva, np.clip(p, 1e-9, 1 - 1e-9)),
                "pr_auc_over_prevalence": average_precision_score(yva, p) / prev})
base = pd.DataFrame(res).set_index("model")
base.round(4).to_csv(OUT / "S_baseline_metrics.csv", encoding="utf-8-sig")
print(base[["pr_auc", "pr_auc_over_prevalence", "roc_auc", "balanced_accuracy", "mcc", "f1", "brier"]].round(4).to_string())
print(f"   เดาสุ่ม: pr_auc={prev:.4f} roc_auc=0.5 balanced_accuracy=0.5 mcc=0\n")

# =====================================================================
# ส่วนที่ 2 — FS2 univariate screening
# =====================================================================
print("ส่วนที่ 2 — FS2 ความสามารถจำแนกของฟีเจอร์เดี่ยว (train)")
uni = []
GROUP = {**{f: "contract" for f in CONTRACT}, **{f: "การมาสาย" for f in LATE},
         **{f: "ประเภทการลา" for f in LEAVE}, **{f: "เงินเดือน/ตำแหน่ง" for f in SALARY},
         **{f: "บุคคล/องค์กร" for f in PERSON}}
for f in CONTRACT + NEW_ALL:
    v = tr[f].astype(float)
    v = v.fillna(v.median())
    if v.nunique() < 2:
        continue
    a = roc_auc_score(ytr, v)
    uni.append({"feature": f, "กลุ่ม": GROUP[f], "auc": a, "auc_strength": max(a, 1 - a)})
uni = pd.DataFrame(uni).sort_values("auc_strength", ascending=False)
uni.round(4).to_csv(OUT / "S_fs2_univariate.csv", index=False, encoding="utf-8-sig")
print(uni.head(12).round(4).to_string(index=False))
print("\n   สรุปตามกลุ่ม (ค่า auc_strength สูงสุดในกลุ่ม):")
print(uni.groupby("กลุ่ม").auc_strength.max().sort_values(ascending=False).round(4).to_string())

# =====================================================================
# ส่วนที่ 3 — Feature Selection + ชุดฟีเจอร์เพิ่มเติม (Time-aware CV ใน train)
# =====================================================================
print("\nส่วนที่ 3 — เทียบชุดฟีเจอร์ด้วย Time-aware CV ภายใน train")
FOLDS = [(n_mo - (3 - i) * 4 - 4, n_mo - (3 - i) * 4 - 3, n_mo - (3 - i) * 4) for i in range(1, 4)]
SETS = {
    "S-All (contract 11)": CONTRACT,
    "S-NoDup (9)": [f for f in CONTRACT if f not in ("available_history_months", "tenure_months")],
    "S-Top5": ["overtime_hours_6m", "available_history_days", "absence_days_6m", "months_since_promotion", "overtime_hours_3m"],
    "S-Behaviour (6)": ["overtime_hours_1m", "overtime_hours_3m", "overtime_hours_6m", "absence_days_1m", "absence_days_3m", "absence_days_6m"],
    "+ การมาสาย": CONTRACT + LATE,
    "+ ประเภทการลา": CONTRACT + LEAVE,
    "+ เงินเดือน/ตำแหน่ง": CONTRACT + SALARY,
    "+ บุคคล/องค์กร": CONTRACT + PERSON,
    "+ ทั้งหมด": CONTRACT + NEW_ALL,
}
bp = params_R1["histogram_gradient_boosting"]["params"]
cvres = []
for name, feats in SETS.items():
    sc = []
    for fe, ss, se in FOLDS:
        m1 = tr["mo"].to_numpy() <= fe
        m2 = (tr["mo"].to_numpy() >= ss) & (tr["mo"].to_numpy() <= se)
        if m1.sum() == 0 or m2.sum() == 0 or ytr[m2].sum() < 10:
            continue
        a, b2 = prep(tr.loc[m1, feats].astype(float).to_numpy(), tr.loc[m2, feats].astype(float).to_numpy())
        e = HistGradientBoostingClassifier(random_state=SEED, **bp).fit(a, ytr[m1])
        sc.append(average_precision_score(ytr[m2], e.predict_proba(b2)[:, 1]))
    cvres.append({"ชุดฟีเจอร์": name, "n": len(feats), "mean CV PR-AUC": float(np.mean(sc)), "std": float(np.std(sc))})
    print(f"   {name:<26} {len(feats):>2} ตัว  mean={np.mean(sc):.4f} (±{np.std(sc):.4f})")
cv = pd.DataFrame(cvres)
cv["เทียบ S-All"] = cv["mean CV PR-AUC"] - cv.iloc[0]["mean CV PR-AUC"]
cv.round(5).to_csv(OUT / "S_fs2_feature_sets.csv", index=False, encoding="utf-8-sig")

summary = {
    "dataset": "S01-standard-seed20260728", "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "seed": SEED, "test_touched": False,
    "scale": {"train_rows": int(len(tr)), "train_pos": int(ytr.sum()),
              "validation_rows": int(len(va)), "validation_pos": int(yva.sum()),
              "prevalence": round(prev, 4), "epv": round(float(ytr.sum()) / 11, 1)},
    "baseline_metrics": base.round(5).to_dict(orient="index"),
    "fs2_new_features": {"การมาสาย": LATE, "ประเภทการลา": LEAVE, "เงินเดือน/ตำแหน่ง": SALARY, "บุคคล/องค์กร": PERSON},
    "fs2_univariate_top10": uni.head(10).round(4).to_dict(orient="records"),
    "feature_sets_cv": cv.round(5).to_dict(orient="records"),
}
(OUT / "S_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nบันทึก -> reports/standard_2026-11-29/")
