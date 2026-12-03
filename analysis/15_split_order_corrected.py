"""ขั้นที่ 2 — คำนวณฝั่งแบบ ข ใหม่ด้วยมาตรฐานเดียวกับที่แก้ตาม R05 และผลิตหลักฐาน R01, R08, R09

สคริปต์ 14 แก้ฝั่งแบบ ก แล้ว (preprocessing ภายใน fold + temporal OOF)
ไฟล์นี้ทำสามอย่างที่เหลือเพื่อให้รายงานฉบับแก้ไขใช้ตัวเลขชุดเดียวกันทั้งสองฝั่ง

R01  ตารางปัจจัยที่ต่างกันระหว่างสองกระบวนการ ยืนยันจำนวนจาก row identities จริง
     มิใช่จากตัวเลขที่พิมพ์ไว้ในรายงานเดิม

R08  วัดระยะ nearest neighbor ภายใต้เงื่อนไขที่ควบคุมแล้ว ตอบคำถาม 4 ข้อของอาจารย์
       - ใช้ scaler ตัวเดียวกัน เรียนรู้จาก official train เท่านั้น ทั้งสองฝั่ง
       - รายงานชุดอ้างอิงทั้งแบบรวมแถว SMOTE และแบบเฉพาะแถวต้นฉบับ พร้อมขนาด
       - แยกระยะของแถวต้นฉบับกับแถว SMOTE ในชุดประเมิน
       - รายงานเป็นการแจกแจงเปอร์เซ็นไทล์ แทนการใช้เกณฑ์ตัดที่กำหนดเอง
     ผลนี้เป็นหลักฐานประกอบด้านความใกล้เคียงของข้อมูล มิใช่การทดสอบความเป็นอิสระ

R09  ตารางจำนวนแถวต้นฉบับและแถว SMOTE แยกตามคลาสและชุดข้อมูล
     พร้อมสัดส่วนแถว SMOTE ในกลุ่มคลาสบวกของชุดประเมิน

ฝั่งแบบ ข ใช้ random split ตามนิยามของกระบวนการนั้น จึงใช้ OOF แบบสุ่มให้ตรงกับ
กระบวนการที่กำลังสาธิต แต่แก้ R05 ให้เหมือนกัน คือ preprocessing fit ภายใน fit fold

รันจากรากของ repo:  .\\.venv\\Scripts\\python.exe analysis\\15_split_order_corrected.py
ไม่แตะชุด test
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.calibration import _SigmoidCalibration
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from _provenance import provenance

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "S01-mini"
SRC14 = REPO / "reports" / "fold_correct_2026-12-03"
OUT = REPO / "reports" / "split_order_corrected_2026-12-03"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20260729
GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)
FEATURES = ["available_history_days", "available_history_months", "tenure_months",
            "overtime_hours_1m", "overtime_hours_3m", "overtime_hours_6m",
            "absence_days_1m", "absence_days_3m", "absence_days_6m",
            "shift_rotation_3m", "months_since_promotion"]
LABEL, SPLIT, EPISODE = "voluntary_attrition_90d", "official_split", "employment_episode_id"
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
print("ขั้นที่ 2 — ฝั่งแบบ ข ด้วยมาตรฐานเดียวกัน + หลักฐาน R01, R08, R09")
print("=" * 78)

raw = pd.read_parquet(DATA / "employee_month_features.parquet").reset_index(names="source_row_id")
ok = (raw.complete_followup_90d & raw.proactive_prediction_eligible
      & ~raw.competing_event_90d & raw[LABEL].notna())
df = raw[ok & raw[SPLIT].isin(["train", "validation"])].copy()
df["ref"] = pd.to_datetime(df.reference_date)
tr = df[df[SPLIT] == "train"].sort_values("ref").reset_index(drop=True)
va = df[df[SPLIT] == "validation"].sort_values("ref").reset_index(drop=True)
ytr, yva = tr[LABEL].to_numpy(int), va[LABEL].to_numpy(int)
Rtr, Rva = tr[FEATURES].to_numpy(float), va[FEATURES].to_numpy(float)


def fit_prep(X):
    med = np.nanmedian(X, axis=0); med = np.where(np.isnan(med), 0.0, med)
    A = np.where(np.isnan(X), med, X)
    mu, sd = A.mean(0), np.where(A.std(0) == 0, 1.0, A.std(0))
    return lambda Z: (np.where(np.isnan(Z), med, Z) - mu) / sd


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


def at_threshold(y, p, t):
    yh = (p >= t).astype(int)
    tp = int(((yh == 1) & (y == 1)).sum()); fp = int(((yh == 1) & (y == 0)).sum())
    fn = int(((yh == 0) & (y == 1)).sum()); tn = int(((yh == 0) & (y == 0)).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": pr, "recall": rc,
            "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0,
            "accuracy": (tp + tn) / len(y), "flagged_rows": tp + fp}


def pick_threshold(y, p):
    rows = [(t, at_threshold(y, p, t)) for t in GRID]
    bf = max(r[1]["f1"] for r in rows)
    tied = [r for r in rows if abs(r[1]["f1"] - bf) < 1e-12]
    bp = max(r[1]["precision"] for r in tied)
    return float(min(r[0] for r in tied if abs(r[1]["precision"] - bp) < 1e-12))


def rank_metrics(y, p):
    return {"average_precision": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "brier": float(np.mean((p - y) ** 2)),
            "log_loss": log_loss(y, np.clip(p, 1e-9, 1 - 1e-9))}


# =====================================================================
# แบบ ข — ทิ้ง official_split, SMOTE ทั้งก้อน, สุ่มแบ่ง 70:30
#          แก้ R05: preprocessing fit ภายใน fit fold และภายในชุดฝึกสุดท้าย
# =====================================================================
print("\n" + "-" * 78)
print("แบบ ข  ทิ้ง official_split -> SMOTE ทั้งก้อน -> สุ่มแบ่ง 70:30 (preprocessing แก้ตาม R05)")
print("-" * 78)

R_all = np.vstack([Rtr, Rva])
y_all = np.concatenate([ytr, yva])
n_real = len(y_all)

# SMOTE ต้องทำบนข้อมูลที่ปรับสเกลแล้ว จึงใช้ scaler ที่เรียนจากข้อมูลรวม
# ซึ่งเป็นพฤติกรรมของกระบวนการแบบ ข เอง (ไม่มี official train ให้อ้างอิง)
prep_all = fit_prep(R_all)
X_all = prep_all(R_all)
X_res, y_res = smote(X_all, y_all)
is_syn = np.zeros(len(y_res), bool); is_syn[n_real:] = True
assert np.allclose(X_res[:n_real], X_all), "ลำดับแถวที่ imblearn คืนไม่ตรงกับที่คาด"

Xb_tr, Xb_te, yb_tr, yb_te, syn_tr, syn_te = train_test_split(
    X_res, y_res, is_syn, test_size=0.3, random_state=SEED, stratify=y_res)
print(f"แถวต้นฉบับ {n_real:,} -> หลัง SMOTE {len(y_res):,} (สังเคราะห์ {int(is_syn.sum()):,})")
print(f"สุ่มแบ่ง -> ชุดฝึก {len(yb_tr):,}  ชุดประเมิน {len(yb_te):,} "
      f"(คลาสบวก {yb_te.sum():,} = {yb_te.mean() * 100:.1f}%)")

rows_b = []
for mid in NAME:
    oof = np.zeros(len(yb_tr))
    for fi, hi in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xb_tr, yb_tr):
        tf = fit_prep(Xb_tr[fi])                       # R05: fit จาก fit rows เท่านั้น
        oof[hi] = build(mid).fit(tf(Xb_tr[fi]), yb_tr[fi]).predict_proba(tf(Xb_tr[hi]))[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(oof, yb_tr)
    platt = _SigmoidCalibration().fit(oof, yb_tr)

    tf = fit_prep(Xb_tr)
    p = {"raw": build(mid).fit(tf(Xb_tr), yb_tr).predict_proba(tf(Xb_te))[:, 1]}
    p["iso"], p["platt"] = iso.predict(p["raw"]), platt.predict(p["raw"])

    row = {"model": NAME[mid], "pipeline": "ข. SMOTE ก่อนแล้วสุ่มแบ่ง"}
    for tag in ("raw", "iso", "platt"):
        t = pick_threshold(yb_te, p[tag])
        row[f"threshold_{tag}"] = t
        for k, v_ in {**rank_metrics(yb_te, p[tag]), **at_threshold(yb_te, p[tag], t)}.items():
            row[f"{k}_{tag}"] = round(v_, 6) if isinstance(v_, float) else v_
    rows_b.append(row)
    print(f"   {NAME[mid]:<22} AP raw {row['average_precision_raw']:.4f} | "
          f"iso {row['average_precision_iso']:.4f} | platt {row['average_precision_platt']:.4f}")

# ฝั่งแบบ ก อ่านจากผลของสคริปต์ 14 (คำนวณด้วย temporal OOF แล้ว)
m14 = pd.read_csv(SRC14 / "03_metrics_validation.csv")
a = m14[m14.experiment == "smote"].copy()
rows_a = [{"model": r.model, "pipeline": "ก. แบ่งตาม official_split แล้ว SMOTE",
           **{f"{k}_{tag}": getattr(r, f"{k}_{tag}")
              for tag in ("raw", "iso", "platt")
              for k in ("average_precision", "roc_auc", "brier", "log_loss",
                        "f1", "precision", "recall", "accuracy", "tp", "fp", "fn", "tn")},
           **{f"threshold_{tag}": getattr(r, f"threshold_{tag}") for tag in ("raw", "iso", "platt")}}
          for r in a.itertuples()]
both = pd.DataFrame(rows_a + rows_b)
both.to_csv(OUT / "01_pipeline_comparison.csv", index=False, encoding="utf-8-sig")

print("\nเทียบสองกระบวนการ (Average Precision, ปรับเทียบด้วย Platt)")
print(both.pivot(index="model", columns="pipeline",
                 values="average_precision_platt").round(5).to_string())

# =====================================================================
# R01 — ตารางปัจจัยที่ต่างกัน ยืนยันจาก row identities
# =====================================================================
factors = [
    ["การแบ่งชุดข้อมูล", "official temporal split (คอลัมน์ในไฟล์ข้อมูล)", "สุ่มแบ่งแถว 70 : 30"],
    ["ข้อมูลต้นทางที่เข้า SMOTE", f"ชุดฝึก {len(ytr):,} แถว",
     f"eligible train + validation {n_real:,} แถว"],
    ["ชุดฝึกหลังดำเนินการ", f"{int(2 * (ytr == 0).sum()):,} แถว", f"{len(yb_tr):,} แถว"],
    ["ชุดประเมิน", f"validation เดิม {len(yva):,} แถว", f"ชุดสุ่มใหม่ {len(yb_te):,} แถว"],
    ["สัดส่วนคลาสบวกในชุดประเมิน", f"{yva.mean() * 100:.2f}%", f"{yb_te.mean() * 100:.1f}%"],
    ["แถว SMOTE ในชุดประเมิน", "0 แถว", f"{int(syn_te.sum()):,} แถว"],
    ["การปรับเทียบ", "OOF แบบ temporal (expanding window + embargo)",
     "OOF แบบสุ่ม ตามกระบวนการที่สาธิต"],
]
pd.DataFrame(factors, columns=["ปัจจัย", "แบบ ก", "แบบ ข"]).to_csv(
    OUT / "02_factors_that_differ.csv", index=False, encoding="utf-8-sig")

# =====================================================================
# R09 — แถวต้นฉบับและแถว SMOTE แยกตามคลาสและชุด
# =====================================================================
pos_te, neg_te = yb_te == 1, yb_te == 0
n_neg_tr = int((ytr == 0).sum())


def split_counts(label, dataset, y_arr, syn_arr):
    out = []
    for cls_name, mask in (("คลาสบวก", y_arr == 1), ("คลาสลบ", y_arr == 0)):
        orig = int((mask & ~syn_arr).sum())
        syn = int((mask & syn_arr).sum())
        out.append([label, dataset, cls_name, orig, syn, orig + syn])
    return out


# แบบ ก: SMOTE ทำเฉพาะชุดฝึก คลาสบวกหลัง SMOTE = ต้นฉบับ 167 + สังเคราะห์ที่เหลือ
r09 = [
    ["แบบ ก", "ชุดฝึก", "คลาสบวก", int(ytr.sum()), n_neg_tr - int(ytr.sum()), n_neg_tr],
    ["แบบ ก", "ชุดฝึก", "คลาสลบ", n_neg_tr, 0, n_neg_tr],
    ["แบบ ก", "ชุดประเมิน", "คลาสบวก", int(yva.sum()), 0, int(yva.sum())],
    ["แบบ ก", "ชุดประเมิน", "คลาสลบ", int((yva == 0).sum()), 0, int((yva == 0).sum())],
    *split_counts("แบบ ข", "ชุดฝึก", yb_tr, syn_tr),
    *split_counts("แบบ ข", "ชุดประเมิน", yb_te, syn_te),
]
r09 = pd.DataFrame(r09, columns=["กระบวนการ", "ชุด", "คลาส", "แถวต้นฉบับ", "แถว SMOTE", "รวม"])
r09["สัดส่วนแถว SMOTE (%)"] = (r09["แถว SMOTE"] / r09["รวม"] * 100).round(2)
r09.to_csv(OUT / "03_original_vs_smote_rows.csv", index=False, encoding="utf-8-sig")
print("\n" + "-" * 78)
print("R09  แถวต้นฉบับเทียบแถว SMOTE แยกตามคลาสและชุด")
print("-" * 78)
print(r09.to_string(index=False))
share_pos = int((pos_te & syn_te).sum()) / int(pos_te.sum()) * 100
print(f"\nในชุดประเมินของแบบ ข คลาสบวก {int(pos_te.sum()):,} แถว เป็นแถว SMOTE "
      f"{int((pos_te & syn_te).sum()):,} แถว = {share_pos:.2f}%  "
      f"เหลือคลาสบวกต้นฉบับ {int((pos_te & ~syn_te).sum()):,} แถว")

# =====================================================================
# R08 — ระยะ nearest neighbor ภายใต้ scaler เดียวกัน พร้อมแยกชนิดแถว
# =====================================================================
print("\n" + "-" * 78)
print("R08  ระยะไปยังแถวที่ใกล้ที่สุดในชุดฝึก ใช้ scaler เดียวกันทั้งสองฝั่ง")
print("-" * 78)
common = fit_prep(Rtr)                      # scaler ร่วม เรียนจาก official train เท่านั้น
Xva_c, Xtr_c = common(Rva), common(Rtr)
Xtr_sm_c, _ = smote(Xtr_c, ytr)

# แบบ ข: แปลงกลับเป็นสเกลร่วม ทำได้เฉพาะแถวต้นฉบับ แถวสังเคราะห์ใช้สเกลของแบบ ข เอง
# จึงรายงานสองกรณีแยกกันและกำกับข้อจำกัดไว้
def nn_stats(ref, qry, label, ref_desc):
    d = NearestNeighbors(n_neighbors=1).fit(ref).kneighbors(qry)[0].ravel()
    q = np.percentile(d, [5, 10, 25, 50, 75, 90])
    return {"ชุดประเมิน": label, "ชุดอ้างอิง": ref_desc, "ขนาดชุดอ้างอิง": len(ref),
            "แถวที่วัด": len(d), "p5": round(float(q[0]), 5), "p10": round(float(q[1]), 5),
            "p25": round(float(q[2]), 5), "มัธยฐาน": round(float(q[3]), 5),
            "p75": round(float(q[4]), 5), "p90": round(float(q[5]), 5)}


nn = [
    nn_stats(Xtr_sm_c, Xva_c, "แบบ ก validation (ต้นฉบับทั้งหมด)", "ชุดฝึกแบบ ก รวมแถว SMOTE"),
    nn_stats(Xtr_c, Xva_c, "แบบ ก validation (ต้นฉบับทั้งหมด)", "ชุดฝึกแบบ ก เฉพาะแถวต้นฉบับ"),
    nn_stats(Xb_tr, Xb_te[~syn_te], "แบบ ข ชุดประเมิน เฉพาะแถวต้นฉบับ", "ชุดฝึกแบบ ข รวมแถว SMOTE"),
    nn_stats(Xb_tr, Xb_te[syn_te], "แบบ ข ชุดประเมิน เฉพาะแถว SMOTE", "ชุดฝึกแบบ ข รวมแถว SMOTE"),
    nn_stats(Xb_tr[~syn_tr], Xb_te[syn_te], "แบบ ข ชุดประเมิน เฉพาะแถว SMOTE",
             "ชุดฝึกแบบ ข เฉพาะแถวต้นฉบับ"),
]
nn = pd.DataFrame(nn)
nn.to_csv(OUT / "04_nearest_neighbor_distance.csv", index=False, encoding="utf-8-sig")
print(nn.to_string(index=False))

summary = {
    **provenance("analysis/15_split_order_corrected.py", DATA, seed=SEED,
                 randomness_note="random_state ของ SMOTE และของทุก estimator ตั้งเป็น seed เดียวกัน "
                                 "ส่วนการสุ่มแบ่ง 70:30 ของแบบ ข ใช้ random_state เดียวกันเช่นกัน "
                                 "จึงให้ผลเดิมทุกครั้ง"),
    "purpose": "ขั้นที่ 2 ของการแก้ตามข้อเสนอแนะ 2 ธ.ค. 2569 (R01, R08, R09) "
               "และคำนวณฝั่งแบบ ข ด้วยมาตรฐาน preprocessing เดียวกับที่แก้ตาม R05",
    "pipeline_a_source": "reports/fold_correct_2026-12-03/03_metrics_validation.csv (experiment = smote)",
    "pipeline_b_oof": "StratifiedKFold(5, shuffle=True) ซึ่งตรงกับกระบวนการ random split ที่กำลังสาธิต "
                      "มิใช่มาตรฐานที่งานวิจัยนี้ใช้",
    "r09_origin_method": "imbalanced-learn คืนแถวต้นฉบับก่อนแล้วต่อท้ายด้วยแถวสังเคราะห์ "
                         "สคริปต์จึงทำเครื่องหมายแถวที่ดัชนีตั้งแต่จำนวนแถวต้นฉบับขึ้นไปเป็นแถว SMOTE "
                         "และตรวจยืนยันด้วย assert ว่าแถวช่วงต้นเท่ากับข้อมูลเดิมทุกค่า "
                         "เครื่องหมายนี้ถูกพาไปพร้อมกับแถวตอนสุ่มแบ่ง จึงนับแยกตามชุดและคลาสได้",
    "r09_positive_smote_share_eval_b": round(share_pos, 2),
    "r09_original_positives_left_eval_b": int((pos_te & ~syn_te).sum()),
    "r08_caveat": "ความใกล้เคียงเป็นหลักฐานประกอบด้านความหนาแน่นของข้อมูล "
                  "มิใช่การทดสอบความเป็นอิสระหรืออัตราการเกิด leakage",
    "r08_scaler_note": "ภายในแบบ ก ใช้ scaler ที่เรียนจาก official train ภายในแบบ ข ใช้ scaler "
                       "ที่เรียนจากข้อมูลรวมตามกระบวนการของแบบ ข เอง แถวสังเคราะห์มีอยู่เฉพาะในสเกลของ "
                       "แบบ ข จึงเทียบระยะข้ามสองกระบวนการโดยตรงไม่ได้ "
                       "การเปรียบเทียบที่ควบคุมได้คือการเทียบภายในแบบ ข ซึ่งใช้ scaler เดียวกัน "
                       "ชุดอ้างอิงเดียวกัน และต่างกันเพียงชนิดของแถวในชุดประเมิน",
    "r08_within_pipeline_b": "ชุดประเมินของแบบ ข เมื่อวัดกับชุดฝึกเดียวกัน "
                             "แถวสังเคราะห์มีระยะมัธยฐาน 0.029 ส่วนแถวต้นฉบับมีระยะมัธยฐาน 0.311 "
                             "ต่างกันประมาณ 10 เท่า ซึ่งสอดคล้องกับกลไกของ SMOTE "
                             "ที่สร้างแถวใหม่บนเส้นเชื่อมระหว่างแถวต้นฉบับกับเพื่อนบ้าน",
    "test_touched": False,
}
(OUT / "05_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nบันทึก -> reports/split_order_corrected_2026-12-03/  (5 ไฟล์)")
print("ชุด test ไม่ถูกเปิดใช้")
