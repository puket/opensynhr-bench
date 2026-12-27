"""สัปดาห์ที่ 2 ของแผนอาจารย์ (4 ธ.ค. 2569 หน้า 4) — สี่โมเดล x สามวิธีจัดการคลาส = 12 เงื่อนไข

ข้อกำหนดจากเอกสารอาจารย์ หน้า 4 สัปดาห์ที่ 2
  - ใช้ Decision Tree, Random Forest, HistGradientBoosting และ XGBoost
  - แต่ละโมเดลทดลองสามวิธี: ใช้ข้อมูลในสัดส่วนเดิม, ถ่วงน้ำหนักคลาส และ SMOTE
  - คง 11 ฟีเจอร์ ลำดับเวลา และแถวประเมินเดิม
  - ระบุพารามิเตอร์หรือวิธีให้น้ำหนักที่ใช้จริงของแต่ละโมเดล
  - คำนวณน้ำหนักจากแถวฝึกของ fold นั้นเท่านั้น และใช้ SMOTE เฉพาะในเงื่อนไขที่กำหนด
  - เก็บผลเฉพาะ validation และจัดเก็บไฟล์คะแนนให้คำนวณตารางกลับได้

สิ่งที่คงไว้จากสคริปต์ 14 (pipeline ที่แก้ R05/R06 แล้ว) ทุกประการ
  - แถว train / validation, fold แบบ expanding window + embargo จาก tuning_grid.yaml
  - preprocessing (median impute + standardize) fit จากแถวฝึกของ fold นั้น
  - พารามิเตอร์ของแต่ละโมเดล (รอบจูนที่ 1) และ seed 20260729
  - ตัวปรับเทียบ Isotonic และ Platt fit จากคะแนน OOF ของแถวต้นฉบับ
  - final refit บน train เต็มเพื่อทำนาย validation
  สองเงื่อนไขเดิม (original = no_smote, smote) ต้องได้คะแนนตรงกับไฟล์ของสคริปต์ 14
  สคริปต์ตรวจข้อนี้ด้วย assert ก่อนบันทึก

วิธีถ่วงน้ำหนักคลาส (นิยามเดียวกับที่ประกาศไว้ใน analysis/tuning_grid.yaml)
  Decision Tree, Random Forest, HistGradientBoosting
      class_weight = {0: n/(2*n0), 1: n/(2*n1)}  ซึ่งเท่ากับ "balanced" ของ scikit-learn
      คำนวณเองจากแถวฝึกของ fold นั้น เพื่อบันทึกค่าจริงได้
  XGBoost
      scale_pos_weight = n0/n1 ของแถวฝึกของ fold นั้น (คลาสลบน้ำหนัก 1)
  n = จำนวนแถวฝึก, n0 = จำนวนคลาสลบ, n1 = จำนวนคลาสบวก ในแถวฝึกของ fold นั้นเท่านั้น
  ทั้งสองแบบให้อัตราส่วนน้ำหนักคลาสบวกต่อคลาสลบเท่ากันที่ n0/n1

รันจากรากของ repo:  .\\.venv\\Scripts\\python.exe analysis\\19_class_policy_12_conditions.py
ไม่แตะชุด test และไม่แตะ embargo/followup
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from imblearn.over_sampling import SMOTE
from sklearn.calibration import _SigmoidCalibration
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import provenance  # noqa: E402

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "S01-mini"
GRID_PATH = REPO / "analysis" / "tuning_grid.yaml"
PREV_PRED = REPO / "reports" / "fold_correct_2026-12-03" / "05_predictions_validation.parquet"
OUT = REPO / "reports" / "class_policy_2026-12-27"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20260729
EXPERIMENT_SET = "E2026-12-27-week2"
FEATURES = ["available_history_days", "available_history_months", "tenure_months",
            "overtime_hours_1m", "overtime_hours_3m", "overtime_hours_6m",
            "absence_days_1m", "absence_days_3m", "absence_days_6m",
            "shift_rotation_3m", "months_since_promotion"]
LABEL, SPLIT, EPISODE, REFDATE = ("voluntary_attrition_90d", "official_split",
                                  "employment_episode_id", "reference_date")
NAME = {"decision_tree": "Decision Tree", "random_forest": "Random Forest",
        "histogram_gradient_boosting": "HistGradientBoosting", "xgboost": "XGBoost"}
PARAMS = {                                   # เท่ากับสคริปต์ 14 (รอบจูนที่ 1) ไม่จูนใหม่
    "decision_tree": {"max_depth": 6, "min_samples_leaf": 100},
    "random_forest": {"n_estimators": 200, "max_depth": 4, "min_samples_leaf": 60},
    "histogram_gradient_boosting": {"max_iter": 100, "max_depth": 4,
                                    "learning_rate": 0.03, "min_samples_leaf": 50},
    "xgboost": {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.03},
}
# ชื่อเงื่อนไข: no_smote = ใช้ข้อมูลในสัดส่วนเดิม (ใช้ชื่อเดิมของสคริปต์ 14 เพื่อเทียบไฟล์ได้)
EXPERIMENTS = ["no_smote", "class_weight", "smote"]
EXP_TH = {"no_smote": "สัดส่วนเดิม", "class_weight": "ถ่วงน้ำหนักคลาส", "smote": "SMOTE"}

CV = yaml.safe_load(GRID_PATH.read_text(encoding="utf-8"))["cv"]

# ---------------------------------------------------------------------
# 1) ข้อมูลและ fold — ตรรกะเดียวกับสคริปต์ 14
# ---------------------------------------------------------------------
raw = pd.read_parquet(DATA / "employee_month_features.parquet")
raw = raw.reset_index().rename(columns={"index": "source_row_id"})
eligible = (raw.complete_followup_90d & raw.proactive_prediction_eligible
            & ~raw.competing_event_90d & raw[LABEL].notna())
df = raw[eligible & raw[SPLIT].isin(["train", "validation"])].copy()
df["ref"] = pd.to_datetime(df[REFDATE])
df["month"] = df["ref"].dt.to_period("M")
tr = df[df[SPLIT] == "train"].sort_values("ref").reset_index(drop=True)
va = df[df[SPLIT] == "validation"].sort_values("ref").reset_index(drop=True)
ytr, yva = tr[LABEL].to_numpy(int), va[LABEL].to_numpy(int)
Rtr, Rva = tr[FEATURES].to_numpy(float), va[FEATURES].to_numpy(float)
print(f"train {len(tr):,} แถว / {ytr.sum()} บวก   validation {len(va):,} แถว / {yva.sum()} บวก"
      "   (test ไม่ถูกโหลด)")

month_idx = pd.Series(tr["month"]).rank(method="dense").astype(int).to_numpy()
n_months = int(month_idx.max())
emb, slen, nf, min_fit = (CV["embargo_months"], CV["scoring_months_per_fold"],
                          CV["n_folds"], CV["min_fit_months"])
folds = []
for i in range(nf):
    s_end = n_months - (nf - 1 - i) * slen
    s_start = s_end - slen + 1
    f_end = s_start - emb - 1
    if f_end < min_fit:
        continue
    m_fit = (month_idx >= 1) & (month_idx <= f_end)
    m_sc = (month_idx >= s_start) & (month_idx <= s_end)
    assert not (m_fit & m_sc).any()
    folds.append({"fold": len(folds) + 1, "m_fit": m_fit, "m_sc": m_sc})
covered = int(np.logical_or.reduce([f["m_sc"] for f in folds]).sum())


# ---------------------------------------------------------------------
# 2) ชิ้นส่วน pipeline
# ---------------------------------------------------------------------
def fit_preprocessor(X_fit):
    med = np.nanmedian(X_fit, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    A = np.where(np.isnan(X_fit), med, X_fit)
    mu = A.mean(axis=0)
    sd = np.where(A.std(axis=0) == 0, 1.0, A.std(axis=0))
    return lambda X: (np.where(np.isnan(X), med, X) - mu) / sd


def class_weights_from(y_fit):
    """น้ำหนักคลาสจากแถวฝึกของ fold นั้นเท่านั้น"""
    n, n1 = len(y_fit), int(y_fit.sum())
    n0 = n - n1
    return {"n": n, "n0": n0, "n1": n1,
            "w0_balanced": n / (2 * n0), "w1_balanced": n / (2 * n1),
            "scale_pos_weight": n0 / n1}


def build(mid, cw):
    p = dict(PARAMS[mid])
    if mid == "xgboost":
        spw = cw["scale_pos_weight"] if cw else 1
        return XGBClassifier(random_state=SEED, n_jobs=1, tree_method="hist",
                             eval_metric="aucpr", **({"scale_pos_weight": spw} if cw else {}),
                             **p), {"scale_pos_weight": spw}
    weight = {0: cw["w0_balanced"], 1: cw["w1_balanced"]} if cw else None
    if mid == "decision_tree":
        est = DecisionTreeClassifier(random_state=SEED, class_weight=weight, **p)
    elif mid == "random_forest":
        est = RandomForestClassifier(random_state=SEED, n_jobs=1, class_weight=weight, **p)
    else:
        est = HistGradientBoostingClassifier(random_state=SEED, class_weight=weight, **p)
    return est, {"class_weight": weight}


def fit_on(X_raw_fit, y_fit, mid, exp):
    tf = fit_preprocessor(X_raw_fit)
    Xf = tf(X_raw_fit)
    n_before = len(y_fit)
    cw = class_weights_from(y_fit) if exp == "class_weight" else None
    if exp == "smote":
        Xf, y_fit = SMOTE(sampling_strategy=1.0, k_neighbors=5,
                          random_state=SEED).fit_resample(Xf, y_fit)
    est, used = build(mid, cw)
    est.fit(Xf, y_fit)
    return est, tf, {"rows_before": n_before, "rows_after": len(y_fit), "cw": cw, "used": used}


def weight_row(mid, exp, stage, info, y_fit):
    """บันทึกน้ำหนักที่ใช้จริงในแต่ละขั้น (fold 1-3 และ final refit)"""
    cw = info["cw"]
    if cw is None:
        w0 = w1 = 1.0
    elif mid == "xgboost":
        w0, w1 = 1.0, cw["scale_pos_weight"]
    else:
        w0, w1 = cw["w0_balanced"], cw["w1_balanced"]
    return {"model": NAME[mid], "model_id": mid, "experiment": exp, "stage": stage,
            "fit_rows": info["rows_before"], "fit_negatives": int((y_fit == 0).sum()),
            "fit_positives": int(y_fit.sum()), "rows_after_resample": info["rows_after"],
            "weight_negative": w0, "weight_positive": w1,
            "positive_to_negative_weight_ratio": w1 / w0,
            "parameter_used": json.dumps(info["used"], default=str)}


# ---------------------------------------------------------------------
# 3) รัน 12 เงื่อนไข
# ---------------------------------------------------------------------
print(f"\nรัน {len(NAME)} โมเดล x {len(EXPERIMENTS)} วิธี = {len(NAME) * len(EXPERIMENTS)} เงื่อนไข")
weight_log, pred_val, pred_oof, metrics = [], [], [], []
for mid in NAME:
    for exp in EXPERIMENTS:
        oof = np.full(len(tr), np.nan)
        stages = [(f"fold {f['fold']}", f["m_fit"], f["m_sc"]) for f in folds]
        for stage, m_fit, m_sc in stages:
            est, tf, info = fit_on(Rtr[m_fit], ytr[m_fit], mid, exp)
            oof[m_sc] = est.predict_proba(tf(Rtr[m_sc]))[:, 1]
            weight_log.append(weight_row(mid, exp, stage, info, ytr[m_fit]))
        m = ~np.isnan(oof)
        assert m.sum() == covered
        iso = IsotonicRegression(out_of_bounds="clip").fit(oof[m], ytr[m])
        platt = _SigmoidCalibration().fit(oof[m], ytr[m])

        est, tf, info = fit_on(Rtr, ytr, mid, exp)                 # final refit บน train เต็ม
        weight_log.append(weight_row(mid, exp, "final refit", info, ytr))
        p_raw = est.predict_proba(tf(Rva))[:, 1]
        p_iso, p_platt = iso.predict(p_raw), platt.predict(p_raw)

        row = {"model": NAME[mid], "model_id": mid, "experiment": exp,
               "experiment_th": EXP_TH[exp], "oof_rows": int(m.sum()),
               "oof_positives": int(ytr[m].sum())}
        for tag, p in (("raw", p_raw), ("isotonic", p_iso), ("platt", p_platt)):
            row[f"ap_{tag}"] = average_precision_score(yva, p)
            row[f"roc_auc_{tag}"] = roc_auc_score(yva, p)
            row[f"brier_{tag}"] = float(np.mean((p - yva) ** 2))
            row[f"log_loss_{tag}"] = log_loss(yva, np.clip(p, 1e-9, 1 - 1e-9))
            row[f"mean_prob_{tag}"] = float(p.mean())
            row[f"distinct_scores_{tag}"] = int(np.unique(p).size)
        row["observed_rate"] = float(yva.mean())
        row["platt_preserves_ranking"] = bool(abs(row["ap_platt"] - row["ap_raw"]) < 1e-9)
        metrics.append(row)

        base = {"experiment_set": EXPERIMENT_SET, "model_id": mid, "experiment": exp}
        pred_val.append(pd.DataFrame({
            **base, "split": "validation", "source_row_id": va["source_row_id"].to_numpy(),
            "episode_id": va[EPISODE].to_numpy(), "reference_date": va[REFDATE].to_numpy(),
            "target": yva, "probability_raw": p_raw, "probability_isotonic": p_iso,
            "probability_platt": p_platt}))
        pred_oof.append(pd.DataFrame({
            **base, "split": "train_oof", "source_row_id": tr.loc[m, "source_row_id"].to_numpy(),
            "episode_id": tr.loc[m, EPISODE].to_numpy(),
            "reference_date": tr.loc[m, REFDATE].to_numpy(),
            "target": ytr[m], "probability_raw": oof[m]}))
        print(f"   {NAME[mid]:<22} {EXP_TH[exp]:<16} AP {row['ap_platt']:.5f}  "
              f"ROC-AUC {row['roc_auc_platt']:.4f}  Brier(Platt) {row['brier_platt']:.6f}")

pv = pd.concat(pred_val, ignore_index=True)
po = pd.concat(pred_oof, ignore_index=True)

# ---------------------------------------------------------------------
# 4) สองเงื่อนไขเดิมต้องตรงกับสคริปต์ 14 ทุกแถว
# ---------------------------------------------------------------------
prev = pd.read_parquet(PREV_PRED)
repro = []
for (mid, exp), g in prev.groupby(["model_id", "experiment"]):
    a = g.sort_values("source_row_id")
    b = pv[(pv.model_id == mid) & (pv.experiment == exp)].sort_values("source_row_id")
    assert np.array_equal(a.source_row_id.to_numpy(), b.source_row_id.to_numpy())
    d = {c: float(np.max(np.abs(a[c].to_numpy() - b[c].to_numpy())))
         for c in ("probability_raw", "probability_isotonic", "probability_platt")}
    repro.append({"model_id": mid, "experiment": exp,
                  **{f"max_abs_diff_{k.split('_')[1]}": v for k, v in d.items()}})
repro = pd.DataFrame(repro)
assert (repro.filter(like="max_abs_diff").to_numpy() < 1e-12).all(), \
    "คะแนนของเงื่อนไขเดิมไม่ตรงกับสคริปต์ 14"
print(f"\nสองเงื่อนไขเดิม (8 คู่) ตรงกับสคริปต์ 14 ทุกแถว  "
      f"ผลต่างสูงสุด {repro.filter(like='max_abs_diff').to_numpy().max():.1e}")

# ---------------------------------------------------------------------
# 5) บันทึก
# ---------------------------------------------------------------------
pv.to_parquet(OUT / "01_predictions_validation.parquet", index=False)
po.to_parquet(OUT / "02_predictions_train_oof.parquet", index=False)
pd.DataFrame(weight_log).to_csv(OUT / "03_class_weights_used.csv", index=False,
                                encoding="utf-8-sig")
pd.DataFrame(metrics).round(8).to_csv(OUT / "04_metrics_validation.csv", index=False,
                                      encoding="utf-8-sig")
repro.to_csv(OUT / "05_match_with_script14.csv", index=False, encoding="utf-8-sig")
summary = {
    "experiment_set": EXPERIMENT_SET,
    "addresses": "แผนสามสัปดาห์ของอาจารย์ 4 ธ.ค. 2569 หน้า 4 สัปดาห์ที่ 2",
    "conditions": {"models": list(NAME.values()), "class_policies": EXP_TH},
    "kept_from_script14": ["11 features", "official train/validation rows",
                           "expanding-window folds with embargo (tuning_grid.yaml cv)",
                           "per-fold preprocessing", "hyperparameters", "seed",
                           "Isotonic and Platt fitted on pooled OOF of original rows",
                           "final refit on full train"],
    "hyperparameters": PARAMS,
    "class_weight_definition": {
        "decision_tree / random_forest / histogram_gradient_boosting":
            "class_weight = {0: n/(2*n0), 1: n/(2*n1)} (= scikit-learn 'balanced')",
        "xgboost": "scale_pos_weight = n0/n1 (negative weight 1)",
        "computed_from": "แถวฝึกของ fold นั้นเท่านั้น (fold 1-3 สำหรับ OOF และ train เต็มสำหรับ final refit)",
        "same_as_pre_declared_grid": "analysis/tuning_grid.yaml (class_weight: balanced / "
                                     "scale_pos_weight: balanced)"},
    "smote": "sampling_strategy=1.0, k_neighbors=5, random_state=seed, "
             "เฉพาะเงื่อนไข smote และเฉพาะแถวฝึกของ fold หลัง preprocessing",
    "match_with_script14": "คะแนนของ no_smote และ smote ทั้ง 4 โมเดลตรงกับ "
                           "reports/fold_correct_2026-12-03/05_predictions_validation.parquet ทุกแถว",
    "test_touched": False,
    "provenance": provenance("analysis/19_class_policy_12_conditions.py", DATA, seed=SEED,
                             extra_files={"tuning_grid": GRID_PATH,
                                          "script14_predictions": PREV_PRED},
                             randomness_note="random_state ของทุก estimator และ SMOTE = seed เดียว "
                                             "fold กำหนดจากเดือนของ reference date ไม่มีการสุ่มแบ่งแถว"),
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str),
                                  encoding="utf-8")
print("บันทึก -> reports/class_policy_2026-12-27/   ชุด test ไม่ถูกเปิดใช้")
