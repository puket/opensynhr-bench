"""ขั้นที่ 1 ของการแก้ตามข้อเสนอแนะ 2 ธ.ค. 2569 — แก้ R05, R06 และผลิตหลักฐานตาม R10

สิ่งที่แก้จากสคริปต์เดิม (12_smote_mini.py / 13_split_order_comparison.py)

R05  preprocessing ภายในแต่ละ fold
     เดิม: impute และ scale จาก official train ทั้งก้อน แล้วค่อยวนลูป fold
           แถว OOF จึงมีส่วนกำหนดค่า median/mean/std ที่ใช้แปลงตัวเอง
     ใหม่: ภายในแต่ละ fold ทำ fit imputer -> fit scaler -> fit SMOTE -> fit estimator
           จากแถวในช่วงฝึกของ fold นั้นเท่านั้น
           แถว OOF ใช้เพียง transform และ predict ไม่ fit และไม่ถูก resample

R06  temporal OOF
     เดิม: StratifiedKFold(n_splits=5, shuffle=True) ซึ่งสุ่มแบ่งแถวข้ามเวลา
     ใหม่: expanding window ตามเดือนของ reference date พร้อม embargo
           ใช้ตรรกะเดียวกับ analysis/04_tuning_cv.py (ประกาศไว้ใน tuning_grid.yaml)
     ตัวปรับเทียบ fit จากคะแนน OOF ของแถวต้นฉบับที่คงสัดส่วนคลาสเดิม ไม่ใช้แถว SMOTE
     โมเดลที่ทำนาย validation เป็น final refit บน train เต็ม ไม่ใช่ fold ensemble

R10  หลักฐานระดับ threshold และ prediction
     เลือก threshold ตาม configuration ของ benchmark (maximize_f1_on_fixed_grid
     grid 0.01-0.99 step 0.01, tie-break: higher_precision แล้ว lower_threshold)
     บันทึกคะแนนก่อนและหลังปรับเทียบ confusion matrix จริง และ alert burden
     เป็นจำนวนแถว employee-month

R11  ตัวควบคุมที่จับคู่กัน
     รันทั้ง no-SMOTE และ SMOTE ภายใต้ features, split, parameters, calibration
     และ threshold policy เดียวกัน เพื่อให้เทียบกันได้

รันจากรากของ repo:  .\\.venv\\Scripts\\python.exe analysis\\14_fold_correct_pipeline.py
ไม่แตะชุด test และไม่แตะ embargo/followup
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import sklearn
import xgboost
import yaml
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.calibration import _SigmoidCalibration
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import imblearn

from _provenance import provenance

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "S01-mini"
CFG_PATH = REPO / "configs" / "evaluation" / "manufacturing_attrition_v1.yaml"
GRID_PATH = REPO / "analysis" / "tuning_grid.yaml"
OUT = REPO / "reports" / "fold_correct_2026-12-03"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20260729
EXPERIMENT_SET = "E2026-12-03"
FEATURES = ["available_history_days", "available_history_months", "tenure_months",
            "overtime_hours_1m", "overtime_hours_3m", "overtime_hours_6m",
            "absence_days_1m", "absence_days_3m", "absence_days_6m",
            "shift_rotation_3m", "months_since_promotion"]
LABEL, SPLIT, EPISODE, REFDATE = ("voluntary_attrition_90d", "official_split",
                                  "employment_episode_id", "reference_date")
NAME = {"decision_tree": "Decision Tree", "random_forest": "Random Forest",
        "histogram_gradient_boosting": "HistGradientBoosting", "xgboost": "XGBoost"}
PARAMS = {                                   # พารามิเตอร์ที่เลือกไว้ในรอบจูนที่ 1 (ไม่จูนใหม่)
    "decision_tree": {"max_depth": 6, "min_samples_leaf": 100},
    "random_forest": {"n_estimators": 200, "max_depth": 4, "min_samples_leaf": 60},
    "histogram_gradient_boosting": {"max_iter": 100, "max_depth": 4,
                                    "learning_rate": 0.03, "min_samples_leaf": 50},
    "xgboost": {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.03},
}
EXPERIMENTS = ["no_smote", "smote"]

cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
TS = cfg["threshold_selection"]
GRID = np.round(np.arange(TS["grid"]["minimum"], TS["grid"]["maximum"] + 1e-9,
                          TS["grid"]["step"]), 2)
CV = yaml.safe_load(GRID_PATH.read_text(encoding="utf-8"))["cv"]

print("=" * 78)
print("ขั้นที่ 1 — แก้ R05 (preprocessing ใน fold) และ R06 (temporal OOF) + หลักฐาน R10")
print("=" * 78)

# =====================================================================
# 1) โหลดข้อมูล — เก็บ source_row_id ไว้ตามรอยกลับได้
# =====================================================================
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
Rtr, Rva = tr[FEATURES].to_numpy(float), va[FEATURES].to_numpy(float)   # ยังไม่แปลงใด ๆ

month_idx = pd.Series(tr["month"]).rank(method="dense").astype(int).to_numpy()
n_months = int(month_idx.max())
print(f"\nชุดฝึก        {len(tr):,} แถว  positives {ytr.sum():,}  "
      f"episodes {tr[EPISODE].nunique():,}  เดือน {n_months}")
print(f"ชุด validation {len(va):,} แถว  positives {yva.sum():,}  "
      f"episodes {va[EPISODE].nunique():,}  prevalence {yva.mean():.4f}")
print("ชุด test และ embargo/followup ไม่ถูกโหลด")

# =====================================================================
# 2) แผน fold แบบ expanding window + embargo (R06)
# =====================================================================
emb, slen, nf, min_fit = (CV["embargo_months"], CV["scoring_months_per_fold"],
                          CV["n_folds"], CV["min_fit_months"])
folds = []
for i in range(nf):
    s_end = n_months - (nf - 1 - i) * slen
    s_start = s_end - slen + 1
    f_end = s_start - emb - 1
    if f_end < min_fit:
        print(f"   ข้าม fold {i + 1}: ช่วงฝึกสั้นเกินไป ({f_end} < {min_fit} เดือน)")
        continue
    folds.append({"fold": len(folds) + 1, "fit": (1, f_end),
                  "embargo": (f_end + 1, s_start - 1), "score": (s_start, s_end)})

print(f"\nแผน fold: expanding window, embargo {emb} เดือน, วัดผล {slen} เดือนต่อ fold")
man = []
for f in folds:
    f["m_fit"] = (month_idx >= f["fit"][0]) & (month_idx <= f["fit"][1])
    f["m_sc"] = (month_idx >= f["score"][0]) & (month_idx <= f["score"][1])
    fit_d, sc_d = tr.loc[f["m_fit"], "ref"], tr.loc[f["m_sc"], "ref"]
    man.append({
        "fold": f["fold"],
        "rows_in_both_fit_and_oof": int((f["m_fit"] & f["m_sc"]).sum()),
        "fit_months": f"{f['fit'][0]}-{f['fit'][1]}",
        "fit_date_min": fit_d.min().date(), "fit_date_max": fit_d.max().date(),
        "fit_label_window_end": (fit_d.max() + pd.Timedelta(days=90)).date(),
        "embargo_months": f"{f['embargo'][0]}-{f['embargo'][1]}",
        "oof_months": f"{f['score'][0]}-{f['score'][1]}",
        "oof_date_min": sc_d.min().date(), "oof_date_max": sc_d.max().date(),
        "fit_rows": int(f["m_fit"].sum()), "fit_pos": int(ytr[f["m_fit"]].sum()),
        "fit_episodes": int(tr.loc[f["m_fit"], EPISODE].nunique()),
        "oof_rows": int(f["m_sc"].sum()), "oof_pos": int(ytr[f["m_sc"]].sum()),
        "oof_episodes": int(tr.loc[f["m_sc"], EPISODE].nunique()),
        "gap_days_fit_end_to_oof_start": int((sc_d.min() - fit_d.max()).days),
    })
    r = man[-1]
    print(f"   fold {r['fold']}: fit {r['fit_date_min']}..{r['fit_date_max']} "
          f"({r['fit_rows']:,} แถว / {r['fit_pos']} pos / {r['fit_episodes']:,} ep)  "
          f"| เว้นเดือน {r['embargo_months']} ({r['gap_days_fit_end_to_oof_start']} วัน) "
          f"| OOF {r['oof_date_min']}..{r['oof_date_max']} "
          f"({r['oof_rows']:,} แถว / {r['oof_pos']} pos)")

oof_mask_any = np.zeros(len(tr), dtype=bool)
for f in folds:
    oof_mask_any |= f["m_sc"]
    assert not (f["m_fit"] & f["m_sc"]).any(), f"fold {f['fold']}: มีแถวที่เป็นทั้ง fit และ OOF"
covered = int(oof_mask_any.sum())
print(f"\n   แถวที่มีคะแนน OOF: {covered:,} จาก {len(tr):,} ({covered / len(tr) * 100:.1f}%)  "
      f"positives {int(ytr[oof_mask_any].sum())} จาก {int(ytr.sum())}")
print(f"   เดือน 1-{folds[0]['score'][0] - 1} ไม่มีคะแนน OOF เพราะประวัติฝึกยังไม่พอ "
      f"(min_fit_months = {min_fit}) -> ตัวปรับเทียบ fit จากช่วงเดือน "
      f"{folds[0]['score'][0]}-{n_months} เท่านั้น")
pd.DataFrame(man).to_csv(OUT / "01_fold_manifest.csv", index=False, encoding="utf-8-sig")

fold_rows = []
for f in folds:
    for role, m in (("fit", f["m_fit"]), ("oof", f["m_sc"])):
        sub = tr.loc[m, ["source_row_id", EPISODE, REFDATE, LABEL]].copy()
        sub.insert(0, "role", role); sub.insert(0, "fold", f["fold"])
        fold_rows.append(sub)
pd.concat(fold_rows).to_csv(OUT / "02_fold_row_ids.csv", index=False, encoding="utf-8-sig")


# =====================================================================
# 3) ชิ้นส่วน pipeline — ทุกตัว fit จาก fit rows เท่านั้น (R05)
# =====================================================================
def fit_preprocessor(X_fit: np.ndarray):
    """เรียนรู้ median และ mean/std จาก fit rows เท่านั้น แล้วคืนฟังก์ชัน transform"""
    med = np.nanmedian(X_fit, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    A = np.where(np.isnan(X_fit), med, X_fit)
    mu = A.mean(axis=0)
    sd = np.where(A.std(axis=0) == 0, 1.0, A.std(axis=0))

    def transform(X):
        return (np.where(np.isnan(X), med, X) - mu) / sd

    return transform, {"median": med.tolist(), "mean": mu.tolist(), "std": sd.tolist()}


def build(mid: str):
    p = dict(PARAMS[mid])
    if mid == "decision_tree":
        return DecisionTreeClassifier(random_state=SEED, **p)
    if mid == "random_forest":
        return RandomForestClassifier(random_state=SEED, n_jobs=1, **p)
    if mid == "histogram_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=SEED, **p)
    return XGBClassifier(random_state=SEED, n_jobs=1, tree_method="hist",
                         eval_metric="aucpr", **p)


def fit_on(X_raw_fit, y_fit, mid, use_smote):
    """fit imputer -> scaler -> SMOTE -> estimator จากแถวชุดฝึกของ fold นั้นเท่านั้น"""
    tf, stats = fit_preprocessor(X_raw_fit)
    Xf = tf(X_raw_fit)
    n_before = len(y_fit)
    if use_smote:
        Xf, y_fit = SMOTE(sampling_strategy=1.0, k_neighbors=5,
                          random_state=SEED).fit_resample(Xf, y_fit)
    est = build(mid).fit(Xf, y_fit)
    return est, tf, {"rows_before": n_before, "rows_after": len(y_fit), **stats}


def counts(y, yhat):
    tp = int(((yhat == 1) & (y == 1)).sum()); fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum()); tn = int(((yhat == 0) & (y == 0)).sum())
    return tp, fp, fn, tn


def at_threshold(y, p, t):
    tp, fp, fn, tn = counts(y, (p >= t).astype(int))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec,
            "f1": f1, "specificity": spec, "balanced_accuracy": (rec + spec) / 2,
            "mcc": (tp * tn - fp * fn) / den if den else 0.0,
            "accuracy": (tp + tn) / len(y), "flagged_rows": tp + fp,
            "alert_rate": (tp + fp) / len(y)}


def select_threshold(y, p):
    """maximize_f1_on_fixed_grid + tie_break: higher_precision -> lower_threshold (ตาม contract)"""
    rows = [(t, at_threshold(y, p, t)) for t in GRID]
    best_f1 = max(r[1]["f1"] for r in rows)
    tied = [r for r in rows if abs(r[1]["f1"] - best_f1) < 1e-12]
    best_prec = max(r[1]["precision"] for r in tied)
    tied = [r for r in tied if abs(r[1]["precision"] - best_prec) < 1e-12]
    return float(min(r[0] for r in tied)), len(rows), len(tied)


def calibration_diagnostics(y, p, n_bins=10):
    """Expected Calibration Error และตาราง reliability แบบแบ่งช่วงเท่ากัน"""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
    bins, ece, mce = [], 0.0, 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        conf, obs, n = float(p[m].mean()), float(y[m].mean()), int(m.sum())
        gap = abs(conf - obs)
        ece += n / len(y) * gap
        mce = max(mce, gap)
        bins.append({"bin": b + 1, "range": f"[{edges[b]:.1f}, {edges[b + 1]:.1f})",
                     "rows": n, "mean_predicted": round(conf, 6),
                     "observed_rate": round(obs, 6), "gap": round(gap, 6)})
    return {"ece": ece, "mce": mce, "n_bins_used": len(bins)}, bins


def ranking_metrics(y, p):
    return {"average_precision": average_precision_score(y, p),
            "roc_auc": roc_auc_score(y, p),
            "brier": float(np.mean((p - y) ** 2)),
            "log_loss": log_loss(y, np.clip(p, 1e-9, 1 - 1e-9))}


# =====================================================================
# 4) OOF แบบ temporal -> ตัวปรับเทียบ -> final refit -> validation
# =====================================================================
print("\n" + "-" * 78)
print("รัน pipeline: 4 แบบจำลอง x 2 แนวทาง (no-SMOTE / SMOTE) ภายใต้ policy เดียวกัน")
print("-" * 78)

metrics_rows, pred_val, pred_oof, fold_fit_log, prep_stats, calib_bins = [], [], [], [], [], []
for mid in NAME:
    for exp in EXPERIMENTS:
        use_smote = exp == "smote"
        oof = np.full(len(tr), np.nan)
        for f in folds:
            est, tf, info = fit_on(Rtr[f["m_fit"]], ytr[f["m_fit"]], mid, use_smote)
            if mid == "decision_tree" and exp == "no_smote":      # บันทึกครั้งเดียวพอ ค่าไม่ขึ้นกับแบบจำลอง
                for k_, feat in enumerate(FEATURES):
                    prep_stats.append({"fold": f["fold"], "feature": feat,
                                       "median_of_fit_rows": round(info["median"][k_], 6),
                                       "mean_of_fit_rows": round(info["mean"][k_], 6),
                                       "std_of_fit_rows": round(info["std"][k_], 6),
                                       "fit_rows": int(f["m_fit"].sum())})
            oof[f["m_sc"]] = est.predict_proba(tf(Rtr[f["m_sc"]]))[:, 1]   # transform+predict เท่านั้น
            fold_fit_log.append({"model": NAME[mid], "experiment": exp, "fold": f["fold"],
                                 "fit_rows_before": info["rows_before"],
                                 "fit_rows_after_resample": info["rows_after"],
                                 "oof_rows_scored": int(f["m_sc"].sum())})

        m = ~np.isnan(oof)
        assert m.sum() == covered, "จำนวนแถว OOF ไม่ตรงกับแผน fold"
        # ตัวปรับเทียบทั้งสองวิธีเรียนรู้จากคะแนน OOF ของแถวต้นฉบับ ซึ่งคงสัดส่วนคลาสเดิม
        iso = IsotonicRegression(out_of_bounds="clip").fit(oof[m], ytr[m])
        platt = _SigmoidCalibration().fit(oof[m], ytr[m])
        oof_prev = float(ytr[m].mean())

        est, tf, info = fit_on(Rtr, ytr, mid, use_smote)        # final refit บน train เต็ม
        p = {"raw": est.predict_proba(tf(Rva))[:, 1]}
        p["iso"] = iso.predict(p["raw"])
        p["platt"] = platt.predict(p["raw"])

        row = {"model": NAME[mid], "model_id": mid, "experiment": exp,
               "train_rows_fit": info["rows_before"], "train_rows_after_resample": info["rows_after"],
               "oof_rows": int(m.sum()), "oof_positives": int(ytr[m].sum()),
               "oof_prevalence": round(oof_prev, 5)}
        res = {}
        for tag in ("raw", "iso", "platt"):
            thr, _, n_tie = select_threshold(yva, p[tag])
            cd, cbins = calibration_diagnostics(yva, p[tag])
            row[f"ece_{tag}"] = round(cd["ece"], 6)
            row[f"mce_{tag}"] = round(cd["mce"], 6)
            for bb in cbins:
                calib_bins.append({"model": NAME[mid], "experiment": exp,
                                   "calibration": tag, **bb})
            r_ = {**ranking_metrics(yva, p[tag]), **at_threshold(yva, p[tag], thr)}
            res[tag] = r_
            row[f"threshold_{tag}"] = thr
            row[f"n_tied_grid_{tag}"] = n_tie
            row[f"distinct_scores_{tag}"] = int(np.unique(p[tag]).size)
            for k, val in r_.items():
                row[f"{k}_{tag}"] = round(val, 6) if isinstance(val, float) else val
        # Platt เป็นฟังก์ชันทางเดียว จึงต้องรักษาลำดับและ AP/ROC-AUC ไว้เท่าเดิม
        row["platt_preserves_ranking"] = bool(
            abs(res["platt"]["average_precision"] - res["raw"]["average_precision"]) < 1e-9
            and abs(res["platt"]["roc_auc"] - res["raw"]["roc_auc"]) < 1e-9)
        metrics_rows.append(row)

        base = {"experiment_set": EXPERIMENT_SET, "model_id": mid, "experiment": exp}
        pred_val.append(pd.DataFrame({
            **base, "split": "validation", "source_row_id": va["source_row_id"].to_numpy(),
            "episode_id": va[EPISODE].to_numpy(), "reference_date": va[REFDATE].to_numpy(),
            "target": yva, "probability_raw": p["raw"],
            "probability_isotonic": p["iso"], "probability_platt": p["platt"],
            "threshold_isotonic": row["threshold_iso"], "threshold_platt": row["threshold_platt"]}))
        pred_oof.append(pd.DataFrame({
            **base, "split": "train_oof",
            "source_row_id": tr.loc[m, "source_row_id"].to_numpy(),
            "episode_id": tr.loc[m, EPISODE].to_numpy(),
            "reference_date": tr.loc[m, REFDATE].to_numpy(),
            "target": ytr[m], "probability_raw": oof[m],
            "probability_isotonic": np.nan, "probability_platt": np.nan,
            "threshold_isotonic": np.nan, "threshold_platt": np.nan}))

        print(f"   {NAME[mid]:<22} {exp:<9} AP raw {res['raw']['average_precision']:.4f} | "
              f"iso {res['iso']['average_precision']:.4f} | platt {res['platt']['average_precision']:.4f}   "
              f"Brier {res['raw']['brier']:.4f} | {res['iso']['brier']:.4f} | {res['platt']['brier']:.4f}   "
              f"ระดับคะแนน {row['distinct_scores_iso']:>4} | {row['distinct_scores_platt']:>5}")

met = pd.DataFrame(metrics_rows)
met.to_csv(OUT / "03_metrics_validation.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(fold_fit_log).to_csv(OUT / "04_fold_fit_log.csv", index=False, encoding="utf-8-sig")
pd.concat(pred_val).to_parquet(OUT / "05_predictions_validation.parquet", index=False)
pd.concat(pred_oof).to_parquet(OUT / "06_predictions_train_oof.parquet", index=False)

pd.DataFrame(prep_stats).to_csv(OUT / "12_fold_preprocessing_stats.csv",
                                index=False, encoding="utf-8-sig")
pd.DataFrame(calib_bins).to_csv(OUT / "13_calibration_reliability_bins.csv",
                                index=False, encoding="utf-8-sig")

cm_parts = []
for tag, label in (("raw", "ก่อนปรับเทียบ"), ("iso", "Isotonic"), ("platt", "Platt")):
    sub = met[["model", "experiment", f"threshold_{tag}", f"tp_{tag}", f"fp_{tag}", f"fn_{tag}",
               f"tn_{tag}", f"precision_{tag}", f"recall_{tag}", f"f1_{tag}",
               f"flagged_rows_{tag}", f"alert_rate_{tag}"]].copy()
    sub.columns = ["แบบจำลอง", "แนวทาง", "threshold", "TP", "FP", "FN", "TN",
                   "Precision", "Recall", "F1", "แถวที่แจ้งเตือน", "อัตราแจ้งเตือน"]
    sub.insert(2, "การปรับเทียบ", label)
    cm_parts.append(sub)
pd.concat(cm_parts).to_csv(OUT / "07_confusion_matrix_validation.csv",
                           index=False, encoding="utf-8-sig")

# ตารางเทียบวิธีปรับเทียบโดยตรง (Isotonic กับ Platt)
calcmp = met[["model", "experiment",
              "average_precision_raw", "average_precision_iso", "average_precision_platt",
              "roc_auc_raw", "roc_auc_iso", "roc_auc_platt",
              "brier_raw", "brier_iso", "brier_platt",
              "log_loss_raw", "log_loss_iso", "log_loss_platt",
              "ece_raw", "ece_iso", "ece_platt", "mce_raw", "mce_iso", "mce_platt",
              "distinct_scores_raw", "distinct_scores_iso", "distinct_scores_platt",
              "platt_preserves_ranking"]].copy()
calcmp.to_csv(OUT / "10_calibration_isotonic_vs_platt.csv", index=False, encoding="utf-8-sig")
print("\n" + "-" * 78)
print("เทียบวิธีปรับเทียบ: Isotonic กับ Platt (sigmoid)")
print("-" * 78)
print(calcmp[["model", "experiment", "average_precision_raw", "average_precision_platt",
              "brier_raw", "brier_iso", "brier_platt",
              "ece_raw", "ece_iso", "ece_platt"]].round(5).to_string(index=False))
print(f"\nPlatt รักษาลำดับเดิมครบทุกกรณี: {bool(met.platt_preserves_ranking.all())}")

# =====================================================================
# 5) เทียบ no-SMOTE กับ SMOTE แบบจับคู่ (R11)
# =====================================================================
print("\n" + "-" * 78)
print("เทียบ no-SMOTE กับ SMOTE ภายใต้ policy เดียวกัน (Average Precision, ปรับเทียบด้วย Platt)")
print("-" * 78)
piv = met.pivot(index="model", columns="experiment", values="average_precision_platt")
piv["ส่วนต่าง"] = piv["smote"] - piv["no_smote"]
print(piv.round(5).to_string())
print(f"\nprevalence ของชุด validation = {yva.mean():.5f}")
piv.round(6).to_csv(OUT / "08_paired_no_smote_vs_smote.csv", encoding="utf-8-sig")


prov = provenance("analysis/14_fold_correct_pipeline.py", DATA, seed=SEED,
                  extra_files={"tuning_grid": GRID_PATH},
                  randomness_note="random_state ของทุก estimator และของ SMOTE ตั้งเป็น seed เดียวกัน "
                                  "ไม่มีการสุ่มแบ่งแถว การแบ่ง fold กำหนดจากเดือนของ reference date")
repro = {
    "experiment_set": EXPERIMENT_SET, **prov,
    "threshold_selection": {"strategy": TS["strategy"], "grid": TS["grid"],
                            "tie_break": TS["tie_break"], "split": "validation"},
    "cv_policy": {"type": "expanding window by reference month", **CV,
                  "oof_coverage_rows": covered, "oof_coverage_pct": round(covered / len(tr) * 100, 2),
                  "months_without_oof": f"1-{folds[0]['score'][0] - 1}",
                  "rows_in_both_fit_and_oof": 0},
    "calibration": {"methods_reported": ["none (raw)", "IsotonicRegression",
                                        "Platt / sigmoid (sklearn _SigmoidCalibration)"],
                    "fitted_on": "pooled OOF of original train rows",
                    "fitted_on_smote_rows": False,
                    "validation_model": "final refit on full train (not fold ensemble)",
                    "diagnostics": "Brier, Log Loss, Expected Calibration Error (10 bins) "
                                   "และตาราง reliability ในไฟล์ 13",
                    "note": "โครงร่างหัวข้อ 7.5.1 อนุญาตทั้ง Platt และ Isotonic "
                            "รายงานฉบับนี้เสนอผลทั้งสองวิธีคู่กัน ยังไม่เลือกวิธีใดเป็นผลหลัก"},
    "test_touched": False,
}
(OUT / "09_reproducibility.json").write_text(json.dumps(repro, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
print(f"\nบันทึก -> reports/fold_correct_2026-12-03/  (13 ไฟล์)")
print("ชุด test ไม่ถูกเปิดใช้")
