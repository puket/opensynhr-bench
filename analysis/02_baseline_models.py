"""เฟส 2: Baseline tree models (DT / RF / HistGB / XGBoost) — วัดผลบน validation เท่านั้น

รันจากรากของ repo:
    .\\.venv\\Scripts\\python.exe analysis\\02_baseline_models.py

กฎที่ script นี้บังคับตัวเอง:
- preprocessing fit บน train เท่านั้น (ใช้ module ของ benchmark)              → กฎข้อ 3
- threshold เลือกบน validation เท่านั้น (ใช้ module ของ benchmark)             → กฎข้อ 4
- ไม่ score / ไม่คำนวณ / ไม่บันทึกอะไรของ test เลย — test ยังล็อกอยู่          → กฎข้อ 5
- ห้ามแตะ configs/evaluation/*.yaml ของอาจารย์ — กรองโมเดลในหน่วยความจำแทน
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve
from xgboost import XGBClassifier

from opensynhr.evaluation.artifacts import load_evaluation_artifacts
from opensynhr.evaluation.calibration import (
    calculate_expected_calibration_error, load_evaluation_calibration_config)
from opensynhr.evaluation.config import load_evaluation_config
from opensynhr.evaluation.dataset import materialize_evaluation_dataset
from opensynhr.evaluation.metrics import (
    calculate_probability_metrics, calculate_threshold_metrics,
    load_evaluation_metrics_config, select_validation_threshold)
from opensynhr.evaluation.models import (
    EvaluationModelsConfig, ModelScoreDataset, _score_split,
    fit_baseline_models, load_evaluation_models_config)
from opensynhr.evaluation.preprocessing import (
    fit_transform_evaluation_dataset, load_evaluation_preprocessing_config)

# ---------- ค่าคงที่ ----------
REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "data" / "S01-mini"
CONFIG_PATH = REPO_ROOT / "configs" / "evaluation" / "manufacturing_attrition_v1.yaml"
OUT_DIR = REPO_ROOT / "reports" / "progress_2026-09-19"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TREE_MODELS = ("decision_tree", "random_forest", "histogram_gradient_boosting")   # 3 ตัวจาก contract
XGB_ID = "xgboost"                                                                # proposed method (เพิ่มเอง)
REPORT_SPLITS = ("train", "validation")                                           # ไม่มี test โดยเจตนา

COLOR = {"decision_tree": "#2a78d6", "random_forest": "#eb6834",
         "histogram_gradient_boosting": "#1baf7a", "xgboost": "#eda100",
         "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#e1e0d9"}
LABEL = {"decision_tree": "Decision Tree", "random_forest": "Random Forest",
         "histogram_gradient_boosting": "HistGradientBoosting", "xgboost": "XGBoost"}
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": COLOR["muted"], "axes.labelcolor": COLOR["ink2"],
    "xtick.color": COLOR["ink2"], "ytick.color": COLOR["ink2"], "axes.grid": True,
    "grid.color": COLOR["grid"], "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG_DIR / name); plt.close(fig)
    print(f"  [fig] {name}")


# =====================================================================
# 1) โหลด dataset ผ่าน benchmark API (verify manifest + eligibility เหมือนเฟส 1)
# =====================================================================
print("1) loading dataset ...")
config = load_evaluation_config(CONFIG_PATH)
artifacts = load_evaluation_artifacts(config=config, dataset_dir=DATASET_DIR, repo_root=REPO_ROOT)
raw_bundle = materialize_evaluation_dataset(config=config, artifacts=artifacts)
features = list(raw_bundle.feature_names)

# =====================================================================
# 2) Preprocessing: fit บน train → transform ทุก split ด้วยค่าจาก train
# =====================================================================
print("2) preprocessing (fit on train only) ...")
pp_config = load_evaluation_preprocessing_config(config)
pp = fit_transform_evaluation_dataset(config=pp_config, datasets=raw_bundle)
bundle = pp.datasets                       # bundle ที่เติม missing + scale แล้ว
prep = pp.preprocessor
prep_table = pd.DataFrame({
    "feature": prep.feature_names,
    "train_missing_count": prep.training_missing_counts,
    "imputation_value(median)": prep.imputation_values,
    "scale_mean": prep.means, "scale_std": prep.scales,
}).round(4)
prep_table.to_csv(OUT_DIR / "table_preprocessing_fitted_on_train.csv", index=False)
print(prep_table.to_string(index=False))

# =====================================================================
# 3) Fit โมเดล — 3 ตัวจาก contract (กรองในหน่วยความจำ ไม่แก้ YAML) + XGBoost
# =====================================================================
print("3) fitting models ...")
all_models_cfg = load_evaluation_models_config(config)
tree_cfg = EvaluationModelsConfig(
    models=tuple(m for m in all_models_cfg.models if m.model_id in TREE_MODELS),
    evaluation_seed=all_models_cfg.evaluation_seed,
)
fitted = fit_baseline_models(config=tree_cfg, datasets=bundle)     # fit บน bundle.train เท่านั้น (module บังคับ)

# XGBoost: parameter เทียบเท่า HistGB ใน contract (100 รอบ, ลึก 6, lr 0.1, seed เดียวกัน) เพื่อเทียบอย่างยุติธรรม
xgb_params = {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.1, "tree_method": "hist",
              "random_state": all_models_cfg.evaluation_seed, "n_jobs": 1, "eval_metric": "aucpr"}
xgb = XGBClassifier(**xgb_params)
xgb.fit(bundle.train.features, bundle.train.targets)

# =====================================================================
# 4) Score เฉพาะ train + validation (ไม่แตะ test)
# =====================================================================
print("4) scoring train + validation only ...")
scores: dict[str, dict[str, ModelScoreDataset]] = {}
estimators: dict[str, object] = {}
model_meta: dict[str, dict] = {}
for m in fitted:
    scores[m.model_id] = {s: _score_split(model=m, dataset=bundle.get_split(s)) for s in REPORT_SPLITS}
    estimators[m.model_id] = m._estimator
    model_meta[m.model_id] = {"implementation": m.implementation, "parameters": dict(m.parameters),
                              "random_state": m.estimator_random_state}

def _xgb_scores(split: str) -> ModelScoreDataset:
    ds = bundle.get_split(split)
    proba = np.ascontiguousarray(xgb.predict_proba(ds.features)[:, 1], dtype=np.float64)
    proba.setflags(write=False)                    # benchmark บังคับให้ probabilities เป็น read-only (กันแก้ค่าโดยไม่ตั้งใจ)
    return ModelScoreDataset(
        model_id=XGB_ID, split=split, feature_names=ds.feature_names,
        probabilities=proba,
        targets=ds.targets, episode_ids=ds.episode_ids,
        reference_dates=ds.reference_dates, source_row_indices=ds.source_row_indices)
scores[XGB_ID] = {s: _xgb_scores(s) for s in REPORT_SPLITS}
estimators[XGB_ID] = xgb
model_meta[XGB_ID] = {"implementation": "xgboost.XGBClassifier", "parameters": xgb_params,
                      "random_state": xgb_params["random_state"]}
MODEL_IDS = list(scores)

# =====================================================================
# 5) Metrics: probability metrics ทุก split ที่รายงาน + threshold จาก validation + ECE
# =====================================================================
print("5) metrics ...")
metrics_cfg = load_evaluation_metrics_config(config)
calib_cfg = load_evaluation_calibration_config(config)
prob_names = tuple(dict.fromkeys(metrics_cfg.discrimination_metrics + metrics_cfg.probabilistic_metrics))

rows = []
selected: dict[str, float] = {}
for mid in MODEL_IDS:
    sel = select_validation_threshold(validation=scores[mid]["validation"], config=metrics_cfg)   # validation เท่านั้น
    selected[mid] = sel.threshold
    for s in REPORT_SPLITS:
        sc = scores[mid][s]
        row = {"model": mid, "split": s, "rows": len(sc.targets), "positives": int(sc.targets.sum())}
        for mv in calculate_probability_metrics(targets=sc.targets, probabilities=sc.probabilities, metric_names=prob_names):
            row[mv.name] = mv.value
        thr = calculate_threshold_metrics(targets=sc.targets, probabilities=sc.probabilities,
                                          threshold=sel.threshold, metric_names=metrics_cfg.threshold_metrics)
        row["threshold(selected_on_validation)"] = sel.threshold
        for mv in thr.metrics:
            row[mv.name] = mv.value
        ece = calculate_expected_calibration_error(model_id=mid, split=s, targets=sc.targets,
                                                   probabilities=sc.probabilities, config=calib_cfg)
        row["ece"] = ece.expected_calibration_error
        rows.append(row)
metrics_tbl = pd.DataFrame(rows).round(4)
metrics_tbl.to_csv(OUT_DIR / "table_model_metrics_train_validation.csv", index=False)

val_tbl = metrics_tbl[metrics_tbl.split == "validation"].set_index("model")
show_cols = ["average_precision", "roc_auc", "log_loss", "brier_score", "ece",
             "threshold(selected_on_validation)", "precision", "recall", "f1", "true_positive", "false_positive"]
print("\n=== VALIDATION (primary = average_precision) ===")
print(val_tbl[show_cols].to_string())
prevalence_val = val_tbl["positives"].iloc[0] / val_tbl["rows"].iloc[0]
print(f"validation prevalence (PR-AUC of a random model) = {prevalence_val:.4f}")
print("\n=== TRAIN (overfit check) ===")
print(metrics_tbl[metrics_tbl.split == "train"].set_index("model")[["average_precision", "roc_auc", "log_loss"]].to_string())

# =====================================================================
# 6) Feature importance (tree-based impurity / gain) — ระดับเบื้องต้น ไม่ใช่ SHAP
# =====================================================================
print("\n6) feature importance ...")
imp = pd.DataFrame({mid: estimators[mid].feature_importances_ for mid in MODEL_IDS
                    if hasattr(estimators[mid], "feature_importances_")}, index=features)
# HistGB ไม่มี feature_importances_ → ใช้ permutation importance บน train เป็นตัวแทน (ยังไม่แตะ validation)
if "histogram_gradient_boosting" not in imp.columns:
    from sklearn.inspection import permutation_importance
    pi = permutation_importance(estimators["histogram_gradient_boosting"], bundle.train.features, bundle.train.targets,
                                scoring="average_precision", n_repeats=5, random_state=all_models_cfg.evaluation_seed, n_jobs=1)
    imp["histogram_gradient_boosting"] = pi.importances_mean
imp = imp[MODEL_IDS].round(4)
imp.index.name = "feature"
imp.to_csv(OUT_DIR / "table_feature_importance.csv")
print(imp.to_string())

# =====================================================================
# 7) Figures (validation เท่านั้น)
# =====================================================================
print("\n7) figures ...")
# 7a PR curves
fig, ax = plt.subplots(figsize=(6, 4.5))
for mid in MODEL_IDS:
    sc = scores[mid]["validation"]
    p, r, _ = precision_recall_curve(sc.targets, sc.probabilities)
    ax.plot(r, p, linewidth=2, color=COLOR[mid], label=f"{LABEL[mid]} (AP={val_tbl.loc[mid, 'average_precision']:.3f})")
ax.axhline(prevalence_val, color=COLOR["muted"], linestyle="--", linewidth=1)
ax.text(0.99, prevalence_val + 0.005, f"prevalence {prevalence_val:.3f}", ha="right", fontsize=8, color=COLOR["ink2"])
ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_ylim(0, max(0.3, ax.get_ylim()[1]))
ax.set_title("Precision-Recall on validation (test locked)", color=COLOR["ink"], loc="left")
ax.legend(frameon=False, fontsize=8)
save_fig(fig, "fig_pr_curve_validation.png")

# 7b PR-AUC train vs validation (overfit check)
fig, ax = plt.subplots(figsize=(6.5, 3.6))
x = np.arange(len(MODEL_IDS)); w = 0.36
for i, s in enumerate(REPORT_SPLITS):
    vals = [metrics_tbl[(metrics_tbl.model == mid) & (metrics_tbl.split == s)]["average_precision"].item() for mid in MODEL_IDS]
    bars = ax.bar(x + (i - 0.5) * w, vals, width=w, color=["#2a78d6", "#eb6834"][i], label=s, linewidth=0)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", fontsize=8, color=COLOR["ink2"])
ax.axhline(prevalence_val, color=COLOR["muted"], linestyle="--", linewidth=1)
ax.set_xticks(x); ax.set_xticklabels([LABEL[m] for m in MODEL_IDS], fontsize=9)
ax.set_ylabel("PR-AUC (average precision)"); ax.legend(frameon=False)
ax.set_title("PR-AUC: train vs validation (gap = overfitting)", color=COLOR["ink"], loc="left")
save_fig(fig, "fig_prauc_train_vs_validation.png")

# 7c Reliability diagram (calibration) validation
fig, ax = plt.subplots(figsize=(5, 4.5))
ax.plot([0, 0.3], [0, 0.3], color=COLOR["muted"], linestyle="--", linewidth=1)
for mid in MODEL_IDS:
    sc = scores[mid]["validation"]
    frac, mean_pred = calibration_curve(sc.targets, sc.probabilities, n_bins=10, strategy="uniform")
    ax.plot(mean_pred, frac, marker="o", markersize=4, linewidth=1.8, color=COLOR[mid],
            label=f"{LABEL[mid]} (ECE={val_tbl.loc[mid, 'ece']:.3f})")
ax.set_xlabel("mean predicted probability"); ax.set_ylabel("observed positive fraction")
ax.set_title("Reliability diagram on validation", color=COLOR["ink"], loc="left")
ax.legend(frameon=False, fontsize=8)
save_fig(fig, "fig_reliability_validation.png")

# 7d Feature importance
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(features)); w = 0.2
for i, mid in enumerate(MODEL_IDS):
    v = imp[mid] / imp[mid].abs().sum()          # normalize ให้รวม = 1 เพื่อเทียบข้ามโมเดล
    ax.bar(x + (i - 1.5) * w, v, width=w, color=COLOR[mid], label=LABEL[mid], linewidth=0)
ax.set_xticks(x); ax.set_xticklabels(features, rotation=40, ha="right", fontsize=8)
ax.set_ylabel("normalized importance"); ax.legend(frameon=False, fontsize=8)
ax.set_title("Feature importance (impurity/gain; HistGB = permutation on train)", color=COLOR["ink"], loc="left")
save_fig(fig, "fig_feature_importance.png")

# =====================================================================
# 8) Save predictions (train + validation) + JSON summary
# =====================================================================
print("\n8) saving ...")
pred_frames = []
for mid in MODEL_IDS:
    for s in REPORT_SPLITS:
        sc = scores[mid][s]
        pred_frames.append(pd.DataFrame({"model": mid, "split": s, "employment_episode_id": sc.episode_ids,
                                         "reference_date": sc.reference_dates, "label": sc.targets,
                                         "probability": sc.probabilities}))
pd.concat(pred_frames).to_parquet(OUT_DIR / "predictions_train_validation.parquet", index=False)

import sklearn, xgboost
summary = {
    "dataset_instance_id": "S01-mini-seed20260728",
    "evaluation_config": str(CONFIG_PATH.relative_to(REPO_ROOT)),
    "evaluation_seed": all_models_cfg.evaluation_seed,
    "splits_reported": list(REPORT_SPLITS), "test_split_touched": False,
    "preprocessing": {"imputation": prep.imputation_strategy, "scaling": prep.scaling_enabled, "fit_split": prep.fit_split},
    "models": model_meta,
    "selected_threshold_on_validation": selected,
    "validation_metrics": val_tbl[show_cols].to_dict(orient="index"),
    "validation_prevalence": round(float(prevalence_val), 4),
    "package_versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
                         "pandas": pd.__version__, "numpy": np.__version__},
}
(OUT_DIR / "model_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"outputs -> {OUT_DIR.relative_to(REPO_ROOT)}")
