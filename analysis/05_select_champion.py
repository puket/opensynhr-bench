"""กิจกรรมที่ 5: เลือก Champion Model + Threshold/Top-K บนชุด validation

รันจากรากของ repo (ต้องรัน 04_tuning_cv.py ก่อน):
    .\\.venv\\Scripts\\python.exe analysis\\05_select_champion.py

หลักการ (โครงร่างหัวข้อ 7.5 ข้อ 3 + 7.5.1):
- รับ candidate 1 ตัว/แบบจำลอง จาก experiments/best_candidates_R1.json (เลือกมาจาก CV ใน train แล้ว)
- fit บน train เต็ม (8,855 แถว) ด้วย preprocessing ที่ fit จาก train เท่านั้น
- ใช้ validation เพียง 2 อย่าง: (1) เทียบ 4 candidate เลือก Champion (2) เลือก threshold/Top-K
  **ห้าม fit อะไรบน validation** รวมถึง calibrator → calibrator fit บน out-of-fold ของ train (7.5.1)
- **ไม่แตะ test** — เปิดครั้งเดียวในกิจกรรมที่ 6 (ธ.ค. 2569)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from opensynhr.evaluation.artifacts import load_evaluation_artifacts
from opensynhr.evaluation.config import load_evaluation_config
from opensynhr.evaluation.dataset import materialize_evaluation_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
_p = argparse.ArgumentParser(description="กิจกรรมที่ 5: เลือก Champion บน validation")
_p.add_argument("--round", default="R1", help="รอบการจูนที่จะใช้ candidate (ต้องมี best_candidates_<round>.json)")
_args = _p.parse_args()
ROUND = _args.round

EXP_DIR = REPO_ROOT / "experiments"
OUT_DIR = REPO_ROOT / "reports" / "progressive_2026-11-28"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SEED = 20260729
TOPK = (0.05, 0.10, 0.20)
N_BOOT = 1000
NAME = {"decision_tree": "Decision Tree", "random_forest": "Random Forest",
        "histogram_gradient_boosting": "HistGradientBoosting", "xgboost": "XGBoost"}
COLOR = {"decision_tree": "#2a78d6", "random_forest": "#eb6834",
         "histogram_gradient_boosting": "#1baf7a", "xgboost": "#c98500",
         "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#e1e0d9"}
plt.rcParams.update({"font.family": ["Tahoma", "DejaVu Sans"],   # Tahoma มีอักษรไทย (ติดมากับ Windows)
                     "font.size": 10, "axes.edgecolor": COLOR["muted"], "axes.labelcolor": COLOR["ink2"],
                     "xtick.color": COLOR["ink2"], "ytick.color": COLOR["ink2"], "axes.grid": True,
                     "grid.color": COLOR["grid"], "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})

best = json.load(open(EXP_DIR / f"best_candidates_{ROUND}.json", encoding="utf-8"))["best_candidates"]

# =====================================================================
# 1) โหลดข้อมูล + preprocessing (fit บน train เท่านั้น)
# =====================================================================
print(f"1) loading dataset; candidates from round {ROUND} ...")
config = load_evaluation_config(REPO_ROOT / "configs/evaluation/manufacturing_attrition_v1.yaml")
artifacts = load_evaluation_artifacts(config=config, dataset_dir=REPO_ROOT / "data/S01-mini", repo_root=REPO_ROOT)
bundle = materialize_evaluation_dataset(config=config, artifacts=artifacts)
features = list(bundle.feature_names)
Xtr_raw, ytr = np.asarray(bundle.train.features, float), np.asarray(bundle.train.targets, int)
Xva_raw, yva = np.asarray(bundle.validation.features, float), np.asarray(bundle.validation.targets, int)
va_months = pd.to_datetime(list(bundle.validation.reference_dates)).strftime("%Y-%m")
va_eps = np.array(bundle.validation.episode_ids)
tr_months_idx = pd.Series(pd.to_datetime(list(bundle.train.reference_dates)).to_period("M")).rank(method="dense").astype(int).to_numpy()

med = np.nanmedian(Xtr_raw, axis=0)
med = np.where(np.isnan(med), 0.0, med)
_tr = np.where(np.isnan(Xtr_raw), med, Xtr_raw)
mu, sd = _tr.mean(axis=0), np.where(_tr.std(axis=0) == 0, 1.0, _tr.std(axis=0))
Xtr = (_tr - mu) / sd
Xva = (np.where(np.isnan(Xva_raw), med, Xva_raw) - mu) / sd
prev = float(yva.mean())
print(f"   train {Xtr.shape} ({ytr.sum()} pos) | validation {Xva.shape} ({yva.sum()} pos, prevalence {prev:.4f})")


def build(model_id: str, params: dict):
    p = dict(params)
    if model_id == "decision_tree":
        return DecisionTreeClassifier(random_state=SEED, **p)
    if model_id == "random_forest":
        return RandomForestClassifier(random_state=SEED, n_jobs=1, **p)
    if model_id == "histogram_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=SEED, **p)
    if p.get("scale_pos_weight") == "balanced":
        p["scale_pos_weight"] = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    return XGBClassifier(random_state=SEED, n_jobs=1, tree_method="hist", eval_metric="aucpr", **p)


# =====================================================================
# 2) fit candidate ทั้ง 4 บน train เต็ม → ให้คะแนน validation
# =====================================================================
print("2) fitting candidates on full train, scoring validation ...")
proba, models = {}, {}
for mid, info in best.items():
    est = build(mid, info["params"]).fit(Xtr, ytr)
    models[mid] = est
    proba[mid] = est.predict_proba(Xva)[:, 1]
    print(f"   {mid:30s} fitted  params={json.dumps(info['params'])}")

# =====================================================================
# 3) metrics บน validation + threshold (maximize F1 บน grid 0.01-0.99 ตาม contract)
# =====================================================================
print("3) validation metrics + threshold selection ...")
grid = np.round(np.arange(0.01, 1.00, 0.01), 2)
rows = []
for mid in NAME:
    p = proba[mid]
    f1s = [(f1_score(yva, (p >= t).astype(int), zero_division=0), precision_score(yva, (p >= t).astype(int), zero_division=0), -t) for t in grid]
    bi = int(np.argmax([f[0] for f in f1s]))
    thr = grid[bi]
    pred = (p >= thr).astype(int)
    tp, fp = int(((pred == 1) & (yva == 1)).sum()), int(((pred == 1) & (yva == 0)).sum())
    rows.append({"model": mid, "cv_pr_auc": best[mid]["mean_cv_pr_auc"],
                 "pr_auc": average_precision_score(yva, p), "roc_auc": roc_auc_score(yva, p),
                 "log_loss": log_loss(yva, p), "brier": brier_score_loss(yva, p),
                 "threshold": thr, "precision": precision_score(yva, pred, zero_division=0),
                 "recall": recall_score(yva, pred, zero_division=0), "f1": f1_score(yva, pred, zero_division=0),
                 "flagged": int(pred.sum()), "true_positive": tp, "false_positive": fp})
val = pd.DataFrame(rows).set_index("model")
val_round = val.round(4)
val_round.to_csv(OUT_DIR / "table_validation_tuned.csv")
print(val_round[["cv_pr_auc", "pr_auc", "roc_auc", "brier", "threshold", "precision", "recall", "f1"]].to_string())
print(f"   prevalence = {prev:.4f}")

# =====================================================================
# 4) cluster bootstrap CI (ตาม episode) — เพื่อเทียบ candidate อย่างมีนัย
# =====================================================================
print("4) cluster bootstrap CI ...")
rng = np.random.default_rng(SEED)
ep_index = {e: i for i, e in enumerate(pd.unique(va_eps))}
groups = [np.where(va_eps == e)[0] for e in ep_index]
boot_ap = {mid: [] for mid in NAME}
for _ in range(N_BOOT):
    pick = rng.integers(0, len(groups), len(groups))
    idx = np.concatenate([groups[i] for i in pick])
    yb = yva[idx]
    if yb.sum() == 0:
        continue
    for mid in NAME:
        boot_ap[mid].append(average_precision_score(yb, proba[mid][idx]))
ci = {mid: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for mid, v in boot_ap.items()}
val["ci_low"], val["ci_high"] = [ci[m][0] for m in val.index], [ci[m][1] for m in val.index]
val["ci_above_prevalence"] = val["ci_low"] > prev
for mid in NAME:
    print(f"   {NAME[mid]:28s} PR-AUC {val.loc[mid,'pr_auc']:.4f}  CI [{ci[mid][0]:.4f}, {ci[mid][1]:.4f}]"
          f"{'  ← CI พ้น prevalence' if val.loc[mid,'ci_above_prevalence'] else ''}")

# =====================================================================
# 5) เลือก Champion (PR-AUC สูงสุดบน validation ตาม contract)
# =====================================================================
champion = val["pr_auc"].idxmax()
print(f"\n*** CHAMPION = {NAME[champion]} (PR-AUC {val.loc[champion,'pr_auc']:.4f}, threshold {val.loc[champion,'threshold']:.2f}) ***")

# =====================================================================
# 6) Top-K ต่อเดือน (proposal 7.1.4) ของทุก candidate
# =====================================================================
print("\n6) Top-K per reference month ...")
tk_rows = []
for mid in NAME:
    d = pd.DataFrame({"m": va_months, "p": proba[mid], "y": yva})
    for k in TOPK:
        tp = flagged = 0
        for _, g in d.groupby("m"):
            n = max(1, int(np.ceil(len(g) * k)))
            top = g.nlargest(n, "p")
            tp += int(top["y"].sum()); flagged += n
        pr = tp / flagged
        tk_rows.append({"model": mid, "top_k": f"{int(k*100)}%", "flagged": flagged, "tp": tp,
                        "precision_at_k": pr, "recall_at_k": tp / yva.sum(), "lift": pr / prev})
topk = pd.DataFrame(tk_rows).round(4)
topk.to_csv(OUT_DIR / "table_topk_tuned.csv", index=False)
print(topk.to_string(index=False))

# =====================================================================
# 7) Calibration ของ champion — fit isotonic บน out-of-fold ของ train (7.5.1) ห้ามใช้ validation
# =====================================================================
print("\n7) calibration (isotonic fitted on train out-of-fold) ...")
oof = np.zeros(len(ytr))
n_months_tr = int(tr_months_idx.max())
for cut in (6, 9, 12, 15):                       # expanding window เดียวกับ CV ตอนจูน
    fit_m, sc_m = tr_months_idx <= cut, (tr_months_idx > cut + 3) & (tr_months_idx <= cut + 6)
    if sc_m.sum() == 0:
        continue
    m = build(champion, best[champion]["params"]).fit(Xtr[fit_m], ytr[fit_m])
    oof[sc_m] = m.predict_proba(Xtr[sc_m])[:, 1]
has_oof = oof > 0
iso = IsotonicRegression(out_of_bounds="clip").fit(oof[has_oof], ytr[has_oof])
p_raw = proba[champion]
p_cal = iso.predict(p_raw)
cal = {"champion": champion, "oof_rows_used": int(has_oof.sum()),
       "brier_raw": float(brier_score_loss(yva, p_raw)), "brier_calibrated": float(brier_score_loss(yva, p_cal)),
       "log_loss_raw": float(log_loss(yva, p_raw)), "log_loss_calibrated": float(log_loss(yva, np.clip(p_cal, 1e-6, 1 - 1e-6)))}
print(f"   Brier  {cal['brier_raw']:.5f} -> {cal['brier_calibrated']:.5f} | "
      f"Log loss {cal['log_loss_raw']:.4f} -> {cal['log_loss_calibrated']:.4f}")

# =====================================================================
# 8) กราฟ
# =====================================================================
print("\n8) figures ...")
fig, ax = plt.subplots(figsize=(6, 4.4))
for mid in NAME:
    pr, rc, _ = precision_recall_curve(yva, proba[mid])
    ax.plot(rc, pr, linewidth=2, color=COLOR[mid], label=f"{NAME[mid]} (AP={val.loc[mid,'pr_auc']:.3f})")
ax.axhline(prev, color=COLOR["muted"], linestyle="--", linewidth=1)
ax.text(0.99, prev + 0.004, f"prevalence {prev:.3f}", ha="right", fontsize=8, color=COLOR["ink2"])
ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_ylim(0, max(0.25, ax.get_ylim()[1]))
ax.set_title("Precision-Recall บน validation หลังปรับจูน (test ยังล็อก)", color=COLOR["ink"], loc="left")
ax.legend(frameon=False, fontsize=8)
fig.savefig(FIG_DIR / "fig_pr_curve_tuned.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 3.8))
x = np.arange(len(NAME)); w = 0.38
base_ap = {"decision_tree": 0.0232, "random_forest": 0.0292, "histogram_gradient_boosting": 0.0288, "xgboost": 0.0326}
b1 = ax.bar(x - w/2, [base_ap[m] for m in NAME], width=w, color="#9ec5f4", label="ก่อนจูน (param ตาม contract)", linewidth=0)
b2 = ax.bar(x + w/2, [val.loc[m, "pr_auc"] for m in NAME], width=w, color="#2a78d6", label=f"หลังจูน ({ROUND})", linewidth=0)
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.0008, f"{b.get_height():.3f}", ha="center", fontsize=8, color=COLOR["ink2"])
ax.axhline(prev, color=COLOR["muted"], linestyle="--", linewidth=1)
ax.text(len(NAME) - 0.4, prev + 0.0008, f"prevalence {prev:.3f}", ha="right", fontsize=8, color=COLOR["ink2"])
ax.set_xticks(x); ax.set_xticklabels([NAME[m] for m in NAME], fontsize=9)
ax.set_ylabel("PR-AUC บน validation"); ax.legend(frameon=False, fontsize=8)
ax.set_title("ผลการปรับจูน: ก่อน vs หลัง (validation)", color=COLOR["ink"], loc="left")
fig.savefig(FIG_DIR / "fig_tuning_gain.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.2, 4.4))
ax.plot([0, 0.25], [0, 0.25], color=COLOR["muted"], linestyle="--", linewidth=1)
for p_, lab, c in [(p_raw, "ก่อน calibrate", "#eb6834"), (p_cal, "หลัง calibrate (isotonic)", "#1baf7a")]:
    frac, mp = calibration_curve(yva, p_, n_bins=10, strategy="uniform")
    ax.plot(mp, frac, marker="o", markersize=4, linewidth=1.8, color=c, label=lab)
ax.set_xlabel("ความน่าจะเป็นที่ทำนาย"); ax.set_ylabel("สัดส่วนที่ลาออกจริง")
ax.set_title(f"Reliability: {NAME[champion]}", color=COLOR["ink"], loc="left")
ax.legend(frameon=False, fontsize=8)
fig.savefig(FIG_DIR / "fig_calibration_champion.png"); plt.close(fig)
print("   3 รูป -> reports/progressive_2026-11-28/figures/")

# =====================================================================
# 9) บันทึกสรุป
# =====================================================================
summary = {
    "round": ROUND, "seed": SEED, "champion": champion, "champion_name": NAME[champion],
    "champion_params": best[champion]["params"],
    "selection_rule": "highest PR-AUC on validation (contract); hyperparameters chosen earlier by time-aware CV inside train",
    "validation_prevalence": round(prev, 4),
    "validation_metrics": val.round(5).to_dict(orient="index"),
    "selected_threshold": float(val.loc[champion, "threshold"]),
    "topk": topk.to_dict(orient="records"),
    "calibration": cal,
    "test_touched": False,
}
(OUT_DIR / "champion_selection.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nบันทึกแล้ว -> reports/progressive_2026-11-28/ (champion_selection.json + 2 CSV + 3 PNG)")
print("test ยังไม่ถูกแตะ — เปิดครั้งเดียวในกิจกรรมที่ 6 (ธ.ค. 2569)")
