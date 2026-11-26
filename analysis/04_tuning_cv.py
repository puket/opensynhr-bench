"""กิจกรรมที่ 4: ปรับจูนไฮเปอร์พารามิเตอร์ด้วย Time-aware CV ภายใน train เท่านั้น

รันจากรากของ repo:
    .\\.venv\\Scripts\\python.exe analysis\\04_tuning_cv.py

หลักการ (โครงร่างหัวข้อ 7.4 + CLAUDE.md หมวด 6.1):
- grid ประกาศล่วงหน้าใน analysis/tuning_grid.yaml — script นี้แค่ "รันตามที่ประกาศ"
- แบ่ง train เป็น fold ตามเดือนของ reference date แบบ expanding window + embargo 3 เดือน
  (label 90 วันของเดือนที่ฝึกกินไปถึง 3 เดือนถัดไป ถ้าไม่เว้นจะเกิด label leakage ภายใน CV)
- preprocessing (median impute + scale) fit บน "ช่วงฝึกของ fold นั้น" เท่านั้น ไม่ใช่ train ทั้งก้อน
- **ไม่แตะ validation และ test เลย** — โหลดเฉพาะ split train
- บันทึกทุกการรันลง experiments/runs.csv แบบ append (ลบไม่ได้ ใช้เป็นตารางในรายงานบท 4)
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from opensynhr.evaluation.artifacts import load_evaluation_artifacts
from opensynhr.evaluation.config import load_evaluation_config
from opensynhr.evaluation.dataset import materialize_evaluation_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
_ap = argparse.ArgumentParser(description="กิจกรรมที่ 4: ปรับจูนด้วย time-aware CV ภายใน train")
_ap.add_argument("--grid", default=str(REPO_ROOT / "analysis" / "tuning_grid.yaml"), help="ไฟล์ grid ที่ประกาศไว้")
_ap.add_argument("--experiments-dir", default=str(REPO_ROOT / "experiments"), help="โฟลเดอร์เก็บ log การทดลอง")
_ap.add_argument("--dry-run", action="store_true", help="แสดงแผน fold + จำนวนชุดที่จะลอง แล้วหยุด (ไม่ฝึกโมเดล ไม่เขียนไฟล์)")
_args = _ap.parse_args()

GRID_PATH = Path(_args.grid)
DATASET_DIR = REPO_ROOT / "data" / "S01-mini"
CONFIG_PATH = REPO_ROOT / "configs" / "evaluation" / "manufacturing_attrition_v1.yaml"
EXP_DIR = Path(_args.experiments_dir)
EXP_DIR.mkdir(parents=True, exist_ok=True)
RUNS_CSV = EXP_DIR / "runs.csv"

grid_cfg = yaml.safe_load(GRID_PATH.read_text(encoding="utf-8"))
ROUND_ID = grid_cfg["round_id"]
SEED = int(grid_cfg["seed"])
CV = grid_cfg["cv"]

# =====================================================================
# 1) โหลดเฉพาะ split train (validation/test ไม่ถูกนำมาใช้ในไฟล์นี้)
# =====================================================================
print(f"[{ROUND_ID}] loading train split only ...")
config = load_evaluation_config(CONFIG_PATH)
artifacts = load_evaluation_artifacts(config=config, dataset_dir=DATASET_DIR, repo_root=REPO_ROOT)
bundle = materialize_evaluation_dataset(config=config, artifacts=artifacts)
train = bundle.train
features = list(bundle.feature_names)
X_all = np.asarray(train.features, dtype=np.float64)
y_all = np.asarray(train.targets, dtype=int)
months = pd.to_datetime(list(train.reference_dates)).to_period("M")
month_no = (months - months.min()).n + 1 if hasattr(months - months.min(), "n") else None
month_index = pd.Series(months).rank(method="dense").astype(int).to_numpy()   # 1..18 ตามลำดับเดือน
n_months = int(month_index.max())
print(f"   train rows={len(y_all)}  positives={int(y_all.sum())}  months={n_months}  features={len(features)}")

# =====================================================================
# 2) สร้าง fold: expanding window + embargo
#    fold i:  ฝึกเดือน 1..f  |  เว้น f+1..f+embargo  |  วัดผล f+embargo+1 .. f+embargo+scoring
# =====================================================================
emb, score_len, n_folds, min_fit = CV["embargo_months"], CV["scoring_months_per_fold"], CV["n_folds"], CV["min_fit_months"]
folds = []
for i in range(n_folds):
    score_end = n_months - (n_folds - 1 - i) * score_len     # fold สุดท้ายวัดผลถึงเดือนสุดท้ายของ train
    score_start = score_end - score_len + 1
    fit_end = score_start - emb - 1
    if fit_end < min_fit:
        print(f"   ข้าม fold {i+1}: ช่วงฝึกสั้นเกินไป ({fit_end} เดือน < {min_fit})")
        continue
    folds.append({"fold": len(folds) + 1, "fit_months": (1, fit_end),
                  "embargo_months": (fit_end + 1, score_start - 1), "score_months": (score_start, score_end)})
print("   fold plan:")
for f in folds:
    m_fit = (month_index >= f["fit_months"][0]) & (month_index <= f["fit_months"][1])
    m_sc = (month_index >= f["score_months"][0]) & (month_index <= f["score_months"][1])
    f["_fit_mask"], f["_score_mask"] = m_fit, m_sc
    print(f"     fold {f['fold']}: fit เดือน {f['fit_months'][0]}-{f['fit_months'][1]} "
          f"({m_fit.sum()} แถว/{int(y_all[m_fit].sum())} pos) | เว้น {f['embargo_months'][0]}-{f['embargo_months'][1]} | "
          f"วัด {f['score_months'][0]}-{f['score_months'][1]} ({m_sc.sum()} แถว/{int(y_all[m_sc].sum())} pos)")


# --- โหมด dry-run: นับจำนวนชุดที่จะลอง แล้วหยุด (ใช้ตรวจ grid ก่อนรันจริง) ---
if _args.dry_run:
    print(f"\n=== DRY RUN: grid {GRID_PATH.name} (round {ROUND_ID}) ===")
    total = 0
    for model_id, spec in grid_cfg["models"].items():
        if not spec.get("enabled", True):
            print(f"  {model_id:30s} ปิดใช้งาน")
            continue
        n = 1
        for k, vals in spec["params"].items():
            n *= len(vals)
        combo_desc = " × ".join(f"{k}({len(v)})" for k, v in spec["params"].items())
        print(f"  {model_id:30s} {n:4d} ชุด   = {combo_desc}")
        total += n
    print(f"  {'รวม':30s} {total:4d} ชุด × {len(folds)} fold = {total*len(folds)} การฝึก")
    print("\nยังไม่ได้ฝึกอะไรและไม่ได้เขียนไฟล์ — ถ้าพอใจแล้วรันใหม่โดยไม่ใส่ --dry-run")
    raise SystemExit(0)


def preprocess(fit_X: np.ndarray, apply_X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """median impute + standard scale โดยคำนวณสถิติจาก fit_X เท่านั้น (เหมือน contract แต่ทำระดับ fold)"""
    med = np.nanmedian(fit_X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    a, b = np.where(np.isnan(fit_X), med, fit_X), np.where(np.isnan(apply_X), med, apply_X)
    mean, std = a.mean(axis=0), a.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return (a - mean) / std, (b - mean) / std


def build(model_id: str, params: dict, pos_weight: float):
    """สร้าง estimator จากพารามิเตอร์ใน grid — แปลงคำว่า balanced ให้เหมาะกับแต่ละไลบรารี"""
    p = dict(params)
    if model_id == "decision_tree":
        return DecisionTreeClassifier(random_state=SEED, **p)
    if model_id == "random_forest":
        return RandomForestClassifier(random_state=SEED, n_jobs=1, **p)
    if model_id == "histogram_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=SEED, **p)
    if model_id == "xgboost":
        if p.get("scale_pos_weight") == "balanced":
            p["scale_pos_weight"] = pos_weight
        return XGBClassifier(random_state=SEED, n_jobs=1, tree_method="hist", eval_metric="aucpr", **p)
    raise ValueError(f"ไม่รู้จักแบบจำลอง: {model_id}")


# =====================================================================
# 3) วน grid ทุกชุด × ทุก fold
# =====================================================================
rows, started = [], datetime.now(timezone.utc).isoformat(timespec="seconds")
for model_id, spec in grid_cfg["models"].items():
    if not spec.get("enabled", True):
        print(f"\n[{model_id}] ปิดใช้งานใน grid — ข้าม")
        continue
    keys = list(spec["params"])
    combos = [dict(zip(keys, vals)) for vals in product(*(spec["params"][k] for k in keys))]
    print(f"\n[{model_id}] {len(combos)} ชุด × {len(folds)} fold = {len(combos)*len(folds)} การฝึก")
    for i, params in enumerate(combos, 1):
        t0 = time.perf_counter()
        fold_scores = []
        for f in folds:
            Xf, yf = X_all[f["_fit_mask"]], y_all[f["_fit_mask"]]
            Xs, ys = X_all[f["_score_mask"]], y_all[f["_score_mask"]]
            Xf_t, Xs_t = preprocess(Xf, Xs)
            pos_w = float((yf == 0).sum() / max((yf == 1).sum(), 1))
            est = build(model_id, params, pos_w)
            est.fit(Xf_t, yf)
            fold_scores.append(average_precision_score(ys, est.predict_proba(Xs_t)[:, 1]))
        rows.append({
            "round_id": ROUND_ID, "run_id": f"{ROUND_ID}-{model_id}-{i:03d}", "started_utc": started,
            "model": model_id, "params": json.dumps(params, sort_keys=True),
            **{f"fold{f['fold']}_ap": round(s, 6) for f, s in zip(folds, fold_scores)},
            "mean_ap": round(float(np.mean(fold_scores)), 6), "std_ap": round(float(np.std(fold_scores)), 6),
            "max_depth": params.get("max_depth", ""), "seconds": round(time.perf_counter() - t0, 2),
        })
        if i % 6 == 0 or i == len(combos):
            print(f"   {i}/{len(combos)} ... ดีสุดถึงตอนนี้ mean PR-AUC = "
                  f"{max(r['mean_ap'] for r in rows if r['model']==model_id):.4f}")

runs = pd.DataFrame(rows)

# =====================================================================
# 4) เลือก candidate 1 ตัวต่อแบบจำลองตามกฎที่ประกาศไว้ (mean_ap ↓, std_ap ↑, max_depth ↑, ลำดับใน grid)
# =====================================================================
print("\n=== candidate ที่เลือกได้ (ยังไม่แตะ validation) ===")
best = {}
for model_id, g in runs.groupby("model", sort=False):
    s = g.sort_values(["mean_ap", "std_ap", "max_depth", "run_id"], ascending=[False, True, True, True]).iloc[0]
    best[model_id] = {"run_id": s.run_id, "params": json.loads(s.params), "mean_cv_pr_auc": s.mean_ap,
                      "std_cv_pr_auc": s.std_ap, "fold_scores": [s[f"fold{f['fold']}_ap"] for f in folds],
                      "n_configs_tried": int(len(g))}
    print(f"  {model_id:30s} mean PR-AUC {s.mean_ap:.4f} (±{s.std_ap:.4f})  {s.params}")

# baseline เดิม (param ตาม contract) เพื่อเทียบว่าการจูนช่วยขึ้นเท่าไร — คิดจาก CV เดียวกัน
summary = {
    "round_id": ROUND_ID, "seed": SEED, "started_utc": started,
    "cv": {**CV, "folds": [{k: v for k, v in f.items() if not k.startswith("_")} for f in folds]},
    "train_rows": int(len(y_all)), "train_positives": int(y_all.sum()),
    "total_configs": int(len(runs)), "total_fits": int(len(runs) * len(folds)),
    "validation_touched": False, "test_touched": False,
    "selection_rule": grid_cfg["selection"], "best_candidates": best,
}
(EXP_DIR / f"best_candidates_{ROUND_ID}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

# append ลง runs.csv (ไม่ลบของเดิม — เก็บทุกรอบไว้เป็นหลักฐาน)
header = not RUNS_CSV.exists()
runs.to_csv(RUNS_CSV, mode="a", header=header, index=False, encoding="utf-8-sig")
def _show(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)

print(f"\nรวม {len(runs)} ชุด × {len(folds)} fold = {len(runs)*len(folds)} การฝึก")
print(f"บันทึกแล้ว -> {_show(RUNS_CSV)} (append) และ {_show(EXP_DIR / f'best_candidates_{ROUND_ID}.json')}")
print("validation และ test ไม่ถูกแตะในขั้นนี้")
