"""เฟส 1: Feasibility Audit ของ dataset S01-mini-seed20260728

รันจากรากของ repo:
    .\\.venv\\Scripts\\python.exe analysis\\01_feasibility_audit.py

หลักการ:
- โหลดข้อมูลผ่าน API ของ benchmark เอง (load_evaluation_artifacts + materialize_evaluation_dataset)
  เพื่อให้ "แถวที่ audit" = "แถวที่โมเดลจะเห็นจริง" ตาม contract ทุกประการ (รวมการ verify manifest)
- การวิเคราะห์ที่ต้องดู label ควบคู่กับ feature ทำบน **train เท่านั้น** (กฎข้อ 5: test เปิดครั้งเดียวตอนจบ)
- สถิติระดับ split ที่ไม่ดู label (missing, distribution) ทำได้ทั้ง 3 split — เป็น temporal diagnostics ตาม contract
- ผลลัพธ์ทุกอย่างบันทึกลง reports/progress_2026-09-19/ เพื่อหยิบไปใส่รายงาน
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # วาดกราฟลงไฟล์โดยไม่เปิดหน้าต่าง
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from opensynhr.evaluation.artifacts import load_evaluation_artifacts
from opensynhr.evaluation.config import load_evaluation_config
from opensynhr.evaluation.dataset import materialize_evaluation_dataset

# ---------- ค่าคงที่ ----------
REPO_ROOT = Path(__file__).resolve().parents[1]           # โฟลเดอร์รากของ repo
DATASET_DIR = REPO_ROOT / "data" / "S01-mini"
CONFIG_PATH = REPO_ROOT / "configs" / "evaluation" / "manufacturing_attrition_v1.yaml"
OUT_DIR = REPO_ROOT / "reports" / "progress_2026-09-19"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# สี (palette ที่ผ่านการตรวจ colorblind-safe แล้ว) — ใช้ชุดเดียวกันทั้งรายงาน
COLOR = {"train": "#2a78d6", "validation": "#eb6834", "test": "#1baf7a",
         "label0": "#2a78d6", "label1": "#eb6834",
         "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#e1e0d9"}
SPLITS = ("train", "validation", "test")

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": COLOR["muted"], "axes.labelcolor": COLOR["ink2"],
    "xtick.color": COLOR["ink2"], "ytick.color": COLOR["ink2"], "axes.grid": True,
    "grid.color": COLOR["grid"], "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def save_fig(fig: plt.Figure, name: str) -> None:
    path = FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  [fig] {path.relative_to(REPO_ROOT)}")


# =====================================================================
# ขั้น A: โหลดข้อมูลผ่าน benchmark API (verify manifest + กรอง eligibility ให้อัตโนมัติ)
# =====================================================================
print("A) loading via benchmark evaluation API ...")
config = load_evaluation_config(CONFIG_PATH)
artifacts = load_evaluation_artifacts(config=config, dataset_dir=DATASET_DIR, repo_root=REPO_ROOT)
bundle = materialize_evaluation_dataset(config=config, artifacts=artifacts)
features = list(bundle.feature_names)
print(f"   features ({len(features)}): {features}")

# แปลงแต่ละ split เป็น DataFrame (ตารางใน memory) เพื่อวิเคราะห์ง่าย
frames: dict[str, pd.DataFrame] = {}
for split in SPLITS:
    ds = bundle.get_split(split)
    df = pd.DataFrame(ds.features, columns=features)
    df["label"] = ds.targets.astype(int)
    df["reference_date"] = pd.to_datetime(list(ds.reference_dates))
    df["reference_month"] = df["reference_date"].dt.strftime("%Y-%m")
    frames[split] = df

# =====================================================================
# ขั้น B: สรุปแถว / positives / positive rate / EPV ต่อ split
# =====================================================================
print("B) split summary ...")
summary_rows = []
for split in SPLITS:
    df = frames[split]
    n, pos = len(df), int(df["label"].sum())
    summary_rows.append({
        "split": split, "rows": n, "positives": pos, "negatives": n - pos,
        "positive_rate_pct": round(pos / n * 100, 2),
        "months": df["reference_month"].nunique(),
        "first_month": df["reference_month"].min(), "last_month": df["reference_month"].max(),
        "unique_episodes": len(set(bundle.get_split(split).episode_ids)),   # นับพนักงาน (episode) ไม่ซ้ำ
    })
split_summary = pd.DataFrame(summary_rows)
epv = split_summary.loc[split_summary.split == "train", "positives"].item() / len(features)
split_summary.to_csv(OUT_DIR / "table_split_summary.csv", index=False)
print(split_summary.to_string(index=False))
print(f"   EPV (train positives / n_features) = {epv:.1f}")

# =====================================================================
# ขั้น C: Missing rate ของ 11 features แยก split
# =====================================================================
print("C) missing rates ...")
missing = pd.DataFrame({s: frames[s][features].isna().mean() * 100 for s in SPLITS}).round(2)
missing.index.name = "feature"
missing.to_csv(OUT_DIR / "table_missing_rate_pct.csv")
print(missing.to_string())

fig, ax = plt.subplots(figsize=(7, 3.6))
x = np.arange(len(features)); w = 0.27
for i, s in enumerate(SPLITS):
    ax.bar(x + (i - 1) * w, missing[s], width=w, color=COLOR[s], label=s, linewidth=0)
ax.set_xticks(x); ax.set_xticklabels(features, rotation=40, ha="right")
ax.set_ylabel("missing (%)"); ax.set_title("Missing rate per feature by split", color=COLOR["ink"], loc="left")
ax.legend(frameon=False)
save_fig(fig, "fig_missing_rate.png")

# =====================================================================
# ขั้น D: Distribution ของ feature แยก split (ดู drift เชิงประจักษ์ — ไม่ดู label)
# =====================================================================
print("D) feature distribution by split ...")
desc_rows = []
for s in SPLITS:
    d = frames[s][features].describe(percentiles=[0.5, 0.95]).T   # mean/std/min/50%/95%/max
    d["split"] = s
    desc_rows.append(d.reset_index().rename(columns={"index": "feature"}))
desc = pd.concat(desc_rows)[["feature", "split", "count", "mean", "std", "min", "50%", "95%", "max"]].round(3)
desc.to_csv(OUT_DIR / "table_feature_distribution_by_split.csv", index=False)

fig, axes = plt.subplots(3, 4, figsize=(12, 8)); axes = axes.ravel()
for ax, f in zip(axes, features):
    for s in SPLITS:
        v = frames[s][f].dropna()
        ax.hist(v, bins=30, histtype="step", linewidth=1.5, color=COLOR[s], density=True, label=s)
    ax.set_title(f, fontsize=9, color=COLOR["ink"]); ax.set_yticks([])
axes[-1].axis("off")
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("Feature distributions by split (density, unconditional on label)", x=0.01, ha="left", color=COLOR["ink"])
save_fig(fig, "fig_feature_dist_by_split.png")

# =====================================================================
# ขั้น E: Feature vs label บน TRAIN เท่านั้น + leakage screen (univariate AUC)
#   แนวคิด: ถ้า feature ตัวเดียวแยก label ได้เกือบสมบูรณ์ (AUC > 0.9) = น่าสงสัยว่า "รู้อนาคต"
#   ค่าที่คาดหวังสำหรับ S01 (signal 0.55): AUC รายตัว ~0.5-0.7 เท่านั้น
# =====================================================================
print("E) train-only label analysis + leakage screen ...")
tr = frames["train"]
rows = []
for f in features:
    v = tr[f]
    med_fill = v.median()                                       # เติม NaN ด้วย median (วิธีเดียวกับ contract)
    auc = roc_auc_score(tr["label"], v.fillna(med_fill))
    rows.append({
        "feature": f,
        "mean_label0": v[tr.label == 0].mean(), "mean_label1": v[tr.label == 1].mean(),
        "median_label0": v[tr.label == 0].median(), "median_label1": v[tr.label == 1].median(),
        "univariate_auc": auc, "direction": "higher→more attrition" if auc >= 0.5 else "higher→less attrition",
        "auc_strength": max(auc, 1 - auc),
        "leakage_flag": bool(max(auc, 1 - auc) > 0.90),
    })
label_tbl = pd.DataFrame(rows).round(4).sort_values("auc_strength", ascending=False)
label_tbl.to_csv(OUT_DIR / "table_train_feature_vs_label.csv", index=False)
print(label_tbl[["feature", "mean_label0", "mean_label1", "univariate_auc", "auc_strength", "leakage_flag"]].to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 3.8))
t = label_tbl.sort_values("auc_strength")
ax.barh(t["feature"], t["auc_strength"] - 0.5, left=0.5, color=COLOR["train"], height=0.6, linewidth=0)
ax.axvline(0.5, color=COLOR["muted"], linewidth=1); ax.axvline(0.9, color=COLOR["label1"], linewidth=1, linestyle="--")
ax.text(0.905, 0.2, "leakage\nthreshold", color=COLOR["label1"], fontsize=8, va="bottom")
ax.set_xlim(0.45, 1.0); ax.set_xlabel("univariate AUC strength (train only)")
ax.set_title("Single-feature discrimination on train (leakage screen)", color=COLOR["ink"], loc="left")
save_fig(fig, "fig_univariate_auc_train.png")

# boxplot feature by label (train) — ดูว่าสัญญาณ "อ่อนแต่มีทิศทาง" จริงไหม
fig, axes = plt.subplots(3, 4, figsize=(12, 8)); axes = axes.ravel()
for ax, f in zip(axes, features):
    data = [tr.loc[tr.label == 0, f].dropna(), tr.loc[tr.label == 1, f].dropna()]
    bp = ax.boxplot(data, tick_labels=["label 0", "label 1"], widths=0.5, showfliers=False, patch_artist=True)
    for patch, c in zip(bp["boxes"], [COLOR["label0"], COLOR["label1"]]):
        patch.set_facecolor(c); patch.set_alpha(0.35); patch.set_edgecolor(c)
    for med in bp["medians"]: med.set_color(COLOR["ink"])
    ax.set_title(f, fontsize=9, color=COLOR["ink"])
axes[-1].axis("off")
fig.suptitle("Train only: feature by label (boxes = IQR, outliers hidden)", x=0.01, ha="left", color=COLOR["ink"])
save_fig(fig, "fig_train_feature_by_label.png")

# =====================================================================
# ขั้น F: Positive rate รายเดือน (temporal diagnostics ตาม contract — report_prevalence)
# =====================================================================
print("F) monthly prevalence ...")
monthly = pd.concat([frames[s].assign(split=s) for s in SPLITS])
monthly = monthly.groupby(["reference_month", "split"]).agg(rows=("label", "size"), positives=("label", "sum")).reset_index()
monthly["positive_rate_pct"] = (monthly.positives / monthly.rows * 100).round(2)
monthly.to_csv(OUT_DIR / "table_monthly_prevalence.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 3.4))
for s in SPLITS:
    m = monthly[monthly.split == s]
    ax.plot(m["reference_month"], m["positive_rate_pct"], marker="o", markersize=4, linewidth=2, color=COLOR[s], label=s)
ax.set_ylabel("positive rate (%)"); ax.set_ylim(0, None)
ax.set_xticks(range(0, len(monthly["reference_month"].unique()), 3))
ax.set_xticklabels(sorted(monthly["reference_month"].unique())[::3], rotation=40, ha="right")
ax.set_title("Monthly positive rate of voluntary_attrition_90d (gaps = embargo months)", color=COLOR["ink"], loc="left")
ax.legend(frameon=False)
save_fig(fig, "fig_monthly_positive_rate.png")

# =====================================================================
# สรุป Go/No-Go ลง JSON
# =====================================================================
pos = dict(zip(split_summary.split, split_summary.positives))
go_checks = {
    "train_positives_ge_100": pos["train"] >= 100,
    "validation_positives_ge_30": pos["validation"] >= 30,
    "test_positives_ge_30": pos["test"] >= 30,
    "epv_ge_10": epv >= 10,
    "no_univariate_leakage_flag": not bool(label_tbl["leakage_flag"].any()),
    "rows_match_proposal": dict(zip(split_summary.split, split_summary.rows)) == {"train": 8855, "validation": 6571, "test": 10708},
}
audit = {
    "dataset_instance_id": "S01-mini-seed20260728",
    "features": features,
    "split_summary": split_summary.to_dict(orient="records"),
    "epv": round(epv, 2),
    "missing_rate_pct": missing.to_dict(),
    "go_no_go_checks": go_checks,
    "decision": "GO" if all(go_checks.values()) else "REVIEW",
    "max_univariate_auc_strength_train": float(label_tbl["auc_strength"].max()),
}
(OUT_DIR / "audit_summary.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
print("\nGo/No-Go checks:", json.dumps(go_checks, indent=1))
print("DECISION:", audit["decision"])
print(f"\noutputs -> {OUT_DIR.relative_to(REPO_ROOT)}")
