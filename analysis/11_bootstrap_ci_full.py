"""ช่วงความเชื่อมั่น (cluster bootstrap) ของตัวชี้วัด "ทุกตัว" ในตารางที่ 3 บนชุด Validation

ทำไมต้องมีสคริปต์นี้
    โครงร่างข้อ 7.1.3 เกณฑ์ที่ 2 เขียนว่า "ความกว้าง CI 95% ของตัวชี้วัดหลัก (PR-AUC หรือ Recall)
    ต้องไม่เกิน 0.25" แต่รอบก่อนเราคำนวณให้เฉพาะ PR-AUC กับ ROC-AUC
    ที่ค่า PR-AUC ~0.03 เกณฑ์ 0.25 ผ่านโดยอัตโนมัติ (ค่าใกล้ 0 ช่วงกว้างไม่ได้) จึงไม่ให้ข้อมูลอะไร
    Recall อยู่ที่ ~0.48 คือกลางช่วง 0-1 พอดี เกณฑ์ 0.25 กับตัวนี้จึง "มีฟัน" จริง

สิ่งที่ทำ
    - cluster bootstrap ตาม employment_episode (7.5.2) 1,000 รอบ บน validation
    - คำนวณ CI ของตัวชี้วัดครบทุกลำดับในตารางที่ 3
    - ตรึง threshold ไว้ที่ค่าที่เลือกจาก validation เต็มชุด ไม่เลือกใหม่ในแต่ละรอบ bootstrap
      (threshold คือกฎตัดสินใจที่จะนำไปใช้จริง ถ้าเลือกใหม่ทุกรอบจะได้ CI ที่ดีเกินจริง)
    - ทดสอบว่าช่วงของแต่ละแบบจำลองทับซ้อนกันหรือไม่ = เลือก champion ได้อย่างมีนัยสำคัญหรือยัง

ใช้ไฟล์ทำนายที่บันทึกไว้แล้วจาก 08_metrics_full.py (ปรับเทียบค่าความน่าจะเป็นแล้ว) ไม่ fit อะไรใหม่
ไม่แตะชุด test

รันจากรากของ repo:  .\\.venv\\Scripts\\python.exe analysis\\11_bootstrap_ci_full.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "reports" / "remediation_2026-11-29" / "A_predictions_validation.parquet"
OUT = REPO / "reports" / "remediation_2026-11-29"
SEED = 20260729
N_BOOT = 1000
CI_LIMIT = 0.25                                  # เกณฑ์ Go ข้อ 2 ของโครงร่าง 7.1.3
TOPK = (0.05, 0.10, 0.20)                        # ระดับติดตามที่ประกาศล่วงหน้า (7.1.4)
GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)
MODELS = ["decision_tree", "random_forest", "histogram_gradient_boosting", "xgboost"]
SCORE = "p_cal"                                  # ใช้ค่าที่ปรับเทียบแล้วตาม 7.5.1

print("ช่วงความเชื่อมั่นของตัวชี้วัดครบตารางที่ 3 บนชุด Validation\n")
pred = pd.read_parquet(SRC)
print(f"อ่าน {SRC.relative_to(REPO)}  {len(pred):,} แถว  {pred.model.nunique()} แบบจำลอง")


# ---------------------------------------------------------------- ตัวชี้วัดจากตารางสับสน
def counts(y: np.ndarray, yhat: np.ndarray):
    tp = int(((yhat == 1) & (y == 1)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum())
    return tp, fp, fn, tn


def threshold_metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    tp, fp, fn, tn = counts(y, yhat)
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    return {"recall": recall, "precision": precision, "f1": f1, "mcc": mcc,
            "balanced_accuracy": (recall + spec) / 2, "alert_rate": float(yhat.mean())}


def topk_metrics(y, p, m, k):
    """Precision/Recall ที่ Top-K% ต่อเดือน แล้วเฉลี่ยแบบ macro ข้ามเดือน (7.5.2)"""
    precs, recs = [], []
    for mm in np.unique(m):
        sel = m == mm
        ym, pm = y[sel], p[sel]
        pos = int(ym.sum())
        if pos == 0:
            continue
        n_k = max(1, int(np.ceil(len(ym) * k)))
        top = np.argsort(-pm, kind="stable")[:n_k]
        hits = int(ym[top].sum())
        precs.append(hits / n_k)
        recs.append(hits / pos)
    return (float(np.mean(precs)) if precs else 0.0), (float(np.mean(recs)) if recs else 0.0)


def all_metrics(y, p, m, thr):
    out = {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
           "brier": float(np.mean((p - y) ** 2))}
    out.update(threshold_metrics(y, p, thr))
    for k in TOPK:
        pk, rk = topk_metrics(y, p, m, k)
        out[f"precision_top{int(k * 100)}"] = pk
        out[f"recall_top{int(k * 100)}"] = rk
    return out


KEYS = ["pr_auc", "roc_auc", "recall", "precision", "f1", "mcc", "balanced_accuracy", "brier",
        *[f"{a}_top{int(k * 100)}" for k in TOPK for a in ("precision", "recall")]]

# ---------------------------------------------------------------- bootstrap ทีละแบบจำลอง
rng = np.random.default_rng(SEED)
point, band, thresholds = {}, {}, {}
for mid in MODELS:
    d = pred[pred.model == mid].reset_index(drop=True)
    y = d["y"].to_numpy(np.int64)
    p = d[SCORE].to_numpy(float)
    m = d["month"].to_numpy()
    idx_by_ep = [g.to_numpy() for _, g in d.groupby("episode", sort=False).groups.items()]
    n_ep = len(idx_by_ep)

    # threshold เลือกครั้งเดียวจาก validation เต็มชุด (maximize F1) แล้วตรึงไว้
    f1s = [threshold_metrics(y, p, t)["f1"] for t in GRID]
    thr = float(GRID[int(np.argmax(f1s))])
    thresholds[mid] = thr
    point[mid] = all_metrics(y, p, m, thr)

    reps = {k: [] for k in KEYS}
    for _ in range(N_BOOT):
        pick = rng.integers(0, n_ep, n_ep)
        idx = np.concatenate([idx_by_ep[i] for i in pick])
        yb, pb, mb = y[idx], p[idx], m[idx]
        if yb.sum() == 0:
            continue
        r = all_metrics(yb, pb, mb, thr)
        for k in KEYS:
            reps[k].append(r[k])
    band[mid] = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in reps.items()}
    print(f"   {mid:<30} threshold={thr:.2f}  episodes={n_ep:,}  รอบที่ใช้ได้ {len(reps['pr_auc']):,}")

# ---------------------------------------------------------------- ตารางผล
rows = []
for mid in MODELS:
    for k in KEYS:
        lo, hi = band[mid][k]
        rows.append({"model": mid, "metric": k, "value": point[mid][k],
                     "ci_low": lo, "ci_high": hi, "ci_width": hi - lo,
                     "width_ok(<=0.25)": bool(hi - lo <= CI_LIMIT),
                     "threshold": thresholds[mid] if k in ("recall", "precision", "f1", "mcc",
                                                           "balanced_accuracy") else ""})
tab = pd.DataFrame(rows).round(4)
tab.to_csv(OUT / "C_bootstrap_ci_all_metrics.csv", index=False, encoding="utf-8-sig")

prev = float(pred[pred.model == MODELS[0]]["y"].mean())
print(f"\nprevalence ของชุด validation = {prev:.4f}")
print("\nเกณฑ์ 7.1.3 ข้อ 2 — ความกว้าง CI ของตัวชี้วัดหลัก (PR-AUC หรือ Recall)")
print(f"{'แบบจำลอง':<32}{'PR-AUC (กว้าง)':>22}{'Recall (กว้าง)':>24}")
for mid in MODELS:
    a, b = band[mid]["pr_auc"], band[mid]["recall"]
    print(f"   {mid:<29}{point[mid]['pr_auc']:.4f} [{a[0]:.4f},{a[1]:.4f}] {a[1] - a[0]:.3f}"
          f"   {point[mid]['recall']:.3f} [{b[0]:.3f},{b[1]:.3f}] {b[1] - b[0]:.3f}")

# ---------------------------------------------------------------- ช่วงทับซ้อนกันหรือไม่
print("\nการเลือก champion มีนัยสำคัญหรือยัง (ดูว่าช่วงทับซ้อนกันไหม)")
overlap = []
for i, a in enumerate(MODELS):
    for b in MODELS[i + 1:]:
        for k in ("pr_auc", "roc_auc", "recall"):
            la, ha = band[a][k]
            lb, hb = band[b][k]
            ov = not (ha < lb or hb < la)
            overlap.append({"metric": k, "model_a": a, "model_b": b,
                            "a": round(point[a][k], 4), "b": round(point[b][k], 4),
                            "ci_overlap": ov,
                            "สรุป": "แยกความต่างไม่ได้" if ov else "ต่างกันอย่างมีนัยสำคัญ"})
ov = pd.DataFrame(overlap)
ov.to_csv(OUT / "C_ci_overlap_pairs.csv", index=False, encoding="utf-8-sig")
for k in ("pr_auc", "roc_auc", "recall"):
    sub = ov[ov.metric == k]
    n_sep = int((~sub.ci_overlap).sum())
    print(f"   {k:<10} คู่ที่ต่างกันอย่างมีนัยสำคัญ {n_sep}/{len(sub)} คู่")
    for _, r in sub[~sub.ci_overlap].iterrows():
        print(f"      {r.model_a} ({r.a}) vs {r.model_b} ({r.b})")

# ---------------------------------------------------------------- ขอบล่างเทียบเส้นเดาสุ่ม
print("\nขอบล่างของช่วง เทียบกับระดับเดาสุ่ม")
base = []
for mid in MODELS:
    lo_pr = band[mid]["pr_auc"][0]
    lo_roc = band[mid]["roc_auc"][0]
    lo_rc = band[mid]["recall"][0]
    ar = point[mid]["alert_rate"]
    base.append({"model": mid, "threshold": thresholds[mid],
                 "pr_auc_ci_low": round(lo_pr, 4), "prevalence": round(prev, 4),
                 "pr_auc_เหนือเดาสุ่ม": bool(lo_pr > prev),
                 "roc_auc_ci_low": round(lo_roc, 4), "roc_auc_เหนือ_0.5": bool(lo_roc > 0.5),
                 "recall_ci_low": round(lo_rc, 4), "alert_rate": round(ar, 4),
                 "recall_เหนือเดาสุ่ม": bool(lo_rc > ar)})
    print(f"   {mid:<30} PR-AUC>prev {str(lo_pr > prev):<6} ROC-AUC>0.5 {str(lo_roc > 0.5):<6} "
          f"Recall>อัตราแจ้งเตือน {str(lo_rc > ar):<6} (แจ้งเตือน {ar * 100:.1f}% ของแถว)")
bas = pd.DataFrame(base)
bas.to_csv(OUT / "C_ci_vs_chance.csv", index=False, encoding="utf-8-sig")

summary = {
    "track": "C", "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "seed": SEED, "n_boot": N_BOOT, "cluster": "employment_episode", "split": "validation",
    "score_column": SCORE, "test_touched": False,
    "threshold_policy": "เลือกครั้งเดียวจาก validation เต็มชุด (max F1) แล้วตรึงตลอด bootstrap",
    "prevalence": prev, "thresholds": thresholds,
    "point_estimates": {m: {k: round(v, 5) for k, v in point[m].items()} for m in MODELS},
    "ci_95": {m: {k: [round(band[m][k][0], 5), round(band[m][k][1], 5)] for k in KEYS} for m in MODELS},
    "criterion_7_1_3_item_2": {
        m: {"pr_auc_width": round(band[m]["pr_auc"][1] - band[m]["pr_auc"][0], 4),
            "recall_width": round(band[m]["recall"][1] - band[m]["recall"][0], 4),
            "limit": CI_LIMIT,
            "pass_on_pr_auc": bool(band[m]["pr_auc"][1] - band[m]["pr_auc"][0] <= CI_LIMIT),
            "pass_on_recall": bool(band[m]["recall"][1] - band[m]["recall"][0] <= CI_LIMIT)}
        for m in MODELS},
    "ci_overlap_pairs": overlap,
    "chance_comparison": base,
    "note": ("เกณฑ์ความกว้าง 0.25 กับ PR-AUC ผ่านโดยอัตโนมัติเพราะค่าอยู่ใกล้ 0 "
             "การทดสอบกับ Recall ซึ่งอยู่กลางช่วง 0-1 จึงเป็นการตรวจสอบที่มีความหมายกว่า"),
}
(OUT / "C_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nบันทึก -> reports/remediation_2026-11-29/C_bootstrap_ci_all_metrics.csv, "
      f"C_ci_overlap_pairs.csv, C_ci_vs_chance.csv, C_summary.json")
print("ไม่ได้แตะชุด test และไม่ได้ fit แบบจำลองใหม่")
