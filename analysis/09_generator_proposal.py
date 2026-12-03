"""ทาง B — ถ้า generator ให้ "โอกาสปิด episode" ขึ้นกับพฤติกรรม ตัวชี้วัดจะไปถึงไหน

ปัญหาที่พิสูจน์แล้ว (src/opensynhr/generator/population.py:218)
    closes_in_window = may_end and rng.random() < 0.35      # คงที่ ไม่ขึ้นกับฟีเจอร์ใดเลย
    episode_end      = _random_date(rng, earliest_end, latest_end)   # สุ่มสม่ำเสมอ
-> สำหรับแถวที่เข้าเกณฑ์ label = "episode ปิดภายใน 90 วัน" ซึ่งเป็นการสุ่มล้วน
-> ตัวชี้วัดฐาน prevalence (PR-AUC, F1, MCC, Precision) จึงขึ้นไม่ได้ไม่ว่าทำอะไร

ข้อเสนอ: ให้โอกาสปิด episode ขึ้นกับพฤติกรรม เช่น
    p_close_i = p0 * exp(beta * z_i)      โดย z = พฤติกรรมมาตรฐาน (OT, การขาดงาน)

สคริปต์นี้ "จำลอง" ผลของข้อเสนอโดยไม่แก้ซอร์สโค้ดของ benchmark
    - ใช้ฟีเจอร์และแถวชุดเดิมทุกประการ
    - เปลี่ยนเฉพาะกลไกสร้าง label แล้ววัดว่าตัวชี้วัดขึ้นไปถึงไหนที่ beta แต่ละระดับ
    - คุม prevalence ให้เท่าเดิม (~2.4%) เพื่อให้เทียบกันได้อย่างเป็นธรรม

รันจากรากของ repo:
    .\\.venv\\Scripts\\python.exe analysis\\09_generator_proposal.py

ไม่แก้ไฟล์ใดใน src/ และไม่แตะชุด test
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef, roc_auc_score)

from opensynhr.evaluation.artifacts import load_evaluation_artifacts
from opensynhr.evaluation.config import load_evaluation_config
from opensynhr.evaluation.dataset import materialize_evaluation_dataset

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "reports" / "remediation_2026-11-29"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20260729
GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)
BETAS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]        # ความแรงของสัญญาณที่เสนอ (0 = แบบปัจจุบัน)

print("ทาง B — จำลองว่าถ้าโอกาสปิด episode ขึ้นกับพฤติกรรม ตัวชี้วัดจะเป็นอย่างไร\n")

cfg = load_evaluation_config(REPO / "configs/evaluation/manufacturing_attrition_v1.yaml")
art = load_evaluation_artifacts(config=cfg, dataset_dir=REPO / "data/S01-mini", repo_root=REPO)
b = materialize_evaluation_dataset(config=cfg, artifacts=art)
feats = list(b.feature_names)
iOT, iAB = feats.index("overtime_hours_3m"), feats.index("absence_days_3m")

Xtr_r, ytr = np.asarray(b.train.features, float), np.asarray(b.train.targets, int)
Xva_r, yva = np.asarray(b.validation.features, float), np.asarray(b.validation.targets, int)
med = np.nanmedian(Xtr_r, axis=0); med = np.where(np.isnan(med), 0.0, med)
A = np.where(np.isnan(Xtr_r), med, Xtr_r)
mu, sd = A.mean(0), np.where(A.std(0) == 0, 1.0, A.std(0))
Xtr, Xva = (A - mu) / sd, (np.where(np.isnan(Xva_r), med, Xva_r) - mu) / sd
prev_real = float(yva.mean())
print(f"ชุดข้อมูลจริง: prevalence train {ytr.mean():.4f} / validation {prev_real:.4f}\n")


def simulate(beta: float, rng: np.random.Generator):
    """สร้าง label ใหม่โดยให้โอกาสเกิดเหตุการณ์ขึ้นกับพฤติกรรม (OT + การขาดงาน)"""
    out = []
    for X, y in ((Xtr, ytr), (Xva, yva)):
        z = 0.7 * X[:, iOT] + 0.3 * X[:, iAB]          # พฤติกรรมมาตรฐาน (ใช้ฟีเจอร์ที่ generator ตั้งใจให้มีผล)
        lin = beta * z
        p = np.exp(lin)
        p = p / p.mean() * y.mean()                     # คุม prevalence ให้เท่าของจริง
        p = np.clip(p, 1e-6, 0.999)
        out.append(rng.binomial(1, p))
    return out


def evaluate(ytr_s, yva_s):
    m = HistGradientBoostingClassifier(random_state=SEED, max_iter=100, max_depth=4,
                                       learning_rate=0.03, min_samples_leaf=50).fit(Xtr, ytr_s)
    p = m.predict_proba(Xva)[:, 1]
    f1s = [f1_score(yva_s, (p >= t).astype(int), zero_division=0) for t in GRID]
    bas = [balanced_accuracy_score(yva_s, (p >= t).astype(int)) for t in GRID]
    mcs = [matthews_corrcoef(yva_s, (p >= t).astype(int)) for t in GRID]
    return {"pr_auc": average_precision_score(yva_s, p), "roc_auc": roc_auc_score(yva_s, p),
            "f1": max(f1s), "mcc": max(mcs), "balanced_accuracy": max(bas),
            "prevalence": float(yva_s.mean())}


rows = []
for beta in BETAS:
    reps = []
    for r in range(3):                                   # ทำซ้ำ 3 ครั้งลดความผันผวนจากการสุ่ม
        rng = np.random.default_rng(SEED + r)
        ytr_s, yva_s = simulate(beta, rng)
        reps.append(evaluate(ytr_s, yva_s))
    avg = {k: float(np.mean([x[k] for x in reps])) for k in reps[0]}
    avg["beta"] = beta
    avg["คำอธิบาย"] = "เท่ากับ generator ปัจจุบัน (ไม่มีสัญญาณ)" if beta == 0 else f"สัญญาณระดับ beta={beta}"
    rows.append(avg)
    print(f"   beta={beta:<4} PR-AUC={avg['pr_auc']:.4f}  ROC-AUC={avg['roc_auc']:.4f}  "
          f"F1={avg['f1']:.4f}  MCC={avg['mcc']:.4f}  BalAcc={avg['balanced_accuracy']:.4f}")

sim = pd.DataFrame(rows)[["beta", "pr_auc", "roc_auc", "f1", "mcc", "balanced_accuracy", "prevalence", "คำอธิบาย"]]
sim.round(4).to_csv(OUT / "B_generator_simulation.csv", index=False, encoding="utf-8-sig")

# หา beta ที่ทำให้ตัวชี้วัดถึงเกณฑ์ 0.5
print("\nระดับสัญญาณที่ต้องมี เพื่อให้ตัวชี้วัดแต่ละตัวถึง 0.5")
need = {}
for k in ("pr_auc", "f1", "mcc", "roc_auc", "balanced_accuracy"):
    hit = sim[sim[k] >= 0.5]
    need[k] = float(hit.beta.min()) if len(hit) else None
    txt = f"beta >= {need[k]}" if need[k] is not None else f"เกิน beta={max(BETAS)} (ยังไม่ถึง)"
    print(f"   {k:<20} {txt}")

summary = {
    "track": "B", "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": SEED,
    "problem": "population.py:218 ใช้ rng.random() < 0.35 คงที่ -> label เป็นการสุ่มที่ไม่ขึ้นกับฟีเจอร์",
    "proposal": "ให้ p_close ขึ้นกับพฤติกรรม: p_close_i = p0 * exp(beta * z_i), z = 0.7*OT_3m + 0.3*absence_3m (มาตรฐาน)",
    "method": "จำลอง label ใหม่บนฟีเจอร์และแถวชุดเดิม คุม prevalence เท่าเดิม ทำซ้ำ 3 ครั้ง",
    "source_untouched": True, "test_touched": False,
    "results": sim.round(5).to_dict(orient="records"),
    "beta_needed_for_0.5": need,
}
(OUT / "B_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nบันทึก -> reports/remediation_2026-11-29/B_*")
print("ไม่ได้แก้ไฟล์ใดใน src/ ของ benchmark")
