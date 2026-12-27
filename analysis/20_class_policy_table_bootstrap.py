"""สัปดาห์ที่ 2 (ต่อ) — ตาราง 12 แถว งบตรวจ 10% และ paired bootstrap ตาม employment episode

สิ่งที่ส่งตามเอกสารอาจารย์ 4 ธ.ค. 2569 หน้า 4 สัปดาห์ที่ 2
  "ตาราง 12 แถว พร้อม AP ผลในงบ 10% และผลต่าง AP เทียบกับวิธีสัดส่วนเดิมภายในโมเดลเดียวกัน
   ใช้ paired bootstrap ตาม employment episode โดยสุ่ม episode ชุดเดียวกันให้สองวิธี
   และรายงานช่วงความเชื่อมั่น 95% เก็บผลเฉพาะ validation"

สคริปต์นี้ไม่ฝึกแบบจำลอง อ่านไฟล์คะแนนที่สคริปต์ 19 บันทึกไว้
(reports/class_policy_2026-12-27/01_predictions_validation.parquet) แล้วคำนวณตาราง

กติกางบ 10% เหมือนสคริปต์ 17 (หน้า 3 ของเอกสารอาจารย์)
  K = floor(0.10 x 6,571) = 657, คะแนน probability_platt
  คะแนนเท่ากันเรียงด้วย SHA-256 ของ "seed:รหัสแถว" ไม่ขึ้นกับ target
  สองวิธีเดิมต้องได้จำนวนที่พบตรงกับสคริปต์ 17 (ตรวจด้วย assert)

paired bootstrap
  สุ่ม employment episode ของ validation แบบใส่คืน 2,000 รอบ seed 20260729
  ใช้ชุด episode เดียวกันในทุกรอบกับทั้ง 12 เงื่อนไข (จับคู่ทั้งภายในและข้ามโมเดล)
  ในแต่ละรอบคำนวณ AP และ Precision ในงบ 10% ของรอบนั้น (K = floor(0.10 x จำนวนแถวในรอบ))
  แล้วเก็บผลต่างของวิธีถ่วงน้ำหนักและ SMOTE เทียบกับสัดส่วนเดิมภายในโมเดลเดียวกัน
  ช่วงความเชื่อมั่น 95% แบบ percentile (2.5, 97.5)

รันจากรากของ repo:  .\\.venv\\Scripts\\python.exe analysis\\20_class_policy_table_bootstrap.py
ไม่แตะชุด test
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import provenance  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "S01-mini"
SRC = REPO / "reports" / "class_policy_2026-12-27"
PRED_FILE = SRC / "01_predictions_validation.parquet"
WEEK1 = REPO / "reports" / "top10_baseline_2026-12-27" / "01_top657_by_model.csv"
R11 = REPO / "reports" / "paired_bootstrap_2026-12-03" / "01_paired_bootstrap_ap.csv"
OUT = SRC

SEED = 20260729
N_BOOT = 2000
BUDGET = 0.10
SCORE = "probability_platt"
TARGETS = {"interim": 32, "stretch": 40}            # หน้า 3 ของเอกสาร 4 ธ.ค.
MODELS = {"decision_tree": "Decision Tree", "random_forest": "Random Forest",
          "histogram_gradient_boosting": "HistGradientBoosting", "xgboost": "XGBoost"}
EXPS = {"no_smote": "สัดส่วนเดิม", "class_weight": "ถ่วงน้ำหนักคลาส", "smote": "SMOTE"}


def tie_key(row_id: int) -> int:
    """เหมือนสคริปต์ 17: SHA-256 ของ "seed:รหัสแถว" ไม่ขึ้นกับ target"""
    return int(hashlib.sha256(f"{SEED}:{row_id}".encode()).hexdigest()[:16], 16)


pred = pd.read_parquet(PRED_FILE)
assert set(pred.split) == {"validation"}, "ไฟล์คะแนนต้องมีเฉพาะชุด validation"

# จัดแถวทุกเงื่อนไขให้เรียงตรงกัน
ref = (pred[(pred.model_id == "xgboost") & (pred.experiment == "no_smote")]
       .sort_values("source_row_id").reset_index(drop=True))
rows = ref.source_row_id.to_numpy()
y = ref.target.to_numpy(int)
ep = ref.episode_id.to_numpy()
n, n_pos = len(y), int(y.sum())
assert (n, n_pos) == (6571, 159)
K = int(n * BUDGET)
keys = [tie_key(int(r)) for r in rows]
tie_rank = np.empty(n, dtype=np.int64)              # อันดับของ tie key (น้อย = มาก่อน)
tie_rank[np.array(sorted(range(n), key=keys.__getitem__))] = np.arange(n)

S = {}
for (mid, exp), g in pred.groupby(["model_id", "experiment"]):
    g = g.sort_values("source_row_id").reset_index(drop=True)
    assert np.array_equal(g.source_row_id.to_numpy(), rows)
    assert np.array_equal(g.target.to_numpy(int), y)
    S[(mid, exp)] = g[SCORE].to_numpy(float)
assert len(S) == 12


def top_idx(score, idx, k):
    """ดัชนีของ k แถวแรก เรียงคะแนนจากมากไปน้อย แล้วเรียง tie key จากน้อยไปมาก"""
    o = np.lexsort((tie_rank[idx], -score[idx]))
    return idx[o[:k]]


# ---------------------------------------------------------------------
# 1) ตาราง 12 แถวบนชุด validation เต็ม
# ---------------------------------------------------------------------
all_idx = np.arange(n)
expected = K * n_pos / n
table, selected, ties = [], [], []
for mid, mname in MODELS.items():
    for exp, eth in EXPS.items():
        s = S[(mid, exp)]
        top = top_idx(s, all_idx, K)
        h = int(y[top].sum())
        cut = s[top[-1]]
        table.append({
            "model": mname, "class_policy": eth, "experiment": exp, "score_type": SCORE,
            "AP": average_precision_score(y, s),
            "K": K, "H_found": h, "precision_at_K": h / K, "recall_at_K": h / n_pos,
            "expected_random": expected, "times_random": h / expected,
            "gap_to_32": TARGETS["interim"] - h, "gap_to_40": TARGETS["stretch"] - h,
            "distinct_episodes_in_H": int(len(set(ep[top][y[top] == 1]))),
        })
        ties.append({"model": mname, "class_policy": eth, "cutoff_score": cut,
                     "rows_tied_at_cutoff": int((s == cut).sum()),
                     "tied_rows_taken_inside_K": int((s[top] == cut).sum()),
                     "tie_break_used": bool((s == cut).sum() > (s[top] == cut).sum())})
        sel = pd.DataFrame({"model": mname, "class_policy": eth, "rank": np.arange(1, K + 1),
                            "source_row_id": rows[top], "episode_id": ep[top],
                            "score": s[top], "target": y[top]})
        selected.append(sel)
tab = pd.DataFrame(table)
base_ap = tab[tab.experiment == "no_smote"].set_index("model")["AP"]
base_h = tab[tab.experiment == "no_smote"].set_index("model")["H_found"]
tab["AP_diff_vs_original"] = tab.AP - tab.model.map(base_ap)
tab["H_diff_vs_original"] = tab.H_found - tab.model.map(base_h)

# สองวิธีเดิมต้องตรงกับสคริปต์ 17
w1 = pd.read_csv(WEEK1, encoding="utf-8-sig")
for _, r in w1.iterrows():
    t = tab[(tab.model == r.model) & (tab.experiment == r.experiment)].iloc[0]
    assert t.H_found == r.H_found and abs(t.AP - r.AP) < 1e-12, (r.model, r.experiment)

# ---------------------------------------------------------------------
# 2) paired bootstrap ตาม employment episode
# ---------------------------------------------------------------------
o = np.argsort(ep, kind="stable")
b = np.flatnonzero(np.r_[True, ep[o][1:] != ep[o][:-1], True])
idx_by_ep = [o[b[i]:b[i + 1]] for i in range(len(b) - 1)]
n_ep = len(idx_by_ep)
rng = np.random.default_rng(SEED)
picks = [np.concatenate([idx_by_ep[i] for i in rng.integers(0, n_ep, n_ep)])
         for _ in range(N_BOOT)]
picks = [ix for ix in picks if y[ix].sum() > 0]
print(f"validation {n:,} แถว / {n_pos} บวก / {n_ep:,} episode   "
      f"bootstrap {N_BOOT:,} รอบ ใช้ได้ {len(picks):,} รอบ")

boot_ap = {c: np.empty(len(picks)) for c in S}
boot_pk = {c: np.empty(len(picks)) for c in S}
for j, ix in enumerate(picks):
    yy = y[ix]
    k = int(len(ix) * BUDGET)
    for c, s in S.items():
        boot_ap[c][j] = average_precision_score(yy, s[ix])
        boot_pk[c][j] = y[top_idx(s, ix, k)].sum() / k


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


paired = []
for mid, mname in MODELS.items():
    for exp in ("class_weight", "smote"):
        d_ap = boot_ap[(mid, exp)] - boot_ap[(mid, "no_smote")]
        d_pk = boot_pk[(mid, exp)] - boot_pk[(mid, "no_smote")]
        t = tab[(tab.model == mname) & (tab.experiment == exp)].iloc[0]
        lo, hi = ci(d_ap)
        plo, phi = ci(d_pk)
        alo, ahi = ci(boot_ap[(mid, exp)])
        paired.append({
            "model": mname, "comparison": f"{EXPS[exp]} - สัดส่วนเดิม",
            "AP_original": float(base_ap[mname]), "AP_method": float(t.AP),
            "AP_diff": float(t.AP_diff_vs_original),
            "AP_diff_ci_low": lo, "AP_diff_ci_high": hi,
            "AP_diff_ci_excludes_0": bool(lo > 0 or hi < 0),
            "share_of_rounds_method_higher_pct": float((d_ap > 0).mean() * 100),
            "AP_method_ci_low": alo, "AP_method_ci_high": ahi,
            "H_original": int(base_h[mname]), "H_method": int(t.H_found),
            "H_diff": int(t.H_diff_vs_original),
            "precision_at_10pct_diff_ci_low": plo, "precision_at_10pct_diff_ci_high": phi,
            "precision_diff_ci_excludes_0": bool(plo > 0 or phi < 0),
        })
pair = pd.DataFrame(paired)
# CI ของ AP ของแต่ละเงื่อนไขเอง ใส่ไว้ในตารางหลักด้วย
# ผลต่าง SMOTE - สัดส่วนเดิม ต้องตรงกับสคริปต์ 16 (seed และการสุ่ม episode ชุดเดียวกัน)
r11 = pd.read_csv(R11, encoding="utf-8-sig")
r11 = r11[r11.iloc[:, 0] == "platt"]
for _, r in r11.iterrows():
    q = pair[(pair.model == r.iloc[1]) & pair.comparison.str.startswith("SMOTE")].iloc[0]
    assert abs(q.AP_diff_ci_low - r.iloc[5]) < 1e-5 and abs(q.AP_diff_ci_high - r.iloc[6]) < 1e-5

conds = [(m, e) for m in MODELS for e in EXPS]       # ลำดับเดียวกับแถวของตาราง
tab["AP_ci_low"] = [ci(boot_ap[c])[0] for c in conds]
tab["AP_ci_high"] = [ci(boot_ap[c])[1] for c in conds]

# ---------------------------------------------------------------------
# 3) บันทึก
# ---------------------------------------------------------------------
tab.round(8).to_csv(OUT / "06_table_12_conditions.csv", index=False, encoding="utf-8-sig")
pair.round(8).to_csv(OUT / "07_paired_bootstrap_vs_original.csv", index=False,
                     encoding="utf-8-sig")
pd.concat(selected).to_csv(OUT / "08_top657_selected_rows.csv", index=False,
                           encoding="utf-8-sig")
pd.DataFrame(ties).to_csv(OUT / "09_tie_check.csv", index=False, encoding="utf-8-sig")
np.savez_compressed(OUT / "10_bootstrap_draws.npz",
                    **{f"ap|{m}|{e}": boot_ap[(m, e)] for m, e in S},
                    **{f"p10|{m}|{e}": boot_pk[(m, e)] for m, e in S})

best = tab.sort_values(["H_found", "AP"], ascending=False).iloc[0]
summary = {
    "addresses": "แผนสามสัปดาห์ของอาจารย์ 4 ธ.ค. 2569 หน้า 4 สัปดาห์ที่ 2 (สิ่งที่ส่ง)",
    "rules": {"rows": n, "positives": n_pos, "K": K, "score_type": SCORE,
              "tie_break": "SHA-256 ของ 'seed:source_row_id' (เหมือนสคริปต์ 17)",
              "expected_random": expected, "targets": TARGETS},
    "bootstrap": {"type": "paired cluster bootstrap", "cluster": "employment_episode_id",
                  "n_episodes": n_ep, "n_boot": N_BOOT, "n_usable": len(picks), "seed": SEED,
                  "pairing": "ชุด episode เดียวกันในแต่ละรอบใช้กับทั้ง 12 เงื่อนไข",
                  "ci": "percentile 2.5-97.5",
                  "budget_in_bootstrap": "K = floor(0.10 x จำนวนแถวของรอบนั้น) รายงานเป็น Precision"},
    "headline": {
        "best_by_H": {"model": best.model, "class_policy": best.class_policy,
                      "H_found": int(best.H_found), "AP": float(best.AP)},
        "conditions_reaching_32": int((tab.H_found >= 32).sum()),
        "conditions_reaching_40": int((tab.H_found >= 40).sum()),
        "AP_diff_ci_excluding_0": int(pair.AP_diff_ci_excludes_0.sum()),
        "comparisons": len(pair),
    },
    "matches_week1_script17": True,
    "smote_ci_matches_script16": True,
    "test_touched": False,
    "provenance": provenance("analysis/20_class_policy_table_bootstrap.py", DATA, seed=SEED,
                             extra_files={"predictions_validation": PRED_FILE,
                                          "week1_table": WEEK1, "script16_r11": R11},
                             randomness_note="สุ่ม episode ด้วย numpy default_rng(seed) ชุดเดียว "
                                             "ใช้ดัชนีเดียวกันกับทุกเงื่อนไขในทุกรอบ"),
}
(OUT / "summary_table_bootstrap.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

print("\nตาราง 12 แถว (validation, งบ 10% = 657 แถว)")
print(tab[["model", "class_policy", "AP", "AP_diff_vs_original", "H_found",
           "H_diff_vs_original", "distinct_episodes_in_H"]].round(5).to_string(index=False))
print("\npaired bootstrap เทียบกับสัดส่วนเดิมภายในโมเดลเดียวกัน")
print(pair[["model", "comparison", "AP_diff", "AP_diff_ci_low", "AP_diff_ci_high",
            "share_of_rounds_method_higher_pct", "H_diff",
            "precision_at_10pct_diff_ci_low", "precision_at_10pct_diff_ci_high"]]
      .round(5).to_string(index=False))
print("\nบันทึก -> reports/class_policy_2026-12-27/   ชุด test ไม่ถูกเปิดใช้")
