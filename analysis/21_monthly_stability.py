"""สัปดาห์ที่ 3 ของแผนอาจารย์ (4 ธ.ค. 2569 หน้า 4) — ตรวจความสม่ำเสมอรายเดือน

ข้อกำหนดจากเอกสารอาจารย์
  หน้า 4  ทำตารางรายเดือนตามหน้า 3 แสดงจำนวนแถวบวก จำนวนที่พบ และจำนวน episode ที่ครอบคลุม
          ตรวจว่าผลเพิ่มกระจุกอยู่ในเดือนเดียว หรือเกิดจากหลายแถวของ episode เดียว
  หน้า 3  เรียงคะแนนเฉพาะแถวของเดือนนั้น ใช้งบ Km = floor(0.10 nm)
          จำนวนบวกที่คาดจากการสุ่มในเดือนนั้น = Km Pm / nm
          รวมผลทุกเดือนแล้วระบุทั้งงบรวม จำนวนที่พบ และจำนวนคาดจากการสุ่ม
          เป็นการวิเคราะห์ประกอบ ต้องระบุแยกจากผล 657 อันดับแรกที่เรียงรวมทั้งช่วง

สคริปต์นี้ไม่ฝึกแบบจำลอง อ่านไฟล์คะแนนของสคริปต์ 19
(reports/class_policy_2026-12-27/01_predictions_validation.parquet) ทั้ง 12 เงื่อนไข
คะแนน probability_platt และกติกาคะแนนเท่ากันแบบเดียวกับสคริปต์ 17 และ 20

ส่วนที่ 1  ตารางงบรายเดือนของทั้ง 12 เงื่อนไข (Km, Pm, ที่พบ, คาดจากการสุ่ม, episode ที่ครอบคลุม, AP รายเดือน)
ส่วนที่ 2  ผลเพิ่มรายเดือนของแต่ละวิธีเทียบสัดส่วนเดิมภายในโมเดลเดียวกัน
ส่วนที่ 3  ตรวจการกระจุกตัว
           - ในงบรายเดือน: กี่เดือนที่ผลเพิ่มเป็นบวก เดือนที่ให้ผลเพิ่มมากที่สุดคิดเป็นเท่าใด
             และผลเพิ่มเหลือเท่าใดเมื่อตัดเดือนนั้นออก
           - ในผล 657 อันดับแรก: ผลเพิ่มเป็นจำนวนแถวและจำนวน episode เท่าใด
             episode ใดให้ผลเพิ่มมากที่สุด และผลเพิ่มเหลือเท่าใดเมื่อหัก episode นั้น
           - แถวที่พบใน 657 อันดับแรกกระจายอยู่ในเดือนใดบ้าง

รันจากรากของ repo:  .\\.venv\\Scripts\\python.exe analysis\\21_monthly_stability.py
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
PRED_FILE = REPO / "reports" / "class_policy_2026-12-27" / "01_predictions_validation.parquet"
TABLE12 = REPO / "reports" / "class_policy_2026-12-27" / "06_table_12_conditions.csv"
DRAWS = REPO / "reports" / "class_policy_2026-12-27" / "10_bootstrap_draws.npz"
OUT = REPO / "reports" / "monthly_stability_2026-12-27"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20260729
BUDGET = 0.10
SCORE = "probability_platt"
MODELS = {"decision_tree": "Decision Tree", "random_forest": "Random Forest",
          "histogram_gradient_boosting": "HistGradientBoosting", "xgboost": "XGBoost"}
EXPS = {"no_smote": "สัดส่วนเดิม", "class_weight": "ถ่วงน้ำหนักคลาส", "smote": "SMOTE"}


def tie_key(row_id: int) -> int:
    """เหมือนสคริปต์ 17 และ 20: SHA-256 ของ "seed:รหัสแถว" ไม่ขึ้นกับ target"""
    return int(hashlib.sha256(f"{SEED}:{row_id}".encode()).hexdigest()[:16], 16)


pred = pd.read_parquet(PRED_FILE)
assert set(pred.split) == {"validation"}, "ไฟล์คะแนนต้องมีเฉพาะชุด validation"
ref = (pred[(pred.model_id == "xgboost") & (pred.experiment == "no_smote")]
       .sort_values("source_row_id").reset_index(drop=True))
rows = ref.source_row_id.to_numpy()
y = ref.target.to_numpy(int)
ep = ref.episode_id.to_numpy()
month = pd.to_datetime(ref.reference_date).dt.to_period("M").astype(str).to_numpy()
n, n_pos = len(y), int(y.sum())
assert (n, n_pos) == (6571, 159)
keys = [tie_key(int(r)) for r in rows]
tie_rank = np.empty(n, dtype=np.int64)
tie_rank[np.array(sorted(range(n), key=keys.__getitem__))] = np.arange(n)

S = {}
for (mid, exp), g in pred.groupby(["model_id", "experiment"]):
    g = g.sort_values("source_row_id").reset_index(drop=True)
    assert np.array_equal(g.source_row_id.to_numpy(), rows)
    assert np.array_equal(g.target.to_numpy(int), y)
    S[(mid, exp)] = g[SCORE].to_numpy(float)
assert len(S) == 12


def top_idx(score, idx, k):
    o = np.lexsort((tie_rank[idx], -score[idx]))
    return idx[o[:k]]


MONTHS = sorted(set(month))
month_idx = {m: np.flatnonzero(month == m) for m in MONTHS}
K_ALL = int(n * BUDGET)

# ---------------------------------------------------------------------
# ส่วนที่ 1  ตารางงบรายเดือน (ทุกเงื่อนไข)
# ---------------------------------------------------------------------
monthly, hits_monthly, hits_pooled = [], {}, {}
for mid, mname in MODELS.items():
    for exp, eth in EXPS.items():
        s = S[(mid, exp)]
        found_all = []
        for m in MONTHS:
            ix = month_idx[m]
            nm, pm = len(ix), int(y[ix].sum())
            km = int(nm * BUDGET)
            top = top_idx(s, ix, km)
            hit = top[y[top] == 1]
            found_all.append(hit)
            monthly.append({
                "model": mname, "class_policy": eth, "experiment": exp, "month": m,
                "rows_nm": nm, "positives_Pm": pm,
                "positive_episodes_in_month": int(len(set(ep[ix][y[ix] == 1]))),
                "budget_Km": km, "found": int(len(hit)),
                "expected_random": km * pm / nm, "times_random": len(hit) / (km * pm / nm),
                "recall_in_month": len(hit) / pm, "precision_in_month": len(hit) / km,
                "episodes_covered": int(len(set(ep[hit]))),
                "AP_in_month": average_precision_score(y[ix], s[ix]),
            })
        hits_monthly[(mid, exp)] = np.concatenate(found_all)
        top = top_idx(s, np.arange(n), K_ALL)
        hits_pooled[(mid, exp)] = top[y[top] == 1]
mon = pd.DataFrame(monthly)

tot = (mon.groupby(["model", "class_policy", "experiment"], sort=False)
       .agg(rows=("rows_nm", "sum"), positives=("positives_Pm", "sum"),
            budget_total=("budget_Km", "sum"), found_total=("found", "sum"),
            expected_random_total=("expected_random", "sum"),
            months_above_random=("times_random", lambda v: int((v > 1).sum())),
            min_found_in_a_month=("found", "min"), max_found_in_a_month=("found", "max"))
       .reset_index())
tot["times_random"] = tot.found_total / tot.expected_random_total
tot["recall_total"] = tot.found_total / tot.positives
tot["episodes_covered_total"] = [int(len(set(ep[hits_monthly[(m, e)]])))
                                 for m in MODELS for e in EXPS]
tot["pooled_657_found"] = [int(len(hits_pooled[(m, e)])) for m in MODELS for e in EXPS]

# ผล 657 อันดับแรกต้องตรงกับตาราง 12 แถวของสคริปต์ 20
t12 = pd.read_csv(TABLE12, encoding="utf-8-sig")
assert (t12.H_found.to_numpy() == tot.pooled_657_found.to_numpy()).all()

# ---------------------------------------------------------------------
# ส่วนที่ 2-3  ผลเพิ่มและการกระจุกตัว (แต่ละวิธีเทียบสัดส่วนเดิมในโมเดลเดียวกัน)
# ---------------------------------------------------------------------
gain_rows, conc_rows, epi_rows, pooled_month_rows = [], [], [], []
for mid, mname in MODELS.items():
    for exp, eth in EXPS.items():
        h = hits_pooled[(mid, exp)]
        for m in MONTHS:
            pooled_month_rows.append({"model": mname, "class_policy": eth, "month": m,
                                      "pooled_657_found_in_month": int((month[h] == m).sum()),
                                      "positives_in_month": int(y[month_idx[m]].sum())})
    base_m = mon[(mon.model == mname) & (mon.experiment == "no_smote")].set_index("month")
    for exp in ("class_weight", "smote"):
        comp = f"{EXPS[exp]} - สัดส่วนเดิม"
        meth_m = mon[(mon.model == mname) & (mon.experiment == exp)].set_index("month")
        g = (meth_m.found - base_m.found).astype(int)
        dap = meth_m.AP_in_month - base_m.AP_in_month
        for m in MONTHS:
            gain_rows.append({"model": mname, "comparison": comp, "month": m,
                              "found_original": int(base_m.found[m]),
                              "found_method": int(meth_m.found[m]),
                              "found_gain": int(g[m]),
                              "AP_original": base_m.AP_in_month[m],
                              "AP_method": meth_m.AP_in_month[m], "AP_gain": dap[m]})
        total_gain = int(g.sum())
        top_m = g.idxmax()
        # ผล 657 อันดับแรก: ผลต่างรายแถวและราย episode
        ha, hb = hits_pooled[(mid, "no_smote")], hits_pooled[(mid, exp)]
        ca = pd.Series(ep[ha]).value_counts()
        cb = pd.Series(ep[hb]).value_counts()
        d = cb.sub(ca, fill_value=0).astype(int)
        d = d[d != 0].sort_values(ascending=False)
        for e_id, v in d.items():
            epi_rows.append({"model": mname, "comparison": comp, "episode_id": e_id,
                             "hits_original": int(ca.get(e_id, 0)),
                             "hits_method": int(cb.get(e_id, 0)), "difference": int(v)})
        pooled_gain = len(hb) - len(ha)
        top_ep = d.index[0] if len(d) and d.iloc[0] > 0 else None
        top_ep_gain = int(d.iloc[0]) if top_ep is not None else 0
        pm_a = pd.Series(month[ha]).value_counts().reindex(MONTHS, fill_value=0)
        pm_b = pd.Series(month[hb]).value_counts().reindex(MONTHS, fill_value=0)
        pg = pm_b - pm_a
        conc_rows.append({
            "model": mname, "comparison": comp,
            # งบรายเดือน
            "monthly_found_original": int(base_m.found.sum()),
            "monthly_found_method": int(meth_m.found.sum()),
            "monthly_gain_total": total_gain,
            "months_gain_positive": int((g > 0).sum()), "months_gain_zero": int((g == 0).sum()),
            "months_gain_negative": int((g < 0).sum()),
            "largest_gain_month": top_m, "largest_gain_in_month": int(g[top_m]),
            "monthly_gain_without_largest_month": total_gain - int(g[top_m]),
            "months_AP_higher": int((dap > 0).sum()),
            # ผล 657 อันดับแรก
            "pooled_found_original": len(ha), "pooled_found_method": len(hb),
            "pooled_gain_rows": pooled_gain,
            "pooled_episodes_original": int(len(set(ep[ha]))),
            "pooled_episodes_method": int(len(set(ep[hb]))),
            "pooled_gain_episodes": int(len(set(ep[hb]))) - int(len(set(ep[ha]))),
            "episodes_with_more_hits": int((d > 0).sum()),
            "episodes_with_fewer_hits": int((d < 0).sum()),
            "largest_episode_gain": top_ep_gain,
            "pooled_gain_without_largest_episode": pooled_gain - top_ep_gain,
            "pooled_largest_gain_month": pg.idxmax(),
            "pooled_largest_gain_in_month": int(pg.max()),
            "pooled_months_gain_positive": int((pg > 0).sum()),
            "pooled_gain_without_largest_month": pooled_gain - int(pg.max()),
        })
gain = pd.DataFrame(gain_rows)
conc = pd.DataFrame(conc_rows)

# ---------------------------------------------------------------------
# ส่วนที่ 4  ตัวเต็งตามเกณฑ์หลัก (AP สูงสุด) เทียบกับตัวเต็งตามเกณฑ์เสริม (พบมากสุดใน 657)
# ใช้รอบ bootstrap ที่สคริปต์ 20 บันทึกไว้ (ชุด episode เดียวกัน) ไม่สุ่มใหม่
# ---------------------------------------------------------------------
t12["key"] = list(zip(t12.model, t12.experiment))
by_ap = t12.sort_values("AP", ascending=False).iloc[0]
by_h = t12.sort_values(["H_found", "AP"], ascending=False).iloc[0]
inv = {v: k for k, v in MODELS.items()}
draws = np.load(DRAWS)
cand = []
if by_ap.key != by_h.key:
    ka = f"{inv[by_h.model]}|{by_h.experiment}"
    kb = f"{inv[by_ap.model]}|{by_ap.experiment}"
    for metric, lab in (("ap", "AP"), ("p10", "Precision ในงบ 10%")):
        dd = draws[f"{metric}|{ka}"] - draws[f"{metric}|{kb}"]
        lo, hi = np.percentile(dd, [2.5, 97.5])
        cand.append({"metric": lab,
                     "A_top_by_H": f"{by_h.model} {EXPS[by_h.experiment]}",
                     "B_top_by_AP": f"{by_ap.model} {EXPS[by_ap.experiment]}",
                     "A_value_full": float(by_h.AP if metric == "ap" else by_h.precision_at_K),
                     "B_value_full": float(by_ap.AP if metric == "ap" else by_ap.precision_at_K),
                     "diff_A_minus_B_ci_low": float(lo), "diff_A_minus_B_ci_high": float(hi),
                     "share_rounds_A_higher_pct": float((dd > 0).mean() * 100)})
cand = pd.DataFrame(cand)

# ---------------------------------------------------------------------
# บันทึก
# ---------------------------------------------------------------------
mon.round(8).to_csv(OUT / "01_monthly_budget_by_condition.csv", index=False, encoding="utf-8-sig")
tot.round(8).to_csv(OUT / "02_monthly_budget_totals.csv", index=False, encoding="utf-8-sig")
gain.round(8).to_csv(OUT / "03_monthly_gain_vs_original.csv", index=False, encoding="utf-8-sig")
conc.to_csv(OUT / "04_gain_concentration.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(epi_rows).to_csv(OUT / "05_episode_difference_top657.csv", index=False,
                              encoding="utf-8-sig")
pd.DataFrame(pooled_month_rows).to_csv(OUT / "06_top657_hits_by_month.csv", index=False,
                                       encoding="utf-8-sig")
cand.round(8).to_csv(OUT / "07_candidates_ap_vs_budget.csv", index=False, encoding="utf-8-sig")

summary = {
    "addresses": "แผนสามสัปดาห์ของอาจารย์ 4 ธ.ค. 2569 หน้า 4 สัปดาห์ที่ 3 และกติกาหน้า 3",
    "rules": {"score_type": SCORE, "budget": "Km = floor(0.10 x nm) ต่อเดือน",
              "expected_random": "Km x Pm / nm", "tie_break": "SHA-256 ของ 'seed:source_row_id'",
              "months": MONTHS, "budget_total": int(mon.groupby("month").budget_Km.first().sum()),
              "reported_separately_from": "ผล 657 อันดับแรกที่เรียงรวมทั้งช่วง (สคริปต์ 20)"},
    "note_on_episodes": "ในแต่ละเดือน episode หนึ่งมีได้ไม่เกินหนึ่งแถว จำนวน episode ที่ครอบคลุม "
                        "จึงต่างจากจำนวนที่พบเฉพาะเมื่อรวมข้ามเดือน",
    "matches_script20_pooled_657": True,
    "extension_feature": "ยังไม่ทำ (อาจารย์ระบุว่าทำเมื่องานหลักเสร็จและยังมีเวลา)",
    "test_touched": False,
    "provenance": provenance("analysis/21_monthly_stability.py", DATA, seed=SEED,
                             extra_files={"predictions_validation": PRED_FILE,
                                          "table_12_conditions": TABLE12,
                                          "bootstrap_draws": DRAWS},
                             randomness_note="ไม่มีการสุ่ม ใช้คะแนนที่บันทึกไว้"),
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str),
                                  encoding="utf-8")

print(f"validation {n:,} แถว / {n_pos} บวก   เดือน {MONTHS[0]} .. {MONTHS[-1]}   "
      f"งบรวมรายเดือน {summary['rules']['budget_total']}")
print("\nผลรวมงบรายเดือน")
print(tot[["model", "class_policy", "budget_total", "found_total", "expected_random_total",
           "times_random", "episodes_covered_total", "months_above_random",
           "min_found_in_a_month", "max_found_in_a_month", "pooled_657_found"]]
      .round(2).to_string(index=False))
print("\nการกระจุกตัวของผลเพิ่ม")
print(conc[["model", "comparison", "monthly_gain_total", "months_gain_positive",
            "months_gain_negative", "largest_gain_month", "largest_gain_in_month",
            "pooled_gain_rows", "pooled_gain_episodes", "largest_episode_gain",
            "pooled_largest_gain_in_month", "pooled_months_gain_positive"]].to_string(index=False))
print("\nตัวเต็งตาม AP กับตัวเต็งตามงบ 10%")
print(cand.round(5).to_string(index=False))
print("\nบันทึก -> reports/monthly_stability_2026-12-27/   ชุด test ไม่ถูกเปิดใช้")
