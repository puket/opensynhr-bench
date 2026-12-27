"""สัปดาห์ที่ 1 — ตารางผลตั้งต้นในงบตรวจ 10% (657 อันดับแรก) จากคะแนนเดิมของทั้งสี่โมเดล

ตามเอกสารอาจารย์ "ข้อเสนอแนะและแผนงานวิจัยระยะถัดไป" 4 ธ.ค. 2569
(docs/advisor_feedback/2026-12-04_review_and_three_week_plan.pdf)

    หน้า 3  วิธีคำนวณที่ใช้ร่วมกันทุกโมเดล
            1. ใช้ validation 6,571 แถวเดิม เรียงคะแนนจากมากไปน้อย งบ 10% ปัดลง = 657 แถว
               บันทึกชนิดคะแนนล่วงหน้า คะแนนเท่ากันให้ใช้ลำดับจากค่าแฮชของรหัสแถวและ seed
               ที่กำหนดไว้ก่อนดูผล โดยไม่ใช้ target ตัดสิน
            2. H = แถวบวกที่พบ, Precision@K = H/657, Recall@K = H/159,
               การสุ่มคาดว่าพบ 657 x 159 / 6571 = 15.90 แถว
            3. รายงาน AP เป็นตัวชี้วัดหลัก และ H เป็นตัวชี้วัดเสริม
    หน้า 4  สัปดาห์ที่ 1 สิ่งที่ส่ง: ตารางผลตั้งต้นจากคะแนนเดิมของทั้งสี่โมเดล แสดง AP
            จำนวนที่พบใน 657 อันดับแรก และชนิดคะแนน ... ตอบให้ได้ว่าโมเดลเดิมเข้าใกล้เป้า 40 แถวเพียงใด
    หน้า 5  งานส่งรอบแรก: แสดงรายโมเดลว่า "พบแถวบวกกี่แถว จาก 159 แถว" พร้อมหลักฐานที่คำนวณซ้ำได้

ชนิดคะแนนที่ใช้: probability_platt (Platt fit บน OOF ของชุดฝึก) ซึ่งรายงาน 3 ธ.ค. 2569
กำหนดเป็นวิธีปรับเทียบหลักไว้ก่อนแล้ว Platt เป็นฟังก์ชันเพิ่มทางเดียว ลำดับจึงเท่ากับคะแนนดิบ
สคริปต์นี้ตรวจข้อนี้ด้วยการคำนวณ H จาก probability_raw เทียบด้วย

ใช้ไฟล์ทำนายเดิมจาก 14_fold_correct_pipeline.py เท่านั้น ไม่ฝึกแบบจำลองใหม่ ไม่แตะชุด test

รันจากรากของ repo:  .\\.venv\\Scripts\\python.exe analysis\\17_top10_budget_baseline.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import provenance  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "S01-mini"
PRED_FILE = REPO / "reports" / "fold_correct_2026-12-03" / "05_predictions_validation.parquet"
OUT = REPO / "reports" / "top10_baseline_2026-12-27"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20260729            # seed เดียวกับทุกสคริปต์การทดลอง กำหนดไว้ก่อนดูผล
BUDGET = 0.10
SCORE = "probability_platt"
TARGETS = {"ระหว่างทาง": 32, "ท้าทาย": 40}   # หน้า 3 ของเอกสาร 4 ธ.ค.
BASELINE_AP = 0.03522                       # จุดตั้งต้นที่อาจารย์ระบุ (RF + SMOTE + Platt)

MODELS = {"decision_tree": "Decision Tree", "random_forest": "Random Forest",
          "histogram_gradient_boosting": "HistGradientBoosting", "xgboost": "XGBoost"}
ARMS = {"no_smote": "ไม่ปรับสมดุล", "smote": "SMOTE 1:1"}


def tie_key(row_id: int) -> int:
    """ลำดับสำรองเมื่อคะแนนเท่ากัน: SHA-256 ของ "seed:รหัสแถว" ไม่ขึ้นกับ target"""
    return int(hashlib.sha256(f"{SEED}:{row_id}".encode()).hexdigest()[:16], 16)


def top_k(g: pd.DataFrame, score: str, k: int) -> pd.DataFrame:
    return g.sort_values([score, "tie_key"], ascending=[False, True]).head(k)


print("=" * 78)
print("สัปดาห์ที่ 1 — ผลตั้งต้นในงบตรวจ 10% จากคะแนนเดิม (validation เท่านั้น)")
print("=" * 78)

pred = pd.read_parquet(PRED_FILE)
assert set(pred.split) == {"validation"}, "ไฟล์ทำนายต้องมีเฉพาะชุด validation"
pred["tie_key"] = pred.source_row_id.map(tie_key)

rows, selected, ties = [], [], []
for mid, mname in MODELS.items():
    for arm, arm_th in ARMS.items():
        g = pred[(pred.model_id == mid) & (pred.experiment == arm)]
        n, p = len(g), int(g.target.sum())
        assert (n, p) == (6571, 159), f"{mname}/{arm}: จำนวนแถวหรือแถวบวกไม่ตรง ({n}, {p})"
        assert g.source_row_id.is_unique
        k = int(n * BUDGET)                      # ปัดลง
        expected = k * p / n

        top = top_k(g, SCORE, k)
        h = int(top.target.sum())
        h_raw = int(top_k(g, "probability_raw", k).target.sum())

        # คะแนนเท่ากันที่ขอบอันดับ k: กติกาแฮชมีผลต่อผลหรือไม่
        cut = top[SCORE].iloc[-1]
        n_tied_total = int((g[SCORE] == cut).sum())
        n_tied_inside = int((top[SCORE] == cut).sum())

        rows.append({
            "model": mname, "imbalance": arm_th, "experiment": arm, "score_type": SCORE,
            "n_rows": n, "n_positive": p, "K": k,
            "H_found": h, "precision_at_K": h / k, "recall_at_K": h / p,
            "expected_random": expected, "H_minus_random": h - expected,
            "times_random": h / expected,
            "gap_to_32": TARGETS["ระหว่างทาง"] - h, "gap_to_40": TARGETS["ท้าทาย"] - h,
            "distinct_episodes_in_H": int(top.loc[top.target == 1, "episode_id"].nunique()),
            "AP": average_precision_score(g.target, g[SCORE]),
            "H_from_raw_score": h_raw,
        })
        ties.append({"model": mname, "experiment": arm, "score_at_cutoff": cut,
                     "rows_with_cutoff_score": n_tied_total,
                     "of_which_inside_top_K": n_tied_inside,
                     "tie_break_used": n_tied_total > n_tied_inside})
        selected.append(top.assign(rank=range(1, k + 1), model=mname)[
            ["model", "experiment", "rank", "source_row_id", "episode_id",
             "reference_date", SCORE, "tie_key", "target"]])

res = pd.DataFrame(rows)
res.to_csv(OUT / "01_top657_by_model.csv", index=False, encoding="utf-8-sig")
pd.concat(selected).to_csv(OUT / "02_top657_selected_rows.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(ties).to_csv(OUT / "03_tie_check.csv", index=False, encoding="utf-8-sig")

best = res.sort_values(["H_found", "AP"], ascending=False).iloc[0]
summary = {
    "task": "สัปดาห์ที่ 1 — ตารางผลตั้งต้นในงบตรวจ 10% จากคะแนนเดิมของทั้งสี่โมเดล",
    "source_document": "docs/advisor_feedback/2026-12-04_review_and_three_week_plan.pdf หน้า 3-5",
    "split_used": "validation เท่านั้น (ชุด test ไม่ถูกเปิด)",
    "rules": {
        "rows": 6571, "positives": 159, "budget": "10% ปัดลง", "K": 657,
        "score_type": SCORE,
        "score_type_reason": "Platt เป็นวิธีปรับเทียบหลักตามรายงาน 3 ธ.ค. 2569 และไม่เปลี่ยนลำดับของคะแนนดิบ",
        "tie_break": f"SHA-256 ของ \"{SEED}:source_row_id\" น้อยไปมาก ไม่ใช้ target",
        "expected_random": round(657 * 159 / 6571, 4),
        "targets": TARGETS,
    },
    "answer_week1": {
        "best_condition": f"{best.model} + {best.imbalance} + Platt",
        "best_H": int(best.H_found),
        "best_times_random": round(float(best.times_random), 3),
        "gap_to_40": int(best.gap_to_40),
        "conditions_reaching_32": int((res.H_found >= 32).sum()),
        "conditions_reaching_40": int((res.H_found >= 40).sum()),
        "baseline_AP_matches_advisor": abs(
            float(res[(res.model == "Random Forest") & (res.experiment == "smote")].AP.iloc[0])
            - BASELINE_AP) < 5e-6,
        "platt_rank_equals_raw_rank": bool((res.H_found == res.H_from_raw_score).all()),
        "tie_break_changed_any_selection": bool(pd.DataFrame(ties).tie_break_used.any()),
    },
    "outputs": ["01_top657_by_model.csv", "02_top657_selected_rows.csv", "03_tie_check.csv"],
    **provenance("analysis/17_top10_budget_baseline.py", DATA, seed=SEED,
                 extra_files={"predictions_validation": PRED_FILE},
                 randomness_note="ไม่มีการสุ่ม ลำดับคะแนนเท่ากันใช้แฮชที่กำหนดล่วงหน้า"),
}
(OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

pd.set_option("display.width", 200)
print(res[["model", "imbalance", "H_found", "precision_at_K", "recall_at_K", "times_random",
           "gap_to_40", "distinct_episodes_in_H", "AP", "H_from_raw_score"]].round(4).to_string(index=False))
print()
print(json.dumps(summary["answer_week1"], ensure_ascii=False, indent=2))
print(f"\nบันทึกผลที่ {OUT.relative_to(REPO)}")
