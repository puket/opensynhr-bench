"""เพดานทางทฤษฎี (Oracle Ceiling) ของชุดข้อมูล S01-mini

คำถาม: ถ้าทำทุกอย่างถูกต้องแล้ว PR-AUC ที่ดีที่สุดเท่าที่เป็นไปได้คือเท่าไร

วิธี: จำลอง "ผู้ทำนายที่รู้สูตรของ generator ทุกอย่าง" (Oracle) แล้ววัดว่ามันทำได้แค่ไหน
      ถ้า Oracle ยังทำได้แค่ X แปลว่าไม่มีแบบจำลองใดทำได้เกิน X บนข้อมูลชุดนี้

สูตรที่ generator ใช้ (src/opensynhr/generator/separation.py:455-492):
    w_voluntary   = 0.56 x exp(1.20*absence_rate + 0.80*late_rate + 0.65*overtime_rate)
    w_termination = 0.15 x exp(2.60*absence_rate + 1.40*late_rate)
    w_abandonment = 0.06 x exp(3.20*absence_rate + 1.10*late_rate)
    ประเภทอื่น ๆ คงที่   -> P(ลาออกสมัครใจ | ปิด episode) = w_voluntary / sum(w)
โดยที่ rate คำนวณจาก attendance 90 วันก่อนวันสิ้นสุด episode (attendance_lookback_days: 90)

ระดับที่วัด 3 แบบ
  O1  Oracle เต็ม       — ใช้ rate จากหน้าต่าง 90 วันก่อนวันออกจริง (รวมข้อมูลอนาคต = ทำไม่ได้จริง)
  O2  Oracle เชิงรุก    — ใช้ rate ที่คำนวณได้ ณ reference date เท่านั้น (เป็นไปได้จริง)
  O3  Oracle + รู้ว่าใครจะปิด episode — เพดานสูงสุดสัมบูรณ์

รันจากรากของ repo:
    .\\.venv\\Scripts\\python.exe analysis\\07_oracle_ceiling.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "S01-mini"
OUT = REPO / "experiments" / "ceiling"
OUT.mkdir(parents=True, exist_ok=True)

cfg = yaml.safe_load((REPO / "configs/generator/separation_mini.yaml").read_text(encoding="utf-8"))
W = cfg["non_contract_type_weights"]
E = cfg["attendance_effects"]
LOOKBACK = int(cfg["attendance_lookback_days"])
print(f"สูตรจาก separation_mini.yaml | lookback {LOOKBACK} วัน")
print(f"  voluntary  : {W['VOLUNTARY_RESIGNATION']} x exp({E['voluntary_absence']}*abs + {E['voluntary_late']}*late + {E['voluntary_overtime']}*ot)")
print(f"  termination: {W['TERMINATION_EMPLOYER']} x exp({E['termination_absence']}*abs + {E['termination_late']}*late)")
print(f"  abandonment: {W['ABANDONMENT']} x exp({E['abandonment_absence']}*abs + {E['abandonment_late']}*late)\n")


def p_voluntary(absence: np.ndarray, late: np.ndarray, ot: np.ndarray) -> np.ndarray:
    """ความน่าจะเป็นที่การพ้นสภาพจะเป็นการลาออกสมัครใจ ตามสูตรของ generator"""
    w = {k: np.full(len(absence), float(v)) for k, v in W.items()}
    w["VOLUNTARY_RESIGNATION"] *= np.exp(np.clip(E["voluntary_absence"] * absence + E["voluntary_late"] * late + E["voluntary_overtime"] * ot, -10, 10))
    w["TERMINATION_EMPLOYER"] *= np.exp(np.clip(E["termination_absence"] * absence + E["termination_late"] * late, -10, 10))
    w["ABANDONMENT"] *= np.exp(np.clip(E["abandonment_absence"] * absence + E["abandonment_late"] * late, -10, 10))
    total = sum(w.values())
    return w["VOLUNTARY_RESIGNATION"] / total


# =====================================================================
# เตรียมข้อมูล
# =====================================================================
att = pd.read_parquet(DATA / "attendance_daily.parquet")
att["work_date"] = pd.to_datetime(att["work_date"])
att["is_absent"] = att["absence_code"].notna().astype(float)
att["is_late"] = (att["late_minutes"] > 0).astype(float)
att["has_ot"] = (att["overtime_hours"] > 0).astype(float)
att["avail_month"] = att["recorded_at"].dt.year * 12 + att["recorded_at"].dt.month

epi = pd.read_parquet(DATA / "employment_episode.parquet")
epi["episode_end_date"] = pd.to_datetime(epi["episode_end_date"])
fm = pd.read_parquet(DATA / "employee_month_features.parquet")
fm["reference_date"] = pd.to_datetime(fm["reference_date"])
fm["ref_month"] = fm["reference_date"].dt.year * 12 + fm["reference_date"].dt.month

el = (fm["voluntary_attrition_90d"].notna() & fm["complete_followup_90d"]
      & fm["proactive_prediction_eligible"] & ~fm["competing_event_90d"])
sup = fm[el & fm["official_split"].isin(["train", "validation"])].copy()
sup["y"] = sup["voluntary_attrition_90d"].astype(int)
print(f"ประเมินบน train+validation: {len(sup):,} แถว, positives {sup.y.sum()} ({sup.y.mean():.4f})\n")

att_by_ep = {e: g for e, g in att.groupby("employment_episode_id", sort=False)}
end_by_ep = dict(zip(epi.employment_episode_id, epi.episode_end_date))

# =====================================================================
# O1 — Oracle เต็ม: rate จากหน้าต่าง 90 วันก่อนวันออกจริง (มองเห็นอนาคต)
# =====================================================================
print("คำนวณ O1 (Oracle เต็ม — ใช้หน้าต่างเดียวกับ generator) ...")
o1_abs, o1_late, o1_ot = [], [], []
for r in sup.itertuples():
    g = att_by_ep.get(r.employment_episode_id)
    end = end_by_ep.get(r.employment_episode_id)
    if g is None or pd.isna(end):
        o1_abs.append(0.0); o1_late.append(0.0); o1_ot.append(0.0); continue
    w = g[(g.work_date > end - pd.Timedelta(days=LOOKBACK)) & (g.work_date <= end)]
    if w.empty:
        o1_abs.append(0.0); o1_late.append(0.0); o1_ot.append(0.0)
    else:
        o1_abs.append(w.is_absent.mean()); o1_late.append(w.is_late.mean()); o1_ot.append(w.has_ot.mean())
sup["o1"] = p_voluntary(np.array(o1_abs), np.array(o1_late), np.array(o1_ot))

# =====================================================================
# O2 — Oracle เชิงรุก: rate ที่รู้ได้ ณ reference date (90 วันย้อนหลังจาก reference date)
# =====================================================================
print("คำนวณ O2 (Oracle เชิงรุก — ใช้เฉพาะข้อมูลก่อน reference date) ...")
o2_abs, o2_late, o2_ot = [], [], []
for r in sup.itertuples():
    g = att_by_ep.get(r.employment_episode_id)
    if g is None:
        o2_abs.append(0.0); o2_late.append(0.0); o2_ot.append(0.0); continue
    w = g[(g.work_date > r.reference_date - pd.Timedelta(days=LOOKBACK)) & (g.work_date <= r.reference_date)
          & (g.avail_month <= r.ref_month)]
    if w.empty:
        o2_abs.append(0.0); o2_late.append(0.0); o2_ot.append(0.0)
    else:
        o2_abs.append(w.is_absent.mean()); o2_late.append(w.is_late.mean()); o2_ot.append(w.has_ot.mean())
sup["o2"] = p_voluntary(np.array(o2_abs), np.array(o2_late), np.array(o2_ot))

# =====================================================================
# O3 — Oracle + รู้ล่วงหน้าว่า episode นี้จะปิดภายใน 90 วัน
# =====================================================================
closes = []
for r in sup.itertuples():
    end = end_by_ep.get(r.employment_episode_id)
    closes.append(1.0 if (pd.notna(end) and r.reference_date < end <= r.reference_date + pd.Timedelta(days=90)) else 0.0)
sup["closes_90d"] = closes
sup["o3"] = sup["o1"] * sup["closes_90d"]

# =====================================================================
# สรุป
# =====================================================================
rows = []
for name, col, note in [
    ("O3 Oracle สูงสุดสัมบูรณ์ (รู้ทั้งสูตรและรู้ว่าใครจะออก)", "o3", "ทำไม่ได้จริง — ต้องรู้อนาคต"),
    ("O1 Oracle เต็ม (รู้สูตร + หน้าต่าง 90 วันก่อนออกจริง)", "o1", "ทำไม่ได้จริง — หน้าต่างกินอนาคต"),
    ("O2 Oracle เชิงรุก (รู้สูตร ใช้เฉพาะข้อมูลอดีต)", "o2", "*** เพดานที่ทำได้จริง ***"),
]:
    rows.append({"ตัวทำนาย": name, "PR-AUC": average_precision_score(sup.y, sup[col]),
                 "ROC-AUC": roc_auc_score(sup.y, sup[col]), "หมายเหตุ": note})
rows.append({"ตัวทำนาย": "แบบจำลองจริงของเรา (XGBoost หลังจูน, validation)", "PR-AUC": 0.0330, "ROC-AUC": 0.5751, "หมายเหตุ": "ผลที่รายงาน"})
rows.append({"ตัวทำนาย": "เกณฑ์เดาสุ่ม (prevalence)", "PR-AUC": float(sup.y.mean()), "ROC-AUC": 0.5, "หมายเหตุ": "พื้นฐาน"})
res = pd.DataFrame(rows)
print()
print("=" * 112)
print(res.round(4).to_string(index=False))
print("=" * 112)

o2_ap = res.loc[res["ตัวทำนาย"].str.startswith("O2"), "PR-AUC"].item()
prev = float(sup.y.mean())
print(f"\nเพดานที่ทำได้จริง (O2) = {o2_ap:.4f}  |  เดาสุ่ม = {prev:.4f}  |  เราทำได้ = 0.0330")
print(f"เรา/เพดาน = {0.0330/o2_ap*100:.0f}%  ของศักยภาพสูงสุดที่ข้อมูลชุดนี้เอื้อให้")
print(f"เพดาน/เดาสุ่ม = {o2_ap/prev:.2f} เท่า   (ถ้าจะให้ PR-AUC = 1.0 ต้องมากกว่าเพดาน {1/o2_ap:.0f} เท่า)")

summary = {
    "study_id": "CEILING1", "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "method": "replicate generator separation.py weighting formula as an oracle predictor",
    "formula_source": "configs/generator/separation_mini.yaml + src/opensynhr/generator/separation.py:455-492",
    "evaluated_on": "train + validation eligible rows", "rows": int(len(sup)), "positives": int(sup.y.sum()),
    "prevalence": round(prev, 4), "results": res.round(5).to_dict(orient="records"),
    "achievable_ceiling_pr_auc": round(o2_ap, 5),
    "our_result_pr_auc": 0.0330,
    "share_of_ceiling_pct": round(0.0330 / o2_ap * 100, 1),
    "test_touched": False,
}
(OUT / "oracle_ceiling.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
res.round(5).to_csv(OUT / "oracle_ceiling.csv", index=False, encoding="utf-8-sig")
print(f"\nบันทึก -> experiments/ceiling/")
