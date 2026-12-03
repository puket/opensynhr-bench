"""R11 — การประเมินความไม่แน่นอนแบบ paired และการนับเหตุการณ์ที่สังเกตได้จริง

ข้อความใน R11 หน้า 9 ของเอกสารข้อเสนอแนะ 2 ธ.ค. 2569
    "ใช้ paired comparison บน validation rows เดียวกัน และเคารพโครงสร้าง employment
     episode ตามแผนวิเคราะห์ที่กำหนด Positive employee-month rows และแถว SMOTE ไม่ใช่
     จำนวนเหตุการณ์ลาออกอิสระ การเพิ่มจำนวนแถวสำหรับฝึกไม่ได้เพิ่มจำนวนเหตุการณ์ที่
     สังเกตจริงใน benchmark"

สคริปต์นี้ทำสองอย่าง

1) Paired cluster bootstrap
   สุ่ม employment episode พร้อมกันทั้งสองแขน (no-SMOTE และ SMOTE) แล้วคำนวณ
   Average Precision ของทั้งสองแขนบนแถวชุดเดียวกัน จากนั้นเก็บ "ผลต่าง" ไว้
   การจับคู่ตัดความผันผวนที่ทั้งสองแขนรับร่วมกันออก ช่วงความเชื่อมั่นของผลต่าง
   จึงแคบกว่าช่วงความเชื่อมั่นของแต่ละแขนที่คำนวณแยกกันมาก
   จัดกลุ่มตาม employment_episode_id ตามโครงร่างหัวข้อ 7.5.2

2) นับเหตุการณ์ลาออกที่สังเกตได้จริง
   แยกให้เห็นว่าจำนวนแถวคลาสบวก จำนวนแถวหลัง SMOTE และจำนวนเหตุการณ์ลาออกที่
   ไม่ซ้ำกัน เป็นคนละจำนวน

ใช้ไฟล์ทำนายจาก 14_fold_correct_pipeline.py ไม่ฝึกแบบจำลองใหม่ ไม่แตะชุด test

รันจากรากของ repo:  .\\.venv\\Scripts\\python.exe analysis\\16_paired_bootstrap.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from _provenance import provenance

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "S01-mini"
SRC = REPO / "reports" / "fold_correct_2026-12-03"
OUT = REPO / "reports" / "paired_bootstrap_2026-12-03"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20260729
N_BOOT = 2000
MODELS = ["Decision Tree", "Random Forest", "HistGradientBoosting", "XGBoost"]
SCORES = {"platt": "probability_platt", "isotonic": "probability_isotonic"}

print("=" * 78)
print("R11 — paired cluster bootstrap และการนับเหตุการณ์ที่สังเกตได้จริง")
print("=" * 78)

pred = pd.read_parquet(SRC / "05_predictions_validation.parquet")

# ---------------------------------------------------------------- จัดแถวให้ตรงกันทุกแขน
ref = (pred[(pred.model_id == "xgboost") & (pred.experiment == "smote")]
       .sort_values("source_row_id").reset_index(drop=True))
row_order = ref.source_row_id.to_numpy()
y = ref.target.to_numpy(int)
episodes = ref.episode_id.to_numpy()

P = {}
for (mid, exp), g in pred.groupby(["model_id", "experiment"]):
    g = g.sort_values("source_row_id").reset_index(drop=True)
    assert np.array_equal(g.source_row_id.to_numpy(), row_order), "ลำดับแถวไม่ตรงกันระหว่างแขน"
    assert np.array_equal(g.target.to_numpy(), y), "ค่า target ไม่ตรงกันระหว่างแขน"
    for cal, col in SCORES.items():
        P[(mid, exp, cal)] = g[col].to_numpy(float)

name_of = {"decision_tree": "Decision Tree", "random_forest": "Random Forest",
           "histogram_gradient_boosting": "HistGradientBoosting", "xgboost": "XGBoost"}
order = np.argsort(episodes, kind="stable")
bounds = np.flatnonzero(np.r_[True, episodes[order][1:] != episodes[order][:-1], True])
idx_by_ep = [order[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]
n_ep = len(idx_by_ep)
print(f"\nชุด validation {len(y):,} แถว  คลาสบวก {y.sum():,}  "
      f"employment episode ที่ไม่ซ้ำ {n_ep:,}")
print(f"จำนวนรอบ bootstrap {N_BOOT:,}  จัดกลุ่มตาม employment_episode_id")

# ---------------------------------------------------------------- paired cluster bootstrap
rng = np.random.default_rng(SEED)
picks = [np.concatenate([idx_by_ep[i] for i in rng.integers(0, n_ep, n_ep)]) for _ in range(N_BOOT)]
usable = [ix for ix in picks if y[ix].sum() > 0]
print(f"รอบที่ใช้ได้ (มีคลาสบวกอย่างน้อย 1 แถว) {len(usable):,}\n")

rows, dist = [], {}
for cal in SCORES:
    for mid, mname in name_of.items():
        a, b = P[(mid, "no_smote", cal)], P[(mid, "smote", cal)]
        ap_a, ap_b = average_precision_score(y, a), average_precision_score(y, b)
        da, db, dd = [], [], []
        for ix in usable:
            yy = y[ix]
            va_ = average_precision_score(yy, a[ix])
            vb_ = average_precision_score(yy, b[ix])
            da.append(va_); db.append(vb_); dd.append(vb_ - va_)
        da, db, dd = np.array(da), np.array(db), np.array(dd)
        lo_d, hi_d = np.percentile(dd, [2.5, 97.5])
        lo_a, hi_a = np.percentile(da, [2.5, 97.5])
        lo_b, hi_b = np.percentile(db, [2.5, 97.5])
        rows.append({
            "การปรับเทียบ": cal, "แบบจำลอง": mname,
            "AP no-SMOTE": round(ap_a, 5), "AP SMOTE": round(ap_b, 5),
            "ผลต่าง": round(ap_b - ap_a, 5),
            "ผลต่าง CI ล่าง": round(float(lo_d), 5), "ผลต่าง CI บน": round(float(hi_d), 5),
            "ความกว้าง CI ผลต่าง": round(float(hi_d - lo_d), 5),
            "สัดส่วนรอบที่ SMOTE สูงกว่า (%)": round(float((dd > 0).mean() * 100), 1),
            "CI ผลต่างไม่คร่อมศูนย์": bool(lo_d > 0 or hi_d < 0),
            "CI แยกของ no-SMOTE": f"[{lo_a:.4f}, {hi_a:.4f}]",
            "CI แยกของ SMOTE": f"[{lo_b:.4f}, {hi_b:.4f}]",
            "ความกว้าง CI แยก (เฉลี่ย)": round(float(((hi_a - lo_a) + (hi_b - lo_b)) / 2), 5),
            "ช่วงทับซ้อนกันหรือไม่": bool(not (hi_a < lo_b or hi_b < lo_a)),
        })
        dist[f"{cal}|{mname}"] = dd
        if cal == "platt":
            print(f"   {mname:<22} ผลต่าง {ap_b - ap_a:+.5f}  "
                  f"CI [{lo_d:+.5f}, {hi_d:+.5f}]  กว้าง {hi_d - lo_d:.5f}  "
                  f"SMOTE สูงกว่าใน {(dd > 0).mean() * 100:.1f}% ของรอบ  "
                  f"{'ไม่คร่อมศูนย์' if lo_d > 0 else 'คร่อมศูนย์'}")

res = pd.DataFrame(rows)
res.to_csv(OUT / "01_paired_bootstrap_ap.csv", index=False, encoding="utf-8-sig")

print("\nเทียบความกว้างของช่วงความเชื่อมั่น (การปรับเทียบด้วย Platt)")
p = res[res["การปรับเทียบ"] == "platt"]
for _, r in p.iterrows():
    print(f"   {r['แบบจำลอง']:<22} ของผลต่าง {r['ความกว้าง CI ผลต่าง']:.5f}   "
          f"ของแต่ละแขนแยกกัน {r['ความกว้าง CI แยก (เฉลี่ย)']:.5f}   "
          f"แคบกว่า {r['ความกว้าง CI แยก (เฉลี่ย)'] / r['ความกว้าง CI ผลต่าง']:.1f} เท่า")

# ---------------------------------------------------------------- นับเหตุการณ์ที่สังเกตได้จริง
raw = pd.read_parquet(DATA / "employee_month_features.parquet")
ok = (raw.complete_followup_90d & raw.proactive_prediction_eligible
      & ~raw.competing_event_90d & raw.voluntary_attrition_90d.notna())
sep = pd.read_parquet(DATA / "separation_events.parquet")
vol = sep[sep.separation_type == "VOLUNTARY_RESIGNATION"]

cnt = []
for split in ("train", "validation"):
    s = raw[ok & (raw.official_split == split)]
    pos = s[s.voluntary_attrition_90d == 1]
    cnt.append({
        "ชุดข้อมูล": split,
        "แถวทั้งหมด": len(s),
        "แถวคลาสบวก": len(pos),
        "เหตุการณ์ลาออกที่ไม่ซ้ำ (episode)": pos.employment_episode_id.nunique(),
        "แถวคลาสบวกต่อ 1 เหตุการณ์": round(len(pos) / pos.employment_episode_id.nunique(), 2),
        "แถวคลาสบวกหลัง SMOTE": int((s.voluntary_attrition_90d == 0).sum()) if split == "train" else len(pos),
        "เหตุการณ์หลัง SMOTE": pos.employment_episode_id.nunique(),
    })
ev = pd.DataFrame(cnt)
ev.to_csv(OUT / "02_observed_events.csv", index=False, encoding="utf-8-sig")
print("\n" + "-" * 78)
print("จำนวนเหตุการณ์ลาออกที่สังเกตได้จริง เทียบกับจำนวนแถว")
print("-" * 78)
print(ev.to_string(index=False))

tr_pos = raw[ok & (raw.official_split == "train") & (raw.voluntary_attrition_90d == 1)]
n_ev_tr = tr_pos.employment_episode_id.nunique()
n_syn = int((raw[ok & (raw.official_split == "train")].voluntary_attrition_90d == 0).sum()) - len(tr_pos)
print(f"\nชุดฝึก: แถวคลาสบวก {len(tr_pos)} แถว มาจากเหตุการณ์ลาออก {n_ev_tr} เหตุการณ์")
print(f"        SMOTE เพิ่มแถวอีก {n_syn:,} แถว แต่จำนวนเหตุการณ์ยังเท่าเดิมที่ {n_ev_tr} เหตุการณ์")

summary = {
    **provenance("analysis/16_paired_bootstrap.py", DATA, seed=SEED,
                 extra_files={"predictions_validation": SRC / "05_predictions_validation.parquet"},
                 randomness_note="การสุ่ม episode ใช้ numpy default_rng(seed) ชุดเดียว "
                                 "และใช้ดัชนีชุดเดียวกันกับทั้งสองแขนในทุกรอบ จึงเป็นการเทียบแบบจับคู่"),
    "addresses": "R11 หัวข้อ การประเมินความไม่แน่นอน (เอกสารข้อเสนอแนะ 2 ธ.ค. 2569 หน้า 9)",
    "method": {
        "type": "paired cluster bootstrap",
        "cluster_unit": "employment_episode_id",
        "n_boot": N_BOOT, "n_usable": len(usable), "seed": SEED,
        "pairing": "สุ่ม episode ชุดเดียวกันให้ทั้งสองแขน แล้วคำนวณ Average Precision "
                   "ของทั้งสองแขนบนแถวชุดเดียวกัน ก่อนหาผลต่าง",
        "source": "reports/fold_correct_2026-12-03/05_predictions_validation.parquet",
        "models_refit": False,
    },
    "results": rows,
    "observed_events": cnt,
    "statement_required_by_r11": (
        f"แถวคลาสบวกในชุดฝึกมี {len(tr_pos)} แถว ซึ่งมาจากเหตุการณ์ลาออกโดยสมัครใจเพียง "
        f"{n_ev_tr} เหตุการณ์ เนื่องจากพนักงานหนึ่งคนปรากฏได้หลายเดือนภายในช่วง 90 วันก่อนพ้นสภาพ "
        f"การทำ SMOTE เพิ่มแถวสำหรับฝึกอีก {n_syn:,} แถว แต่ไม่ได้เพิ่มจำนวนเหตุการณ์ที่สังเกตได้จริง "
        f"ซึ่งยังคงเป็น {n_ev_tr} เหตุการณ์เท่าเดิม ดังนั้นแถวคลาสบวกระดับ employee-month "
        f"และแถวที่ SMOTE สร้างขึ้น จึงไม่ใช่จำนวนเหตุการณ์ลาออกอิสระ"),
    "test_touched": False,
}
(OUT / "03_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nบันทึก -> reports/paired_bootstrap_2026-12-03/  (3 ไฟล์)")
print("ชุด test ไม่ถูกเปิดใช้")
