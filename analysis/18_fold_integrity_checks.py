"""ตรวจความถูกต้องของ fold ตามแผนสามสัปดาห์ของอาจารย์ (4 ธ.ค. 2569 หน้า 4 สัปดาห์ที่ 1)

checklist ข้อ 1.8  ไม่มีรหัสแถวซ้ำระหว่าง fit กับ OOF ภายใน fold เดียวกัน
checklist ข้อ 1.9  label ของช่วงฝึกพร้อมใช้ก่อนช่วงทำนาย

สคริปต์นี้ไม่ฝึกแบบจำลอง อ่านไฟล์รหัสแถวของแต่ละ fold ที่สคริปต์ 14 บันทึกไว้
(reports/fold_correct_2026-12-03/02_fold_row_ids.csv) แล้วตรวจกับข้อมูลต้นทาง

ข้อ 1.8  ตรวจสามระดับ
  - รหัสแถว (source_row_id) ที่อยู่ทั้งใน fit และ OOF ของ fold เดียวกัน ต้องเป็น 0
  - คู่ (employment_episode_id, reference_date) ที่ซ้ำกัน ต้องเป็น 0
    (กันกรณีรหัสแถวต่างกันแต่เป็นแถวเดียวกันจริง)
  - จำนวน episode ที่อยู่ทั้งสองฝั่ง แสดงไว้เพื่ออ่านประกอบเท่านั้น ไม่ใช่การรั่ว
    เพราะการแบ่งตามเวลาทำให้คนเดิมปรากฏในเดือนก่อนและเดือนหลังได้ตามปกติ
  ตรวจคู่ official train กับ validation ที่ใช้ตอน final refit ด้วย

ข้อ 1.9  label ของแถวฝึกรู้ได้แล้วหรือยัง ณ เวลาทำนายแถวแรกของช่วงถัดไป
  เวลาตัด (cutoff) = ปลายวันของ reference date แรกในช่วงทำนาย
  (สิ้นวัน 23:59:59 UTC ตามกติกา _reference_timestamp ของ feature mart)
  แถวฝึกหนึ่งแถวพร้อมใช้เมื่อครบทั้งสองเงื่อนไข
    (ก) ช่วงติดตาม 90 วันจบแล้ว  reference_date + 90 วัน <= cutoff
    (ข) ถ้า episode นั้นมีเหตุการณ์พ้นสภาพที่วันทำงานวันสุดท้ายอยู่ในช่วง 90 วัน
        เหตุการณ์ต้องถูกบันทึกแล้ว  recorded_at <= cutoff
  เงื่อนไข (ข) จำเป็นเพราะ label ในชุดข้อมูลตัดสินจากสิ่งที่บันทึกไว้จนถึง
  observation_end_date (2024-03-31) ไม่ใช่ ณ เวลาที่ทำนาย ถ้าเหตุการณ์บันทึกหลัง cutoff
  ผู้ที่ฝึกแบบจำลองในวันนั้นจะยังไม่รู้ว่าแถวนั้นเป็นบวก

รันจากรากของ repo:  .\\.venv\\Scripts\\python.exe analysis\\18_fold_integrity_checks.py
ไม่แตะชุด test
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import provenance  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "S01-mini"
FOLD_ROWS = REPO / "reports" / "fold_correct_2026-12-03" / "02_fold_row_ids.csv"
FOLD_MANIFEST = REPO / "reports" / "fold_correct_2026-12-03" / "01_fold_manifest.csv"
OUT = REPO / "reports" / "week1_checks_2026-12-27"
OUT.mkdir(parents=True, exist_ok=True)

HORIZON_DAYS = 90
LABEL, SPLIT, EPISODE, REFDATE = ("voluntary_attrition_90d", "official_split",
                                  "employment_episode_id", "reference_date")


def end_of_day(d) -> pd.Timestamp:
    """ปลายวันแบบเดียวกับ _reference_timestamp ใน feature_mart.py"""
    return pd.Timestamp(d, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)


# ---------------------------------------------------------------------
# 1) โหลดข้อมูลต้นทาง แล้วสร้างชุด train / validation แบบเดียวกับสคริปต์ 14
# ---------------------------------------------------------------------
raw = pd.read_parquet(DATA / "employee_month_features.parquet")
raw = raw.reset_index().rename(columns={"index": "source_row_id"})
eligible = (raw.complete_followup_90d & raw.proactive_prediction_eligible
            & ~raw.competing_event_90d & raw[LABEL].notna())
df = raw[eligible & raw[SPLIT].isin(["train", "validation"])].copy()
df["ref"] = pd.to_datetime(df[REFDATE])
tr, va = df[df[SPLIT] == "train"], df[df[SPLIT] == "validation"]
print(f"train {len(tr):,} แถว / validation {len(va):,} แถว (test ไม่ถูกโหลด)")

sep = pd.read_parquet(DATA / "separation_events.parquet")
assert not sep[EPISODE].duplicated().any(), "พบ episode ที่มีเหตุการณ์พ้นสภาพมากกว่าหนึ่งครั้ง"
sep["lwd"] = pd.to_datetime(sep["last_working_date"])
sep = sep[[EPISODE, "separation_event_id", "separation_type", "lwd", "recorded_at"]]

fr = pd.read_csv(FOLD_ROWS, encoding="utf-8-sig")
fm = pd.read_csv(FOLD_MANIFEST, encoding="utf-8-sig")

# ไฟล์รหัสแถวต้องชี้ไปยังแถว train จริงทุกแถว และ label ต้องตรงกับข้อมูลต้นทาง
src = tr.set_index("source_row_id")
missing = set(fr.source_row_id) - set(src.index)
assert not missing, f"มีรหัสแถวในไฟล์ fold ที่ไม่ใช่แถว train: {len(missing)}"
assert (src.loc[fr.source_row_id, LABEL].to_numpy(int) == fr[LABEL].to_numpy(int)).all()
assert (src.loc[fr.source_row_id, EPISODE].to_numpy() == fr[EPISODE].to_numpy()).all()

# ---------------------------------------------------------------------
# 2) ข้อ 1.8 — แถวซ้ำระหว่าง fit กับ OOF
# ---------------------------------------------------------------------
def overlap_row(name, fit_df, oof_df, fit_role, oof_role):
    fit_ids, oof_ids = set(fit_df.source_row_id), set(oof_df.source_row_id)
    fit_keys = set(zip(fit_df[EPISODE], fit_df[REFDATE].astype(str)))
    oof_keys = set(zip(oof_df[EPISODE], oof_df[REFDATE].astype(str)))
    fit_ep, oof_ep = set(fit_df[EPISODE]), set(oof_df[EPISODE])
    fit_dates = pd.to_datetime(fit_df[REFDATE])
    oof_dates = pd.to_datetime(oof_df[REFDATE])
    return {
        "check": name, "fit_role": fit_role, "scored_role": oof_role,
        "fit_rows": len(fit_df), "fit_unique_row_ids": len(fit_ids),
        "scored_rows": len(oof_df), "scored_unique_row_ids": len(oof_ids),
        "duplicate_row_ids_within_fit": len(fit_df) - len(fit_ids),
        "duplicate_row_ids_within_scored": len(oof_df) - len(oof_ids),
        "row_ids_in_both": len(fit_ids & oof_ids),
        "episode_month_pairs_in_both": len(fit_keys & oof_keys),
        "fit_date_max": fit_dates.max().date(), "scored_date_min": oof_dates.min().date(),
        "dates_strictly_ordered": bool(fit_dates.max() < oof_dates.min()),
        "episodes_in_both_info_only": len(fit_ep & oof_ep),
    }


ov = []
for k in sorted(fr.fold.unique()):
    f = fr[fr.fold == k]
    ov.append(overlap_row(f"fold {k}", f[f.role == "fit"], f[f.role == "oof"], "fit", "oof"))
ov.append(overlap_row("final refit", tr, va, "official train", "official validation"))
ov = pd.DataFrame(ov)
ov.to_csv(OUT / "01_fit_oof_overlap.csv", index=False, encoding="utf-8-sig")
print("\nข้อ 1.8 — แถวซ้ำระหว่าง fit กับแถวที่ถูกทำนาย")
print(ov[["check", "fit_rows", "scored_rows", "row_ids_in_both",
          "episode_month_pairs_in_both", "dates_strictly_ordered",
          "episodes_in_both_info_only"]].to_string(index=False))

# ---------------------------------------------------------------------
# 3) ข้อ 1.9 — label ของแถวฝึกพร้อมใช้ก่อนช่วงทำนาย
# ---------------------------------------------------------------------
def readiness(name, fit_df, scored_df):
    cutoff_date = pd.to_datetime(scored_df[REFDATE]).min()
    cutoff = end_of_day(cutoff_date)
    x = fit_df[["source_row_id", EPISODE, REFDATE, LABEL]].copy()
    x["ref"] = pd.to_datetime(x[REFDATE])
    x["horizon_end"] = x["ref"] + pd.Timedelta(days=HORIZON_DAYS)
    x = x.merge(sep, on=EPISODE, how="left")
    x["event_in_horizon"] = (x["lwd"] > x["ref"]) & (x["lwd"] <= x["horizon_end"])
    x["horizon_closed"] = [end_of_day(h) <= cutoff for h in x["horizon_end"]]
    x["event_recorded"] = ~x["event_in_horizon"] | (x["recorded_at"] <= cutoff)
    x["label_ready"] = x["horizon_closed"] & x["event_recorded"]
    x["slack_days_horizon"] = (cutoff_date - x["horizon_end"]).dt.days
    rec_lag = (cutoff - x.loc[x.event_in_horizon, "recorded_at"]).dt.total_seconds() / 86400
    pos = x[x[LABEL] == 1]
    summary = {
        "check": name, "cutoff_reference_date": cutoff_date.date(),
        "cutoff_timestamp_utc": cutoff.isoformat(),
        "fit_rows": len(x), "fit_positives": int((x[LABEL] == 1).sum()),
        "latest_fit_reference_date": x["ref"].max().date(),
        "latest_horizon_end": x["horizon_end"].max().date(),
        "min_slack_days_horizon_to_cutoff": int(x["slack_days_horizon"].min()),
        "rows_horizon_not_closed": int((~x.horizon_closed).sum()),
        "rows_with_event_in_horizon": int(x.event_in_horizon.sum()),
        "latest_event_recorded_at": (x.loc[x.event_in_horizon, "recorded_at"].max().isoformat()
                                     if x.event_in_horizon.any() else None),
        "min_days_event_recorded_before_cutoff": (round(float(rec_lag.min()), 2)
                                                  if len(rec_lag) else None),
        "rows_event_not_yet_recorded": int((~x.event_recorded).sum()),
        "positives_with_event_in_horizon": int(pos.event_in_horizon.sum()),
        "rows_label_not_ready": int((~x.label_ready).sum()),
        "all_labels_ready": bool(x.label_ready.all()),
    }
    detail = x.loc[x.event_in_horizon, ["source_row_id", EPISODE, REFDATE, LABEL,
                                        "separation_event_id", "separation_type", "lwd",
                                        "recorded_at", "horizon_end"]].copy()
    detail.insert(0, "check", name)
    detail["cutoff_timestamp_utc"] = cutoff
    detail["recorded_before_cutoff"] = detail["recorded_at"] <= cutoff
    return summary, detail


rd, details = [], []
for k in sorted(fr.fold.unique()):
    f = fr[fr.fold == k]
    s, d = readiness(f"fold {k}", f[f.role == "fit"], f[f.role == "oof"])
    rd.append(s); details.append(d)
s, d = readiness("final refit", tr, va)
rd.append(s); details.append(d)
rd = pd.DataFrame(rd)
rd.to_csv(OUT / "02_label_readiness.csv", index=False, encoding="utf-8-sig")
det = pd.concat(details)
for c in ("lwd", "horizon_end"):
    det[c] = det[c].dt.date
det["recorded_at"] = det["recorded_at"].dt.strftime("%Y-%m-%d %H:%M:%S")
det["cutoff_timestamp_utc"] = det["cutoff_timestamp_utc"].dt.strftime("%Y-%m-%d %H:%M:%S")
det = det.rename(columns={"lwd": "last_working_date"})
det.to_csv(OUT / "03_label_readiness_events.csv", index=False, encoding="utf-8-sig")
print("\nข้อ 1.9 — label ของแถวฝึกพร้อมใช้ก่อนช่วงทำนาย")
print(rd[["check", "cutoff_reference_date", "latest_horizon_end",
          "min_slack_days_horizon_to_cutoff", "rows_with_event_in_horizon",
          "min_days_event_recorded_before_cutoff", "rows_label_not_ready"]].to_string(index=False))

# fold manifest เดิมต้องสอดคล้องกับที่ตรวจได้
for k, row in fm.set_index("fold").iterrows():
    r = ov[ov.check == f"fold {k}"].iloc[0]
    assert r.fit_rows == row.fit_rows and r.scored_rows == row.oof_rows
    assert row.rows_in_both_fit_and_oof == r.row_ids_in_both

ok_18 = bool((ov.row_ids_in_both == 0).all() and (ov.episode_month_pairs_in_both == 0).all()
             and (ov.duplicate_row_ids_within_fit == 0).all()
             and (ov.duplicate_row_ids_within_scored == 0).all()
             and ov.dates_strictly_ordered.all())
ok_19 = bool(rd.all_labels_ready.all())
summary = {
    "checklist": {"1.8_no_fit_oof_duplicate_rows": ok_18,
                  "1.9_train_labels_ready_before_prediction": ok_19},
    "source_files": {"fold_row_ids": str(FOLD_ROWS.relative_to(REPO)).replace("\\", "/"),
                     "fold_manifest": str(FOLD_MANIFEST.relative_to(REPO)).replace("\\", "/")},
    "definitions": {
        "cutoff": "ปลายวัน (23:59:59 UTC) ของ reference date แรกในช่วงที่ถูกทำนาย",
        "label_ready": "reference_date + 90 วัน <= cutoff และถ้ามีเหตุการณ์พ้นสภาพที่ "
                       "last_working_date อยู่ในช่วง 90 วัน ต้องมี recorded_at <= cutoff",
        "episodes_in_both": "ข้อมูลประกอบเท่านั้น ไม่ใช่การรั่ว คนเดิมปรากฏได้ทั้งเดือนก่อนและเดือนหลัง",
    },
    "overlap": json.loads(ov.to_json(orient="records", date_format="iso")),
    "label_readiness": json.loads(rd.to_json(orient="records", date_format="iso")),
    "test_touched": False,
    "provenance": provenance("analysis/18_fold_integrity_checks.py", DATA, seed=None,
                             extra_files={"fold_row_ids": FOLD_ROWS,
                                          "fold_manifest": FOLD_MANIFEST},
                             randomness_note="ไม่มีการสุ่ม"),
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str),
                                  encoding="utf-8")
print(f"\nข้อ 1.8 ผ่าน: {ok_18}   ข้อ 1.9 ผ่าน: {ok_19}")
print("บันทึก -> reports/week1_checks_2026-12-27/  ชุด test ไม่ถูกเปิดใช้")
