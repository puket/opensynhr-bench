"""เปิดดูโครงสร้างและเนื้อข้อมูลของ dataset (S01-mini หรือ S01-standard)

วิธีใช้ (รันจากรากของ repo):
    .\\.venv\\Scripts\\python.exe analysis\\explore_data.py                           # โครงสร้างทุกตารางของ mini
    .\\.venv\\Scripts\\python.exe analysis\\explore_data.py --excel                   # ส่งออก Excel เปิดดูเองได้
    .\\.venv\\Scripts\\python.exe analysis\\explore_data.py --dataset S01-standard --excel
    .\\.venv\\Scripts\\python.exe analysis\\explore_data.py --table attendance_daily --rows 50
    .\\.venv\\Scripts\\python.exe analysis\\explore_data.py --episode E000000012      # ดูพนักงาน 1 คนทุกตาราง

ไฟล์ .parquet เปิดด้วย Excel โดยตรงไม่ได้ ต้องใช้ --excel แปลงก่อน
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ATT_SAMPLE = 100_000          # attendance_daily มีหลายแสนถึงสิบกว่าล้านแถว ส่งออก Excel แค่บางส่วน
ROW_CAP = 200_000             # ตารางอื่นก็จำกัดไม่ให้ไฟล์ Excel ใหญ่เกินเปิดไหว

TABLES = [
    ("employee_master", "ข้อมูลพนักงาน 1 คน 1 แถว (ไม่มีข้อมูลระบุตัวตน)"),
    ("employment_episode", "ช่วงการจ้างงาน 1 ช่วง 1 แถว — 1 คนมีได้หลายช่วงถ้าถูกจ้างซ้ำ"),
    ("organization_history", "ประวัติแผนก/ตำแหน่ง/กะ แบบ effective-dated (SCD Type 2)"),
    ("attendance_daily", "บันทึกเวลารายวัน 1 คน-1 วัน 1 แถว"),
    ("separation_events", "เหตุการณ์พ้นสภาพ 1 ช่วงการจ้างที่ปิดแล้ว 1 แถว"),
    ("employee_month_features", "*** ตารางที่ใช้สร้างโมเดลจริง *** 1 คน-1 เดือน 1 แถว"),
    ("official_splits", "เดือนไหนอยู่ชุด train/validation/test"),
]

ap = argparse.ArgumentParser(description="สำรวจข้อมูลชุด benchmark")
ap.add_argument("--dataset", default="S01-mini", help="ชื่อโฟลเดอร์ใน data/ เช่น S01-mini หรือ S01-standard")
ap.add_argument("--excel", action="store_true", help="ส่งออกเป็นไฟล์ Excel")
ap.add_argument("--table", help="ดูเฉพาะตารางนี้ พร้อมข้อมูลตัวอย่าง")
ap.add_argument("--rows", type=int, default=20, help="จำนวนแถวตัวอย่างที่แสดง")
ap.add_argument("--episode", help="ดูข้อมูลของ employment_episode_id นี้ในทุกตาราง")
a = ap.parse_args()

DATA = REPO / "data" / a.dataset
OUT_XLSX = REPO / "reports" / f"dataset_{a.dataset}_explorer.xlsx"
if not DATA.is_dir():
    raise SystemExit(f"ไม่พบโฟลเดอร์ข้อมูล: {DATA}")
print(f"ชุดข้อมูล: {a.dataset}  ->  {DATA}")

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
load = lambda n: pd.read_parquet(DATA / f"{n}.parquet")


def schema_rows(name: str, d: pd.DataFrame) -> list[dict]:
    out = []
    for c in d.columns:
        s = d[c]
        out.append({
            "ตาราง": name, "ฟิลด์": c, "ชนิดข้อมูล": str(s.dtype),
            "จำนวนแถว": len(d), "ไม่ว่าง": int(s.notna().sum()),
            "ว่าง %": round(s.isna().mean() * 100, 2),
            "ค่าไม่ซ้ำ": int(s.nunique(dropna=True)),
            "ตัวอย่างค่า": str(s.dropna().iloc[0])[:40] if s.notna().any() else "",
        })
    return out


# ---------- ดูพนักงานรายคน ----------
if a.episode:
    eid = a.episode
    print(f"\n{'='*90}\nข้อมูลทั้งหมดของ employment_episode_id = {eid}\n{'='*90}")
    epi = load("employment_episode")
    row = epi[epi.employment_episode_id == eid]
    if row.empty:
        raise SystemExit(f"ไม่พบ {eid} (ตัวอย่างที่มี: {', '.join(epi.employment_episode_id.head(3))})")
    print("\n[employment_episode]"); print(row.to_string(index=False))
    pid = row.iloc[0].synthetic_person_id
    print("\n[employee_master]"); print(load("employee_master").query("synthetic_person_id == @pid").to_string(index=False))
    for t, key in [("organization_history", "employment_episode_id"), ("separation_events", "employment_episode_id")]:
        d = load(t); d = d[d[key] == eid]
        print(f"\n[{t}]  {len(d)} แถว"); print(d.to_string(index=False) if len(d) else "  (ไม่มี)")
    att = load("attendance_daily"); att = att[att.employment_episode_id == eid]
    print(f"\n[attendance_daily]  {len(att)} แถว — แสดง 10 แถวแรกและ 5 แถวสุดท้าย")
    print(pd.concat([att.head(10), att.tail(5)]).to_string(index=False))
    fm = load("employee_month_features"); fm = fm[fm.employment_episode_id == eid]
    print(f"\n[employee_month_features]  {len(fm)} แถว (เดือนที่ถูกนับ)")
    print(fm.to_string(index=False))
    raise SystemExit(0)

# ---------- ดูตารางเดียว ----------
if a.table:
    d = load(a.table)
    print(f"\n{a.table}: {len(d):,} แถว x {len(d.columns)} คอลัมน์\n")
    print(pd.DataFrame(schema_rows(a.table, d)).drop(columns=["ตาราง"]).to_string(index=False))
    print(f"\n--- {a.rows} แถวแรก ---")
    print(d.head(a.rows).to_string(index=False))
    raise SystemExit(0)

# ---------- ส่งออก Excel ----------
if a.excel:
    OUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    allrows = []
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as xw:
        for name, desc in TABLES:
            d = load(name)
            allrows += schema_rows(name, d)
        pd.DataFrame(allrows).to_excel(xw, sheet_name="00_schema", index=False)
        pd.DataFrame([{"ตาราง": n, "คำอธิบาย": de, "แถว": len(load(n))} for n, de in TABLES]) \
            .to_excel(xw, sheet_name="00_tables", index=False)
        for name, _ in TABLES:
            d = load(name)
            note = ""
            cap = ATT_SAMPLE if name == "attendance_daily" else ROW_CAP
            if len(d) > cap:
                note = f" (แสดง {cap:,} แถวแรกจากทั้งหมด {len(d):,})"
                d = d.head(cap)
            # Excel ไม่รับ timezone ต้องถอดออกก่อน
            for c in d.columns:
                if str(d[c].dtype).startswith("datetime64") and "UTC" in str(d[c].dtype):
                    d[c] = d[c].dt.tz_localize(None)
            d.to_excel(xw, sheet_name=name[:31], index=False)
            print(f"  เขียนชีต {name:<30} {len(d):>8,} แถว{note}")
    print(f"\nเปิดไฟล์นี้ใน Excel ได้เลย -> {OUT_XLSX.relative_to(REPO)}")
    raise SystemExit(0)

# ---------- พิมพ์โครงสร้างทั้งหมด (ค่าเริ่มต้น) ----------
print(f"\nDataset: S01-mini-seed20260728   ({DATA.relative_to(REPO)})\n")
for name, desc in TABLES:
    d = load(name)
    print("=" * 104)
    print(f"{name}   {len(d):,} แถว x {len(d.columns)} คอลัมน์")
    print(f"   {desc}")
    print("=" * 104)
    print(pd.DataFrame(schema_rows(name, d)).drop(columns=["ตาราง", "จำนวนแถว"]).to_string(index=False))
    print()
print("""ความสัมพันธ์ระหว่างตาราง (วิธี join)
   employee_master.synthetic_person_id  --<  employment_episode.synthetic_person_id
   employment_episode.employment_episode_id  --<  organization_history   (หลายแถวต่อช่วงการจ้าง)
                                              --<  attendance_daily       (หลายแถวต่อช่วงการจ้าง)
                                              --1  separation_events      (อย่างมาก 1 แถว)
                                              --<  employee_month_features(1 แถวต่อเดือน)
   employee_month_features.reference_date (เดือน)  --  official_splits.reference_month

คำสั่งที่ใช้ต่อได้
   --excel                      ส่งออกทุกตารางเป็นไฟล์ Excel
   --table employee_month_features   ดูตารางเดียวพร้อมตัวอย่างแถว
   --episode E000000012         ไล่ดูข้อมูลพนักงาน 1 คนครบทุกตาราง""")
