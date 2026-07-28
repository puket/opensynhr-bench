# Issue #2 — Canonical Schema Lock Patch

## จุดประสงค์

Patch นี้จัดทำเพื่อดำเนินการ Issue #2:

> Lock canonical schemas and temporal availability rules

## ไฟล์สำคัญ

- `docs/data_contracts.md`
- `docs/temporal_availability_rules.md`
- `docs/separation_taxonomy.md`
- `docs/schema_lock_record.md`
- `src/opensynhr/contracts.py`
- `schemas/*.schema.json`
- `tests/schema/test_canonical_contracts.py`
- `tests/temporal/test_temporal_contracts.py`

## ขั้นตอนติดตั้ง

1. แตก ZIP
2. คัดลอกไฟล์ทั้งหมดไปวางที่รากของ Local Repository
3. เปิด PowerShell ใน Repository
4. ติดตั้ง Dependencies หากยังไม่ได้ติดตั้ง:

```powershell
python -m pip install -e ".[dev]"
```

5. รัน:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\apply_issue2_schema_patch.ps1
```

สคริปต์จะ:

- ดึง `main` ล่าสุด
- สร้าง Branch `docs/2-lock-canonical-schemas`
- รัน Schema และ Temporal Contract Tests
- Commit และ Push
- เปิด Pull Request ที่ปิด Issue #2 เมื่อ Merge

## ก่อน Merge

ตรวจสอบและดำเนินการสองรายการ:

1. คัดลอก D-009 ถึง D-014 จาก `docs/decision_log_issue2_append.md` ไปต่อท้ายตารางใน `docs/decision_log.md`
2. ทำเครื่องหมาย Approval Checklist ใน `docs/schema_lock_record.md`

จากนั้น Commit เพิ่มใน Branch เดิม:

```powershell
git add docs/decision_log.md docs/schema_lock_record.md
git commit -m "docs: record canonical schema approval decisions"
git push
```

แล้วจึง Review และ Squash Merge Pull Request
