# คู่มือย้ายเครื่องและเก็บงานขึ้น Git

คู่มือนี้ใช้เมื่อ (1) ต้องย้ายงานไปเครื่องใหม่ (2) เครื่องเดิมเสีย หรือ (3) ต้องการตรวจว่าผลทำซ้ำได้
ทุกคำสั่งใช้ PowerShell บน Windows และรันจากรากของ repo

เทียบกับงาน PHP ที่คุ้นเคย: Git เก็บ "ซอร์สโค้ด + ผลลัพธ์ที่เป็นไฟล์เล็ก" ส่วน `.venv` เทียบได้กับโฟลเดอร์ `vendor/` ของ Composer
ไม่ต้องเก็บขึ้น Git เพราะสร้างใหม่ได้จากไฟล์รายการ package

---

## 1. อะไรอยู่ใน Git และอะไรไม่อยู่

| สิ่งของ | อยู่ใน Git | ถ้าเครื่องเสีย กู้อย่างไร |
|---|---|---|
| สคริปต์ `analysis/` | ใช่ | clone ใหม่ |
| ผลลัพธ์ `reports/` และ `experiments/` (CSV, JSON, PNG, PDF, parquet ของผล) | ใช่ | clone ใหม่ |
| ร่างเล่ม `docs/thesis/` และรูป | ใช่ | clone ใหม่ |
| ข้อเสนอแนะอาจารย์ `docs/advisor_feedback/` และ `docs/research_log.md` | ใช่ | clone ใหม่ |
| `CLAUDE.md` (คู่มือสำหรับ Claude Code) | ใช่ | clone ใหม่ |
| ข้อมูล `data/S01-mini/*.parquet` | **ไม่** (`.gitignore` ตัด `*.parquet`) | สร้างใหม่ด้วย generator (ข้อ 4) ได้ข้อมูลเดิมทุกไบต์ |
| ข้อมูล `data/S01-standard/` | **ไม่** | สร้างใหม่ด้วย `analysis\generate_standard.ps1` |
| `.venv/` | **ไม่** | สร้างใหม่ (ข้อ 3) |
| `docs_ake/` (โครงร่าง ร่างเล่ม เล่มของรุ่นพี่) | **ไม่** (ตั้งใจตัดออก) | **ต้องสำรองเองแยกต่างหาก** (ข้อ 2) |
| ประวัติการคุยกับ Claude และ memory | **ไม่** (อยู่ใน `C:\Users\<ชื่อ>\.claude\`) | สรุปสำคัญอยู่ใน `CLAUDE.md` และ `docs/research_log.md` แล้ว |

**ทำไม `docs_ake/` ไม่ขึ้น Git:** มีเล่มของรุ่นพี่ซึ่งเป็นงานของคนอื่น และร่างเล่มที่ยังแก้อยู่ ไม่ควรอยู่ใน repo ที่อาจแชร์กับอาจารย์

---

## 2. ก่อนย้ายเครื่อง (ทำบนเครื่องเดิม)

### 2.1 ส่งงานขึ้น GitHub

ดูว่ามี commit ที่ยังไม่ได้ push กี่ตัว

```powershell
git status
```

```powershell
git log origin/is/progress-2026-09-19..HEAD --oneline
```

ถ้ามีรายการ ให้ push

```powershell
git push origin is/progress-2026-09-19
```

### 2.2 สำรอง `docs_ake/`

คัดลอกโฟลเดอร์ `docs_ake/` ไปเก็บที่ Google Drive, OneDrive หรือ USB
ไฟล์สำคัญที่สุดคือ `FN_IS_2026_01.docx` (ร่างเล่ม) และ `Proposal_IS.pdf` (โครงร่างฉบับอนุมัติ)

### 2.3 (ทางเลือก) สำรองข้อมูลที่สร้างแล้ว

ไม่จำเป็น เพราะสร้างใหม่ได้ แต่ถ้าต้องการประหยัดเวลา คัดลอก `data/` ไปด้วย (S01-standard ใช้เวลาสร้างนาน)

---

## 3. ตั้งค่าเครื่องใหม่

### 3.1 ติดตั้งโปรแกรมพื้นฐาน

```powershell
winget install Python.Python.3.12
```

```powershell
winget install Git.Git
```

ปิดแล้วเปิด PowerShell ใหม่ ตรวจรุ่น

```powershell
python --version
```

### 3.2 ดึงงานจาก GitHub

```powershell
git clone https://github.com/puket/opensynhr-bench.git
```

```powershell
cd opensynhr-bench
```

```powershell
git checkout is/progress-2026-09-19
```

ตั้ง remote ของอาจารย์ไว้สำหรับดึงอัปเดต benchmark

```powershell
git remote add upstream https://github.com/pmeesad/opensynhr-bench.git
```

### 3.3 สร้าง virtual environment และติดตั้ง package

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r analysis\requirements-analysis.txt
```

บรรทัดแรกสร้าง `.venv` บรรทัดที่สองติดตั้ง benchmark ของอาจารย์ในโหมดแก้ไขได้ (คำสั่ง `opensynhr` จะใช้ได้)
บรรทัดที่สามติดตั้ง package รุ่นเดียวกับที่ใช้ทำผลในรายงาน

### 3.4 วางไฟล์ `docs_ake/` คืน

คัดลอกโฟลเดอร์ที่สำรองไว้ในข้อ 2.2 มาไว้ที่รากของ repo

---

## 4. สร้างข้อมูลใหม่และยืนยันว่าตรงของเดิม

generator ใช้ seed คงที่ จึงได้ข้อมูลเดิมทุกไบต์ รัน 6 คำสั่งตามลำดับ (ใช้เวลาไม่กี่นาที)

```powershell
.\.venv\Scripts\opensynhr.exe generate-population --config configs/generator/population_mini.yaml --output-dir data/S01-mini
```

```powershell
.\.venv\Scripts\opensynhr.exe generate-organization-history --episodes data/S01-mini/employment_episode.parquet --config configs/generator/organization_history_mini.yaml --output-dir data/S01-mini
```

```powershell
.\.venv\Scripts\opensynhr.exe generate-attendance --episodes data/S01-mini/employment_episode.parquet --organization-history data/S01-mini/organization_history.parquet --config configs/generator/attendance_mini.yaml --output-dir data/S01-mini
```

```powershell
.\.venv\Scripts\opensynhr.exe generate-separations --episodes data/S01-mini/employment_episode.parquet --attendance data/S01-mini/attendance_daily.parquet --config configs/generator/separation_mini.yaml --output-dir data/S01-mini
```

```powershell
.\.venv\Scripts\opensynhr.exe build-feature-mart --episodes data/S01-mini/employment_episode.parquet --attendance data/S01-mini/attendance_daily.parquet --organization-history data/S01-mini/organization_history.parquet --separations data/S01-mini/separation_events.parquet --config configs/generator/feature_mart_mini.yaml --output-dir data/S01-mini
```

**ห้ามสร้าง manifest ใหม่** เพราะ `generation_manifest.json` ใน Git คือหลักฐานต้นฉบับ ให้ตรวจเทียบแทน

```powershell
.\.venv\Scripts\opensynhr.exe verify-generation-manifest --manifest data/S01-mini/generation_manifest.json --dataset-dir data/S01-mini --config configs/generator/generation_manifest_mini.yaml --repo-root . --report data/S01-mini/verification_report.json
```

ต้องได้ `verified: true` ถ้าไม่ได้ แปลว่ารุ่นของ package ต่างจากเดิม ให้ตรวจข้อ 3.3 อีกครั้ง

ถ้าต้องการชุด standard ด้วย

```powershell
.\analysis\generate_standard.ps1
```

---

## 5. ตรวจว่าผลทำซ้ำได้

### 5.1 รันการตรวจรอบแรก (ขั้น 0–3)

```powershell
.\analysis\run_all.ps1
```

ใช้เวลาประมาณ 1 นาที ตรวจ manifest แล้วรันสคริปต์ 01–03

### 5.2 รัน pipeline หลักที่ใช้ในรายงานฉบับแก้ไข

```powershell
.\.venv\Scripts\python.exe analysis\14_fold_correct_pipeline.py
```

```powershell
.\.venv\Scripts\python.exe analysis\15_split_order_corrected.py
```

```powershell
.\.venv\Scripts\python.exe analysis\16_paired_bootstrap.py
```

16 ต้องรันหลัง 14 เพราะใช้ไฟล์ทำนายของ 14

### 5.3 เทียบกับผลใน Git

```powershell
git status
```

ถ้าไฟล์ CSV ใน `reports/` ไม่ขึ้นว่าถูกแก้ แปลว่าผลตรงของเดิม
ไฟล์ JSON ที่มีเวลาและ commit จะเปลี่ยนเสมอ เป็นเรื่องปกติ ดูเฉพาะไฟล์ CSV

### 5.4 สร้างรูปประกอบเล่ม

```powershell
.\.venv\Scripts\python.exe analysis\thesis_figures.py
```

---

## 6. ข้อห้ามและข้อควรระวัง

1. **ห้ามรัน `analysis\04_tuning_cv.py` ซ้ำ** สคริปต์นี้ต่อท้ายผลลง `experiments/runs.csv` ถ้ารันซ้ำ บันทึกรอบ R1 จะซ้ำ ถ้าจำเป็นต้องจูนใหม่ให้ตั้งเป็นรอบ R2 ตามข้อตกลงใน `CLAUDE.md` หมวด 6.1
2. **ห้ามรัน `scripts\apply_phase0_patch.ps1` และ `configure_private_repo.ps1`** เป็นสคริปต์ฝั่งอาจารย์
3. **ห้ามแก้ไฟล์ใน `src/opensynhr/` และ `configs/`** เป็นของ benchmark ของอาจารย์
4. **ชุด test ยังล็อก** ห้ามรันโค้ดที่คำนวณตัวชี้วัดบน test จนกว่าจะถึงขั้นประเมินครั้งสุดท้าย
5. ไฟล์ `.ps1` ที่มีภาษาไทยต้องบันทึกเป็น **UTF-8 with BOM** ไม่เช่นนั้น Windows PowerShell 5.1 อ่านไม่ได้
6. ถ้าเปิด PowerShell เองและอยากพิมพ์ `python` หรือ `opensynhr` สั้นๆ ให้ activate ก่อน: `.\.venv\Scripts\Activate.ps1`

---

## 7. การทำงานประจำวันกับ Git

ดูว่าแก้อะไรไปบ้าง

```powershell
git status
```

เก็บงานเป็น commit (เลือกไฟล์ที่จะเก็บ แล้วเขียนข้อความอธิบาย)

```powershell
git add analysis docs reports
```

```powershell
git commit -m "อธิบายสั้นๆ ว่าแก้อะไร"
```

ส่งขึ้น GitHub

```powershell
git push origin is/progress-2026-09-19
```

**ไม่ควร commit:** `docs_ake/`, `data/*.parquet`, `.venv/`, ไฟล์ `~$*.docx` ที่ Word สร้างตอนเปิดไฟล์

ดึงอัปเดต benchmark จากอาจารย์ (ทำเมื่ออาจารย์แจ้งว่ามีรุ่นใหม่เท่านั้น และควรถามก่อนว่ากระทบข้อมูลหรือไม่)

```powershell
git fetch upstream
```

---

## 8. แผนที่ของโปรเจกต์

| ต้องการหา | ดูที่ |
|---|---|
| ภาพรวมโปรเจกต์ ข้อตกลง กฎเหล็ก | `CLAUDE.md` |
| ลำดับเหตุการณ์ทั้งหมดและงานค้าง | `docs/research_log.md` |
| ร่างเนื้อหาเล่ม | `docs/thesis/00_README.md` |
| ข้อเสนอแนะอาจารย์ | `docs/advisor_feedback/` |
| วิธีรันสคริปต์ (สำหรับอาจารย์) | `analysis/README.md` |
| รายงานที่ส่งอาจารย์ | `reports/*.pdf` |
