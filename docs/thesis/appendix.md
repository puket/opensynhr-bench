# ภาคผนวก

> แนวทางเดียวกับเล่มของรุ่นพี่: ภาคผนวก ก = ข้อมูล, ภาคผนวก ข = สภาพแวดล้อมและโค้ด
> เพิ่มภาคผนวก ค = ข้อเสนอแนะของอาจารย์และการตอบกลับ เพราะงานนี้มีการแก้ไขตามข้อเสนอแนะหลายรอบ

---

## ภาคผนวก ก ข้อมูล

### ก.1 ชุดข้อมูลและการยืนยัน

| รายการ | ค่า |
|---|---|
| Benchmark | OpenSynHR-Bench Manufacturing Attrition v1 |
| Instance | S01-mini-seed20260728 |
| ไฟล์ manifest | `data/S01-mini/generation_manifest.json` |
| ค่า hash ของ manifest | `b3cd56b3…` |
| SHA-256 ของ `employee_month_features.parquet` | `a848d186…` |
| SHA-256 ของ `official_splits.parquet` | `1862b601…` |
| ผลตรวจ | `verified: true` (`data/S01-mini/verification_report.json`) |

### ก.2 พจนานุกรมข้อมูลของตารางวิเคราะห์

| คอลัมน์ | ชนิด | บทบาท |
|---|---|---|
| employment_episode_id | ข้อความ | รหัสช่วงการจ้างงาน ใช้จัดกลุ่มใน bootstrap ห้ามนำเข้าแบบจำลอง |
| reference_date | วันที่ | วันอ้างอิง ห้ามนำเข้าแบบจำลอง |
| คุณลักษณะ 11 ตัว | ตัวเลข | ตัวแปรนำเข้า (ตารางที่ 3-3) |
| complete_followup_90d | จริง/เท็จ | ติดตามผลครบ 90 วันหรือไม่ |
| competing_event_90d | จริง/เท็จ | มีเหตุการณ์แข่งขันภายใน 90 วันหรือไม่ |
| proactive_prediction_eligible | จริง/เท็จ | ยังไม่ได้ยื่นใบลาออก ณ วันอ้างอิง |
| voluntary_attrition_90d | 1 / 0 / ว่าง | ตัวแปรผลลัพธ์ |
| official_split | ข้อความ | train / validation / test / embargo / followup ห้ามนำเข้าแบบจำลอง |

### ก.3 ตัวอย่างข้อมูล

> ใส่ภาพหน้าจอ 10 แถวแรกของ `employee_month_features` (เคยทำภาพหน้าจอ Excel ที่ล้าง filter แล้วส่งอาจารย์)
> หรือรันคำสั่ง `.\.venv\Scripts\python.exe analysis\explore_data.py` เพื่อดูตัวอย่าง

---

## ภาคผนวก ข สภาพแวดล้อมและโค้ด

### ข.1 ซอฟต์แวร์

รุ่นของ package ทั้งหมดอยู่ใน `analysis/requirements-analysis.txt`
ระบบปฏิบัติการ Windows 11, Python 3.12.10

### ข.2 สคริปต์และผลลัพธ์

| สคริปต์ | หน้าที่ | ผลลัพธ์ | ใช้ในหัวข้อ |
|---|---|---|---|
| `01_feasibility_audit.py` | ตรวจความพร้อมของข้อมูล | `reports/progress_2026-09-19/` | 3.5, 4.1 |
| `02_baseline_models.py` | แบบจำลองพื้นฐานตามสัญญา benchmark | `reports/progress_2026-09-19/` | (รอบแรก) |
| `03_bootstrap_ci_validation.py` | Go/No-Go และ CI รอบแรก | `reports/progress_2026-09-19/` | 3.5 |
| `04_tuning_cv.py` + `tuning_grid.yaml` | ปรับจูน R1 | `experiments/runs.csv`, `best_candidates_R1.json` | 3.6.2, 4.2 |
| `05_select_champion.py` | เลือก champion รอบสอบก้าวหน้า | `reports/progressive_2026-11-28/` | (ประวัติ) |
| `06_feature_study.py` | ทดสอบคุณลักษณะบน mini | `experiments/feature_study/` | (ประวัติ) |
| `07_oracle_ceiling.py` | เพดานทางทฤษฎี | `experiments/ceiling/` | 4.10.2 |
| `08_metrics_full.py` | ตัวชี้วัดครบตามตารางที่ 3 | `reports/remediation_2026-11-29/A_*` | 4.9 |
| `09_generator_proposal.py` | จำลองความแรงของสัญญาณ | `reports/remediation_2026-11-29/B_*` | 4.10.3 |
| `10_standard_study.py` | ศึกษาบน S01-standard | `reports/standard_2026-11-29/` | 4.3, 4.9 |
| `11_bootstrap_ci_full.py` | CI ของทุกตัวชี้วัด | `reports/remediation_2026-11-29/C_*` | (ประวัติ) |
| `12_smote_mini.py`, `13_split_order_comparison.py` | SMOTE รอบแรก (ถูกแทนด้วย 14–15) | `reports/smote_2026-12-01/` | (ประวัติ) |
| `14_fold_correct_pipeline.py` | **pipeline หลักที่แก้แล้ว** | `reports/fold_correct_2026-12-03/` | 3.6–3.8, 4.4–4.8 |
| `15_split_order_corrected.py` | เปรียบเทียบลำดับ SMOTE | `reports/split_order_corrected_2026-12-03/` | 3.7.2, 4.11 |
| `16_paired_bootstrap.py` | paired cluster bootstrap | `reports/paired_bootstrap_2026-12-03/` | 4.4.2 |
| `17_top10_budget_baseline.py` | ผลตั้งต้นในงบตรวจ 10% (657 อันดับแรก) จากคะแนนเดิม | `reports/top10_baseline_2026-12-27/` | 4.7 |
| `18_fold_integrity_checks.py` | ตรวจแถวซ้ำระหว่าง fit กับ OOF และความพร้อมของ label ก่อนช่วงทำนาย | `reports/week1_checks_2026-12-27/` | 3 |
| `19_class_policy_12_conditions.py` | ฝึก 4 โมเดล × 3 วิธีจัดการคลาส (น้ำหนักคำนวณราย fold) | `reports/class_policy_2026-12-27/` | 4 |
| `20_class_policy_table_bootstrap.py` | ตาราง 12 เงื่อนไข งบ 10% และ paired bootstrap ตาม episode | `reports/class_policy_2026-12-27/` | 4 |
| `21_monthly_stability.py` | งบรายเดือนตามหน้า 3 และการกระจุกตัวของผลเพิ่มรายเดือนและราย episode | `reports/monthly_stability_2026-12-27/` | 4 |
| `thesis_figures.py` | สร้างรูปประกอบเล่ม | `docs/thesis/figures/` | บทที่ 3–4 |
| `_provenance.py` | บันทึก commit, hash, รุ่น package | ฝังในไฟล์ JSON ของผลลัพธ์ | ทุกหัวข้อ |

"(ประวัติ)" หมายถึงผลรอบก่อนที่ถูกแทนแล้ว เก็บไว้เพื่อแสดงเส้นทางของงาน ไม่ใช้เป็นผลหลักในเล่ม

### ข.3 การบันทึก provenance

สคริปต์ 14–16 บันทึกลงไฟล์ `09_reproducibility.json` และไฟล์ JSON อื่นๆ ได้แก่
commit และ branch ของ Git, สถานะว่าซอร์สโค้ดมีการแก้ที่ยังไม่ commit หรือไม่,
SHA-256 ของ config, manifest และตารางข้อมูล, และรุ่นของ Python และ package
สคริปต์ 14 รันซ้ำสองครั้งแล้วได้ผลตรงกัน (`11_repeat_run_check.json`)

### ข.4 ตัวอย่างโค้ดสำคัญ

> ควรใส่ในเล่มแบบย่อ (ไม่ต้องทั้งไฟล์) 3 ส่วน
> 1. การสร้าง fold แบบ expanding window + embargo (`14_fold_correct_pipeline.py`)
> 2. การ fit imputer → scaler → SMOTE → แบบจำลอง ภายใน fold
> 3. การ fit ตัวปรับเทียบจาก OOF ของแถวต้นฉบับ

---

## ภาคผนวก ค ข้อเสนอแนะของอาจารย์และการตอบกลับ

| วันที่ | เอกสาร | ที่เก็บ |
|---|---|---|
| 2 ธ.ค. 2569 | ข้อเสนอแนะ R01–R12 เรื่อง SMOTE และการประเมินตามเวลา (14 หน้า) | `docs/advisor_feedback/2026-12-02_comments_SMOTE_and_temporal_evaluation.pdf` |
| 3 ธ.ค. 2569 | รายงานฉบับแก้ไขและตารางตอบกลับ R01–R12 | `reports/IS_revised_report_2026-12-03.pdf`, `reports/IS_response_table_R01-R12_2026-12-03.pdf` |
| 4 ธ.ค. 2569 | ผลการตรวจและแผน 3 สัปดาห์ | `docs/advisor_feedback/2026-12-04_review_and_three_week_plan.pdf` |

ลำดับเหตุการณ์ทั้งหมดอยู่ใน `docs/research_log.md`
