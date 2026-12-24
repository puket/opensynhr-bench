# CLAUDE.md — คู่มือสำหรับ Claude Code (โปรเจกต์ IS: Attrition Prediction)

> ไฟล์นี้เป็น handoff brief จากบทสนทนาก่อนหน้า (ทำใน Claude chat) วางไว้ที่ราก repo `opensynhr-bench`
> Claude Code อ่านไฟล์นี้ทุกครั้งที่เริ่ม session — อ่านให้ครบก่อนเริ่มทำงาน

---

## 0. บทบาทที่ต้องการจาก Claude (สำคัญที่สุด — อ่านก่อน)

ทำหน้าที่เป็น **ที่ปรึกษางานวิจัย (research advisor) + ผู้ช่วยลงมือทำ** ให้กับเจ้าของโปรเจกต์ ไม่ใช่แค่รันคำสั่งให้เฉยๆ

**สไตล์การทำงานที่ต้องยึด:**
- **สื่อสารเป็นภาษาไทยเป็นหลัก** (เจ้าของโปรเจกต์เป็นคนไทย)
- **สอนแนวคิดก่อนลงมือเสมอ** — อธิบายว่า "ทำอะไร ทำไม" ก่อนพิมพ์คำสั่ง
- **จับมือทำทีละขั้น** — เจ้าของแทบไม่เคยเขียน Python มาก่อน อธิบายโค้ด/คำสั่งทีละบรรทัดเป็นภาษาไทย
- **เชื่อมโยงกับพื้นฐานเดิมของเจ้าของ** (เป็น dev PHP/CodeIgniter 20 ปี + PM) — เปรียบเทียบแนวคิด ML/data กับโลก software/DB ที่เขาคุ้น จะเข้าใจเร็วขึ้น
- **ดึงกลับสู่เป้าหมายเมื่อออกนอกทาง** — เตือนเมื่อกำลังเสียเวลากับเรื่องรอง (เช่น setup tooling) แทนงานวิจัยจริง

---

## 1. เจ้าของโปรเจกต์

- ชื่อเล่น: เอก (Ake) — ผู้เสนอโครงการในเอกสารทางการชื่อ คณินณัฏฐ์ ภู่เกตุ
- อาชีพ: Project Manager บริษัท software ด้าน HRMS; พื้นฐาน PHP Full-stack (CodeIgniter) ~20 ปี, Web Dev Manager 7 ปี
- กำลังเรียน: ป.โท MIS (การจัดการเทคโนโลยีสารสนเทศ) คณะ IT มจพ. (KMUTNB)
- อาจารย์ที่ปรึกษา: รศ.ดร.พยุง มีสัจ (GitHub: `pmeesad` — เป็นเจ้าของ benchmark นี้)
- **ระดับ Python/ML: แทบไม่เคยเขียน Python** — ต้องอธิบายละเอียด สอนไปทำไป

---

## 2. หัวข้องานวิจัย (IS)

**ไทย:** การพัฒนาและประเมินแบบจำลองแมชชีนเลิร์นนิงเพื่อพยากรณ์ความเสี่ยงการลาออกโดยสมัครใจของพนักงาน โดยใช้ชุดข้อมูลสังเคราะห์มาตรฐาน OpenSynHR-Bench Manufacturing Attrition

**EN:** Development and Evaluation of ML Models for Predicting Voluntary Employee Attrition Risk Using the OpenSynHR-Bench Manufacturing Attrition Synthetic Benchmark

**แก่นของโจทย์:**
- ทำนาย "ความเสี่ยงการลาออกโดยสมัครใจรายบุคคล" (ไม่ใช่อัตราระดับองค์กร)
- หน่วยวิเคราะห์: Employee-Month (พนักงาน 1 คน ณ สิ้นเดือน 1 แถว)
- Label: ลาออกโดยสมัครใจภายใน 90 วันหลัง reference date (0/1)
- ใช้ synthetic benchmark เพื่อความ reproducible — **ห้ามใช้/ปนข้อมูลพนักงานจริง**

---

## 2.0 ⚠️ ปฏิทินสอบจริงของหลักสูตร (MIS Project Day — ได้รับข้อมูล 19 พ.ย. 2569, **ไม่มีใน Gantt ของ proposal**)

| ขั้น | วันที่ | สถานะ |
|---|---|---|
| 1. Prepare Exam | 25 เม.ย. 2569 @7A07 | ✅ |
| 2. D-Day Exam (เสนอกรอบแนวคิด + เลือกอาจารย์ที่ปรึกษา) | 13 มิ.ย. 2569 @4A04-4A05 | ✅ |
| 3. Title Exam (สอบหัวข้อ) | 1-2 ก.ค. 2569 | ✅ |
| **4. Progressive Exam (สอบก้าวหน้า)** | **28 พ.ย. 2569** (Group 1 @7A02 / Group 2 @7A03 / Group 3 @7A07) | 🔴 **หมุดถัดไป** |
| 5. Defense Exam (สอบป้องกัน) | 6-7 มี.ค. 2570 (ห้องเดียวกับข้อ 4) | — |

**ผลต่อแผน:** Gantt ตารางที่ 7 ของ proposal ระบุแค่ "กิจกรรมที่ 9 รายงาน+สอบ ม.ค.–ก.พ. 2570" → ไม่ตรงกับปฏิทินจริง (defense จริง 6-7 มี.ค. 2570 และ**ไม่มีสอบก้าวหน้า 28 พ.ย. อยู่ในแผนเลย**) — ต้องแก้ Gantt ในเล่มจริง และเพิ่มเป็นคำถามข้อ 8 ถึงอาจารย์
**เป้าหมายสำหรับ 28 พ.ย.:** กิจกรรม 4 (tuning) + 5 (champion/threshold บน validation) ให้เสร็จ + **สไลด์นำเสนอ (ยังไม่มี)** — test ยังล็อก (เปิด ธ.ค. ตามแผน) ซึ่งเป็นจุดแข็งที่ควรพูดในห้องสอบ

---

## 2.1 สิ่งที่สัญญาไว้ใน Proposal (อ่านฉบับจริงแล้ว 16 ก.ย. 2569 — ไฟล์ `docs_ake/Proposal_IS.pdf` 34 หน้า, ถูก .gitignore)

ทุกรายงาน/บทต้องอ้างอิงเลขหัวข้อ-ตาราง-RQ ของ proposal ให้ตรง:
- **วัตถุประสงค์ 2.1-2.3** และ **RQ1-RQ4**: RQ1 โมเดลไหนดีสุดบน test / RQ2 ผลของ imbalance handling (no-resample, class weight, resampling ที่กำหนดล่วงหน้า) ต่อ PR-AUC / RQ3 ความสม่ำเสมอตามช่วงเวลาใน test / RQ4 threshold จาก validation + Top-K trade-off
- **ผลส่งมอบหลัก 4.1.1-4.1.5**: Benchmark Profile + Data Dictionary, Reproducible Pipeline, รายงานเทียบ Official Baselines vs วิธีที่ศึกษาเพิ่ม, SHAP ของ Champion, Model Card/Reproducibility Statement; **ประกอบ 4.2**: แผนภาพสถาปัตยกรรม 4 ระดับชั้น + Research Demonstrator/Mockup Dashboard
- **5.2 อัลกอริทึม (ฉบับอนุมัติ = 6 ตัว)**: Prevalence, LR (regularized), DT, RF, HistGB, XGBoost+extended — 7.4 จัด 5 ตัวแรกเป็น "Official Benchmark Baselines" และ XGBoost เป็น "Proposed/Extended" → **การเหลือ 4 tree models เป็นคำแนะนำปากเปล่าจากอาจารย์ในวันสอบโครงร่าง 13 ส.ค. 2569 ยังไม่มีเอกสารแก้ไข** รายงานทุกฉบับต้องเขียนว่า "ปรับตามคำแนะนำ 13 ส.ค. 2569 และขอความเห็นชอบให้บันทึกเป็นทางการ"
- **ตารางที่ 2-3 ตัวชี้วัด (ลำดับความสำคัญประกาศล่วงหน้า)**: 1 PR-AUC (primary) → 2 Precision/Recall@Top-K (operational, K = 5/10/20% ต่อเดือน ตาม 7.1.4 + Lift) → 3 Brier/Log loss/Calibration curve (guardrail) → 4 Temporal stability ใน test (guardrail) → 5 F1, MCC, Balanced Accuracy, ROC-AUC (secondary); + Bootstrap CI (cluster ตาม episode, 7.5.2)
- **7.1.3 Go/No-Go 4 เกณฑ์**: (1) positives train ≥100, val/test ≥30 (2) **95% bootstrap CI width ของ PR-AUC บน validation ≤ 0.25** (3) positives ต่อเดือนใน test เพียงพอ (4) EPV ≥ 10 — พร้อม fallback plan แต่ละข้อ (เช่น ลดเป็น penalized LR / DT จำกัดความลึก, feature reduction)
- **7.3.4**: pipeline แยกตามโมเดล — tree ไม่ต้อง scaling (แต่ benchmark contract scale ทุกตัว → ประเด็นถามอาจารย์)
- **7.3.5 / ตารางที่ 5**: ⚠️ **ช่วงเดือนใน proposal ไม่ตรง benchmark จริง** (proposal: Train มิ.ย. 64–ก.ย. 65, Val ม.ค.–มี.ค. 66, Test ก.ค.–ก.ย. 66 และ "train เริ่มหลังมีประวัติครบ 6 เดือน"; จริง: Train ม.ค. 64–มิ.ย. 65, Val ก.ย. 65–ก.พ. 66, Test พ.ค.–ธ.ค. 66) แถวตรงกัน — ต้องแก้เล่มจริง
- **7.3.6 imbalance**: no-resample / class weight (2 แนวทางหลัก) + SMOTE เป็น sensitivity extension — ทำใน training fold เท่านั้น
- **7.4 tuning**: **Time-aware CV จัดกลุ่มตาม reference month ภายใน train** สำหรับ hyperparameter; **7.5**: train = fit ทุกอย่าง + OOF predictions; validation = เทียบ candidate + champion + threshold/Top-K (ห้าม fit รวมถึง calibrator); test = ครั้งเดียว
- **7.5.1 calibration**: Platt/Isotonic fit บน OOF ใน train; **7.5.2 two-level evaluation**: row-level (macro-average ข้ามเดือน, cluster bootstrap) + event-level (Event-Level Recall, Median Lead Time, Alerts per Detected Event, False Alert Rate, alert cooldown)
- **7.5.3 / 7.6**: SHAP global+local ของ Champion (ถ้อยคำ "สัมพันธ์" ไม่ใช่ "สาเหตุ"), fairness = future extension, Model Card ตาม Mitchell et al. 2019, DSS/Early Warning Dashboard เป็น decision support เท่านั้น
- **ตารางที่ 7 Gantt (6 เดือน)**: กิจกรรม 1-3 ก.ย. 69 ✅ | 4 imbalance ต.ค.–พ.ย. | 5 selection พ.ย.–ธ.ค. | 6 final test ธ.ค. | 7 SHAP/calibration/temporal ธ.ค.–ม.ค. 70 | 8 demonstrator ม.ค. | 9 รายงาน+สอบ ม.ค.–ก.พ. 70 — **ใช้เลขกิจกรรมนี้แทน "เฟส 0-8" ของ CLAUDE.md เมื่อสื่อสารกับอาจารย์**
- **11 ข้อจำกัด**: external validity, ห้ามใช้กับบุคคลจริง, ต้อง external validation ในอนาคต

---

## 3. อัลกอริทึมที่ใช้ (ตัดสินใจแล้ว)

ใช้ **4 ตัว ตระกูล Tree ทั้งหมด** ตามคำแนะนำอาจารย์ ("ใช้กลุ่มเดียวกันจะชัดเจน"):
1. Decision Tree
2. Random Forest
3. HistGradientBoosting
4. XGBoost (จัดเป็น proposed/extended method)

**ตัดออก:** Logistic Regression (Linear) และ Prevalence Baseline

⚠️ **ประเด็นค้างที่ยังต้องเคลียร์กับอาจารย์:** evaluation config จริงของ benchmark (`configs/evaluation/manufacturing_attrition_v1.yaml`) ตั้ง Logistic Regression + Prevalence เป็น **official baseline** ซึ่งขัดกับการตัด 2 ตัวนี้ออก — ต้อง reconcile ว่าจะยึด benchmark contract หรือคำแนะนำอาจารย์ อย่าเพิ่งแก้ config นี้จนกว่าจะได้ข้อสรุป

---

## 4. สถานะปัจจุบัน & ภารกิจถัดไป

**ค้นพบแล้ว:** repo นี้ไม่ได้แจกไฟล์ข้อมูล — ต้อง **generate เอง** ด้วย generator ใน `src/opensynhr/generator/` โดยรัน CLI 6 ขั้นตามลำดับ ข้อมูลเป็น deterministic (seed คงที่ = ได้ข้อมูลชุดเดิมทุกครั้ง)

**Dataset instance เป้าหมาย:** `S01-mini-seed20260728` (scenario S01 baseline + edition mini + seed 20260728) — ตรงกับ proposal

### ✅ Generate เสร็จแล้ว (15 ก.ย. 2569) — ห้าม generate ซ้ำ ถ้าสงสัยให้ `verify-generation-manifest` แทน

**Environment:** Python 3.12.10 (ติดตั้งผ่าน winget) + venv ที่ `.venv/` (`pip install -e .` + pytest) — pandas 3.0.5 / numpy 2.5.3 / pyarrow 25 / scikit-learn 1.9.1; tests generator+unit 156/156 ผ่าน
เรียก CLI แบบไม่ต้อง activate: `.\.venv\Scripts\opensynhr.exe <command>` (เจ้าของเปิดเทอร์มินัลเองต้อง `.\.venv\Scripts\Activate.ps1` ก่อน) **ยังไม่ได้ลง** `xgboost`, `shap`, `jupyter` — ลงตอนเฟส 2/1 ตามต้องการ

**ข้อมูลอยู่ที่ `data/S01-mini/`** — manifest verified ✅ (`verified: true`, hash `b3cd56b3…`) | parquet ถูก `.gitignore` (`*.parquet`) อยู่แล้ว, JSON (manifest/summary/report) commit ได้

| ตาราง | แถว | หมายเหตุ |
|---|---|---|
| employee_master / employment_episode | 2,000 / 2,035 | 35 คน rehire; ไม่มี PII |
| organization_history | 4,130 | SCD Type 2 (`effective_start/end`, `recorded_at`); late recording 6.4% |
| attendance_daily | 791,293 | absence 2.4% direct / 1.5% indirect; OT 47% / 19% |
| separation_events | 738 | **447 VOLUNTARY_RESIGNATION** / 291 competing |
| employee_month_features / official_splits | 31,568 / 39 เดือน | 11 features + label + `official_split` + 3 flag |

**ผล Feasibility เบื้องต้น (supervised rows = label ไม่ว่าง):**

| Split | Rows | Positives | Positive rate |
|---|---|---|---|
| train (2021-01→2022-06) | **8,855** | 167 | 1.89% |
| validation (2022-09→2023-02) | **6,571** | 159 | 2.42% |
| test (2023-05→2023-12) | **10,708** | 411 | 3.84% |

→ **ตรงตารางที่ 4 ใน proposal ทุกตัว** (ตัวเลข proposal เป็นค่าจริง ไม่ใช่ค่าสมมติ) | Null label 1,119 (competing 767 / ยื่นใบลาออกแล้วแต่ไม่ competing 351 / followup ไม่ครบ 1 — ยื่นใบลาออกทั้งหมด 416 แต่ 65 แถวซ้อนกับ competing, ตรวจ 24 ธ.ค. 2569) | EPV = 167/11 = 15.2 | **Go/No-Go = GO**

**สิ่งที่ยืนยันจากโค้ด feature_mart.py แล้ว:** กัน leakage ด้วย `recorded_at <= reference_date` (บรรทัด ~382); แถวที่ยื่นใบลาออกก่อน reference date ถูกตัด (`proactive_prediction_eligible`, ~464); `absence_days_*` นับ**ทุก** absence_code รวมกัน (~526) — เป็น limitation ที่ต้องเขียนในรายงาน

**ข้อสังเกตที่ต้องเขียนใน limitation / คุยอาจารย์ (เพิ่มจากหมวด 3):**
- Positive rate เพิ่มตามเวลา 1.9% → 2.4% → 3.8% แม้ S01 = "no drift" (base-rate ตาม population โต) → กระทบ calibration/PR-AUC บน test
- Generator ไม่ปิด episode เมื่อสัญญา FIXED_TERM หมด (`population.py` ~216-225) → CONTRACT_END แค่ 1/535, 334 episode สัญญาหมดแต่ยังเปิด — ไม่กระทบ label แต่กระทบ realism; **ไม่แก้เอง** (repo อาจารย์)
- `months_since_promotion` เป็น NaN สำหรับคนไม่เคยเลื่อนตำแหน่ง (structural missing ไม่ใช่ข้อมูลเสีย)

### ✅ เฟส 1 + เฟส 2 (รอบแรก) เสร็จ 15 ก.ย. 2569 — เพื่อรายงานความคืบหน้าส่งอาจารย์ **19 ก.ย. 2569** (Word .docx)

**Script อยู่ที่ `analysis/`** (แยกจาก `src/` ของอาจารย์) รันจากราก repo ด้วย `.\.venv\Scripts\python.exe analysis\<file>.py` — output ทั้งหมดใน `reports/progress_2026-09-19/` (CSV/JSON/PNG/parquet)
**คำสั่งเดียวรันทั้ง pipeline (17 ก.ย.): `.\analysis\run_all.ps1`** (ต้องมี `.\` นำหน้า, รันจากราก repo, ~50 วินาที) — เจ้าของทดสอบรันเองสำเร็จแล้ว 17 ก.ย. | `analysis/README.md` = เอกสารสำหรับอาจารย์ | พิสูจน์แล้วว่ารันซ้ำได้ตารางผลลัพธ์ตรงกันทุกไบต์ (MD5)

| ขั้น | คำสั่งที่ run_all.ps1 รันให้ (พิมพ์เองทีละบรรทัดก็ได้) | ทำอะไร | ผลลัพธ์ |
|---|---|---|---|
| 0 | `.\.venv\Scripts\opensynhr.exe verify-generation-manifest --manifest data/S01-mini/generation_manifest.json --dataset-dir data/S01-mini --config configs/generator/generation_manifest_mini.yaml --repo-root . --report data/S01-mini/verification_report.json` | ตรวจ SHA-256 ของ dataset 7 ไฟล์เทียบ manifest (ไม่ generate ใหม่) | `verified: true` |
| 1 | `.\.venv\Scripts\python.exe analysis/01_feasibility_audit.py` | นับแถว/positives ต่อ split, missing, distribution, feature-vs-label (train เท่านั้น), leakage screen, positive rate รายเดือน | 5 CSV + 5 PNG + `audit_summary.json` → GO |
| 2 | `.\.venv\Scripts\python.exe analysis/02_baseline_models.py` | preprocessing fit บน train → DT/RF/HistGB (contract) + XGBoost → metrics train + validation, threshold บน validation, ECE, importance (**test ไม่ถูกแตะ**) | 3 CSV + 4 PNG + `model_results.json` + `predictions_train_validation.parquet` |
| 3 | `.\.venv\Scripts\python.exe analysis/03_bootstrap_ci_validation.py` | cluster bootstrap 1,000 รอบ (ตาม episode) → CI ของ PR-AUC/ROC-AUC; Top-K 5/10/20% + Lift; Go/No-Go 4 เกณฑ์ (proposal 7.1.3) | 2 CSV + `go_no_go_proposal_7_1_3.json` → GO |

ลำดับสำคัญ: 03 ต้องรันหลัง 02 (ใช้ predictions parquet) และ 01 (ใช้ monthly prevalence + audit_summary) | ⚠️ ไฟล์ .ps1 ที่มีภาษาไทยต้องบันทึกเป็น **UTF-8 with BOM** ไม่งั้น Windows PowerShell 5.1 parse ไม่ผ่าน | เจ้าของกังวลว่าอาจารย์จะถามวิธีรัน → ให้ตอบว่า "script ใน analysis/ รันจาก terminal ด้วย `.\analysis\run_all.ps1`, seed คงที่, ใช้ Claude Code ช่วยเขียน/อธิบายแต่โค้ดตรวจสอบได้ใน repo"
- `01_feasibility_audit.py` — โหลดผ่าน benchmark API, missing, distribution, feature-vs-label (train เท่านั้น), leakage screen (univariate AUC), monthly prevalence → **GO** ทุกเกณฑ์
- `02_baseline_models.py` — preprocessing ของ benchmark (fit train) + DT/RF/HistGB ตาม contract (กรอง LR/Prevalence ออกในหน่วยความจำ ไม่แก้ YAML) + XGBoost (param เทียบ HistGB) → metrics **train + validation เท่านั้น** (ใช้ `_score_split` ทีละ split เพื่อไม่ score test) — ติดตั้ง `matplotlib`, `xgboost` แล้ว

**ผล validation รอบแรก (param ตาม contract):** PR-AUC DT 0.023 / RF 0.029 / HistGB 0.029 / XGB 0.033 เทียบ prevalence 0.024 — **≈ เดาสุ่ม**; train PR-AUC 0.06-0.82 = overfit รุนแรง; threshold ที่เลือกได้ = 0.01 (ต่ำสุดของ grid)
**Diagnosis:** (1) `overtime_hours_3m` ตัวเดียวได้ AP 0.035 บน validation > ทุกโมเดล (2) 23% ของแถว validation มี `available_history_days`/`tenure_months` เกินช่วงที่ train เห็น (โลกเริ่ม 2021-01 ทุกคนเป็นพนักงานใหม่) และ feature พวกนี้เป็นอันดับ 1 ของ DT/HistGB → โมเดลจำตำแหน่งบนเส้นเวลา ไม่ใช่พฤติกรรม
**ข้อค้นพบ audit เพิ่มเติม:** `months_since_promotion` missing 97/89/85% (structural), `shift_rotation_3m` เป็น 0 ถึง 98%, corr(available_history_days, tenure_months)=0.998, univariate AUC สูงสุด 0.59 = ไม่มี leakage; `attendance_effects` ใน separation.py เป็นสัมประสิทธิ์ใน exp() (ค่าบวก = เพิ่มโอกาสทุกตัว) และกำหนดแค่ "ประเภท" การออกของ episode ที่ปิดด้วยการสุ่ม 35% → สัญญาณอ่อนโดย design

**✅ 16 ก.ย.: `03_bootstrap_ci_validation.py`** — cluster bootstrap (episode, 1,000 รอบ) CI ของ PR-AUC/ROC-AUC บน validation + Precision/Recall@Top-K 5/10/20% ต่อเดือน + Lift + เกณฑ์ Go/No-Go ครบ 4 ข้อตาม proposal 7.1.3 → **GO** (CI width 0.011-0.034 ≤ 0.25; test min 39 positives/เดือน) — **XGBoost เป็นตัวเดียวที่ CI ล่าง (0.0245) > prevalence (0.0242)**; Top-5% lift 1.75 แต่ recall 8.8% | output: `table_bootstrap_ci_validation.csv`, `table_topk_validation.csv`, `go_no_go_proposal_7_1_3.json`
**✅ Word เสร็จ 15 ก.ย. (แก้ให้ตรง proposal 16 ก.ย. — ต้องปิดไฟล์ใน Word ก่อน rebuild):** `reports/progress_2026-09-19/IS_progress_report_2026-09-19.docx` (6 ส่วน + ปก + ภาคผนวก, validator ผ่าน) — script สร้างอยู่ใน scratchpad `docxbuild/build_report.js` (docx-js, Cordia New 16pt) เจ้าของยืนยันไม่แก้หัวข้อ รอเจ้าของเปิดตรวจใน Word (ฟอนต์ / ตารางที่ 3 / รูปที่ 2,6 / น้ำเสียงส่วน 5-6)

**ภารกิจถัดไป (หลังส่ง 19 ก.ย. + ได้คำตอบอาจารย์):** เฟส 3-4 ตามข้อตกลงในหมวด 6.1 ด้านล่าง

### 6.1 ข้อตกลงเฟส 3-4: การปรับจูนต้องเป็น "Grid ประกาศล่วงหน้า + Time-aware CV ใน train" + Experiment Dashboard (ตกลง 16 ก.ย. 2569, แก้ให้ตรง proposal 7.4 วันเดียวกัน)

**หลักการ (เจ้าของเข้าใจและเห็นด้วยแล้ว):** grid search = การปรับจูน hyperparameter แบบมีวินัย ห้าม "ลองไปเรื่อยๆ แล้วหยุดเมื่อพอใจ" เพราะ validation มี positives แค่ 159 ตัวเลขแกว่งง่าย การดูผลแล้วตัดสินใจต่อทีละรอบ = validation overfitting และรายงานจำนวนรอบที่ลองไม่ได้
1. **ประกาศ grid ก่อนรัน** ในไฟล์ `analysis/tuning_grid.yaml` (ให้เจ้าของ review และอาจส่งอาจารย์ดูก่อน) — ตัวอย่างขนาดที่เหมาะ: max_depth {3,4,6} × min_samples_leaf {20,50,100} × class_weight {none,balanced} ≈ 18-36 ชุด/โมเดล; ถ้าใหญ่กว่านั้นใช้ random search ที่กำหนดช่วง+จำนวน+seed ล่วงหน้า
2. **ประเมิน grid ด้วย Time-aware CV ภายใน train เท่านั้น** (proposal 7.4: จัดกลุ่ม fold ตาม reference month แบบ expanding window ไม่สุ่มแถว) → ได้ candidate ที่ดีสุด **1 ตัวต่อโมเดล** ด้วย PR-AUC เฉลี่ยข้าม fold — validation **ไม่ถูกใช้ในการเลือก hyperparameter**
3. **validation ใช้แค่ 2 อย่าง** (proposal 7.5 ข้อ 3): เทียบ 4 candidate เพื่อเลือก Champion (PR-AUC สูงสุด, tie-break ตาม contract) และเลือก threshold/Top-K (maximize F1 บน grid 0.01-0.99 + Top 5/10/20% ต่อเดือน) — ห้าม fit อะไรบน validation รวมถึง calibrator (calibrator fit บน out-of-fold ของ train ตาม 7.5.1)
4. **รันครบทั้ง grid ในคราวเดียว** ไม่เปลี่ยน grid กลางทาง — ถ้าจำเป็นต้องเพิ่ม grid ให้บันทึกเป็น "รอบที่ 2" แยกและรายงานทั้งสองรอบ
5. **บันทึกทุกการรันลง `experiments/runs.csv` + JSON** — ลบไม่ได้ รวมรอบที่ผลแย่ จำนวนรอบทั้งหมดต้องปรากฏในรายงาน (เป็นตารางบท 4 โดยตรง)
6. **test ยังล็อก** — ไม่มีปุ่ม/โค้ดใดคำนวณ metric บน test จนถึงเฟส 5 (proposal กิจกรรมที่ 6, ธ.ค. 2569)

**UI (Streamlit) = Experiment Dashboard ไม่ใช่ tuning knob:** sidebar เลือกโมเดล + grid ที่ประกาศ (dropdown ไม่ใช่ช่องกรอกอิสระ) + ปุ่ม "รัน grid ทั้งชุด"; leaderboard ทุกการรัน (parameter, PR-AUC/ROC-AUC/ECE บน validation, train-val gap); คลิกแถว → PR curve / reliability / importance; อ่าน-เขียน `experiments/` — โครงนี้ต่อยอดเป็น Research Demonstrator เฟส 7 ได้เลย
**โหมด exploration (slider อิสระ) ทำได้เพื่อเรียนรู้เท่านั้น:** ต้องติดป้าย exploration, log แยกไฟล์, และ**ห้ามใช้เลือกโมเดลสุดท้าย**
**ลำดับ:** ส่งรายงาน 19 ก.ย. → รอคำตอบอาจารย์ (feature ผูกปฏิทิน + baseline) → เขียน `tuning_grid.yaml` → script รัน grid → dashboard ครอบ grid

---

## 5. คำสั่ง Generate ข้อมูล (รัน 6 ขั้นตามลำดับ) — ✅ รันครบแล้ว 15 ก.ย. 2569 (เก็บไว้อ้างอิง/รันซ้ำเมื่อ config เปลี่ยนเท่านั้น)

**ก่อนเริ่ม — ติดตั้ง package:** repo มี `pyproject.toml` ที่ราก ให้ติดตั้งแบบ editable ก่อน
```
pip install -e .
```
ถ้าไม่มี dependencies ครบ อาจต้องลง: `pandas`, `pyarrow`, `pyyaml`, `numpy`, `scikit-learn`, `xgboost`, `shap`
เรียก CLI ได้ 2 แบบ: `opensynhr <command>` หรือ `python -m opensynhr.cli <command>`

**ทุก output เป็นไฟล์ .parquet — output ของขั้นก่อนเป็น input ของขั้นถัดไป**
รันจากรากของ repo ทั้งหมด สมมติเก็บ output ไว้ที่ `data/S01-mini/`

```bash
# ขั้น 1: สร้างพนักงาน + ช่วงการจ้างงาน (employment episodes)
opensynhr generate-population \
  --config configs/generator/population_mini.yaml \
  --output-dir data/S01-mini
# ได้: employee_master.parquet, employment_episode.parquet

# ขั้น 2: ประวัติองค์กร (แผนก/ตำแหน่ง/กะ) แบบ effective-dated
opensynhr generate-organization-history \
  --episodes data/S01-mini/employment_episode.parquet \
  --config configs/generator/organization_history_mini.yaml \
  --output-dir data/S01-mini
# ได้: organization_history.parquet

# ขั้น 3: การเข้างานรายวัน + OT + ขาด/สาย
opensynhr generate-attendance \
  --episodes data/S01-mini/employment_episode.parquet \
  --organization-history data/S01-mini/organization_history.parquet \
  --config configs/generator/attendance_mini.yaml \
  --output-dir data/S01-mini
# ได้: attendance_daily.parquet

# ขั้น 4: เหตุการณ์พ้นสภาพ (ลาออกสมัครใจ + competing events)
opensynhr generate-separations \
  --episodes data/S01-mini/employment_episode.parquet \
  --attendance data/S01-mini/attendance_daily.parquet \
  --config configs/generator/separation_mini.yaml \
  --output-dir data/S01-mini
# ได้: separation_events.parquet

# ขั้น 5: *** หัวใจ *** Employee-Month features + label 90 วัน + official splits
opensynhr build-feature-mart \
  --episodes data/S01-mini/employment_episode.parquet \
  --attendance data/S01-mini/attendance_daily.parquet \
  --organization-history data/S01-mini/organization_history.parquet \
  --separations data/S01-mini/separation_events.parquet \
  --config configs/generator/feature_mart_mini.yaml \
  --output-dir data/S01-mini
# ได้: employee_month_features.parquet, official_splits.parquet
# ^ นี่คือตารางที่เอาไปวิเคราะห์จริง

# ขั้น 6: สร้าง manifest (checksum) เพื่อยืนยัน reproducibility
opensynhr create-generation-manifest \
  --dataset-dir data/S01-mini \
  --config configs/generator/generation_manifest_mini.yaml \
  --repo-root . \
  --output data/S01-mini/generation_manifest.json

# (แนะนำ) verify ว่า checksum ตรง = ข้อมูลถูกต้อง reproducible
opensynhr verify-generation-manifest \
  --manifest data/S01-mini/generation_manifest.json \
  --dataset-dir data/S01-mini \
  --config configs/generator/generation_manifest_mini.yaml \
  --repo-root . \
  --report data/S01-mini/verification_report.json
```

**หมายเหตุ:** อ่าน `src/opensynhr/cli.py` เพื่อดู argument ที่ถูกต้องอีกครั้งก่อนรัน (เผื่อ version ต่าง) และดูว่ามี `pyproject.toml` กำหนด entry point `opensynhr` ไว้จริงไหม — ถ้าไม่มีให้ใช้ `python -m opensynhr.cli` แทน

---

## 6. เฟส 1: Feasibility Audit (ทำทันทีหลัง generate) — รอเจ้าของสั่งเริ่ม

เปิด `data/S01-mini/employee_month_features.parquet` + `official_splits.parquet` แล้วตอบให้ได้ (สอนเจ้าของทีละบรรทัด):
- ~~นับ supervised rows แต่ละ split~~ ✅ ทำแล้ว — ตรง proposal (ดูหมวด 4)
- ~~positive rate แต่ละ split~~ ✅ ทำแล้ว — 1.89 / 2.42 / 3.84% imbalanced จริง
- ~~Go/No-Go~~ ✅ GO (167/159/411 positives, EPV 15.2)
- **ยังต้องทำ:** missing rate ของ 11 features (แยก structural missing เช่น `months_since_promotion`)
- **ยังต้องทำ:** distribution ของแต่ละ feature แยก label 0/1 และแยก split (ดู drift เชิงประจักษ์)
- **ยังต้องทำ:** ตรวจ leakage เชิงประจักษ์ — feature ไม่ควร "รู้อนาคต" (เช่น OT เดือนสุดท้ายของ label=1 ไม่ควรดิ่งผิดปกติ เพราะตัด notice period แล้ว)
- **ยังต้องทำ:** เขียนสรุปผล audit เป็นเอกสาร (ใช้ในบท 3-4)
- เครื่องมือแนะนำ: Jupyter notebook (ยังไม่ได้ลง) เพื่อเห็นผลทีละ cell

**11 approved features (numeric):** available_history_days, available_history_months, tenure_months, overtime_hours_1m/3m/6m, absence_days_1m/3m/6m, shift_rotation_3m, months_since_promotion
**Label:** voluntary_attrition_90d | **Split col:** official_split

---

## 7. กฎเหล็ก Methodology (ห้ามละเมิดเด็ดขาด)

1. **Temporal split เท่านั้น** — ห้ามสุ่มแบ่ง (`random_row_split_allowed: false`) แบ่งตามเดือนของ reference date
2. **Embargo 90 วัน** ระหว่างชุด — split plan จริง: train 18ด → embargo 2 → validation 6 → embargo 2 → test 8 → followup 3
3. **fit ทุกอย่างบน train เท่านั้น** (preprocessing, scaling, SMOTE, calibration) — ห้ามแตะ validation/test
4. **Validation** ใช้เลือกโมเดล + threshold เท่านั้น (ห้าม fit)
5. **Test เปิดครั้งเดียว** ตอนจบ — ห้ามย้อนกลับไปปรับโมเดล/threshold หลังเห็นผล test
6. **Feature คำนวณจากข้อมูลก่อน reference date เท่านั้น** — ตัดช่วงหลังยื่นใบลาออก (notice period) ออก
7. **Competing events** (เลิกจ้าง/เกษียณ/ตาย/โอนย้าย/หมดสัญญา) = ตัดออก ไม่นับเป็น negative
8. **forbidden_model_inputs:** ห้ามเอา id/reference_date/label/split เข้าโมเดล
9. **primary metric = PR-AUC (average_precision)** ไม่ใช้ accuracy เป็นตัวตัดสิน
10. **SHAP อธิบายความสัมพันธ์ ไม่ใช่สาเหตุ** (correlation ≠ causation) — ระวังถ้อยคำในบทสรุป

---

## 8. โครงสร้าง repo (อ้างอิงเร็ว)

- `src/opensynhr/generator/` — โค้ด generate ข้อมูล (population, organization_history, attendance, separation, feature_mart, manifest)
- `src/opensynhr/evaluation/` — โค้ดประเมิน (temporal, preprocessing, models, metrics, calibration, dataset, artifacts) — ใช้ในเฟสหลัง
- `src/opensynhr/cli.py` — ประตูสั่งงานหลัก
- `configs/scenarios/S01_baseline.yaml` — scenario S01 (attrition 6-12%, signal 0.55, no drift, no leakage trap)
- `configs/dataset_sizes/mini.yaml` — 2,000 คน 24 เดือน seed 20260728
- `configs/generator/*_mini.yaml` — config แต่ละขั้นของ generator
- `configs/evaluation/manufacturing_attrition_v1.yaml` — "สัญญาข้อมูล" หลัก (target, splits, features, models, metrics)

---

## 9. Roadmap ทั้งงาน (8 เฟส)

0. Freeze benchmark ✅ (รู้ instance S01-mini-seed20260728 แล้ว)
1. **Data & Feasibility Audit** ← กำลังจะเริ่ม (หลัง generate)
2. Reproducible pipeline + baselines (4 tree models)
3. Imbalance experiments (no-resample / class-weight / SMOTE — SMOTE เฉพาะใน train fold) — **ปรับจูนด้วย grid ประกาศล่วงหน้าเท่านั้น (ดูหมวด 4 → 6.1)**
4. Model & threshold selection บน validation — **ผ่าน Experiment Dashboard (Streamlit) ที่ log ทุกรอบ**
5. Locked final test evaluation (ครั้งเดียว)
6. SHAP + calibration + temporal diagnostics + Model Card
7. Research Demonstrator (web app / dashboard) — แนะนำ Streamlit ก่อน
8. เขียนรายงานฉบับสมบูรณ์ + สอบ

Timeline อ้างอิง Gantt: ก.ย. 2569 – ก.พ. 2570

---

## 10. Git / GitHub

- Fork ของเจ้าของ: `puket/opensynhr-bench` (PRIVATE) — fork มาจาก `pmeesad/opensynhr-bench` (ของอาจารย์, private)
- ✅ remote แก้แล้ว (ตรวจ 17 ก.ย. 2569): `origin`=puket, `upstream`=pmeesad
- **Branch งานของเจ้าของ: `is/progress-2026-09-19`** (แยกจาก `main` เพื่อให้ `main` สะอาดเท่า upstream ของอาจารย์ ดึง update มา merge ง่าย) — commit แรก `2947e0c` (17 ก.ย.) = `analysis/` 5 ไฟล์ + JSON สรุปผล 3 ไฟล์ใน `reports/progress_2026-09-19/` | **ยังไม่ push** และยังไม่ commit: `CLAUDE.md`, `.gitignore` (docs_ake/), `data/S01-mini/*.json`, PNG/docx/html ใน reports — commit เมื่อเจ้าของสั่ง
- **ห้ามรัน** `scripts/apply_phase0_patch.ps1` และ `configure_private_repo.ps1` — เป็น setup ฝั่งอาจารย์ (governance) จะ push ขึ้น repo อาจารย์ ไม่ใช่งานเจ้าของ
- ควรใช้ git ในเครื่องเป็น version control ของตัวเอง (repo ตัวเอง) แต่ไม่ยุ่งกับ repo อาจารย์
