# OpenSynHR-Bench

> **Project status: Pre-alpha / Specification Draft**  
> Private development repository. No official dataset or benchmark release has been published.

**Open Temporal Synthetic Human Resources Benchmark for Attrition, Drift, Fairness, and Explainability**

OpenSynHR-Bench is an open, reproducible synthetic benchmark for graduate-level research in Data Science, Artificial Intelligence, Information Systems, HR Analytics, Responsible AI, and related disciplines.

> **Important:** All records are synthetic-from-scratch. They do not represent real employees, real companies, or anonymized organizational microdata.

## ภาษาไทยโดยสรุป

โครงการนี้พัฒนาชุดข้อมูลสังเคราะห์เชิงเวลาแบบเปิดสำหรับการวิจัยด้านการพยากรณ์ความเสี่ยงการลาออกของพนักงาน โดยรองรับข้อมูลแบบพนักงาน–เดือน การพยากรณ์ล่วงหน้า 90 วัน การเปลี่ยนแปลงตามเวลา การตรวจข้อมูลรั่วไหล การปรับเทียบค่าความน่าจะเป็น การอธิบายแบบจำลอง และการทดสอบความเป็นธรรมภายใต้สถานการณ์ควบคุม

## Benchmark tasks

- T1 Temporal data engineering and as-of joins
- T2 90-day voluntary attrition prediction
- T3 Early-warning ranking and Top-K evaluation
- T4 Probability calibration
- T5 Temporal generalization and concept drift
- T6 Leakage detection
- T7 Fairness stress testing
- T8 Explainability validation against known synthetic ground truth
- T9 Data-quality robustness

## Planned release sizes

| Edition | Synthetic employees | Reference period | Approx. employee-month rows |
|---|---:|---:|---:|
| Mini | 2,000 | 24 months | 30,000–45,000 |
| Standard | 20,000 | 48 months | 500,000–750,000 |
| Stress | 100,000 | 60 months | 3–5 million |

## Repository status

This repository is a **v0.1 starter kit** containing the benchmark charter, initial schemas, scenario specifications, governance rules, reproducibility requirements, and a minimal Python package scaffold.

## Transparency

The benchmark challenge, synthetic data requirements, and scenario families may be designed by the benchmark steward/advisor. Student researchers remain responsible for analysis design, implementation, model selection, evaluation, interpretation, and critical discussion. Hidden-test configurations must be fixed and hash-registered before evaluation.

## Licenses

- Code: Apache License 2.0
- Synthetic data and documentation: CC BY 4.0
