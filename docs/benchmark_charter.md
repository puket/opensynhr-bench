# OpenSynHR-Bench Charter v0.1

**Status:** Approved by Benchmark Steward  
**Approval Date:** 28 July 2026  
**Benchmark Steward:** Assoc. Prof. Dr. Phayung Meesad  
**Independent Methodological Reviewer:** To be appointed before sealed-test approval  
**Repository Visibility:** Private — Pre-alpha  

## 1. Purpose

OpenSynHR-Bench will provide an open, temporal, synthetic benchmark for rigorous graduate-level research on employee attrition prediction and related responsible-AI questions.

The benchmark is intended to support research more demanding than ordinary cross-sectional binary classification. It includes temporal data construction, future-only evaluation, data leakage traps, class imbalance, calibration, drift, explainability, fairness stress testing, and operational ranking.

## 2. Foundational principles

1. **Synthetic-from-scratch:** no employee-level or organizational microdata are used.
2. **Open and reproducible:** generator code, public configurations, seeds, schemas, and manifests are released.
3. **Temporal by design:** tasks respect reference dates, observation windows, prediction horizons, and follow-up periods.
4. **Auditable:** every release has lineage, version, configuration hash, and checksum.
5. **No predetermined winner:** multiple generator families prevent systematic favoritism toward one model class.
6. **Negative results are valid:** researchers may conclude that no tested model is suitable.
7. **Transparent contribution:** advisor, student, maintainer, and reviewer roles are disclosed.
8. **Stable releases:** corrections require a new version; released artifacts are immutable.
9. **Extensible architecture:** new tasks and scenarios may be added without silently changing earlier benchmarks.
10. **Responsible interpretation:** results must not be generalized to real employees without external validation.

## 3. Core benchmark tasks

| ID | Task | Primary research question |
|---|---|---|
| T1 | Temporal data engineering | Can valid employee-month features be constructed using as-of rules? |
| T2 | 90-day attrition prediction | Can models estimate future voluntary attrition risk on unseen periods? |
| T3 | Early-warning ranking | Can a system prioritize a limited Top-K intervention capacity? |
| T4 | Calibration | Are predicted probabilities reliable? |
| T5 | Temporal generalization | How much does performance degrade under drift? |
| T6 | Leakage detection | Can future-derived information be detected and excluded? |
| T7 | Fairness stress testing | How do errors and calibration differ across controlled groups? |
| T8 | Explainability validation | Do explanations recover known signal and ignore noise? |
| T9 | Robustness | How does the pipeline behave under missingness, label noise, and rare events? |

## 4. Unit of analysis and target

- Canonical unit: employment episode–reference month
- Observation windows: 1, 3, and 6 months
- Primary prediction horizon: 90 days
- Positive event: synthetic voluntary resignation
- Competing events: synthetic termination, retirement, contract end, internal transfer, and other configured events
- Incomplete follow-up rows are excluded from official binary-classification labels
- Rows at or after synthetic notice dates are excluded from proactive-prediction tasks

## 5. Official split policy

The Standard benchmark targets:

- Training: M01–M24
- Embargo: M25–M27
- Validation: M28–M33
- Embargo: M34–M36
- Final test: M37–M48
- Follow-up only: M49–M51

All rows from the same reference month belong to the same split. Official comparisons must use the released split manifest.

## 6. Release editions

### Mini
For instruction, notebooks, continuous integration, and rapid prototyping.

### Standard
The primary graduate-research benchmark.

### Stress
For scalability, distributed computing, and systems research; generated on demand from public configuration.

## 7. Scenario requirements

Version 1.0 should contain at least null signal, moderate baseline signal, severe imbalance, weak signal, nonlinear interaction, seasonality, gradual drift, abrupt structural change, missingness shift, proxy bias, leakage trap, and label noise.

## 8. Official metrics

- Primary: PR-AUC
- Operational: Recall@Top-K, Precision@Top-K, Lift@Top-K
- Calibration: Brier score, calibration intercept, calibration slope, expected calibration error
- Event-level: event-level recall, median lead time, alerts per detected event, repeated-alert rate, false-alert burden
- Explainability: rank correlation with known signal, false importance on noise, explanation stability
- Fairness stress test: TPR/FPR/precision differences and ratios, groupwise calibration, confidence intervals

## 9. Quality gates

A release candidate must pass schema validation, referential integrity, temporal consistency, label-window completeness, leakage checks, reproducibility checks, scenario-distribution checks, baseline smoke tests, checksum verification, and documentation review.

## 10. Governance

Major changes require a Benchmark Change Proposal. Hidden-test configurations must be timestamped and hash-registered before evaluation, with verification by a second reviewer.

## 11. Non-goals

The benchmark does not represent real employees, estimate real attrition rates, establish causal factors, certify production readiness, replace real external validation, or provide evidence about real-world fairness.

## 12. v0.1 decisions

- Project name: OpenSynHR-Bench
- First module: Manufacturing Attrition v1
- Code license: Apache-2.0
- Data/docs license: CC BY 4.0
- Standard target: 20,000 synthetic employees, 48 reference months
- Primary horizon: 90 days
- Official benchmark: at least 10 scenarios × 5 seeds
- GitHub is the development repository
- DOI releases should be archived through Zenodo or an equivalent repository

## 13. Approval conditions

This Charter is approved as the governing specification for the
pre-alpha development of OpenSynHR-Bench, subject to the following
conditions:

1. Canonical schemas and temporal availability rules must be approved
   separately under Issue #2.
2. Hidden-test configurations must not be made available to student
   researchers before the analysis pipeline is locked.
3. An independent methodological reviewer must verify hidden-test
   configuration hashes before official evaluation.
4. No public release or DOI may be issued until the Mini Generator,
   validation tests, documentation, and baseline report are complete.
5. Changes affecting target definition, official splits, scenarios,
   metrics, or benchmark compatibility require a Benchmark Change Proposal.