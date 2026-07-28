# Attendance and Work-behavior Generator

## Purpose

Issue #5 produces deterministic daily attendance records conditioned on
employment episodes and effective-dated organization history. The output is
intended for temporal feature engineering, missingness studies, workload
analysis, and later attrition-risk scenarios.

## Output grain

One row represents one scheduled episode-day.

Primary key:

```text
(employment_episode_id, work_date)
```

Non-scheduled Sundays and non-selected Saturdays are not emitted. Direct labor
may receive configured Saturday schedules; indirect labor uses weekday
schedules by default.

## Generated fields

- scheduled hours
- actual hours
- overtime hours
- late minutes
- early-leave minutes
- absence code
- business-effective shift code
- operational availability timestamp (`recorded_at`)

## Behavioral mechanisms

The generator creates episode-level latent behavior propensities and daily
stochastic outcomes. Configurable rates differ between direct and indirect
labor. High-demand months increase overtime probability.

Absence rows satisfy these constraints:

- `actual_hours = 0`
- `overtime_hours = 0`
- `late_minutes = 0`
- `early_leave_minutes = 0`

## Temporal semantics

The daily `shift_code` is taken from the organization state that is
business-effective on `work_date`. `recorded_at` represents when the attendance
record becomes operationally available and may occur several days after the
work date for controlled late-recording experiments.

## Commands

```powershell
opensynhr generate-population `
  --config configs/generator/population_mini.yaml `
  --output-dir data/generated/S01-mini-seed20260728

opensynhr generate-organization-history `
  --episodes data/generated/S01-mini-seed20260728/employment_episode.parquet `
  --config configs/generator/organization_history_mini.yaml `
  --output-dir data/generated/S01-mini-seed20260728

opensynhr generate-attendance `
  --episodes data/generated/S01-mini-seed20260728/employment_episode.parquet `
  --organization-history data/generated/S01-mini-seed20260728/organization_history.parquet `
  --config configs/generator/attendance_mini.yaml `
  --output-dir data/generated/S01-mini-seed20260728
```

Expected additional files:

- `attendance_daily.parquet`
- `attendance_generation_summary.json`

Generated data remain excluded from Git through `data/generated/`.
