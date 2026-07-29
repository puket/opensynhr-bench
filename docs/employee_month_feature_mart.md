# Employee-month Feature Mart and 90-day Labels

## Purpose

Issue #7 transforms the canonical episode, attendance, organization-history,
and separation tables into the official employee-month analytical mart. One
row represents one employment episode at one month-end reference date.

## Reference-time contract

The reference timestamp is `reference_date 23:59:59 UTC`. Predictive features
use only source rows available by that timestamp:

- attendance requires `work_date <= reference_date` and `recorded_at <= reference_timestamp`;
- organization history requires `effective_start <= reference_timestamp` and `recorded_at <= reference_timestamp`;
- late-recorded rows are excluded until they become operationally available.

Rows are generated only while an episode remains in the at-risk set. A closed
episode is therefore included only when `reference_date < episode_end_date`.

## Feature windows

The official trailing calendar windows end at the month-end reference date:

- one calendar month;
- three calendar months;
- six calendar months.

The mart publishes overtime-hour sums and absence-day counts for all three
windows. New episodes remain in the mart and expose `available_history_days`
and `available_history_months` so limited history is not interpreted as zero
behavior.

`shift_rotation_3m` counts available shift transitions in the trailing
three-month window. `months_since_promotion` is inferred from increases in the
configured job-level order and remains null when no available promotion exists.

## Primary 90-day outcome

The prediction horizon is the next 90 calendar days after the reference date.

- `voluntary_attrition_90d = 1`: a voluntary resignation occurs in the horizon;
- `voluntary_attrition_90d = 0`: the episode remains free of an event through a
  completely observed horizon;
- null label: a competing event occurs, follow-up is incomplete, or the row is
  not proactively eligible.

A row at or after a known notice date is not proactively eligible. Separation
fields are used only to construct labels and eligibility flags; they are never
included as clean predictive features.

## Official temporal split

Reference months, not individual employees, receive split assignments. The
mini configuration contains 39 months:

| Role | Months |
|---|---:|
| Train | 18 |
| Embargo 1 | 2 |
| Validation | 6 |
| Embargo 2 | 2 |
| Test | 8 |
| Follow-up only | 3 |

Follow-up-only months appear in `official_splits.parquet` but do not become
prediction rows in `employee_month_features.parquet`.

## Command

```powershell
opensynhr build-feature-mart `
  --episodes data/generated/S01-mini-seed20260728/employment_episode.parquet `
  --attendance data/generated/S01-mini-seed20260728/attendance_daily.parquet `
  --organization-history data/generated/S01-mini-seed20260728/organization_history.parquet `
  --separations data/generated/S01-mini-seed20260728/separation_events.parquet `
  --config configs/generator/feature_mart_mini.yaml `
  --output-dir data/generated/S01-mini-seed20260728
```

Expected additional files:

- `employee_month_features.parquet`
- `official_splits.parquet`
- `feature_mart_summary.json`
