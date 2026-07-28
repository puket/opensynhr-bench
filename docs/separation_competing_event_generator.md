# Separation and Competing-event Generator

## Purpose

Issue #6 assigns one canonical separation event to every closed employment
episode and leaves open episodes right-censored. The generator preserves the
benchmark rule that only `VOLUNTARY_RESIGNATION` is the positive target; all
other separation types are competing events.

## Inputs

- `employment_episode.parquet`
- `attendance_daily.parquet`
- `configs/generator/separation_mini.yaml`

Attendance is summarized only within the configured trailing lookback window
ending on the episode's last working date. Rows after the last working date are
ignored, which prevents future-event leakage.

## Event rules

- `last_working_date` equals `episode_end_date`.
- Every closed episode has exactly one separation event.
- Open episodes have no separation event and remain censored.
- A fixed-term episode ending on `planned_contract_end_date` is forced to
  `CONTRACT_END`.
- Voluntary resignations always have `notice_date`.
- `notice_date` must fall within the episode.
- `recorded_at` cannot precede the notice date, or the last working date when
  notice is absent.

## Attendance-conditioned event mix

The baseline type weights are adjusted using pre-separation absence, lateness,
and overtime rates. These mechanisms create controlled predictive signal for
the benchmark. They are synthetic design choices, not estimates of real-world
causal effects or prevalence.

## Command

```powershell
opensynhr generate-separations `
  --episodes data/generated/S01-mini-seed20260728/employment_episode.parquet `
  --attendance data/generated/S01-mini-seed20260728/attendance_daily.parquet `
  --config configs/generator/separation_mini.yaml `
  --output-dir data/generated/S01-mini-seed20260728
```

Expected additional files:

- `separation_events.parquet`
- `separation_generation_summary.json`

Generated outputs remain excluded from Git through `data/generated/`.
