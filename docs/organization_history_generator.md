# Effective-dated Organization History Generator

## Purpose

Issue #4 generates synthetic organization assignments for every employment
episode. The output follows the canonical dual-time contract:

- `effective_start`: inclusive business-effective start;
- `effective_end`: exclusive business-effective end;
- `recorded_at`: earliest operational availability timestamp.

## Output grain

One row represents one effective-dated organization state for one employment
episode.

Primary key:

```text
(employment_episode_id, effective_start)
```

## Generated fields

- department
- production line
- job level
- salary band
- shift
- supervisor cluster
- business-effective interval
- system-availability timestamp

## Labor-type constraints

Direct labor:

- belongs only to configured direct-labor departments;
- always has a production line;
- uses a configured production shift.

Indirect labor:

- belongs only to configured support departments;
- has a null production line;
- normally uses the configured day shift.

## Change mechanisms

The generator may create:

- department transfers
- promotions
- salary adjustments
- shift changes
- supervisor changes
- production-line transfers

Change counts follow a Poisson process controlled by
`annual_change_rate`, subject to maximum-record and minimum-spacing limits.

## Late-recorded changes

A configurable proportion of state changes is recorded after its
business-effective date. These rows are intentional and support testing of
valid as-of joins. `recorded_at` never precedes `effective_start` and is kept
inside the corresponding effective interval.

## Command

First create population tables:

```powershell
opensynhr generate-population `
  --config configs/generator/population_mini.yaml `
  --output-dir data/generated/S01-mini-seed20260728
```

Then create organization history:

```powershell
opensynhr generate-organization-history `
  --episodes data/generated/S01-mini-seed20260728/employment_episode.parquet `
  --config configs/generator/organization_history_mini.yaml `
  --output-dir data/generated/S01-mini-seed20260728
```

Expected additional files:

- `organization_history.parquet`
- `organization_history_summary.json`

Generated data remain excluded from Git through `data/generated/`.
