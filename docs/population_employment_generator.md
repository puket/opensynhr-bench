# Population and Employment Episode Generator v0.1

## Scope

Issue #3 produces two canonical tables:

- `employee_master`
- `employment_episode`

It does not generate organization history, attendance, separation events, labels, or feature marts.

## Determinism

Generation uses NumPy's explicit random generator initialized from the configuration seed. The same configuration and seed must produce identical tables.

## Person and episode semantics

- One row in `employee_master` represents one synthetic person.
- One person has one or two non-overlapping employment episodes in Issue #3.
- Rehire creates a new `employment_episode_id` while preserving `synthetic_person_id`.
- IDs do not encode protected attributes, scenario, seed, or outcome.

## Configuration

The Mini configuration is located at:

```text
configs/generator/population_mini.yaml
```

## Command

```powershell
opensynhr generate-population `
  --config configs/generator/population_mini.yaml `
  --output-dir data/generated/S01-mini-seed20260728
```

Generated outputs:

- `employee_master.parquet`
- `employment_episode.parquet`
- `population_generation_summary.json`

Generated datasets remain excluded from Git by `.gitignore`.

## Validation

The generator validates:

- requested population size
- unique person IDs
- unique episode IDs
- valid person-to-episode references
- episode date ordering
- minimum episode duration
- non-overlapping rehire episodes
- fixed-term planned-end requirements
- permanent-contract null semantics
- canonical JSON Schema compatibility

## Limitations

The probability values in the configuration are benchmark-design parameters. They are not estimates of any real organization, industry, or country.
