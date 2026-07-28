# Phase 1 Work Plan — Generator MVP

## Phase objective

Produce a deterministic Mini-edition generator that creates structurally valid synthetic HR data and supports construction of a clean employee-month feature mart.

## Scope

Phase 1 includes:

1. population and employment episodes
2. effective-dated organization history
3. daily attendance
4. employment and separation events
5. external monthly context
6. clean baseline scenario S01
7. configuration validation
8. schema and referential-integrity tests
9. temporal availability tests
10. reproducibility manifest

Phase 1 excludes:

- public release
- Zenodo DOI
- leaderboard
- full Standard edition
- hidden-test execution
- production HR use
- real-data calibration

## Work packages

### WP1 — Generator contracts

- define typed configuration models
- lock field names and null rules
- document `effective_at` versus `recorded_at`
- define primary and foreign keys

### WP2 — Population and employment episodes

- generate synthetic persons
- generate one or more employment episodes
- generate hire and optional rehire dates
- validate non-overlapping episodes

### WP3 — Effective-dated organization history

- department
- production line
- job level
- salary band
- shift assignment
- supervisor cluster
- late-recorded updates for as-of testing

### WP4 — Attendance and work behavior

- scheduled and actual hours
- overtime
- lateness
- early leave
- absence categories
- shift rotation

### WP5 — Separation and competing events

- voluntary resignation
- termination
- retirement
- contract end
- internal transfer
- notice date and last working date
- availability timestamp

### WP6 — Employee-month feature mart

- month-end reference dates
- 1/3/6-month windows
- as-of joins
- complete 90-day follow-up
- competing-event flags
- proactive-prediction eligibility
- official split field

### WP7 — Validation

- schema
- uniqueness
- referential integrity
- date ordering
- no future information in clean features
- deterministic checksum
- scenario event-rate tolerance

## Definition of done

Phase 1 is complete when:

- `opensynhr generate` creates a Mini S01 dataset
- two runs with the same seed produce identical manifests
- all schema and temporal tests pass
- generated data contain no real identifiers or external microdata
- a sample notebook reads the data and summarizes its structure
- README contains one verified end-to-end command
