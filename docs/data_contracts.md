# Canonical Data Contracts v0.2

**Status:** Proposed for approval under Issue #2  
**Scope:** Manufacturing Attrition v1  
**Compatibility:** Pre-alpha; becomes locked after approval

## 1. Contract principles

1. All identifiers are synthetic and opaque.
2. `synthetic_person_id` identifies a synthetic person.
3. `employment_episode_id` identifies one continuous employment episode.
4. Rehire creates a new `employment_episode_id`.
5. Business-effective time and system-availability time are distinct.
6. Official predictive features may use only records available on or before the reference timestamp.
7. All canonical timestamps use ISO 8601 and UTC unless the field is explicitly a date.
8. Released tables must satisfy their JSON Schemas and cross-table integrity rules.
9. Clean benchmark tables must not include direct post-outcome or post-notice information as predictive features.
10. Schema changes after approval require a Benchmark Change Proposal.

## 2. Canonical tables

| Table | Grain | Primary key |
|---|---|---|
| `employee_master` | one synthetic person | `synthetic_person_id` |
| `employment_episode` | one continuous employment episode | `employment_episode_id` |
| `organization_history` | one effective-dated organization state | (`employment_episode_id`, `effective_start`) |
| `attendance_daily` | one episode-day | (`employment_episode_id`, `work_date`) |
| `employment_events` | one employment event | `employment_event_id` |
| `separation_events` | zero or one final separation event per episode | `separation_event_id` |
| `external_context_monthly` | one calendar month | `context_month` |
| `employee_month_features` | one episode-reference month | (`employment_episode_id`, `reference_date`) |
| `official_splits` | one reference month assignment | `reference_month` |
| `generation_manifest` | one generated dataset instance | `dataset_instance_id` |

## 3. Identifier rules

### `synthetic_person_id`

- Format recommendation: `P` followed by a zero-padded integer or UUID-like opaque token.
- Must not encode sex, age, department, scenario, seed, or outcome.
- Stable across rehire episodes for the same synthetic person.

### `employment_episode_id`

- Must be unique across the dataset instance.
- Must not be reusable after an episode ends.
- May link to only one `synthetic_person_id`.

### Event identifiers

- `employment_event_id` and `separation_event_id` must be globally unique within a dataset instance.
- They must not reveal event type through their text representation.

## 4. Date and timestamp rules

- Date-only fields use `YYYY-MM-DD`.
- Datetime fields use ISO 8601 UTC, for example `2026-07-28T09:00:00Z`.
- `effective_start` is inclusive.
- `effective_end` is exclusive; null means open-ended.
- `recorded_at` is the earliest time the record is available to an operational system.
- A record is eligible for an as-of feature at reference timestamp `r` only when:
  - `effective_start <= r`
  - `effective_end` is null or `r < effective_end`
  - `recorded_at <= r`

## 5. Null policy

Null values are permitted only when their meaning is documented.

| Field | Null allowed | Meaning |
|---|---:|---|
| `effective_end` | yes | state remains open-ended |
| `production_line` | yes | role is not assigned to a production line |
| `notice_date` | yes | no notice date exists for that event type |
| `absence_code` | yes | not absent |
| `months_since_promotion` | yes | no prior promotion in the available episode history |
| `voluntary_attrition_90d` | yes | official binary label is not observable or row is ineligible |
| direct identifiers | no | direct identifiers are prohibited, not nullable |

Unknown, not applicable, and not recorded should not be silently conflated. Categorical fields should use documented categories such as `UNKNOWN` only when the scenario intentionally models an observed unknown value.

## 6. Referential integrity

1. Every `employment_episode.synthetic_person_id` must exist in `employee_master`.
2. Every episode-linked record must reference an existing `employment_episode_id`.
3. `employment_episode.episode_start_date` must be on or after the synthetic person's earliest allowed workforce entry date.
4. An episode end must not precede its start.
5. Episodes belonging to one person must not overlap.
6. Attendance and employment events must fall within the corresponding episode, unless a documented late-recorded correction is being modeled.
7. A separation event's `last_working_date` must equal the episode end date when the episode is closed by that event.
8. Every `employee_month_features.reference_date` must map to exactly one `official_splits.reference_month`.

## 7. Prohibited source fields in clean prediction features

The following may exist in raw event tables for leakage-testing scenarios but must not enter clean feature marts:

- notice date
- resignation request status
- last working date
- separation date
- separation type
- separation reason
- exit interview
- offboarding status
- replacement requisition
- final-pay or severance fields
- badge or account deactivation
- clearance workflow
- values recorded after the reference timestamp
- any direct future label or transformed copy of it

## 8. Contract stability

After Issue #2 is approved:

- field removal or semantic change requires a major or explicitly approved pre-release compatibility change;
- additive optional fields require schema and documentation review;
- official benchmark releases remain immutable.
