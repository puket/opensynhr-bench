# Synthetic Separation and Competing-Event Taxonomy v0.2

## 1. Purpose

This taxonomy defines the target event and competing events consistently across generated datasets.

## 2. Canonical separation types

| Code | Name | Binary attrition target | Competing event | Notice date normally present |
|---|---|---:|---:|---:|
| `VOLUNTARY_RESIGNATION` | employee-initiated resignation | 1 | 0 | yes |
| `TERMINATION_EMPLOYER` | employer-initiated termination | null | 1 | no/optional |
| `RETIREMENT` | retirement | null | 1 | optional |
| `CONTRACT_END` | planned fixed-term contract end | null | 1 | no |
| `INTERNAL_TRANSFER` | movement outside the benchmark employment episode | null | 1 | no |
| `DEATH` | death | null | 1 | no |
| `MUTUAL_SEPARATION` | mutually agreed separation | null by default | 1 | optional |
| `ABANDONMENT` | job abandonment | configurable; default null | 1 | no |
| `OTHER_NON_TARGET` | other documented non-target separation | null | 1 | configurable |

## 3. Voluntary-reason codes

Suggested synthetic reason codes:

- `VOL_PERSONAL`
- `VOL_NEW_JOB`
- `VOL_RELOCATION`
- `VOL_EDUCATION`
- `VOL_FAMILY`
- `VOL_COMPENSATION`
- `VOL_CAREER_GROWTH`
- `VOL_WORK_SCHEDULE`
- `VOL_OTHER`

Reason codes are synthetic scenario attributes. They must not be interpreted as real prevalence or causal evidence.

## 4. Event ordering

For voluntary resignation:

```text
notice_date <= last_working_date
recorded_at >= notice_date
```

The generator may model delayed recording, but a delayed `recorded_at` means the notice is not operationally available before that timestamp.

For fixed-term contract end:

```text
last_working_date = planned_contract_end_date
```

For retirement, the event date must be consistent with the synthetic retirement rule configured for the scenario.

## 5. Episode closure

A final separation closes an employment episode. A rehire creates a new episode.

Internal transfer behavior is configurable:

- transfer inside the same benchmark organization may continue the episode through `organization_history`;
- transfer outside the modeled organizational boundary closes the episode and is a competing event.

The selected interpretation must be fixed by scenario configuration.

## 6. Label-noise scenario

S11 may perturb separation type or reason code. It must preserve:

- an unreleased or sealed true event;
- an observed noisy event;
- the configured noise mechanism;
- a manifest record of the noise rate.

Clean baseline scenarios do not contain hidden label corruption beyond their explicitly configured level.
