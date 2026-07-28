# Temporal Availability and As-of Rules v0.2

## 1. Reference timestamp

The canonical reference date is the last calendar day of a reference month. For availability checks, the reference timestamp is:

```text
reference_timestamp = reference_date at 23:59:59 UTC
```

A future benchmark version may support an explicitly configured local timezone, but all v1 artifacts normalize to UTC.

## 2. Dual-time model

OpenSynHR-Bench distinguishes:

- **business-effective time:** when a state or event applies;
- **system-availability time:** when the value becomes available to an operational system.

Canonical fields:

- `effective_start`
- `effective_end`
- `event_date`
- `recorded_at`

A record may be business-effective before it is recorded. Such late-recorded data must not be used for an earlier reference date.

## 3. As-of eligibility rule

A state record is available at reference timestamp `r` only when:

```text
effective_start <= r
AND (effective_end IS NULL OR r < effective_end)
AND recorded_at <= r
```

An event record is available only when:

```text
event_date <= r
AND recorded_at <= r
```

For attendance, `work_date <= reference_date` and the row must have been recorded by the reference timestamp.

## 4. Observation windows

Official windows are trailing calendar windows ending at the reference date:

- 1 month
- 3 months
- 6 months

Windowed features must document whether they use:

- calendar-day sums;
- eligible-workday rates;
- scheduled-hour denominators;
- episode-available-history denominators.

New employees are retained. Lack of six months of history must not be interpreted as six months of zero behavior.

Required supporting fields include:

- `available_history_days`
- `available_history_months`
- denominator fields where rates are reported

## 5. Notice-date exclusion

For proactive attrition prediction:

```text
reference_date >= notice_date
```

makes the employee-month row ineligible.

If a scenario intentionally omits notice dates, a configured buffer rule may be applied. The buffer length and sensitivity settings must be recorded in the generation manifest.

## 6. Prediction horizon

The primary outcome horizon is 90 calendar days after the reference timestamp.

### Positive outcome

A voluntary separation occurs within the horizon and before any competing event.

### Negative outcome

The episode remains active through the complete 90-day horizon.

### Competing event

A configured non-voluntary or non-target event occurs before a voluntary separation within the horizon.

### Incomplete follow-up

The generated dataset does not contain sufficient future time to determine the 90-day outcome.

Official binary labels are null for competing-event or incomplete-follow-up rows unless a task-specific protocol explicitly defines another treatment.

## 7. Official temporal split

Reference months, not individual rows, are assigned to splits. All employee-month rows for the same reference month must have the same split.

The planned Standard split is:

| Role | Months |
|---|---|
| Train | M01–M24 |
| Embargo 1 | M25–M27 |
| Validation | M28–M33 |
| Embargo 2 | M34–M36 |
| Test | M37–M48 |
| Follow-up only | M49–M51 |

Follow-up-only months are used to determine outcomes and are not prediction reference months.

## 8. Temporal leakage tests

A clean release must verify:

1. no feature source has `recorded_at > reference_timestamp`;
2. no event source has `event_date > reference_date`;
3. no post-notice row is eligible;
4. no target-derived field appears in the approved feature list;
5. preprocessing parameters are learned only from the training period;
6. resampling occurs only within training folds;
7. validation and test months remain untouched by feature-fit operations.

## 9. Leakage-trap scenario

S10 may intentionally publish raw fields that permit leakage. It must also publish:

- the clean approved feature list;
- a trap-field registry;
- expected leakage-test outcomes.

The clean official baseline must exclude trap fields.
