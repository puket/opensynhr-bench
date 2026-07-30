# OpenSynHR-Bench Evaluation Protocol

**Module:** Manufacturing Attrition v1  
**Protocol version:** 0.1-draft  
**Status:** Phase 2 design  
**Benchmark release baseline:** v0.1.0-rc2

## 1. Purpose

This protocol defines the official deterministic evaluation procedure for the
Manufacturing Attrition v1 module of OpenSynHR-Bench.

The protocol evaluates whether benchmark implementations can train and assess
attrition-risk models without temporal leakage while preserving reproducibility,
traceability, and clear synthetic-data limitations.

This benchmark is not an employee-selection, disciplinary, promotion, or
termination system. It does not establish predictive validity, fairness,
causality, or generalizability for real employees or organizations.

## 2. Evaluation Unit

The evaluation unit is one employment episode at one eligible reference month:

`employment episode × reference month`

Each row must represent the information that would have been observable as of
the documented reference date.

Repeated rows from the same employment episode are expected because an episode
may contribute multiple eligible reference months. Implementations must not
treat these rows as independent real-world employees when interpreting results.

## 3. Prediction Task

The supervised task is binary prediction of voluntary resignation occurring
within 90 days after the reference date.

The sole positive outcome is voluntary resignation.

All other separation types are competing events and must not be silently
converted into positive voluntary-attrition outcomes.

Rows with incomplete 90-day follow-up must retain a null or unavailable label
and must be excluded from supervised performance metrics.

Rows at or after a valid notice date are ineligible for prediction.

## 4. Temporal Information Contract

All features must satisfy the benchmark temporal rules:

- `effective_start <= reference_date`
- `effective_end is null or reference_date < effective_end`
- `recorded_at <= reference_date`

The effective end boundary is exclusive.

Future attendance, future organization states, future employment events,
post-outcome information, and late-recorded information unavailable at the
reference date are prohibited.

## 5. Official Data Inputs

The evaluation pipeline must consume only versioned benchmark artifacts,
including:

- the employee-month feature mart
- official temporal splits
- the generation manifest
- the benchmark evaluation configuration
- canonical schemas and temporal contracts

The executable configuration must record the exact file paths or logical
artifact identifiers used during evaluation.

The evaluation report must include the generation-manifest hash and evaluation
configuration hash.

## 6. Official Temporal Splits

Only the official benchmark splits may be used for reportable results.

The expected roles are:

- training split: model fitting and preprocessing fitting
- validation split: model selection, calibration selection, and threshold
  selection
- embargo split: temporal separation between model-development periods and
  locked test periods; excluded from model fitting, preprocessing fitting,
  calibration, threshold selection, and final performance metrics
- test split: final locked evaluation
- follow-up split and incomplete-follow-up rows: excluded from supervised
  metrics

Random row-level train-test splitting is prohibited.

Rows from future reference periods must never influence earlier training,
preprocessing, calibration, feature selection, or threshold selection.

## 7. Leakage Controls

The evaluation pipeline must maintain an explicit prohibited-feature registry.

At minimum, the registry must exclude:

- target-label fields
- target-availability fields
- future separation fields
- separation-event type or reason
- notice dates unavailable at prediction time
- last-working dates
- post-reference employment status
- split-assignment fields from model inputs
- manifest and provenance identifiers not intended as predictors
- direct future-window aggregates
- fields explicitly prohibited by the canonical temporal contracts

Identifier fields may be retained for joins and auditing but must not enter the
model feature matrix unless the protocol explicitly defines an encoded
benchmark feature.

All preprocessing operations must be fitted on the training split only.

## 8. Baseline Models

The initial official baseline suite is:

1. prevalence baseline
2. logistic regression
3. decision tree classifier
4. random forest classifier
5. histogram-based gradient-boosted tree classifier

The initial suite should rely on stable open-source dependencies already
declared by the project where practical.

Each stochastic model must receive an explicit seed.

Parallel behavior that could alter deterministic output should be constrained
or documented.

Hyperparameter search is outside the first Phase 2 baseline implementation.
Initial baselines must use version-controlled fixed configurations.

## 9. Preprocessing

The benchmark pipeline must define separate numeric and categorical feature
handling.

Numeric processing may include:

- missing-value imputation
- scaling where required by the model

Categorical processing may include:

- missing-category handling
- one-hot encoding
- deterministic category ordering
- explicit handling of unknown categories

Training-derived statistics and category vocabularies must not be fitted using
validation or test data.

Feature order must be deterministic and recorded in the evaluation report.

## 10. Primary and Secondary Metrics

### 10.1 Discrimination

Report:

- average precision
- ROC AUC

Average precision is the primary ranking metric for the initial benchmark
because the positive class may be imbalanced.

ROC AUC must not be reported as the sole performance measure.

### 10.2 Probabilistic Performance

Report:

- log loss
- Brier score
- calibration intercept where implemented
- calibration slope where implemented
- expected calibration error using a documented binning rule

The official expected-calibration-error implementation uses the following
uniform-bin contract:

- for `B` bins, probability edges are `e_i = i / B` for
  `i = 0, ..., B`
- bins `0, ..., B - 2` use left-closed, right-open intervals
  `[e_i, e_(i+1))`
- the final bin uses the closed interval `[e_(B-1), 1.0]`
- a probability exactly equal to an internal edge enters the
  higher-index bin
- probabilities `0.0` and `1.0` enter the first and final bins,
  respectively
- all configured bins must be reported in ascending order
- empty bins report row count and positive count as zero
- empty-bin mean probability, observed event rate, and absolute gap are
  unavailable rather than zero
- an empty bin contributes `0.0` to expected calibration error

For non-empty bin `b`, the weighted contribution is

`(n_b / n) * abs(mean_probability_b - observed_event_rate_b)`.

Expected calibration error is the sum of the weighted contributions across all
configured bins. This diagnostic does not refit or alter model probabilities.

### 10.3 Threshold Metrics

Report at a documented validation-selected threshold:

- precision
- recall
- F1 score
- specificity
- confusion-matrix counts

The test split must not be used to select the threshold.

The threshold-selection rule must be fixed in configuration and reported.

### 10.4 Uncertainty

Where confidence intervals are implemented, the resampling unit must respect
the employment-episode structure.

Naive row-level bootstrap confidence intervals must not be presented as though
monthly rows were independent employees.

## 11. Temporal Drift Evaluation

Performance must be evaluated across ordered reference periods where sample
support is sufficient.

Reportable temporal outputs should include:

- metric by reference month or quarter
- positive-class prevalence by period
- missingness changes by period
- feature-distribution drift statistics
- degradation relative to a documented baseline period

Temporal variation in synthetic benchmark performance must not be interpreted
as evidence of drift in a real organization.

## 12. Subgroup Evaluation

The initial subgroup evaluation may use synthetic demographic or employment
attributes defined by the benchmark configuration.

For every subgroup, report:

- row count
- employment-episode count
- positive count
- positive prevalence
- discrimination metrics where mathematically defined
- threshold metrics
- calibration metrics where sample support permits

Metrics must be suppressed or marked unavailable when subgroup support is below
a configured minimum.

Differences across synthetic subgroups are benchmark diagnostics only. They do
not establish fairness or unfairness in real employment settings.

## 13. Explainability Evaluation

The initial explainability layer should use methods compatible with the
baseline models and declared dependencies.

The first implementation may include:

- logistic-regression coefficient summaries
- tree-based feature-importance summaries
- permutation importance on a locked evaluation sample

Explanation stability should be evaluated across repeated deterministic seeds
or repeated fitted configurations using a documented feature-rank comparison
method.

Explanation output must not be presented as causal evidence.

## 14. Determinism and Reproducibility

A fixed evaluation configuration and fixed benchmark dataset must produce
stable machine-readable outputs.

The evaluation report must record:

- benchmark release or source commit
- source-code commit
- dataset generation-manifest hash
- evaluation configuration hash
- official split identifiers
- model identifier
- random seed
- package versions
- feature list and feature order
- threshold rule
- metric definitions
- output artifact hashes

Floating-point values must use a documented serialization and rounding policy.

## 15. Machine-Readable Evaluation Report

The report should contain at least:

- report schema version
- benchmark module
- benchmark release
- dataset identity
- manifest identity
- evaluation configuration identity
- execution environment
- split summary
- feature summary
- model configuration
- overall metrics
- threshold metrics
- temporal metrics
- subgroup metrics
- explainability diagnostics
- warnings and suppressed metrics
- synthetic-data limitation statement
- artifact hashes

A canonical JSON Schema must be introduced before the report is treated as an
official benchmark artifact.

## 16. Failure Conditions

An evaluation run must fail rather than silently continue when:

- required input files are missing
- the generation manifest fails verification
- required schema validation fails
- official split values are unknown
- target and competing-event definitions overlap
- prohibited model features are present
- training data contain unavailable labels
- validation or test information is used to fit preprocessing
- the configured target field is absent
- the model output row count does not match the evaluated split
- a deterministic artifact cannot be reproduced under the documented policy

## 17. Publication and Interpretation Rules

Reports must state that OpenSynHR-Bench contains synthetic data only.

Permitted claims include:

- comparison of algorithms under the documented synthetic benchmark
- verification of temporal leakage controls
- reproducibility of benchmark outputs
- analysis of synthetic temporal or subgroup behavior

Unsupported claims include:

- validity for real employee prediction
- suitability for employment decisions
- proof of organizational fairness
- causal effects of employee characteristics
- guaranteed performance in production systems

## 18. Phase 2 Implementation Sequence

The recommended implementation order is:

1. verify canonical field names and input artifact contracts
2. create the versioned evaluation YAML configuration
3. create the evaluation configuration loader and validator
4. implement prohibited-feature checks
5. implement official-split loading
6. implement deterministic prevalence and logistic-regression baselines
7. implement core metrics
8. add tree-based baselines
9. add temporal diagnostics
10. add subgroup diagnostics
11. add explainability diagnostics
12. define the evaluation-report JSON Schema
13. implement report generation and artifact hashing
14. add end-to-end determinism tests
15. document interpretation limitations and reproducibility commands

## 19. Phase 2 Design Gate

No executable evaluation configuration should be finalized until the following
have been verified from the repository:

- exact target-label field name
- exact label-availability representation
- exact reference-date field name
- exact split field name and allowed split values
- exact employment-episode identifier
- exact person identifier, when present
- current prohibited-feature registry
- feature types in the canonical feature schema
- available machine-learning dependencies