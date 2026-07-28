# Decision Log

Use this file for decisions that materially constrain the benchmark.

| ID | Date | Decision | Rationale | Approved by | Status |
|---|---|---|---|---|---|
| D-001 | 2026-07-28 | All benchmark microdata are synthetic-from-scratch. | Avoid privacy risk and preserve open reproducibility. | Benchmark Steward | Accepted |
| D-002 | 2026-07-28 | Canonical unit is employment episode–reference month. | Supports rehire episodes and temporal prediction. | Benchmark Steward | Accepted |
| D-003 | 2026-07-28 | Primary horizon is 90 days. | Matches early-warning use case while allowing temporal evaluation. | Benchmark Steward | Accepted |
| D-004 | 2026-07-28 | GitHub repository remains private during pre-alpha development. | Allows controlled design review before public claims or releases. | Benchmark Steward | Accepted |
| D-005 | 2026-07-28 | Hidden-test configurations are hash-registered before evaluation. | Reduces designer–evaluator bias and post-result rule changes. | Benchmark Steward | Accepted |
| D-006 | 2026-07-28 | Approve Benchmark Charter v0.1 for private pre-alpha development. | Establishes the governing research and engineering specification before generator implementation and experimental results. | Benchmark Steward | Accepted |
| D-007 | 2026-07-28 | Require an independent methodological reviewer before sealed-test approval. | Reduces designer–evaluator bias and protects hidden-test integrity. | Benchmark Steward | Accepted |
| D-008 | 2026-07-28 | Prohibit public release and DOI assignment during Phase 0 and early Phase 1. | Prevents an incomplete benchmark from being represented as a stable research artifact. | Benchmark Steward | Accepted |

## Decision procedure

A new entry is required when a decision changes or locks:

- target definition
- official temporal split
- schema
- scenario semantics
- metric hierarchy
- hidden-test governance
- release compatibility
- licensing
