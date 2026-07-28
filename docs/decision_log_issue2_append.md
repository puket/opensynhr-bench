Append the following rows to `docs/decision_log.md` when Issue #2 is approved:

| D-009 | 2026-07-28 | Separate synthetic person identity from employment episodes. | Supports rehire without overlapping or reusing one continuous episode. | Benchmark Steward | Accepted |
| D-010 | 2026-07-28 | Use dual-time semantics with business-effective time and system-availability time. | Prevents late-recorded information from leaking into earlier reference dates. | Benchmark Steward | Accepted |
| D-011 | 2026-07-28 | Treat `effective_end` as exclusive and null as open-ended. | Provides deterministic as-of joins and avoids boundary duplication. | Benchmark Steward | Accepted |
| D-012 | 2026-07-28 | Define voluntary resignation as the sole primary positive separation type. | Preserves target clarity; all other configured final separations are competing events by default. | Benchmark Steward | Accepted |
| D-013 | 2026-07-28 | Prohibit post-notice, separation, and target-derived fields from clean feature marts. | Establishes a formal temporal leakage blacklist. | Benchmark Steward | Accepted |
| D-014 | 2026-07-28 | Retain employees with shorter than six months of history and report available-history denominators. | Avoids excluding early-tenure attrition and avoids treating unavailable history as zero behavior. | Benchmark Steward | Accepted |
