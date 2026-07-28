# Schema Lock Record v0.2

## Approval checklist

- [ ] Canonical tables and grains approved
- [ ] Primary keys approved
- [ ] Foreign keys approved
- [ ] Null rules approved
- [ ] UTC timestamp policy approved
- [ ] `effective_start` / `effective_end` semantics approved
- [ ] `recorded_at` availability semantics approved
- [ ] Separation taxonomy approved
- [ ] Prohibited leakage fields approved
- [ ] Official split schema approved
- [ ] Generation manifest schema approved
- [ ] Schema tests pass

## Lock declaration

After approval under Issue #2, the files listed below form the canonical pre-alpha data contract:

- `docs/data_contracts.md`
- `docs/temporal_availability_rules.md`
- `docs/separation_taxonomy.md`
- `schemas/*.schema.json`
- `src/opensynhr/contracts.py`
- `tests/schema/test_canonical_contracts.py`
- `tests/temporal/test_temporal_contracts.py`

Changes affecting meaning require a Benchmark Change Proposal.
