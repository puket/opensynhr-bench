# Private Repository Setup

This pre-alpha repository should remain private until the generator MVP, Mini dataset, schema tests, temporal-leakage tests, and baseline smoke tests are operational.

## Initial repository state

- Visibility: Private
- Default branch: main
- Releases: none
- Zenodo integration: disabled
- Hidden tests: store only hashes in the student-accessible repository
- Large generated datasets: do not commit to the main branch

## Initial commit message

```text
chore: establish OpenSynHR-Bench specification v0.1 draft
```

## Recommended branch protection after adding collaborators

- Require a pull request before merging
- Require at least one approval
- Require status checks to pass
- Block force pushes and branch deletion
