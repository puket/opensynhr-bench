# Collaboration Workflow

## Branches

- `main`: reviewed and integration-ready work
- `feature/<issue-number>-<short-name>`: implementation
- `docs/<issue-number>-<short-name>`: documentation
- `fix/<issue-number>-<short-name>`: defect correction

## Required flow

1. Create or assign an issue.
2. Create a branch from current `main`.
3. Commit a bounded change with tests/documentation.
4. Push the branch.
5. Open a pull request.
6. Resolve review comments.
7. Merge by squash.
8. Delete the merged branch.

## Commit examples

```text
feat(generator): add employment episode generation
test(temporal): reject records available after reference date
docs(schema): define separation reason mapping
fix(labels): exclude post-notice employee-month rows
```

## Student independence

Student contributors must document methodological choices and limitations. Advisor review should verify rigor without replacing the student's analysis and reasoning.
