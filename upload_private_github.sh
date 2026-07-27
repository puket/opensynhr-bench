#!/usr/bin/env bash
set -euo pipefail

OWNER="${1:-pmeesad}"
REPO_NAME="${2:-opensynhr-bench}"
DESCRIPTION="Open temporal synthetic HR benchmark for attrition, drift, fairness, and explainability"
FULL_NAME="$OWNER/$REPO_NAME"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

command -v git >/dev/null || { echo "git is required" >&2; exit 1; }
command -v gh >/dev/null || { echo "GitHub CLI (gh) is required: https://cli.github.com/" >&2; exit 1; }

if ! gh auth status --hostname github.com >/dev/null 2>&1; then
  gh auth login --hostname github.com --web --git-protocol https
fi
gh auth setup-git --hostname github.com

echo "Authenticated as: $(gh api user --jq .login)"
echo "Target private repository: $FULL_NAME"

if [[ ! -d .git ]]; then
  git init -b main
  git add .
  git commit -m "chore: establish OpenSynHR-Bench specification v0.1 draft"
fi

if gh repo view "$FULL_NAME" >/dev/null 2>&1; then
  visibility="$(gh repo view "$FULL_NAME" --json visibility --jq .visibility)"
  [[ "$visibility" == "PRIVATE" ]] || { echo "Existing repository is not private; stopping." >&2; exit 1; }
  git remote get-url origin >/dev/null 2>&1 || git remote add origin "https://github.com/$FULL_NAME.git"
  git push -u origin main
else
  gh repo create "$FULL_NAME" --private --description "$DESCRIPTION" --source . --remote origin --push
fi

gh repo view "$FULL_NAME" --json nameWithOwner,visibility,url,defaultBranchRef \
  --jq '{name: .nameWithOwner, visibility: .visibility, url: .url, defaultBranch: .defaultBranchRef.name}'
