#!/usr/bin/env bash
# Adds the 'ci:gpu' label to a PR whose author asked for it with a /ci-gpu comment, if the author is in
# .github/ci-gpu-allowlist.txt or has at least MIN_MERGED_PRS PRs merged into this repository, and replies
# on the PR either way. Run by .github/workflows/ci-gpu-label.yaml.
#
# Environment: REPO (owner/name), PR (number), PR_AUTHOR, COMMENTER, MIN_MERGED_PRS, ALLOWLIST (file),
# TRIGGERS_CI (1 when GH_TOKEN is not the workflow's GITHUB_TOKEN, so the label starts the CI run),
# DRY_RUN (1: print the decision instead of labeling and replying).
set -euo pipefail

label=ci:gpu

reply() {
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    echo "reply: $1"
  else
    gh pr comment "${PR}" --repo "${REPO}" --body "$1"
  fi
}

if [[ "${COMMENTER,,}" != "${PR_AUTHOR,,}" ]]; then
  reply "@${COMMENTER} only the PR author can use \`/ci-gpu\`. Maintainers can add the \`${label}\` label directly."
  exit 0
fi

allowlisted=0
if [[ -f "${ALLOWLIST}" ]] && sed 's/#.*//' "${ALLOWLIST}" | awk 'NF {print $1}' | grep -Fxiq -- "${PR_AUTHOR}"; then
  allowlisted=1
fi

merged=$(gh api -X GET search/issues -f q="repo:${REPO} is:pr is:merged author:${PR_AUTHOR}" --jq .total_count)
echo "author=${PR_AUTHOR} allowlisted=${allowlisted} merged_prs=${merged} required=${MIN_MERGED_PRS}"

if [[ "${allowlisted}" == 0 ]] && ((merged < MIN_MERGED_PRS)); then
  reply "@${PR_AUTHOR} \`/ci-gpu\` needs ${MIN_MERGED_PRS} merged PRs in this repository (you have ${merged}) or an entry in \`.github/ci-gpu-allowlist.txt\`. A maintainer will add the \`${label}\` label after review."
  exit 0
fi

if [[ "${allowlisted}" == 1 ]]; then
  reason="you are in \`.github/ci-gpu-allowlist.txt\`"
else
  reason="you have ${merged} merged PRs"
fi

if gh pr view "${PR}" --repo "${REPO}" --json labels --jq '.labels[].name' | grep -Fxq "${label}"; then
  reply "@${PR_AUTHOR} this PR already has the \`${label}\` label; GPU CI runs on every push."
  exit 0
fi

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  echo "would add label ${label}"
else
  gh api "repos/${REPO}/issues/${PR}/labels" -f "labels[]=${label}" > /dev/null
fi

if [[ "${TRIGGERS_CI}" == 1 ]]; then
  reply "@${PR_AUTHOR} added \`${label}\` (${reason}); GPU CI is starting."
else
  reply "@${PR_AUTHOR} added \`${label}\` (${reason}). GitHub does not start CI for a label added by the workflow token, so GPU CI starts on your next push (or close and reopen the PR)."
fi
