#!/usr/bin/env bash
# Find the full build a release tag publishes: the newest successful "Stability" run that was dispatched by hand on
# exactly the tagged commit of this repository. Writes run_id=<id> to GITHUB_OUTPUT.
# The exact SHA also fixes the workflow file that run used, so the branch it was dispatched on does not matter. Pull
# request and push runs, forks, other workflows and unfinished or failed runs never qualify.
set -euo pipefail

repo="${GITHUB_REPOSITORY:?}"
sha="${GITHUB_SHA:?}"
[[ "$sha" =~ ^[0-9a-f]{40}$ ]] || { printf 'Malformed commit SHA: %s\n' "$sha" >&2; exit 1; }
id="$(gh api "repos/$repo/actions/workflows/stability.yml/runs?event=workflow_dispatch&head_sha=$sha&status=success&per_page=100" \
  --jq "[.workflow_runs[] | select(.path == \".github/workflows/stability.yml\" and .event == \"workflow_dispatch\" and
    .head_sha == \"$sha\" and .status == \"completed\" and .conclusion == \"success\" and
    .repository.full_name == \"$repo\" and .head_repository.full_name == \"$repo\")] | max_by(.run_number) | .id // empty")"
if [[ ! "$id" =~ ^[0-9]+$ ]]; then
  printf 'No successful dispatched Stability run of %s. Dispatch the Stability workflow on this commit, wait for it\n' "$sha" >&2
  printf 'to pass, then rerun this job. Its archives expire 3 days after that run.\n' >&2
  exit 1
fi
printf 'Publishing the archives of run %s.\n' "$id"
printf 'run_id=%s\n' "$id" >> "${GITHUB_OUTPUT:?}"
