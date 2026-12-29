#!/usr/bin/env bash
# Publish exactly the two packaged archives of one full build with the .sha256 sidecars their package jobs wrote. The
# tag must equal package.json's version. Re-runs add only missing files and never replace published bytes.
set -euo pipefail

root="${1:?usage: publish-release.sh <download-directory>}"
version="$(node -p 'require("./package.json").version')"
case "$version" in
  ''|*[!0-9A-Za-z.-]*) printf 'Invalid package version: %s\n' "$version" >&2; exit 1 ;;
esac
tag="v$version"
if [[ "${GITHUB_REF_NAME:-}" != "$tag" ]]; then
  printf 'Release tag does not match package version: expected %s\n' "$tag" >&2
  exit 1
fi
mapfile -d '' found < <(find "$root" -type f -print0)
files=()
for name in "mom-${tag}-lin.tgz" "mom-${tag}-win.zip"; do
  mapfile -d '' archive < <(find "$root" -type f -name "$name" -print0)
  # The package job hashed the archive it audited; a missing, malformed or other sidecar stops here.
  if (( ${#archive[@]} != 1 )) || ! grep -qxE "[0-9a-f]{64}  $name" "${archive[0]}.sha256" 2>/dev/null ||
      ! (cd "$(dirname "${archive[0]}")" && sha256sum --quiet -c "$name.sha256"); then
    printf 'Expected one %s with the SHA-256 sidecar of its package job.\n' "$name" >&2
    exit 1
  fi
  files+=("${archive[0]}" "${archive[0]}.sha256")
done
if (( ${#found[@]} != 4 )); then
  printf 'Expected exactly the two archives and their sidecars; found:\n' >&2
  printf '  %s\n' "${found[@]}" >&2
  exit 1
fi
# A rerun uploads only files the release lacks. A published file is never replaced: users and deployments pin its
# SHA-256, so other bytes under the same name stop the job. The title and the placeholder notes are set once, and the
# notes are edited by hand after the first publication. Only a 404 means a first publication; an auth, network or
# API error stops here instead of trying to create a release that may exist.
query_error="$(mktemp)"
trap 'rm -f "$query_error"' EXIT
if published="$(gh api "repos/$GITHUB_REPOSITORY/releases/tags/$GITHUB_REF_NAME" \
    --jq '.assets[] | .name + " " + (.digest // "none")' 2>"$query_error")"; then
  missing=()
  for file in "${files[@]}"; do
    name="$(basename "$file")"
    current="$(awk -v name="$name" '$1 == name { print $2 }' <<< "$published")"
    if [[ -z "$current" ]]; then
      missing+=("$file")
    elif [[ "$current" != "sha256:$(sha256sum -- "$file" | awk '{print $1}')" ]]; then
      printf 'Release %s already has %s with other bytes (%s); refusing to replace it.\n' "$GITHUB_REF_NAME" "$name" \
        "$current" >&2
      exit 1
    fi
  done
  if (( ${#missing[@]} )); then
    gh release upload "$GITHUB_REF_NAME" "${missing[@]}" --repo "$GITHUB_REPOSITORY"
  else
    printf 'Release %s already has these exact files.\n' "$GITHUB_REF_NAME"
  fi
elif grep -q '(HTTP 404)' "$query_error"; then
  gh release create "$GITHUB_REF_NAME" "${files[@]}" --repo "$GITHUB_REPOSITORY" --title "$GITHUB_REF_NAME" \
    --notes "mom $GITHUB_REF_NAME"
else
  printf 'Cannot query release %s: %s\n' "$GITHUB_REF_NAME" "$(cat "$query_error")" >&2
  exit 1
fi
