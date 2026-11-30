#!/usr/bin/env bash

# GYP and its incremental-build receipt consume the x64 defines only for an x64 target.
# The single-feature form remains a boolean probe for callers.
set -eu
case "${1:-}" in
  x86_64) [[ $(uname -m) == x86_64 ]]; exit;;
  defines) [[ ${2:-x64} == x64 ]] || exit 0;;
  aes|msr|sse2|ssse3|sse4_1|xop|avx2|avx512f|vaes) ;;
  *) echo "Unrecognized CPU feature check: ${1:-}" >&2; exit 1;;
esac

# Match whole tokens in Linux feature records. Substrings in model names, "vaes", or
# "avx512f" alone are not evidence that a different instruction is available.
awk -v query="$1" '
  $1 == "flags" || $1 == "Features" {for (i = 2; i <= NF; ++i) present[$i] = 1}
  END {
    if (query != "defines") exit !(query in present)
    if ("avx512f" in present) print "-DHAVE_AVX512F"
    if ("avx2" in present) print "-DHAVE_AVX2 -DXMRIG_FEATURE_AVX2"
    if ("xop" in present) print "-DHAVE_XOP"
    if ("sse4_1" in present) print "-DXMRIG_FEATURE_SSE4_1"
    if ("ssse3" in present) print "-DHAVE_SSSE3"
    if ("sse2" in present) print "-DHAVE_SSE2"
    if ("msr" in present) print "-DXMRIG_FEATURE_MSR"
    if ("vaes" in present) print "-DHAVE_VAES"
  }
' /proc/cpuinfo
