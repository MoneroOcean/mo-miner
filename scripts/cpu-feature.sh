#!/usr/bin/env bash

# Print the XMRig CPU feature defines for GYP and its incremental-build receipt. Only an x64
# target gets any; other architectures print nothing.
set -eu
[[ ${1:-} == defines ]] || { echo "Usage: cpu-feature.sh defines [target-arch]" >&2; exit 1; }
[[ ${2:-x64} == x64 ]] || exit 0

# Match whole tokens in Linux feature records. Substrings in model names, "vaes", or
# "avx512f" alone are not evidence that a different instruction is available.
awk '
  $1 == "flags" || $1 == "Features" {for (i = 2; i <= NF; ++i) present[$i] = 1}
  END {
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
