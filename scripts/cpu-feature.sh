#!/usr/bin/env bash

# Print the XMRig CPU feature defines for GYP and its incremental-build receipt. MoM builds for
# x86-64 only, so another target architecture fails the configure here.
set -eu
[[ ${1:-} == defines ]] || { echo "Usage: cpu-feature.sh defines [target-arch]" >&2; exit 1; }
[[ ${2:-x64} == x64 ]] || { echo "MoM builds for x86-64 only, not $2" >&2; exit 1; }

# Match whole tokens in Linux feature records. Substrings in model names, "vaes", or
# "avx512f" alone are not evidence that a different instruction is available.
awk '
  $1 == "flags" || $1 == "Features" {for (i = 2; i <= NF; ++i) present[$i] = 1}
  END {
    if ("avx2" in present) print "-DXMRIG_FEATURE_AVX2"
    if ("sse4_1" in present) print "-DXMRIG_FEATURE_SSE4_1"
    if ("msr" in present) print "-DXMRIG_FEATURE_MSR"
  }
' /proc/cpuinfo
