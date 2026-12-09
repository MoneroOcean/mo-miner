// Copyright GNU GPLv3 (c) 2023-2026 MoneroOcean <support@moneroocean.stream>

#include "lib-internal.h"
#include "cn-gpu/launch.h"
#include "nvidia-features.h"
#include "../native/cpu-scheduling.h"
#include <algorithm>
#include <cctype>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <vector>

// Shared runtime/discovery, launch heuristics, then algorithm admission. Algorithm entrypoints
// themselves live in their named .cpp files; these fragments share this registry's lifetime.
#include "runtime.inc"
#include "intensity.inc"
#include "hip-split-table.inc"
#include "intel-uncompressed.inc"
using mom::cpu::add_result_dev;
#include "algo-params.inc"
