#pragma once

#include <set>
#include "pearlhash-host.h"
#include "../../sycl/pearlhash/merkle-host.h"
#include "../../sycl/pearlhash/claim.h"
#include "../../sycl/pearlhash/seed.inc"

// Independent retained legacy stream and the qualified compact stream. Keeping
// these here lets the regression run without SDKs or archived experiments.
static int8_t old_gv(uint32_t seed, uint32_t idx, bool positive) {
  uint32_t x = seed + idx * 0x9e3779b9u;
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return positive ? int8_t(63 + (x & 1u)) : int8_t((x & 127u) - 64);
}
static int8_t qualified_gv(uint32_t seed, uint32_t idx) { return int8_t(idx < 32 ? 63 + ((seed >> idx) & 1u) : 64); }
