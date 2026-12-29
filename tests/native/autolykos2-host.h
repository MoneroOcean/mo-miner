#pragma once

#include "test-common.h"

// Host stand-ins for the worker definitions needed by the Autolykos2 device fragments.
constexpr bool mom_sycl_portable_opencl = false;
constexpr unsigned HASH_LEN = 32;
__extension__ typedef unsigned __int128 mom_u128;
inline uint64_t mom_mul_hi_u64(const uint64_t a, const uint64_t b) {
  return static_cast<uint64_t>((static_cast<mom_u128>(a) * b) >> 64);
}

#include "../../native/job-boundary.h"
#include "../../sycl/blake2b.h"
// blake2b.inc defines AUTOLYKOS_DEVICE_INLINE for prehash.inc.
#include "blake2b.inc"
#include "prehash.inc"
