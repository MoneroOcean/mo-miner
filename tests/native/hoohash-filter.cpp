// Fixture for tests/hoohash-host.js: the device search filter (sycl/hoohash/phased.inc with the device BLAKE3;
// first.inc is prepare_first from hoohash.cpp) as host code against canonical host math. A lane shares no state with
// other lanes, so one nonce is plain scalar code, and the host's double arithmetic is IEEE, as the filter expects of a
// device.
//
// usage: hoohash-filter BLOB_HEX160 NONCES; lists the nonces from the blob's own whose filter digest differs.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace sycl {
template <typename To, typename From> inline To bit_cast(const From& from) {
  To to;
  std::memcpy(&to, &from, sizeof(to));
  return to;
}
inline double floor(double x) { return std::floor(x); }
inline float rsqrt(float x) { return 1.0f / std::sqrt(x); }
} // namespace sycl

inline uint64_t mom_mul_hi_u64(uint64_t a, uint64_t b) {
  return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
}

extern "C" {
#include "../../sycl/hoohash/host-math.h"
}

namespace mom_hoohash {
#include "../../sycl/blake3-device.inc"
#include "../../sycl/hoohash/phased.inc"
#include "first.inc"
} // namespace mom_hoohash
using namespace mom_hoohash;

int main(int argc, char** argv) {
  if (argc != 3 || std::strlen(argv[1]) != 160 || mom_hoohash_math_error()) return 2;
  uint8_t blob[80];
  for (unsigned i = 0; i < 80; ++i) {
    const char pair[3] = {argv[1][2 * i], argv[1][2 * i + 1], 0};
    blob[i] = static_cast<uint8_t>(std::strtoul(pair, nullptr, 16));
  }
  uint64_t start = 0;
  for (unsigned i = 0; i < 8; ++i) start |= static_cast<uint64_t>(blob[72 + i]) << (8 * i);
  const uint64_t count = std::strtoull(argv[2], nullptr, 10);

  // The tables as hoohash.cpp uploads them.
  const auto matrix = std::make_unique<double[]>(4096);
  const auto scaled = std::make_unique<uint64_t[]>(PHASED_TABLE);
  const auto exp_table = std::make_unique<PhasedEntry[]>(size_t{1} << PHASED_LUT_BITS);
  const auto sin2_table = std::make_unique<PhasedEntry[]>(size_t{1} << PHASED_LUT_BITS);
  mom_hoohash_make_matrix(blob, matrix.get());
  for (unsigned k = 0; k < 4096; ++k) scaled[k] = static_cast<uint64_t>(matrix[k] * .0001 * 0x1p54);
  phased_fill_tables(exp_table.get(), sin2_table.get());

  unsigned long long differing = 0;
  for (uint64_t i = 0; i < count; ++i) {
    const uint64_t nonce = start + i;
    uint8_t canonical[32], first[32], out[32];
    mom_hoohash_canonical_hash(blob, nonce, canonical);
    const uint32_t hash_mod = prepare_first(blob, nonce, first);
    // The digest must depend neither on the runs per round nor on how a run's steps are issued.
    for (uint32_t runs = 1; runs <= 2; ++runs)
      for (unsigned form = PHASED_RUN_LOOP; form <= PHASED_RUN_PRELOADED; ++form) {
        const auto filter = form == PHASED_RUN_LOOP       ? filter_phased<PHASED_RUN_LOOP>
                            : form == PHASED_RUN_UNROLLED ? filter_phased<PHASED_RUN_UNROLLED>
                                                          : filter_phased<PHASED_RUN_PRELOADED>;
        filter(first, hash_mod, nonce, matrix.get(), scaled.get(), exp_table.get(), sin2_table.get(), runs, out);
        if (!std::memcmp(canonical, out, 32)) continue;
        ++differing;
        std::printf("nonce %llu differs with %u runs per round, run form %u\n", static_cast<unsigned long long>(nonce),
                    runs, form);
      }
  }
  std::printf("%llu of %llu filter digests differ from canonical math\n", differing,
              6 * static_cast<unsigned long long>(count));
  return differing ? 1 : 0;
}
