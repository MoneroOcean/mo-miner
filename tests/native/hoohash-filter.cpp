// Fixture for tests/hoohash-host.js: the device search filter (sycl/hoohash/phased.inc with the device BLAKE3;
// first.inc contains the digest helpers from hoohash.cpp) as host code against canonical host math. A lane shares no state with
// other lanes, so one nonce is plain scalar code, and the host's double arithmetic is IEEE, as the filter expects of a
// device.
//
// usage: hoohash-filter BLOB_HEX160 NONCES; lists differences from canonical math for each filter starting at the
// blob's nonce. Exits 1 after the scan if either filter differs, or 3 on a schedule mismatch.
// usage: hoohash-filter divide COUNT; compares phased_divide with x / divisor on COUNT random operands of its range and
// on its ends, and exits 1 when any quotient differs.
#include <cmath>
#include "fault-harness.h"
#include "fixture-random.h"
#include "hex-fixture.h"

// Exercise the actual G21 specialization in the Linux host fixture.
#if defined(__linux__) && !defined(_WIN32) && !defined(MOM_SYCL_INTEL_LAYOUT)
#define MOM_SYCL_INTEL_LAYOUT
#endif

namespace sycl {
inline uint32_t mul_hi(uint32_t a, uint32_t b) { return static_cast<uint32_t>((static_cast<uint64_t>(a) * b) >> 32); }
inline double floor(double x) { return std::floor(x); }
inline double fma(double a, double b, double c) { return std::fma(a, b, c); }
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

static int check_divide(uint64_t count) {
  uint64_t state = 0x9e3779b97f4a7c15ULL, differing = 0;
  const auto check = [&](double x, double divisor) {
    const double quotient = phased_divide(x, divisor);
    const double root_input = phased_divide(x, divisor, true);
    if (quotient == x / divisor &&
        (sycl::bit_cast<uint64_t>(quotient) >> 29) == (sycl::bit_cast<uint64_t>(root_input) >> 29))
      return;
    if (++differing <= 8) std::printf("%a / %a differs\n", x, divisor);
  };
  // The ends of the range: the largest x is phased_argument's for entry 1e6, hash_mod 2^32 - 1 and nibble 15.
  for (const double x : {3e6, 1e6 * 4294967295.0 * 15 + 255})
    for (const double divisor : {1.75, std::nextafter(2.0, 1.75)}) check(x, divisor);
  for (uint64_t i = 0; i < count; ++i) {
    // A significand in [1, 2) times 2^21..2^55, over a divisor in [1.75, 2).
    const uint64_t r = nextWord64(state);
    const double x = std::ldexp(sycl::bit_cast<double>(0x3ff0000000000000ULL | r >> 12), 21 + static_cast<int>(r % 35));
    check(x, sycl::bit_cast<double>(0x3ffc000000000000ULL | nextWord64(state) >> 14));
  }
  std::printf("%llu of %llu quotients differ\n", static_cast<unsigned long long>(differing),
              static_cast<unsigned long long>(count));
  return differing ? 1 : 0;
}

// Walk one element at a time with the filter's own term math, independent of its run and row packing schedules.
template <bool G21>
static bool matches_scalar(const uint8_t* blob, uint64_t nonce, const double* matrix, const uint32_t* scaled,
                           const PhasedEntry* exp_table, const PhasedEntry* sin2_table, const uint8_t digest[32]) {
  uint8_t first[32], sums[32]{}, out[32];
  const uint32_t hash_mod = prepare_first(blob, nonce, first);
  bool nonlinear = true; // Only the product resets at a row boundary.
  for (unsigned row = 0; row < 64; ++row) {
    uint32_t product = 0;
    for (unsigned col = 0; col < 64; ++col) {
      const unsigned k = row * 64 + col;
      const uint32_t nibble = (first[col / 2] >> (col & 1 ? 0 : 4)) & 15;
      if (nonlinear && nibble) {
        const auto arg = phased_argument<false, G21>(matrix[k], hash_mod, nibble, nonce & 255);
        product += phased_term<G21>(arg, nibble, exp_table, sin2_table);
      } else {
        product += scaled[k] * nibble;
      }
      nonlinear = product <= PHASED_THRESHOLD;
    }
    sums[row / 2] += static_cast<uint8_t>(product >> 22);
  }
  for (unsigned i = 0; i < 32; ++i) first[i] ^= sums[i];
  blake3_dev(out, 32, first, 32);
  return !std::memcmp(out, digest, 32);
}

int main(int argc, char** argv) {
  if (argc == 3 && !std::strcmp(argv[1], "divide")) return check_divide(std::strtoull(argv[2], nullptr, 10));
  if (argc != 3 || std::strlen(argv[1]) != 160 || mom_hoohash_math_error()) return 2;
  uint8_t blob[80];
  from_hex(argv[1], blob);
  uint64_t start = 0;
  for (unsigned i = 0; i < 8; ++i) start |= static_cast<uint64_t>(blob[72 + i]) << (8 * i);
  const uint64_t count = std::strtoull(argv[2], nullptr, 10);

  // The tables as hoohash.cpp uploads them.
  const auto matrix = std::make_unique<double[]>(4096);
  const auto scaled = std::make_unique<uint32_t[]>(PHASED_TABLE);
  const auto exp_table = std::make_unique<PhasedEntry[]>(size_t{1} << PHASED_LUT_BITS);
  const auto sin2_table = std::make_unique<PhasedEntry[]>(size_t{1} << PHASED_LUT_BITS);
  mom_hoohash_make_matrix(blob, matrix.get());
  for (unsigned k = 0; k < 4096; ++k) scaled[k] = phased_coefficient(matrix[k]);
  phased_fill_tables(exp_table.get(), sin2_table.get());

  const Header header = prepare_header(blob);
  unsigned long long generic_differing = 0, g21_differing = 0;
  for (uint64_t i = 0; i < count; ++i) {
    const uint64_t nonce = start + i;
    uint8_t canonical[32], generic[32], g21[32];
    uint32_t digest[8], out[8];
    mom_hoohash_canonical_hash(blob, nonce, canonical);
    filter_phased<PHASED_RUN_LOOP>(header, nonce, matrix.get(), scaled.get(), exp_table.get(), sin2_table.get(), 1,
                                   digest);
    // The digest must depend neither on the runs per round nor on how a run's steps are issued.
    for (uint32_t runs = 1; runs <= 4; runs *= 2)
      for (unsigned form : {PHASED_RUN_LOOP, PHASED_RUN_PRELOADED}) {
        const auto filter =
            form == PHASED_RUN_LOOP ? filter_phased<PHASED_RUN_LOOP> : filter_phased<PHASED_RUN_PRELOADED>;
        filter(header, nonce, matrix.get(), scaled.get(), exp_table.get(), sin2_table.get(), runs, out);
        if (!std::memcmp(digest, out, 32)) continue;
        std::printf("nonce %llu: %u runs per round, run form %u change the digest\n",
                    static_cast<unsigned long long>(nonce), runs, form);
        return 3;
      }
    filter_phased<PHASED_RUN_G21>(header, nonce, matrix.get(), scaled.get(), exp_table.get(), sin2_table.get(), 2, out);
    for (unsigned w = 0; w < 8; ++w) {
      store32_le_dev(generic + 4 * w, digest[w]);
      store32_le_dev(g21 + 4 * w, out[w]);
    }
    // G21 rounds periodic terms differently. Resolve disagreements against each schedule's own scalar walk.
    if (std::memcmp(generic, g21, 32)) {
      if (!matches_scalar<false>(blob, nonce, matrix.get(), scaled.get(), exp_table.get(), sin2_table.get(), generic)) {
        std::printf("nonce %llu: generic schedule changes the digest\n", static_cast<unsigned long long>(nonce));
        return 3;
      }
      if (!matches_scalar<true>(blob, nonce, matrix.get(), scaled.get(), exp_table.get(), sin2_table.get(), g21)) {
        std::printf("nonce %llu: G21 schedule changes the digest\n", static_cast<unsigned long long>(nonce));
        return 3;
      }
    }
    uint8_t emulated[32];
    filter_emulated(blob, nonce, matrix.get(), scaled.get(), exp_table.get(), sin2_table.get(), emulated);
    if (std::memcmp(emulated, generic, 32)) {
      std::printf("nonce %llu: emulated FP64 path differs\n", static_cast<unsigned long long>(nonce));
      return 3;
    }
    if (std::memcmp(canonical, generic, 32)) {
      ++generic_differing;
      std::printf("nonce %llu: generic differs\n", static_cast<unsigned long long>(nonce));
    }
    if (std::memcmp(canonical, g21, 32)) {
      ++g21_differing;
      std::printf("nonce %llu: G21 differs\n", static_cast<unsigned long long>(nonce));
    }
  }
  std::printf("generic: %llu of %llu filter digests differ from canonical math\n", generic_differing,
              static_cast<unsigned long long>(count));
  std::printf("G21: %llu of %llu filter digests differ from canonical math\n", g21_differing,
              static_cast<unsigned long long>(count));
  return generic_differing || g21_differing ? 1 : 0;
}
