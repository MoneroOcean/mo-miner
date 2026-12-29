// Source-derived CPU key/opening-policy regression. The BLAKE3 spy captures its
// exact input only; full digest/proof correctness is verified independently.
#include "test-check.h"
#include "native/job-boundary.h"
#include "sycl/pearlhash/claim.h"
using test::require;

using namespace mom_pearlhash; // ProofAxis and the canonical opening axes
static std::array<uint8_t, 128> keyed_input;
namespace pearlhash_b3 {
static void b3(const uint8_t* p, size_t n, const void*, uint8_t*) {
  if (n != 128) throw std::runtime_error("key length");
  std::copy(p, p + n, keyed_input.begin());
}
} // namespace pearlhash_b3
#include "config_pattern.inc"

#include "compact_profile.inc"

int main() {
  return run_checked_main([] {
    require(CompactProfile::supports(32640, 15360, 65536, 128), "shape");
    const int unsupported[][4] = {{32641, 15360, 65536, 128}, {32640, 15361, 65536, 128},
                                  {32640, 15360, 65536, 256}, {32640, 15360, 8192, 128},
                                  {0, 15360, 65536, 128},     {2147483520, 15360, 65536, 128}};
    for (const auto& [m, n, k, rank] : unsupported) require(!CompactProfile::supports(m, n, k, rank), "invalid shape");
    std::array<uint8_t, 76> header{};
    for (int i = 0; i < 76; ++i) header[i] = uint8_t(i);
    std::array<uint8_t, 32> key{};
    CompactProfile::derive_key(header.data(), key.data());
    require(std::equal(header.begin(), header.end(), keyed_input.begin()), "header");
    // K, rank, then the six-byte A and B patterns. The remaining bytes are reserved zeros.
    constexpr std::array<uint8_t, 52> gold{0, 0, 1, 0, 128, 0, 0, 0, 0, 1, 7, 11, 0, 0, 7, 1, 3, 3, 0, 0};
    require(std::equal(gold.begin(), gold.end(), keyed_input.begin() + 76), "canonical config");
    std::vector<int> rows, cols;
    unsigned origins = 0;
    for (int row = 0; row < 768; ++row)
      for (int col = 0; col < 512; ++col) {
        bool valid = row % 192 < 16 && row % 2 == 0 && col % 256 < 56 && col % 16 < 8;
        require(CompactProfile::lists(row, col, 768, 512, rows, cols) == valid, "origin");
        if (!valid) {
          require(rows.empty() && cols.empty(), "invalid stale lists");
          continue;
        }
        ++origins;
        require(rows.size() == 24 && cols.size() == 8, "counts");
        for (int i = 0; i < 24; ++i) require(rows[i] == row + (i / 2) * 16 + i % 2, "row opening");
        for (int i = 0; i < 8; ++i) require(cols[i] == col + (i / 2) * 64 + (i % 2) * 8, "column opening");
      }
    for (const auto rc : {std::array<int, 2>{-1, 0}, {0, -1}, {32640, 0}, {0, 15360}, {32639, 15359}})
      require(!CompactProfile::lists(rc[0], rc[1], 32640, 15360, rows, cols), "bounds");
    uint32_t factor = 0;
    require(mom_pearlhash::pearlhash_adjustment_factor(24, 8, 65536, 128, &factor) && factor == 12582912, "factor");
    std::printf("P24_SOURCE_POLICY_PASS origins=%u config=canonical factor=%u stale_lists=cleared "
                "invalid_shapes=rejected GPU_calls=0\n",
                origins, factor);
  }, "FAIL ");
}
