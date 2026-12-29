// Copyright GNU GPLv3 (c) 2026 MoneroOcean CPU-only regression for the actual rank-128 CUDA transcript store body.
//
// The test driver supplies store.inc by extracting the production CUDA source at test time.  It deliberately accepts
// either the existing shuffle/pair producer or the direct one-word-per-lane producer: both must realize the same
// canonical 16-word record layout.

#include "test-check.h"
#include <exception>

#define CUTE_UNROLL

namespace {
using test::require;

constexpr uint32_t kLaneCount = 32, kWordsPerLane = 8, kWordsPerRecord = 16, kRecordsPerWarp = 16;
constexpr uint64_t kBEndpoint = UINT64_C(0xffffffff);

std::array<std::array<uint32_t, kWordsPerLane>, kLaneCount> g_inputs{};
uint32_t g_lane = 0;

[[maybe_unused]] uint32_t mock_shfl(uint32_t mask, uint32_t value, int delta, int word) {
  require(mask == 0xffffffffu && delta == 4 && word >= 0 && word < int(kWordsPerLane) && g_lane < kLaneCount &&
              (g_lane ^ uint32_t(delta)) < kLaneCount,
          "actual CUDA shuffle contract failed");
  (void)value;
  return g_inputs[g_lane ^ uint32_t(delta)][size_t(word)];
}

#define __shfl_xor_sync(mask, value, delta) mock_shfl(mask, value, delta, word)

struct OutputSink {
  static constexpr uint32_t kGuard = 0xcdcdcdcd;
  static constexpr size_t kPrefix = 5, kOutput = kWordsPerRecord * kRecordsPerWarp, kSuffix = 7;

  uint64_t base;
  std::array<uint32_t, kPrefix + kOutput + kSuffix> storage{};
  std::array<bool, kOutput> written{};

  explicit OutputSink(uint64_t absolute_base) : base(absolute_base) { storage.fill(kGuard); }

  uint32_t& operator[](uint64_t absolute) {
    require(absolute >= base && absolute - base < kOutput, "actual CUDA store escaped bounded output");
    const size_t slot = size_t(absolute - base);
    require(!written[slot], "actual CUDA store duplicated an output word");
    written[slot] = true;
    return storage[kPrefix + slot];
  }

  void verify() const {
    const auto guard = [](auto word) { return word == kGuard; };
    require(std::all_of(storage.begin(), storage.begin() + kPrefix, guard) &&
                std::all_of(storage.end() - kSuffix, storage.end(), guard),
            "actual CUDA store completeness/canary failure");
    // A record interleaves the eight words of a pair of lanes separated by four.
    for (size_t index = 0; index < kOutput; ++index) {
      require(written[index], "actual CUDA store left an output word missing");
      const auto slot = index / kWordsPerRecord;
      const auto lane = (slot / 4) * 8 + slot % 4 + (index % 2) * 4;
      require(storage[kPrefix + index] == g_inputs[lane][index % kWordsPerRecord / 2],
              "actual CUDA store differs from canonical dense map");
    }
  }
};

static void run_actual_store(uint32_t block_m, uint32_t block_n, uint32_t warp_m, uint32_t warp_n, uint32_t n,
                             uint32_t lane, OutputSink& transcript_out) {
  uint32_t transcript[kWordsPerLane];
  std::copy(g_inputs[lane].begin(), g_inputs[lane].end(), transcript);
  g_lane = lane;
#include "store.inc"
}

static uint64_t dense_base(uint32_t block_m, uint32_t block_n, uint32_t warp_m, uint32_t warp_n, uint32_t n) {
  const uint64_t index =
      ((uint64_t(block_m) * 2u + uint64_t(warp_m)) * uint64_t(n / 64u) + uint64_t(block_n) * 4u + uint64_t(warp_n)) *
      16u;
  return index * kWordsPerRecord;
}

static void fill_inputs(uint64_t salt) {
  for (uint32_t lane = 0; lane < kLaneCount; ++lane)
    for (uint32_t word = 0; word < kWordsPerLane; ++word)
      g_inputs[lane][word] =
          uint32_t(UINT32_C(0x9e3779b9) ^ uint32_t(salt) ^ lane * UINT32_C(0x01010101) ^ word * UINT32_C(0x1020304));
}

static void check_case(uint32_t m, uint32_t n, uint32_t block_m, uint32_t block_n, uint32_t warp_m, uint32_t warp_n,
                       uint64_t salt) {
  if (m == 0 || n == 0 || m % 128u != 0 || n % 256u != 0 || warp_m >= 2u || warp_n >= 4u || block_m >= m / 128u ||
      block_n >= n / 256u)
    throw std::runtime_error("invalid CUDA store fixture geometry");

  fill_inputs(salt ^ (uint64_t(m) << 32) ^ n);
  OutputSink output(dense_base(block_m, block_n, warp_m, warp_n, n));
  for (uint32_t lane = 0; lane < kLaneCount; ++lane)
    run_actual_store(block_m, block_n, warp_m, warp_n, n, lane, output);

  output.verify();
}

static void check_duplicate_rejected() {
  fill_inputs(UINT64_C(0xdeadbeef));
  OutputSink output(dense_base(0, 0, 0, 0, 256));
  const auto store = [&] { run_actual_store(0, 0, 0, 0, 256, 0, output); };
  store();
  require(test::throws<std::exception>(store), "duplicate-write control was accepted");
  std::puts("CUDA_STORE_NEGATIVE duplicate_write=REJECTED");
}

static void run_all() {
  constexpr uint32_t m = 8192, n = 524288;
  for (uint32_t warp_m = 0; warp_m < 2; ++warp_m)
    for (uint32_t warp_n = 0; warp_n < 4; ++warp_n)
      check_case(128, 256, 0, 0, warp_m, warp_n, UINT64_C(0x101) + warp_m * 17u + warp_n);
  check_case(m, n, 63, 2047, 1, 3, UINT64_C(0x27182818));

  const uint64_t b_endpoint = (uint64_t(2047) * 256u + uint64_t(3) * 64u + 63u) * 8192u + 8191u;
  if (b_endpoint != kBEndpoint) throw std::runtime_error("4-GiB B endpoint arithmetic changed");
  std::puts("CUDA_STORE_FIXTURE PASS source=actual rank128 words=256 canaries=PASS "
            "warp_coords=PASS endpoint_B=0xffffffff");
}

} // namespace

int main(int argc, char** argv) {
  return run_checked_main([&] {
    if (argc == 2 && std::string(argv[1]) == "--duplicate") {
      check_duplicate_rejected();
      return 0;
    }
    if (argc != 1) return 64;
    run_all();
    return 0;
  }, "CUDA_STORE_FIXTURE FAIL ");
}
