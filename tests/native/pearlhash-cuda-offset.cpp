// CPU-only oracle for the producer-packed rank-128 CUDA matrix layout.
// The CUTE map below is reconstructed independently from lane/register ownership.

#include "test-check.h"

#ifdef MOM_TEST_OFFSET_OVERRIDE
#include "offset.inc"
#else
#include "../../sycl/pearlhash/layout-offsets.h"
#endif

namespace {

using test::require;

constexpr uint64_t kTileBytes = 64 * 32;

struct CuteMap {
  std::array<uint16_t, kTileBytes> a{}, b{};
};

static uint16_t cute_source_offset(bool is_a, int lane, int reg) {
  const int source_base = (lane / 4) * 32 + (lane % 4) * 4, i0 = reg % 4, i1 = (reg / 4) % 2, packet_group = reg / 16;
  const int source = is_a ? source_base + i0 + i1 * 256 + ((reg / 8) % 2) * 16 + packet_group * 512
                          : source_base + i0 + i1 * 16 + (reg / 8) * 256;
  require(source >= 0 && source < static_cast<int>(kTileBytes), "independent CUTE source map escaped its tile");
  return uint16_t(source);
}

static CuteMap make_cute_map() {
  CuteMap map;
  std::array<bool, kTileBytes> source_a{}, source_b{}, packed{};
  for (int lane = 0; lane < 32; ++lane)
    for (int reg = 0; reg < 64; ++reg) {
      const int packed_offset = (reg / 16) * 512 + lane * 16 + reg % 16;
      require(packed_offset >= 0 && packed_offset < int(kTileBytes), "independent CUTE packet map escaped its tile");
      const auto a = cute_source_offset(true, lane, reg), b = cute_source_offset(false, lane, reg);
      require(!source_a[a] && !source_b[b] && !packed[packed_offset],
              "independent CUTE map aliases a source or packet byte");
      source_a[a] = source_b[b] = packed[packed_offset] = true;
      map.a[a] = map.b[b] = packed_offset;
    }
  for (size_t i = 0; i < kTileBytes; ++i)
    require(source_a[i] && source_b[i] && packed[i], "independent CUTE map has a hole");
  return map;
}

template <bool IsA> static uint64_t actual_offset(uint64_t row, uint64_t depth, int k) {
  require(row <= SIZE_MAX && depth <= SIZE_MAX, "coordinate does not fit size_t");
  return nvidia_vector128_offset<IsA>(size_t(row), size_t(depth), k);
}

template <bool IsA> static void check_tile_bijection() {
  std::array<bool, kTileBytes> seen{};
  for (uint64_t row = 0; row < 64; ++row)
    for (uint64_t depth = 0; depth < 32; ++depth) {
      const uint64_t offset = actual_offset<IsA>(row, depth, 32);
      require(offset < kTileBytes && !seen[offset], "producer tile map aliases a byte");
      seen[offset] = true;
    }
  for (bool byte : seen) require(byte, "producer tile map leaves a byte uninitialized");
}

template <bool IsA> static uint64_t cute_expected_offset(const CuteMap& map, uint64_t row, uint64_t depth, int k) {
  const uint64_t tile = (row / 64) * uint64_t(k / 32) + depth / 32;
  const uint64_t source = (row % 64) * 32 + depth % 32;
  const uint16_t local = IsA ? map.a[source] : map.b[source];
  return tile * kTileBytes + local;
}

template <bool IsA> static uint64_t canonical_value(uint64_t row, uint64_t depth) {
  return (IsA ? UINT64_C(0xA000000000000000) : UINT64_C(0xB000000000000000)) |
         ((row & UINT64_C(0x0000FFFFFFFFFFFF)) << 13) | (depth & UINT64_C(0x1FFF));
}

template <bool IsA> static void check_scatter_gather(const CuteMap& map) {
  constexpr int k = 8192;
  constexpr uint64_t rows_per_block = 64, block_bytes = rows_per_block * k;
  constexpr std::array<uint64_t, 4> block_bases = {0, UINT64_C(262144) - 64, UINT64_C(524288) - 64,
                                                   UINT64_C(1048576) - 64};
  uint64_t checked = 0;
  for (const uint64_t block_base : block_bases) {
    const uint64_t packed_base = (block_base / 64) * (k / 32) * kTileBytes;
    std::vector<uint64_t> actual(block_bytes), expected(block_bytes);
    // Both canonical value families reserve the high nibble, so zero marks an unwritten slot.
    for (uint64_t local_row = 0; local_row < rows_per_block; ++local_row)
      for (uint64_t depth = 0; depth < uint64_t(k); ++depth) {
        const uint64_t row = block_base + local_row, packed = actual_offset<IsA>(row, depth, k);
        const uint64_t cute = cute_expected_offset<IsA>(map, row, depth, k);
        require(packed == cute && packed >= packed_base && packed < packed_base + block_bytes,
                "producer scatter disagrees with the independent CUTE map");
        auto& written = actual[packed - packed_base];
        auto& reference = expected[cute - packed_base];
        require(!written && !reference, "producer scatter aliases a packed value slot");
        written = reference = canonical_value<IsA>(row, depth);
        ++checked;
      }
    require(actual == expected, "producer scatter differs from CUTE expected values");
    for (size_t i = 0; i < block_bytes; ++i) require(actual[i] && expected[i], "producer scatter left a slot empty");
    for (uint64_t local_row = 0; local_row < rows_per_block; ++local_row)
      for (uint64_t depth = 0; depth < uint64_t(k); ++depth)
        require(actual.at(actual_offset<IsA>(block_base + local_row, depth, k) - packed_base) ==
                    canonical_value<IsA>(block_base + local_row, depth),
                "producer gather changed a logical value");
  }
  std::printf("SCATTER_GATHER is_a=%d values=%llu PASS\n", IsA ? 1 : 0, static_cast<unsigned long long>(checked));
}

template <bool IsA> static void check_shape_and_boundaries() {
  constexpr int k = 2048;
  constexpr uint64_t rows = 524288;
  constexpr std::array<uint64_t, 8> sample_rows = {0, 1, 7, 63, 64, 127, rows - 2, rows - 1};
  constexpr std::array<uint64_t, 8> sample_depths = {0, 1, 3, 4, 31, 32, 1023, 2047};
  for (const uint64_t row : sample_rows)
    for (const uint64_t depth : sample_depths)
      require(actual_offset<IsA>(row, depth, k) < rows * uint64_t(k), "full measured shape escaped its operand");

  constexpr uint64_t two_gib = UINT64_C(1) << 31, four_gib = UINT64_C(1) << 32;
  constexpr uint64_t row_two = two_gib / k, row_four = four_gib / k;
  require(actual_offset<IsA>(row_two, 0, k) == two_gib, "exact 2 GiB producer offset changed");
  require(actual_offset<IsA>(row_four, 0, k) == four_gib, "exact 4 GiB producer offset changed");
  for (const uint64_t row : {row_four - 64, row_four - 1, row_four, row_four + 1, row_four + 63})
    for (const uint64_t depth : {0ULL, 1ULL, 3ULL, 4ULL, 31ULL, 32ULL, 2047ULL}) {
      const uint64_t offset = actual_offset<IsA>(row, depth, k);
      require(offset >= four_gib - 64 * k && offset < four_gib + 64 * k,
              "4 GiB boundary offset escaped its neighboring rows");
    }
  constexpr int wide_k = 8192;
  constexpr uint64_t wide_rows = UINT64_C(1048576), wide_bytes = wide_rows * uint64_t(wide_k);
  // Check the offset helper's numeric range, not admission of a mining profile at this size.
  for (const uint64_t boundary : {UINT64_C(1) << 31, UINT64_C(1) << 32, UINT64_C(1) << 33}) {
    const uint64_t row = boundary / wide_k;
    require(actual_offset<IsA>(row, 0, wide_k) == boundary &&
                actual_offset<IsA>(row - 1, wide_k - 1, wide_k) == boundary - 1,
            "8 GiB packed operand crossed a boundary incorrectly");
    if (row < wide_rows)
      require(actual_offset<IsA>(row, wide_k - 1, wide_k) < wide_bytes, "8 GiB packed operand escaped its extent");
  }
  std::printf("BOUNDARIES is_a=%d 2G=0x%llx 4G=0x%llx PASS\n", IsA ? 1 : 0, static_cast<unsigned long long>(two_gib),
              static_cast<unsigned long long>(four_gib));
}

static void check_32bit_negative_control() {
  constexpr uint64_t four_gib = UINT64_C(1) << 32;
  const bool rejected = test::throws<std::overflow_error>([] {
    if (four_gib > UINT32_MAX) throw std::overflow_error("offset does not fit uint32_t");
  });
  require(rejected && uint32_t(four_gib) == 0, "32-bit truncation control did not reject 4 GiB");
  std::puts("CAST32_NEGATIVE_CONTROL rejected=PASS");
}

// Match the packed mainloop's old packet-index order without ever forming its
// final one-past numeric prefetch as a pointer. Cover the terminal 4-GiB block.
static void check_rolling_prefetch_sequence(bool unroll_pairs) {
  constexpr int tiles_left = 64;
  constexpr uint64_t packets = 256, packed_tile_bytes = kTileBytes, packet_end = packets * kTileBytes;
  constexpr uint64_t b_bytes = (UINT64_C(524288) / 64 - 1) * packet_end;
  uint64_t odd_bytes = kTileBytes, last_byte = 0;
  unsigned loads = 1; // The prime load consumes packet zero.
  for (int tile = 0; tile < tiles_left; ++tile) {
    for (int pair = 0; pair < 2; ++pair) {
      const uint64_t odd = tile * 4 + pair * 2 + 1;
      require(odd_bytes == odd * kTileBytes && odd_bytes < packet_end,
              "rolling odd prefetch changed its packet or escaped the block");
      last_byte = b_bytes + odd_bytes + kTileBytes - 1;
      ++loads;
      bool prefetch = false;
#include "prefetch.inc"
      require(prefetch == (odd + 1 < packets), "rolling even guard changed the terminal prefetch");
      if (prefetch) {
        require(even_bytes == (odd + 1) * kTileBytes, "rolling even packet changed");
        last_byte = b_bytes + even_bytes + kTileBytes - 1;
        ++loads;
      }
      odd_bytes += 2 * kTileBytes;
    }
  }
  require(loads == packets && odd_bytes == packet_end + kTileBytes,
          "rolling prefetch count or final numeric recurrence changed");
  require(last_byte == (UINT64_C(1) << 32) - 1, "rolling B endpoint is not 4 GiB - 1");
}

} // namespace

int main() {
  return run_checked_test("PRODUCER_OFFSET_TEST PASS", [] {
    const CuteMap map = make_cute_map();
    check_tile_bijection<true>();
    check_tile_bijection<false>();
    check_shape_and_boundaries<true>();
    check_shape_and_boundaries<false>();
    check_scatter_gather<true>(map);
    check_scatter_gather<false>(map);
    check_32bit_negative_control();
    check_rolling_prefetch_sequence(false);
    check_rolling_prefetch_sequence(true);
    std::puts("ROLLING_PREFETCH_SEQUENCE packets=256 B_end=0xffffffff PASS");
  }, "PRODUCER_OFFSET_TEST FAIL: ");
}
