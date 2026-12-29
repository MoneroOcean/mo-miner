// Host-only lifecycle and footprint checks.  The tiny layout is injectable so this test never
// allocates a real ZHash arena and never needs a SYCL runtime or physical GPU.

#include "sycl-profile.h"
#include <cstdint>
#include <iostream>

#include "../../sycl/zhash/session-layout.h"

namespace {

// Smallest test arena here that retains the production HIP parent-record widths.
using Tiny = mom_zhash::ZHashArenaLayout<512>;

template <typename Layout>
constexpr bool footprint(std::size_t initial, std::size_t later, std::uint64_t bytes, std::size_t local) {
  return Layout::slot_count == initial && Layout::LaterLayout::slot_count == later && Layout::device_bytes == bytes &&
         Layout::local_memory_bytes == local;
}

int test_footprint() {
  using Fast = mom_zhash::FastZHashArenaLayout;
  using Default = mom_zhash::DefaultZHashArenaLayout;
#ifdef MOM_ZHASH_INTEL_LATE_BUCKETS
  // Intel builds without CUDA (compact records) also space their bucket counters four words apart.
  constexpr bool compact = mom_equihash::compact_zhash_records;
  static_assert(mom_equihash::bucket_count_stride == (compact ? 4 : 1));
#if defined(__linux__) || !defined(MOM_SYCL_HAS_CUDA)
  static_assert(footprint<Fast>(36634624, 46071808, compact ? 3132137724ull : 3684442364ull, 19440));
#else
  static_assert(footprint<Fast>(36700160, 46137344, 3690209532ull, 19456));
#endif
  static_assert(footprint<Default>(38273024, 46137344, compact ? 3200033020ull : 3753124092ull, 19456));
  using Tiled = mom_zhash::TiledZHashArenaLayout;
  static_assert(Tiled::InitialLayout::tile_slots == 128 && Tiled::LaterLayout::tile_slots == 128);
  static_assert(Tiled::slot_count == 36700160 && Tiled::LaterLayout::slot_count == 46137344);
  static_assert(Tiled::local_memory_bytes == 19456);
  // Only the untiled (Alchemist) layouts keep left-parent last-round records on Intel.
  static_assert(!Tiled::resolves_right_parents);
#elif defined(MOM_SYCL_HAS_HIP)
  static_assert(footprint<Fast>(35717120, 35717120, 2722095356ull, 33824));
  static_assert(footprint<Default>(37748736, 37748736, 2876498172ull, 34816));
  // The 13-bit later rounds (Navi 31, 32 and 48) keep the fast initial arena and add 33 MB (2.6 % more later slots).
  static_assert(footprint<mom_zhash::WideLaterZHashArenaLayout>(35717120, 36634624, 2755174652ull, 33824));
#elif defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  // AdaptiveCpp CUDA's 8-byte last-round records shrink both arenas by about 300 MB. Its round-one references add 512 KiB.
  static_assert(footprint<Fast>(35651584, 35651584, 2860245244ull, 33792));
  static_assert(footprint<Default>(37748736, 37748736, 3028017404ull, 34816));
#else
  static_assert(footprint<Fast>(35651584, 35651584, 3144868092ull, 33792));
  static_assert(footprint<Default>(37748736, 37748736, 3329417468ull, 34816));
#endif
  static_assert(Default::device_bytes + 512ull * 1024 * 1024 <= 4ull * 1024 * 1024 * 1024);
  static_assert(Tiny::slot_count == 2097152);
  static_assert(Tiny::level0_bytes == Tiny::slot_count * 20);
  static_assert(sizeof(Default::Round1Record) == 20);
  static_assert(Tiny::round1_bytes == Tiny::slot_count * 20);
  static_assert(Tiny::round2_bytes == Tiny::LaterLayout::slot_count * 16);
  constexpr unsigned late_record_bytes = mom_equihash::compact_zhash_records ? 12 : 16;
  static_assert(Tiny::round3_bytes == Tiny::LaterLayout::slot_count * late_record_bytes);
  // HIP's, AdaptiveCpp CUDA's and Intel's untiled last-round records keep only their left parent (8 bytes); the root
  // recovery resolves the right one.
  static_assert(Tiny::round4_bytes ==
                (Tiny::resolves_right_parents ? Tiny::LaterLayout::slot_count * 8 : Tiny::round3_bytes));
#if defined(MOM_SYCL_HAS_HIP) || defined(MOM_SYCL_ADAPTIVECPP_CUDA) || \
    (defined(MOM_ZHASH_INTEL_LATE_BUCKETS) && !defined(MOM_SYCL_HAS_CUDA))
  static_assert(Tiny::resolves_right_parents && Tiny::resolved_parent_bytes == Tiny::max_candidate_roots * 8);
#else
  static_assert(!Tiny::resolves_right_parents && Tiny::resolved_parent_bytes == 0);
#endif
  // AdaptiveCpp CUDA keeps 16 round-one references per candidate for the tails it rebuilds.
  static_assert(Tiny::round1_ref_bytes == (Tiny::head_only_round1 ? Tiny::max_candidate_roots * 16 * 4 : 0));
  static_assert(Tiny::head_only_round1 == profile::adaptiveCuda);
  constexpr std::size_t expected = Tiny::provenance_bytes + Tiny::bucket_counts_bytes + Tiny::candidate_root_bytes +
                                   Tiny::recovered_leaf_bytes + Tiny::recovered_valid_bytes +
                                   Tiny::verified_field_bytes + Tiny::resolved_parent_bytes + Tiny::round1_ref_bytes +
                                   Tiny::counter_bytes;
  static_assert(Tiny::device_bytes == expected);
  if (!Tiny::is_valid() || Tiny::device_bytes != expected) return 1;
  return 0;
}

int test_lifecycle() {
  mom_zhash::ZHashSessionLifecycle lifecycle(Tiny::slot_count);
  if (!lifecycle.begin() || lifecycle.status() != mom_zhash::SessionStatus::running) return 1;
  if (!lifecycle.generated(0) || lifecycle.stage() != 1) return 2;
  for (unsigned round = 0; round < 4; ++round) {
    if (!lifecycle.flat_output(12u - round) || !lifecycle.scattered(0)) return 3;
  }
  if (lifecycle.stage() != 5 || !lifecycle.flat_output(1) || !lifecycle.roots(1, 1)) return 4;
  lifecycle.finish(true);
  if (lifecycle.status() != mom_zhash::SessionStatus::solved || lifecycle.root_count() != 1 ||
      lifecycle.zero_root_count() != 1)
    return 5;
  return 0;
}

int test_overflow_resets_attempt() {
  mom_zhash::ZHashSessionLifecycle lifecycle(4);
  if (!lifecycle.begin() || !lifecycle.generated(0)) return 1;
  if (lifecycle.flat_output(5) || lifecycle.status() != mom_zhash::SessionStatus::capacity_overflow) return 2;
  if (!lifecycle.begin() || lifecycle.status() != mom_zhash::SessionStatus::running) return 3;
  if (lifecycle.generated(1) || lifecycle.status() != mom_zhash::SessionStatus::capacity_overflow) return 4;
  if (!lifecycle.begin() || !lifecycle.generated(0)) return 5;
  if (!lifecycle.flat_output(1) || lifecycle.scattered(1) ||
      lifecycle.status() != mom_zhash::SessionStatus::capacity_overflow)
    return 6;
  return 0;
}

} // namespace

int main() {
  if (const int result = test_footprint()) return 10 + result;
  if (const int result = test_lifecycle()) return 20 + result;
  if (const int result = test_overflow_resets_attempt()) return 30 + result;
  std::cout << "ZHash session layout/lifecycle: PASS\n";
}
