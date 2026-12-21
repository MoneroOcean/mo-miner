#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "../equihash-sycl.h"

namespace mom_equihash192_7::direct {

using Spec = mom_equihash::Equihash192_7;

template <unsigned BucketBits, unsigned SlotsPerBucket> struct BucketLayout {
  static_assert(BucketBits < Spec::collision_bits && SlotsPerBucket != 0);
  static constexpr unsigned bucket_bits = BucketBits, bucket_count = 1u << bucket_bits;
  static constexpr unsigned local_bits = Spec::collision_bits - bucket_bits, local_bins = 1u << local_bits;
  static constexpr unsigned collision_work_group = 64;
  static constexpr unsigned bucket_slot_capacity = SlotsPerBucket;
  static constexpr std::size_t slot_count = static_cast<std::size_t>(bucket_count) * bucket_slot_capacity;
  // CUDA arenas interleave the buckets in 256-slot tiles (mom_equihash::slot_position): RTX 5060 Ti
  // fixed-header solve 38.0 -> 36.5 ms (32/64/128/512 slots: 37.1/37.1/36.6/36.5 ms). Other backends keep
  // bucket-major arenas, except in a TiledBucketLayout level.
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  static constexpr unsigned tile_slots = SlotsPerBucket % 256 == 0 ? 256 : 0;
#else
  static constexpr unsigned tile_slots = 0;
#endif
  // A collision work-group stages one bucket's bin heads and slot links in local memory.
  static constexpr std::size_t local_memory_bytes =
      static_cast<std::size_t>(local_bins) * sizeof(std::uint32_t) +
      static_cast<std::size_t>(bucket_slot_capacity) * sizeof(std::uint16_t);

  static constexpr unsigned bucket_for(const std::uint32_t field) { return field >> local_bits; }
  static constexpr unsigned local_bin(const std::uint32_t field) { return field & (local_bins - 1u); }
};

template <typename Level0, typename Round1, typename Round2, typename Round3, typename Round4, typename Round5,
          typename Round6>
struct StagedArenaLayout {
  using Layout = Level0;
  using Level0Layout = Level0;
  using Round1Layout = Round1;
  using Round2Layout = Round2;
  using Round3Layout = Round3;
  using Round4Layout = Round4;
  using Round5Layout = Round5;
  using Round6Layout = Round6;
  using Level0Record = mom_equihash::PackedBucketLevel0Record<Spec, Level0Layout::local_bits>;
  using Round1Record =
      mom_equihash::PackedBucketCollisionRecord<Spec, 7, Round1Layout::local_bits, Level0Layout::bucket_bits,
                                                Level0Layout::bucket_slot_capacity>;
  using Round2Record =
      mom_equihash::PackedBucketCollisionRecord<Spec, 6, Round2Layout::local_bits, Round1Layout::bucket_bits,
                                                Round1Layout::bucket_slot_capacity>;
  using Round3Record =
      mom_equihash::PackedBucketCollisionRecord<Spec, 5, Round3Layout::local_bits, Round2Layout::bucket_bits,
                                                Round2Layout::bucket_slot_capacity>;
  using Round4Record =
      mom_equihash::PackedBucketCollisionRecord<Spec, 4, Round4Layout::local_bits, Round3Layout::bucket_bits,
                                                Round3Layout::bucket_slot_capacity>;
  using Round5Record =
      mom_equihash::PackedBucketCollisionRecord<Spec, 3, Round5Layout::local_bits, Round4Layout::bucket_bits,
                                                Round4Layout::bucket_slot_capacity>;
  using Round6Record =
      mom_equihash::PackedBucketCollisionRecord<Spec, 2, Round6Layout::local_bits, Round5Layout::bucket_bits,
                                                Round5Layout::bucket_slot_capacity>;
  using RootRecord = mom_equihash::EquihashRootRecord<Spec>;

  static_assert(Level0Layout::slot_count == Round1Layout::slot_count &&
                Level0Layout::slot_count == Round2Layout::slot_count &&
                Level0Layout::slot_count == Round3Layout::slot_count &&
                Level0Layout::slot_count == Round4Layout::slot_count &&
                Level0Layout::slot_count == Round5Layout::slot_count &&
                Level0Layout::slot_count == Round6Layout::slot_count);
  static constexpr std::size_t arena_bytes =
      Layout::slot_count * (sizeof(Level0Record) + sizeof(Round1Record) + sizeof(Round2Record) + sizeof(Round3Record) +
                            sizeof(Round4Record) + sizeof(Round5Record) + sizeof(Round6Record));

  static_assert(Layout::slot_count < (1ull << Spec::parent_ref_bits));
#if defined(__INTEL_LLVM_COMPILER) || defined(MOM_SYCL_INTEL_LAYOUT)
  static constexpr std::size_t level0_record_bytes = 28;
#else
  static constexpr std::size_t level0_record_bytes = 32;
#endif
#if defined(__INTEL_LLVM_COMPILER) || defined(MOM_SYCL_INTEL_LAYOUT)
  static constexpr std::size_t round1_record_bytes = Round1Record::word_count * sizeof(std::uint32_t);
#else
  static constexpr std::size_t round1_record_bytes = 32;
#endif
#if defined(MOM_SYCL_HAS_HIP) || defined(__INTEL_LLVM_COMPILER) || defined(MOM_SYCL_INTEL_LAYOUT) || \
    defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  static constexpr std::size_t round2_record_bytes = 24;
#else
  static constexpr std::size_t round2_record_bytes = 32;
#endif
#if defined(MOM_SYCL_HAS_HIP) || defined(__INTEL_LLVM_COMPILER) || defined(MOM_SYCL_INTEL_LAYOUT)
  static constexpr std::size_t round6_record_bytes = 12;
#else
  static constexpr std::size_t round6_record_bytes = 16;
#endif
  static_assert(sizeof(Level0Record) == level0_record_bytes && sizeof(Round1Record) == round1_record_bytes &&
                sizeof(Round2Record) == round2_record_bytes && sizeof(Round3Record) == 24 &&
                sizeof(Round4Record) == 16 && sizeof(Round5Record) == 16 &&
                sizeof(Round6Record) == round6_record_bytes && sizeof(RootRecord) == 12);
};

template <unsigned BucketBits, unsigned SlotsPerBucket>
using ArenaLayout =
    StagedArenaLayout<BucketLayout<BucketBits, SlotsPerBucket>, BucketLayout<BucketBits, SlotsPerBucket>,
                      BucketLayout<BucketBits, SlotsPerBucket>, BucketLayout<BucketBits, SlotsPerBucket>,
                      BucketLayout<BucketBits, SlotsPerBucket>, BucketLayout<BucketBits, SlotsPerBucket>,
                      BucketLayout<BucketBits, SlotsPerBucket>>;

#if defined(MOM_SYCL_HAS_HIP) || defined(__INTEL_LLVM_COMPILER) || defined(MOM_SYCL_INTEL_LAYOUT)
constexpr unsigned ProductionSlotsPerBucket = 9232;
#else
constexpr unsigned ProductionSlotsPerBucket = 9216;
#endif
using ProductionArena = ArenaLayout<12, ProductionSlotsPerBucket>;
using RetryArena = ArenaLayout<13, ProductionSlotsPerBucket / 2>;
// The Hybrid geometry: 14-bit buckets around three 12-bit middle levels.
template <typename Level0, typename Outer, typename Middle>
using HybridGeometry = StagedArenaLayout<Level0, Outer, Outer, Middle, Middle, Middle, Outer>;
using HybridArena =
    HybridGeometry<BucketLayout<14, ProductionSlotsPerBucket / 4>, BucketLayout<14, ProductionSlotsPerBucket / 4>,
                   BucketLayout<12, ProductionSlotsPerBucket>>;

#if defined(__INTEL_LLVM_COMPILER) || defined(MOM_SYCL_INTEL_LAYOUT)
// Battlemage's Hybrid layout (session.h): every level but the first in tiles (mom_equihash::slot_position). On the
// Arc B580 the round that appends to a tiled level saves 0.7-1.5 ms and the round that reads it loses 0.1-0.8 ms
// (64 slots suit the 14-bit levels and 128 the 12-bit ones; 32, 128 and 256 measured); level 0 would only pay the
// read, because its generation is not faster. Profiled solve 53.1 -> 49.0 ms. Tiles need a capacity they divide:
// 2432 and 9728 slots (2308 and 9232 in HybridArena), which also keeps the fullest buckets seen in 1152 solves, 2311
// and 8687 slots, from overflowing. A type of its own because the same worker runs HybridArena on Alchemist.
#define MOM_EQUIHASH192_7_TILED_ARENA
template <unsigned BucketBits, unsigned SlotsPerBucket, unsigned TileSlots>
struct TiledBucketLayout : BucketLayout<BucketBits, SlotsPerBucket> {
  static constexpr unsigned tile_slots = TileSlots;
};
using TiledHybridArena =
    HybridGeometry<BucketLayout<14, 2432>, TiledBucketLayout<14, 2432, 64>, TiledBucketLayout<12, 9728, 128>>;
#endif

// The queued solves on HIP and Linux Alchemist (session.h) keep only the left parent of the last two rounds' records:
// 12 bytes instead of 16 and 8 instead of 12 (mom_equihash::LeftParentRecord, as ZHash's round 4). The next round and
// the root scan are their only readers; the right parents of the few root candidates are found again before recovery
// (mom_equihash::submit_resolve_right_parents, last round first).
template <typename Arena> struct LeftParentArena : Arena {
  using Round5Record =
      mom_equihash::LeftParentRecord<Spec, Arena::Round5Layout::local_bits, Arena::Round4Layout::bucket_bits,
                                     Arena::Round4Layout::bucket_slot_capacity, 3>;
  using Round6Record =
      mom_equihash::LeftParentRecord<Spec, Arena::Round6Layout::local_bits, Arena::Round5Layout::bucket_bits,
                                     Arena::Round5Layout::bucket_slot_capacity, 2>;
  static_assert(sizeof(Round5Record) == 12 && sizeof(Round6Record) == 8);
};
// They run each backend's default layout: HIP's is ProductionArena (HybridArena's 14-bit buckets overflow there).
#ifdef MOM_SYCL_HAS_HIP
using QueuedArena = LeftParentArena<ProductionArena>;
#else
using QueuedArena = LeftParentArena<HybridArena>;
#endif
// HybridGeometry arenas: HybridArena, its queued form and TiledHybridArena.
template <typename Arena>
inline constexpr bool is_hybrid_arena =
    Arena::Level0Layout::bucket_bits == 14 && Arena::Round3Layout::bucket_bits == 12;
template <typename Arena>
inline constexpr bool resolves_right_parents = requires { Arena::Round6Record::left_parent_only; };

// Parent-bin records (sycl/equihash-core.h) shrink Equihash 192,7 rounds 2-4 to 20/16/12 bytes on RDNA and Battlemage
// (plus 24-byte parent-bin round 1 on 12-bit HIP), while 13-bit HIP keeps 32-byte exact L1, Battlemage keeps 24-byte
// exact L1, and L5/L6 keep exact two-slot records (or 12/8-byte LeftParentArena on HIP when alignment permits).
template <unsigned I, typename C, typename P>
using CompactBinRecord =
    mom_equihash::ParentBinRecord<Spec, 8 - I, C::local_bits, Spec::collision_bits, P::bucket_bits, P::local_bits,
                                  7 - I>;

template <typename A> struct CompactArena : A {
  using Round1Record = std::conditional_t<A::Layout::bucket_bits >= 13 || is_hybrid_arena<A>,
                                          typename A::Round1Record,
                                          CompactBinRecord<1, typename A::Round1Layout, typename A::Level0Layout>>;
  using Round2Record = CompactBinRecord<2, typename A::Round2Layout, typename A::Round1Layout>;
  using Round3Record = CompactBinRecord<3, typename A::Round3Layout, typename A::Round2Layout>;
  using Round4Record = CompactBinRecord<4, typename A::Round4Layout, typename A::Round3Layout>;
  static_assert(sizeof(Round1Record) == (A::Layout::bucket_bits == 13 ? 32 : 24) && sizeof(Round2Record) == 20 &&
                sizeof(Round3Record) == 16 && sizeof(Round4Record) == 12);
  static_assert(alignof(Round3Record) == 16 && Round4Record::tag_bits == 0);
  static_assert(Spec::proof_indices == 128 && Spec::collision_bits == 24);
};

template <typename A>
inline constexpr bool compact = mom_equihash::keeps_parent_bin<typename A::Round2Record>;

#ifdef MOM_SYCL_HAS_HIP
static_assert(!mom_equihash::keeps_parent_bin<CompactArena<RetryArena>::Round1Record> &&
              sizeof(CompactArena<RetryArena>::Round1Record) == 32);
static_assert(CompactArena<RetryArena>::Round2Record::tag_bits == 11 &&
              CompactArena<RetryArena>::Round3Record::tag_bits == 8);
static_assert(sizeof(CompactArena<RetryArena>::Round5Record) == 16 &&
              sizeof(CompactArena<RetryArena>::Round6Record) == 12 &&
              !resolves_right_parents<CompactArena<RetryArena>>);
static_assert(compact<LeftParentArena<CompactArena<RetryArena>>> &&
              resolves_right_parents<LeftParentArena<CompactArena<RetryArena>>> &&
              sizeof(LeftParentArena<CompactArena<RetryArena>>::Round5Record) == 12 &&
              sizeof(LeftParentArena<CompactArena<RetryArena>>::Round6Record) == 8);
static_assert(mom_equihash::keeps_parent_bin<CompactArena<ProductionArena>::Round1Record> &&
              CompactArena<ProductionArena>::Round1Record::tag_bits == 12 &&
              CompactArena<ProductionArena>::Round2Record::tag_bits == 12 &&
              CompactArena<ProductionArena>::Round3Record::tag_bits == 8);
#endif
#ifdef MOM_EQUIHASH192_7_TILED_ARENA
static_assert(!mom_equihash::keeps_parent_bin<CompactArena<TiledHybridArena>::Round1Record> &&
              CompactArena<TiledHybridArena>::Round2Record::tag_bits == 10 &&
              CompactArena<TiledHybridArena>::Round3Record::tag_bits == 6);
static_assert(!mom_equihash::keeps_parent_bin<CompactArena<HybridArena>::Round1Record> &&
              CompactArena<HybridArena>::Round2Record::tag_bits == 10 &&
              CompactArena<HybridArena>::Round3Record::tag_bits == 6);
#endif

template <typename Storage, typename Active>
inline constexpr bool arena_storage_compatible =
    sizeof(typename Storage::Level0Record) >= sizeof(typename Active::Level0Record) &&
    alignof(typename Storage::Level0Record) >= alignof(typename Active::Level0Record) &&
    sizeof(typename Storage::Round1Record) >= sizeof(typename Active::Round1Record) &&
    alignof(typename Storage::Round1Record) >= alignof(typename Active::Round1Record) &&
    sizeof(typename Storage::Round2Record) >= sizeof(typename Active::Round2Record) &&
    alignof(typename Storage::Round2Record) >= alignof(typename Active::Round2Record) &&
    sizeof(typename Storage::Round3Record) >= sizeof(typename Active::Round3Record) &&
    alignof(typename Storage::Round3Record) >= alignof(typename Active::Round3Record) &&
    sizeof(typename Storage::Round4Record) >= sizeof(typename Active::Round4Record) &&
    alignof(typename Storage::Round4Record) >= alignof(typename Active::Round4Record) &&
    sizeof(typename Storage::Round5Record) >= sizeof(typename Active::Round5Record) &&
    alignof(typename Storage::Round5Record) >= alignof(typename Active::Round5Record) &&
    sizeof(typename Storage::Round6Record) >= sizeof(typename Active::Round6Record) &&
    alignof(typename Storage::Round6Record) >= alignof(typename Active::Round6Record);

static_assert(ProductionArena::Layout::slot_count == RetryArena::Layout::slot_count);
static_assert(arena_storage_compatible<ProductionArena, RetryArena>);
static_assert(arena_storage_compatible<ProductionArena, HybridArena>);
#ifdef MOM_EQUIHASH192_7_TILED_ARENA
// TiledHybridArena's records fit the stored ones; its larger slot count is the session's (Session::arena_slots_).
static_assert(arena_storage_compatible<ProductionArena, TiledHybridArena>);
#endif
// QueuedArena's 8-byte last-round records are 8-aligned, the stored ones 4-aligned; the USM base is aligned far beyond.
static_assert(sizeof(ProductionArena::Round5Record) >= sizeof(QueuedArena::Round5Record) &&
              sizeof(ProductionArena::Round6Record) >= sizeof(QueuedArena::Round6Record));
// CompactArena's records fit in the full backing storage; HIP L3's 16-byte alignment is checked on the USM pointer.
template <typename Storage, typename Active>
inline constexpr bool compact_storage_compatible =
    sizeof(typename Storage::Level0Record) >= sizeof(typename Active::Level0Record) &&
    alignof(typename Storage::Level0Record) >= alignof(typename Active::Level0Record) &&
    sizeof(typename Storage::Round1Record) >= sizeof(typename Active::Round1Record) &&
    alignof(typename Storage::Round1Record) >= alignof(typename Active::Round1Record) &&
    sizeof(typename Storage::Round2Record) >= sizeof(typename Active::Round2Record) &&
    alignof(typename Storage::Round2Record) >= alignof(typename Active::Round2Record) &&
    sizeof(typename Storage::Round3Record) >= sizeof(typename Active::Round3Record) &&
    sizeof(typename Storage::Round4Record) >= sizeof(typename Active::Round4Record) &&
    alignof(typename Storage::Round4Record) >= alignof(typename Active::Round4Record) &&
    sizeof(typename Storage::Round5Record) >= sizeof(typename Active::Round5Record) &&
    alignof(typename Storage::Round5Record) >= alignof(typename Active::Round5Record) &&
    sizeof(typename Storage::Round6Record) >= sizeof(typename Active::Round6Record) &&
    alignof(typename Storage::Round6Record) >= alignof(typename Active::Round6Record);
#ifdef MOM_SYCL_HAS_HIP
static_assert(compact_storage_compatible<ProductionArena, CompactArena<ProductionArena>>);
static_assert(compact_storage_compatible<ProductionArena, CompactArena<RetryArena>>);
#endif
#ifdef MOM_EQUIHASH192_7_TILED_ARENA
static_assert(compact_storage_compatible<ProductionArena, CompactArena<HybridArena>>);
static_assert(compact_storage_compatible<ProductionArena, CompactArena<TiledHybridArena>>);
#endif

template <unsigned WorkGroup, typename Layout> struct LaunchLayout : Layout {
  static constexpr unsigned collision_work_group = WorkGroup;
};

template <typename Arena> class RecoverLeavesKernel;

template <typename Arena>
// Walk retained root provenance on device and mark candidates invalid if any parent escapes its arena. Left-parent
// arenas read `resolved` (2 last-round right parents per candidate, then from 2 * candidate_capacity on the 4 of the
// round before) and pack their candidates: the ones that pass are counted in `packed_count` and written in that order
// while they fit `packed_capacity`, so a queued packet carries no candidate whose two halves share a parent (the
// full records' root rule; deeper duplicates still go to the host's verification). With `split_refs` it only writes
// each candidate's round-three references, for submit_resolve_split_tails.
inline sycl::event submit_recover_leaves(
    sycl::queue& queue, const typename Arena::Level0Record* const level0,
    const typename Arena::Round1Record* const round1, const typename Arena::Round2Record* const round2,
#ifdef MOM_SYCL_HAS_HIP
    const typename Arena::Round3Record* const round3,
#else
    const mom_equihash::SplitRecordHead* const round3_heads, const std::uint32_t* const round3_tails,
#endif
    const typename Arena::Round4Record* const round4, const typename Arena::Round5Record* const round5,
    const typename Arena::Round6Record* const round6, const typename Arena::RootRecord* const roots,
    const std::uint32_t* const candidate_count, const std::uint32_t candidate_capacity, std::uint32_t* const leaves,
    std::uint8_t* const valid, const std::uint32_t* const resolved = nullptr,
    std::uint32_t* const packed_count = nullptr, const std::uint32_t packed_capacity = 0,
    std::uint32_t* const split_refs = nullptr) {
  constexpr std::uint32_t slots = static_cast<std::uint32_t>(Arena::Layout::slot_count);
  return queue.parallel_for<RecoverLeavesKernel<Arena>>(sycl::range<1>(candidate_capacity),
                                                        [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
    const unsigned candidate = static_cast<unsigned>(id[0]);
    if (candidate >= candidate_count[0]) return;
    std::uint32_t current[Spec::proof_indices], next[Spec::proof_indices];
    const auto& root = roots[candidate];
    current[0] = mom_equihash::load_collision_left<Spec, 1>(root);
    current[1] = mom_equihash::load_collision_right<Spec, 1>(root);
    unsigned count = 2;
    // A parent reference points into the arena of the round that wrote it, addressed by that round's layout.
    bool ok = true;
    if constexpr (resolves_right_parents<Arena>) {
      // A candidate whose last-round halves share a parent is no solution: the root rule of the full records, which
      // the root scan could apply to the left parents only.
      ok = mom_equihash::expand_left_parent_round<typename Arena::Round6Layout, typename Arena::Round5Layout>(
               round6, resolved + 2 * candidate, current, next, count) &&
           mom_equihash::root_parents_distinct(current[0], current[1], current[2], current[3]) &&
           mom_equihash::expand_left_parent_round<typename Arena::Round5Layout, typename Arena::Round4Layout>(
               round5, resolved + 2 * candidate_capacity + 4 * candidate, current, next, count);
    } else {
      ok = mom_equihash::expand_recovery_round<typename Arena::Round6Layout>(round6, current, next, count) &&
           mom_equihash::expand_recovery_round<typename Arena::Round5Layout>(round5, current, next, count);
    }
    ok = ok && mom_equihash::expand_recovery_round<typename Arena::Round4Layout>(round4, current, next, count);
#ifndef MOM_SYCL_HAS_HIP
    // split_refs: stop at the round-three references (~0u for an unrecoverable candidate, whose expansion may have
    // stopped short of them) for submit_resolve_split_tails; the recovery proper runs after it.
    if (split_refs != nullptr) {
      constexpr unsigned refs = Spec::proof_indices >> 3; // two per root, doubled by rounds 6, 5 and 4
      for (unsigned i = 0; i < refs; ++i) split_refs[candidate * refs + i] = ok ? current[i] : ~0u;
      return;
    }
#endif
#ifdef MOM_SYCL_HAS_HIP
    ok = ok && mom_equihash::expand_recovery_round<typename Arena::Round3Layout>(round3, current, next, count);
#else
    ok = ok && mom_equihash::expand_split_recovery_round<typename Arena::Round3Layout, typename Arena::Round3Record>(
                   round3_heads, round3_tails, current, next, count);
#endif
    ok = ok && mom_equihash::expand_recovery_round<typename Arena::Round2Layout>(round2, current, next, count) &&
         mom_equihash::expand_recovery_round<typename Arena::Round1Layout>(round1, current, next, count);
    unsigned slot = candidate;
    if constexpr (resolves_right_parents<Arena>) {
      // A candidate that recovers takes the next packed slot.
      for (unsigned i = 0; i < count; ++i) ok = ok && current[i] < slots;
      if (!ok) return;
      slot = mom_equihash::global_atomic_u32(packed_count[0]).fetch_add(1u);
      if (slot >= packed_capacity) return;
    }
    const unsigned base = slot * Spec::proof_indices;
    for (unsigned i = 0; i < count; ++i) {
      ok = ok && current[i] < slots;
      if (ok) {
        leaves[base + i] = mom_equihash::load_bucket_level0_leaf(
            level0[mom_equihash::reference_position<typename Arena::Level0Layout>(current[i])]);
      }
    }
    if (ok) mom_equihash::pow::canonicalize_leaves<Spec::k>(leaves + base);
    valid[slot] = ok;
  });
}

template <typename Arena> class CompactPrefixKernel;
template <typename Arena> class CompactGatherKernel;

// Expand each root candidate in [0, raw_capacity) through L6 and L5 records (full or left-parent with `resolved`),
// filter by root_parents_distinct, and pack surviving candidates' eight L4 references into [0, packed_capacity).
// Out-of-range or unresolved references flag a miss so the session falls back to slots.
template <typename Arena>
inline sycl::event submit_compact_prefix(sycl::queue& queue, const typename Arena::Round5Record* const round5,
                                         const typename Arena::Round6Record* const round6,
                                         const typename Arena::RootRecord* const roots,
                                         const std::uint32_t* const candidate_count, const std::uint32_t raw_capacity,
                                         std::uint32_t* const r4_refs, std::uint8_t* const valid,
                                         std::uint32_t* const packed_count, const std::uint32_t packed_capacity,
                                         std::uint32_t* const misses, const std::uint32_t* const resolved = nullptr) {
  static_assert(compact<Arena>);
  return queue.parallel_for<CompactPrefixKernel<Arena>>(sycl::range<1>(raw_capacity),
                                                        [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
    const std::uint32_t candidate = static_cast<std::uint32_t>(id[0]);
    if (candidate >= candidate_count[0]) return;
    std::uint32_t current[8], next[8];
    const auto& root = roots[candidate];
    current[0] = mom_equihash::load_collision_left<Spec, 1>(root);
    current[1] = mom_equihash::load_collision_right<Spec, 1>(root);
    unsigned count = 2;
    if constexpr (resolves_right_parents<Arena>) {
      if (!mom_equihash::expand_left_parent_round<typename Arena::Round6Layout, typename Arena::Round5Layout>(
              round6, resolved + 2 * candidate, current, next, count)) {
        mom_equihash::global_atomic_u32(*misses).fetch_add(1u);
        return;
      }
      if (!mom_equihash::root_parents_distinct(current[0], current[1], current[2], current[3])) return;
      if (!mom_equihash::expand_left_parent_round<typename Arena::Round5Layout, typename Arena::Round4Layout>(
              round5, resolved + 2 * static_cast<std::size_t>(raw_capacity) + 4 * candidate, current, next, count)) {
        mom_equihash::global_atomic_u32(*misses).fetch_add(1u);
        return;
      }
    } else {
      if (!mom_equihash::expand_recovery_round<typename Arena::Round6Layout>(round6, current, next, count)) {
        mom_equihash::global_atomic_u32(*misses).fetch_add(1u);
        return;
      }
      if (!mom_equihash::root_parents_distinct(current[0], current[1], current[2], current[3])) return;
      if (!mom_equihash::expand_recovery_round<typename Arena::Round5Layout>(round5, current, next, count)) {
        mom_equihash::global_atomic_u32(*misses).fetch_add(1u);
        return;
      }
    }
    for (unsigned i = 0; i < 8; ++i) {
      if (current[i] >= Arena::Round4Layout::slot_count) {
        mom_equihash::global_atomic_u32(*misses).fetch_add(1u);
        return;
      }
    }
    const std::uint32_t slot = mom_equihash::global_atomic_u32(*packed_count).fetch_add(1u);
    if (slot >= packed_capacity) return;
    valid[slot] = 0;
    std::uint32_t* const dst = r4_refs + static_cast<std::size_t>(slot) * 8u;
    for (unsigned i = 0; i < 8; ++i) dst[i] = current[i];
  });
}

// Gather 128 canonical leaves for each compact candidate in [begin, begin + size), decoding exact L1 pairs when L1
// keeps slots or reading resolved L0 references when L1 is a parent-bin record.
template <typename Arena>
inline sycl::event submit_compact_gather(sycl::queue& queue, const typename Arena::Level0Record* const level0,
                                         const typename Arena::Round1Record* const round1,
                                         const std::uint32_t* const refs, const std::uint32_t* const candidate_count,
                                         const std::uint32_t candidate_begin, const std::uint32_t candidate_size,
                                         const std::uint32_t root_capacity, std::uint32_t* const leaves,
                                         std::uint8_t* const valid, std::uint32_t* const misses) {
  static_assert(compact<Arena>);
  return queue.parallel_for<CompactGatherKernel<Arena>>(sycl::range<1>(candidate_size),
                                                        [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
    const std::uint32_t candidate = candidate_begin + static_cast<std::uint32_t>(id[0]);
    if (candidate >= candidate_count[0] || candidate >= root_capacity) return;
    std::uint32_t* const out = leaves + static_cast<std::size_t>(candidate) * Spec::proof_indices;
    if constexpr (mom_equihash::keeps_parent_bin<typename Arena::Round1Record>) {
      const std::uint32_t* const src = refs + static_cast<std::size_t>(candidate) * Spec::proof_indices;
      for (unsigned i = 0; i < Spec::proof_indices; ++i) {
        if (src[i] == ~0u) return;
        if (src[i] >= Arena::Level0Layout::slot_count) {
          mom_equihash::global_atomic_u32(*misses).fetch_add(1u);
          return;
        }
      }
      for (unsigned i = 0; i < Spec::proof_indices; ++i) {
        out[i] = mom_equihash::load_bucket_level0_leaf(
            level0[mom_equihash::reference_position<typename Arena::Level0Layout>(src[i])]);
      }
    } else {
      const std::uint32_t* const src = refs + static_cast<std::size_t>(candidate) * (Spec::proof_indices / 2);
      for (unsigned i = 0; i < Spec::proof_indices / 2; ++i) {
        if (src[i] == ~0u) return;
        if (src[i] >= Arena::Round1Layout::slot_count) {
          mom_equihash::global_atomic_u32(*misses).fetch_add(1u);
          return;
        }
      }
      for (unsigned i = 0; i < Spec::proof_indices / 2; ++i) {
        const auto& rec = round1[mom_equihash::reference_position<typename Arena::Round1Layout>(src[i])];
        const std::uint32_t left = mom_equihash::load_bucket_collision_parent(rec, false);
        const std::uint32_t right = mom_equihash::load_bucket_collision_parent(rec, true);
        if (left >= Arena::Level0Layout::slot_count || right >= Arena::Level0Layout::slot_count) {
          mom_equihash::global_atomic_u32(*misses).fetch_add(1u);
          return;
        }
        out[2 * i] = mom_equihash::load_bucket_level0_leaf(
            level0[mom_equihash::reference_position<typename Arena::Level0Layout>(left)]);
        out[2 * i + 1] = mom_equihash::load_bucket_level0_leaf(
            level0[mom_equihash::reference_position<typename Arena::Level0Layout>(right)]);
      }
    }
    mom_equihash::pow::canonicalize_leaves<Spec::k>(out);
    valid[candidate] = 1;
  });
}

} // namespace mom_equihash192_7::direct
