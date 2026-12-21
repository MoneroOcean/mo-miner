#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "../equihash-core.h"

namespace mom_zhash {

using ZHashSpec = mom_equihash::ZHash144_5;

// Default arena tiling (mom_equihash::slot_position): CUDA arenas interleave the buckets in 256-slot tiles: RTX 5060 Ti
// fixed-header solve 22.65 -> 19.73 ms (tiles of 16/64/128/512 slots: 20.78/20.04/20.02/19.79 ms). Other backends keep
// bucket-major arenas unless a layout names its tile size.
constexpr unsigned default_zhash_tile_slots([[maybe_unused]] const unsigned slots_per_bucket) {
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  return slots_per_bucket % 256 == 0 ? 256 : 0;
#else
  return 0;
#endif
}

template <unsigned BucketBits, unsigned SlotsPerBucket, unsigned TileSlots = default_zhash_tile_slots(SlotsPerBucket)>
struct ZHashBucketLayout {
  static_assert(BucketBits < ZHashSpec::collision_bits && SlotsPerBucket != 0,
                "ZHash bucket geometry must be non-zero");
  static constexpr unsigned bucket_bits = BucketBits, bucket_count = 1u << bucket_bits;
  static constexpr unsigned local_bits = ZHashSpec::collision_bits - BucketBits, local_bins = 1u << local_bits;
  static constexpr unsigned collision_work_group = ZHashSpec::collision_work_group;
  static constexpr unsigned bucket_slot_capacity = SlotsPerBucket;
  static constexpr std::size_t slot_count = static_cast<std::size_t>(bucket_count) * bucket_slot_capacity;
  static_assert(TileSlots == 0 || SlotsPerBucket % TileSlots == 0, "tiles must divide the bucket capacity");
  static constexpr unsigned tile_slots = TileSlots;
  static constexpr unsigned bucket_for(const std::uint32_t field) { return field >> local_bits; }
  static constexpr unsigned local_bin(const std::uint32_t field) { return field & (local_bins - 1u); }
  static constexpr std::size_t local_memory_bytes =
      static_cast<std::size_t>(local_bins) * sizeof(std::uint32_t) +
      static_cast<std::size_t>(bucket_slot_capacity) * sizeof(std::uint16_t);
};

// Initial and later rounds can tune their bucket geometry independently. This lets a backend
// reduce collision work without truncating the arena or changing the portable layout.
// TileSlots selects a tile size for both bucket layouts; the default keeps each layout's default_zhash_tile_slots.
// ParentBins stores rounds one and two as parent-bin records (mom_equihash::ParentBinRecord, see Round1Record).
template <unsigned SlotsPerBucket, unsigned LaterSlotsPerBucket = SlotsPerBucket, unsigned LaterBucketBits = 12,
          unsigned InitialBucketBits = 12, unsigned TileSlots = ~0u, bool ParentBins = false>
struct ZHashArenaLayout : ZHashBucketLayout<InitialBucketBits, SlotsPerBucket,
                                            TileSlots == ~0u ? default_zhash_tile_slots(SlotsPerBucket) : TileSlots> {
  using InitialLayout = ZHashBucketLayout<InitialBucketBits, SlotsPerBucket,
                                          TileSlots == ~0u ? default_zhash_tile_slots(SlotsPerBucket) : TileSlots>;
  using LaterLayout = ZHashBucketLayout<LaterBucketBits, LaterSlotsPerBucket,
                                        TileSlots == ~0u ? default_zhash_tile_slots(LaterSlotsPerBucket) : TileSlots>;
  static constexpr unsigned max_candidate_roots = 8192;

  using Level0Record = mom_equihash::PackedBucketLevel0Record<ZHashSpec, InitialLayout::local_bits>;
  // Parent-bin records keep the parents' bucket and bin (or its low bits) instead of two slots: round one in one
  // 16-byte head instead of a head and a tail, round two in 12 bytes instead of 16. Their last field keeps the bits of
  // the level-zero head (20 on HIP, 21 on Intel), so precision is that of the slot records. Bits of the parent bin
  // kept (Round1Record::tag_bits, Round2Record::tag_bits): HIP 12 and 4 (5 with 13-bit later rounds), Intel 11 and 3.
  // The recovery finds the parent pairs again (Session::recover), and a header whose pairs it cannot all resolve
  // uniquely is solved again on DefaultZHashArenaLayout's slot records.
  static constexpr bool parent_bin_records = ParentBins;
  static_assert(!ParentBins || (mom_equihash::compact_zhash_records && Level0Record::compact_selection_head),
                "parent-bin records read the bin from the level-zero head");
  static constexpr unsigned final_field_bits =
      Level0Record::compact_selection_head ? 128 - (InitialLayout::local_bits + 4 * ZHashSpec::collision_bits)
                                           : ZHashSpec::collision_bits;
  using Round1Record = std::conditional_t<
      ParentBins,
      mom_equihash::ParentBinRecord<ZHashSpec, 5, InitialLayout::local_bits, final_field_bits,
                                    InitialLayout::bucket_bits, InitialLayout::local_bits, 4>,
      mom_equihash::PackedBucketCollisionRecord<ZHashSpec, 5, InitialLayout::local_bits, InitialLayout::bucket_bits,
                                                InitialLayout::bucket_slot_capacity>>;
  using Round2Record = std::conditional_t<
      ParentBins,
      mom_equihash::ParentBinRecord<ZHashSpec, 4, LaterLayout::local_bits, final_field_bits,
                                    InitialLayout::bucket_bits, InitialLayout::local_bits, 3>,
      mom_equihash::PackedBucketCollisionRecord<ZHashSpec, 4, LaterLayout::local_bits, InitialLayout::bucket_bits,
                                                InitialLayout::bucket_slot_capacity>>;
  using Round3Record =
      mom_equihash::PackedBucketCollisionRecord<ZHashSpec, 3, LaterLayout::local_bits, LaterLayout::bucket_bits,
                                                LaterLayout::bucket_slot_capacity>;
  // HIP, AdaptiveCpp CUDA and Intel's untiled (Alchemist) layouts keep only the left parent of the last round's
  // records (8 instead of 12 or 16 bytes; see LeftParentRecord): Arc A770 round 4 4.41 -> 3.78 ms and the root scan
  // 1.61 -> 1.19 ms per solve; RTX 5060 Ti round 4 3.15 -> 3.05 ms and the root scan 1.40 -> 0.98 ms (19.73 -> 19.30 ms
  // per solve, same proofs). Battlemage's tiled layout was not measured with it and keeps the full record.
#if defined(MOM_SYCL_HAS_HIP) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  static constexpr bool resolves_right_parents = true;
#elif defined(MOM_ZHASH_INTEL_LATE_BUCKETS) && !defined(MOM_SYCL_HAS_CUDA)
  static constexpr bool resolves_right_parents = TileSlots == ~0u;
#else
  static constexpr bool resolves_right_parents = false;
#endif
  using Round4Record = std::conditional_t<
      resolves_right_parents,
      mom_equihash::LeftParentRecord<ZHashSpec, LaterLayout::local_bits, LaterLayout::bucket_bits,
                                     LaterLayout::bucket_slot_capacity, 2>,
      std::conditional_t<mom_equihash::compact_zhash_records,
                         mom_equihash::PackedBucketCollisionRecord<ZHashSpec, 2, LaterLayout::local_bits,
                                                                   LaterLayout::bucket_bits,
                                                                   LaterLayout::bucket_slot_capacity>,
                         mom_equihash::CollisionRoundRecord<ZHashSpec, 4>>>;
  using RootRecord = mom_equihash::EquihashRootRecord<ZHashSpec>;

  static constexpr std::size_t level0_bytes = InitialLayout::slot_count * sizeof(Level0Record);
  static constexpr std::size_t round1_bytes = InitialLayout::slot_count * sizeof(Round1Record);
  static constexpr std::size_t round2_bytes = LaterLayout::slot_count * sizeof(Round2Record);
  static constexpr std::size_t round3_bytes = LaterLayout::slot_count * sizeof(Round3Record);
  static constexpr std::size_t round4_bytes = LaterLayout::slot_count * sizeof(Round4Record);
  static constexpr std::size_t candidate_root_bytes = max_candidate_roots * sizeof(RootRecord);
  static constexpr std::size_t recovered_leaf_bytes =
      max_candidate_roots * ZHashSpec::proof_indices * sizeof(std::uint32_t);
  static constexpr std::size_t recovered_valid_bytes = max_candidate_roots;
  static constexpr std::size_t resolved_parent_bytes =
      resolves_right_parents ? max_candidate_roots * 2 * sizeof(std::uint32_t) : 0;
  // AdaptiveCpp CUDA's flat schedule writes round-one heads only and rebuilds the tails of the records its candidates
  // name (Session::head_only_round1); this holds those references.
#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
  static constexpr bool head_only_round1 = true;
#else
  static constexpr bool head_only_round1 = false;
#endif
  static constexpr std::size_t round1_ref_bytes =
      head_only_round1 ? max_candidate_roots * (ZHashSpec::proof_indices / 2) * sizeof(std::uint32_t) : 0;
  static_assert(!(ParentBins && head_only_round1));
  // Parent-bin recovery: each candidate's 8 round-two, 16 round-one and 32 level-zero references.
  static constexpr std::size_t parent_ref_bytes =
      ParentBins ? max_candidate_roots * (ZHashSpec::proof_indices / 4 + ZHashSpec::proof_indices / 2 +
                                          ZHashSpec::proof_indices) * sizeof(std::uint32_t)
                 : 0;
  // The result packet's counts: five overflow counts, the zero-root count, and with parent-bin records the records
  // whose parent pair the recovery did not resolve uniquely.
  static constexpr unsigned result_counts = ParentBins ? 7 : 6;
  static constexpr std::size_t verified_field_bytes =
      max_candidate_roots * ZHashSpec::proof_indices * ZHashSpec::rounds * sizeof(std::uint32_t);
  static constexpr std::size_t local_memory_bytes = InitialLayout::local_memory_bytes > LaterLayout::local_memory_bytes
                                                        ? InitialLayout::local_memory_bytes
                                                        : LaterLayout::local_memory_bytes;

  // Level zero plus four retained provenance arenas. Canonical ordering is deferred until root
  // recovery, so hot collision rounds need no parallel minimum-index arenas or flat root scratch.
  static constexpr std::size_t provenance_bytes =
      level0_bytes + round1_bytes + round2_bytes + round3_bytes + round4_bytes;
  static constexpr std::size_t bucket_counts_bytes =
      (2u * InitialLayout::bucket_count + 3u * LaterLayout::bucket_count) * mom_equihash::bucket_count_stride *
      sizeof(std::uint32_t);
  static constexpr std::size_t counter_bytes =
      ((ZHashSpec::header_length + 7u) & ~std::size_t{7}) + 8u * sizeof(std::uint64_t) +
      (5u + result_counts) * sizeof(std::uint32_t); // five flat counts and the result packet's counts

  // This is the exact sum of requested device allocations, excluding allocator/runtime metadata.
  static constexpr std::size_t device_bytes = provenance_bytes + bucket_counts_bytes + candidate_root_bytes +
                                              recovered_leaf_bytes + recovered_valid_bytes + verified_field_bytes +
                                              resolved_parent_bytes + round1_ref_bytes + parent_ref_bytes +
                                              counter_bytes;

  static constexpr std::size_t logical_row_count = ZHashSpec::row_count;

  static constexpr bool is_valid() {
    return InitialLayout::local_bits <= 16 && LaterLayout::local_bits <= 16 &&
           InitialLayout::bucket_slot_capacity <= 65535 && LaterLayout::bucket_slot_capacity <= 65535;
  }
  static constexpr bool holds_logical_rows() { return InitialLayout::slot_count >= logical_row_count; }
  static_assert(is_valid(), "ZHash layout has incompatible local bucket geometry");
  static_assert(sizeof(Level0Record) == 20 && sizeof(Round1Record) == (ParentBins ? 16 : 20) &&
                    sizeof(Round2Record) == (ParentBins ? 12 : 16),
                "ZHash packed record ABI changed; update the footprint contract");
  static_assert(sizeof(Round3Record) == (mom_equihash::compact_zhash_records ? 12 : 16) &&
                    sizeof(Round4Record) == (resolves_right_parents ? 8 : sizeof(Round3Record)),
                "ZHash packed record ABI changed; update the footprint contract");
};

// The compact layout keeps Intel below a local-memory occupancy cliff. Mining retries any bounded
// overflow with the larger default layout, which also raises level-zero capacity while keeping the
// peak allocation below the documented 4 GiB device minimum.
#ifdef MOM_ZHASH_INTEL_LATE_BUCKETS
#if defined(__linux__) || !defined(MOM_SYCL_HAS_CUDA)
// The shorter strides stagger adjacent bucket heads on Alchemist (and go with the compact records on Windows).
using FastZHashArenaLayout = ZHashArenaLayout<4472, 5624, 13, 13>;
#else
using FastZHashArenaLayout = ZHashArenaLayout<4480, 5632, 13, 13>;
#endif
using DefaultZHashArenaLayout = ZHashArenaLayout<4672, 5632, 13, 13>;
// Battlemage tiles its arenas in 128-slot chunks of every bucket, so a round's appends share one moving region of
// each arena: together with the spaced bucket counters this raised B580 ZHash from 70.3 to 80.5 Sol/s (tiles alone
// 70.9 against 66.7). Alchemist's rounds read tiled arenas slower (probe: -20..-60 % on the round skeletons) and
// keep the contiguous form above.
using TiledZHashArenaLayout = ZHashArenaLayout<4480, 5632, 13, 13, 128>;
#if !defined(MOM_SYCL_HAS_CUDA)
#define MOM_ZHASH_HAS_PARENT_BINS 1
// The same arenas with parent-bin records in rounds one and two (ZHashArenaLayout::parent_bin_records).
using ParentBinZHashArenaLayout = ZHashArenaLayout<4472, 5624, 13, 13, ~0u, true>;
using ParentBinTiledZHashArenaLayout = ZHashArenaLayout<4480, 5632, 13, 13, 128, true>;
#endif
#elif defined(MOM_SYCL_HAS_HIP)
// Offset adjacent bucket heads within a page instead of repeating a strongly aligned stride.
using FastZHashArenaLayout = ZHashArenaLayout<8720>;
using DefaultZHashArenaLayout = ZHashArenaLayout<9216>;
// mom::amd::prefers_zhash_13bit_later_rounds: rounds 2-4 on 13-bit buckets of 4472 slots (33 MB more arena), so the
// cached later rounds scan in two partitions instead of four (Session::later_partitions).
using WideLaterZHashArenaLayout = ZHashArenaLayout<8720, 4472, 13, 12>;
#define MOM_ZHASH_HAS_PARENT_BINS 1
// The same arenas with parent-bin records in rounds one and two (ZHashArenaLayout::parent_bin_records).
using ParentBinZHashArenaLayout = ZHashArenaLayout<8720, 8720, 12, 12, ~0u, true>;
using ParentBinWideLaterZHashArenaLayout = ZHashArenaLayout<8720, 4472, 13, 12, ~0u, true>;
#else
using FastZHashArenaLayout = ZHashArenaLayout<8704>;
using DefaultZHashArenaLayout = ZHashArenaLayout<9216>;
#endif

enum class SessionStatus : std::uint8_t {
  idle,
  running,
  solved,
  no_solution,
  capacity_overflow,
  device_error,
};

// Host-only state machine used by the SYCL controller and by injectable-layout tests.  It makes
// truncation a terminal condition for one attempt: callers must reset/recreate the session before
// trying a different layout, so stale counts can never be mistaken for a complete solve.
class ZHashSessionLifecycle {
public:
  explicit ZHashSessionLifecycle(const std::size_t capacity) : capacity_(capacity) {}

  // Discard the previous attempt's status and counters before admitting a new header.
  void reset() {
    status_ = SessionStatus::idle;
    stage_ = 0;
    overflow_count_ = 0;
    root_count_ = 0;
    zero_root_count_ = 0;
  }

  // Admit one attempt at a time; completed or failed attempts restart from a clean state.
  bool begin() {
    if (status_ == SessionStatus::running) return false;
    reset();
    status_ = SessionStatus::running;
    return true;
  }

  // Advance past generation only when no leaf was lost to a bounded bucket write.
  bool generated(const std::uint32_t overflow_count) {
    if (!running() || stage_ != 0) return false;
    if (overflow_count != 0) return fail_capacity(overflow_count);
    stage_ = 1;
    return true;
  }

  // Record a materialized round total and make oversized output terminal for this attempt.
  bool flat_output(const std::uint32_t count) {
    if (!running() || stage_ == 0 || stage_ > 5) return false;
    if (count > capacity_) return fail_capacity(count - static_cast<std::uint32_t>(capacity_));
    return true;
  }

  // Advance one collision stage only after all reservations fit the selected bucket layout.
  bool scattered(const std::uint32_t overflow_count) {
    if (!running() || stage_ == 0 || stage_ >= 5) return false;
    if (overflow_count != 0) return fail_capacity(overflow_count);
    ++stage_;
    return true;
  }

  // Admit root recovery only after all collision stages and consistent bounded root counts.
  bool roots(const std::uint32_t root_count, const std::uint32_t zero_root_count) {
    if (!running() || stage_ != 5 || root_count > capacity_ || zero_root_count > root_count) {
      return fail_capacity(root_count > capacity_ ? root_count - static_cast<std::uint32_t>(capacity_) : 1u);
    }
    root_count_ = root_count;
    zero_root_count_ = zero_root_count;
    stage_ = 6;
    return true;
  }

  // After root recovery: parent-bin records that did not resolve to one parent pair make the attempt incomplete.
  bool parents_resolved(const std::uint32_t misses) {
    if (!running() || stage_ != 6) return false;
    return misses == 0 || fail_capacity(misses);
  }

  // Publish the proof outcome without overwriting a terminal overflow or device failure.
  void finish(const bool solved) {
    if (running()) { status_ = solved ? SessionStatus::solved : SessionStatus::no_solution; }
  }

  // Stop an active attempt on runtime failure while retaining earlier terminal statuses.
  void device_error() {
    if (running()) { status_ = SessionStatus::device_error; }
  }

  bool running() const { return status_ == SessionStatus::running; }
  SessionStatus status() const { return status_; }
  unsigned stage() const { return stage_; }
  std::size_t capacity() const { return capacity_; }
  std::uint32_t overflow_count() const { return overflow_count_; }
  std::uint32_t root_count() const { return root_count_; }
  std::uint32_t zero_root_count() const { return zero_root_count_; }

private:
  // Accumulate truncation evidence and prevent incomplete work from being reported as a solve.
  bool fail_capacity(const std::uint32_t count) {
    overflow_count_ += count;
    status_ = SessionStatus::capacity_overflow;
    return false;
  }

  std::size_t capacity_;
  SessionStatus status_ = SessionStatus::idle;
  unsigned stage_ = 0;
  std::uint32_t overflow_count_ = 0, root_count_ = 0, zero_root_count_ = 0;
};

} // namespace mom_zhash
