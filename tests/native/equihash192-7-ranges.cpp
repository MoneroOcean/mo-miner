// Equihash 192,7's CUDA bin ranges of the AdaptiveCpp CUDA build (sycl/equihash192-7/session.h, cuda_ranges_sm):
// every round with Session's cuda_range_partitions and non-coherent partner loads runs the production kernels on host
// work-groups, over two buckets of each production level (the 12-bit and the 13-bit layout's record shapes, local bins
// and slot capacity). Each must store exactly the records and roots of the flat round. A bin range with one record
// more than its selected slots must count as one arena overflow and join nothing. The 12-bit layout also runs every
// round on the Wide counts (the 13-bit layout's).
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <type_traits>
#include <vector>

#include "host-sycl.h"

#define MOM_SYCL_KERNEL_ARGS_RESTRICT
#include "../../sycl/equihash-sycl.h"

namespace mom_equihash192_7::direct {
using Spec = mom_equihash::Equihash192_7;
// Production StagedArenaLayout and LaunchLayout from sycl/equihash192-7/layout.h.
#include "staged_arena.inc"
#include "launch_layout.inc"

// Production cuda_ranges_sm, cuda_wide_ranges_sm and cuda_range_partitions from sycl/equihash192-7/session.h.
struct Ranges {
#include "members.inc"
};
} // namespace mom_equihash192_7::direct

using namespace mom_equihash192_7::direct;

namespace {
void require(const bool condition, const char* const message) {
  if (!condition) host::fail(message);
}

template <unsigned BucketBits, unsigned Slots> struct TightLayout {
  static constexpr unsigned bucket_bits = BucketBits, bucket_count = 2;
  static constexpr unsigned local_bits = Spec::collision_bits - bucket_bits, local_bins = 1u << local_bits;
  static constexpr unsigned collision_work_group = 64, bucket_slot_capacity = Slots, tile_slots = 256;
  static constexpr std::size_t slot_count = std::size_t{bucket_count} * bucket_slot_capacity;
  static constexpr std::size_t local_memory_bytes =
      local_bins * sizeof(std::uint32_t) + bucket_slot_capacity * sizeof(std::uint16_t);
  static constexpr unsigned bucket_for(const std::uint32_t field) { return (field >> local_bits) % bucket_count; }
  static constexpr unsigned local_bin(const std::uint32_t field) { return field & (local_bins - 1u); }
};
template <unsigned BucketBits, unsigned Slots, typename Level = TightLayout<BucketBits, Slots>>
using TightArena = StagedArenaLayout<Level, Level, Level, Level, Level, Level, Level>;

// Host arenas of `A`'s levels, launched with two sub-groups per work-group.
template <typename A> struct Arenas {
  using L = LaunchLayout<64, typename A::Layout>;
  static constexpr std::uint32_t root_capacity = 8192;
  static constexpr std::size_t slots = A::Layout::slot_count;
  static constexpr std::size_t count_stride = A::Layout::bucket_count * mom_equihash::bucket_count_stride;

  Arenas() {
    for (unsigned level = 0; level < 7; ++level) counts[level] = counters.data() + level * count_stride;
  }

  sycl::queue queue;
  std::vector<typename A::Level0Record> level0 = std::vector<typename A::Level0Record>(slots);
  std::vector<typename A::Round1Record> round1 = std::vector<typename A::Round1Record>(slots);
  std::vector<typename A::Round2Record> round2 = std::vector<typename A::Round2Record>(slots);
  std::vector<mom_equihash::SplitRecordHead> round3_heads = std::vector<mom_equihash::SplitRecordHead>(slots);
  std::vector<std::uint32_t> round3_tails = std::vector<std::uint32_t>(slots);
  std::vector<typename A::Round4Record> round4 = std::vector<typename A::Round4Record>(slots);
  std::vector<typename A::Round5Record> round5 = std::vector<typename A::Round5Record>(slots);
  std::vector<typename A::Round6Record> round6 = std::vector<typename A::Round6Record>(slots);
  std::vector<typename A::RootRecord> roots = std::vector<typename A::RootRecord>(root_capacity);
  std::vector<std::uint32_t> counters = std::vector<std::uint32_t>(7 * count_stride);
  std::array<std::uint32_t*, 7> counts{};
  std::uint32_t overflow = 0, root_count = 0;

  // Round `Round` (6: the root round) as Session::submit_solve submits it on AdaptiveCpp CUDA: flat (the round-0
  // kernel with two ranges), or on cuda_range_partitions with non-coherent partner loads.
  template <unsigned Round, bool Ranged, bool Wide = false> void submit() {
    constexpr unsigned parts = Ranged ? Ranges::cuda_range_partitions<A, Wide>(Round) : 0u;
    const mom_equihash::SplitRecordOutput split{round3_heads.data(), round3_tails.data()};
    const auto whole = [&](const auto fields, const auto* input, auto output, const auto* out_tag) {
      constexpr unsigned Fields = decltype(fields)::value;
      using In = std::remove_const_t<std::remove_pointer_t<decltype(input)>>;
      using Out = std::remove_const_t<std::remove_pointer_t<decltype(out_tag)>>;
      if constexpr (Ranged)
        mom_equihash::submit_collision_round_bucketed_partitioned<Spec, Fields, L, L, In, Out, parts, false, false,
                                                                  true>(queue, input, counts[Round], output,
                                                                        counts[Round + 1], &overflow);
      else
        mom_equihash::submit_collision_round_bucketed<Spec, Fields, L, L, In, Out>(queue, input, counts[Round], output,
                                                                                   counts[Round + 1], &overflow);
    };
    if constexpr (Round == 0) {
      constexpr unsigned round0_parts = Ranged ? parts : 2u;
      mom_equihash::submit_bucket_round_bucketed_full<Spec, L, L, typename A::Round1Record, round0_parts, Ranged>(
          queue, level0.data(), counts[0], round1.data(), counts[1], &overflow);
    } else if constexpr (Round == 1) {
      whole(std::integral_constant<unsigned, 7>{}, round1.data(), round2.data(), (typename A::Round2Record*)nullptr);
    } else if constexpr (Round == 2) {
      whole(std::integral_constant<unsigned, 6>{}, round2.data(), split, (typename A::Round3Record*)nullptr);
    } else if constexpr (Round == 3) {
      if constexpr (Ranged)
        mom_equihash::submit_split_collision_round_bucketed_partitioned<Spec, L, L, typename A::Round3Record,
                                                                        typename A::Round4Record, parts, false, false,
                                                                        true>(
            queue, round3_heads.data(), round3_tails.data(), counts[3], round4.data(), counts[4], &overflow);
      else
        mom_equihash::submit_split_collision_round_bucketed<Spec, L, L, typename A::Round3Record,
                                                            typename A::Round4Record>(
            queue, round3_heads.data(), round3_tails.data(), counts[3], round4.data(), counts[4], &overflow);
    } else if constexpr (Round == 4) {
      whole(std::integral_constant<unsigned, 4>{}, round4.data(), round5.data(), (typename A::Round5Record*)nullptr);
    } else if constexpr (Round == 5) {
      whole(std::integral_constant<unsigned, 3>{}, round5.data(), round6.data(), (typename A::Round6Record*)nullptr);
    } else if constexpr (Ranged) {
      mom_equihash::submit_zero_root_round_bucketed_partitioned<Spec, L, typename A::Round6Record, parts, false, true>(
          queue, round6.data(), counts[6], roots.data(), &root_count, root_capacity, &overflow);
    } else {
      mom_equihash::submit_zero_root_round_bucketed<Spec, L>(queue, round6.data(), counts[6], roots.data(),
                                                             &root_count, root_capacity);
    }
  }
};

using Records = std::vector<std::vector<std::uint32_t>>;
template <typename T> std::vector<std::uint32_t> words_of(const T& record) {
  return {std::begin(record.words), std::end(record.words)};
}

// The record of `level` (7: the roots) at arena position `at`; level 3 is stored as a head and a tail.
template <typename A>
std::vector<std::uint32_t> record_words(Arenas<A>& s, const unsigned level, const std::size_t at) {
  switch (level) {
  case 0: return words_of(s.level0[at]);
  case 1: return words_of(s.round1[at]);
  case 2: return words_of(s.round2[at]);
  case 3:
    return words_of(mom_equihash::load_split_record<typename A::Round3Record>(s.round3_heads.data(),
                                                                              s.round3_tails.data(), at));
  case 4: return words_of(s.round4[at]);
  case 5: return words_of(s.round5[at]);
  case 6: return words_of(s.round6[at]);
  default: return words_of(s.roots[at]);
  }
}

// Fill a round's input level: bucket 0 holds `skewed` records in its first `skewed_bins` bins, bucket 1 `uniform`
// records over all bins. Each bucket has its own random stream, so one bucket's records do not depend on the other's.
template <typename A, unsigned Level>
void load(Arenas<A>& s, const unsigned skewed, const unsigned skewed_bins, const unsigned uniform) {
  using L = typename A::Layout;
  for (unsigned bucket = 0; bucket < L::bucket_count; ++bucket) {
    std::mt19937 random(7 + bucket);
    const unsigned count = bucket == 0 ? skewed : uniform;
    const unsigned bins = bucket == 0 ? skewed_bins : L::local_bins;
    require(count <= L::bucket_slot_capacity, "a test bucket exceeds its capacity");
    s.counts[Level][bucket * mom_equihash::bucket_count_stride] = count;
    for (unsigned slot = 0; slot < count; ++slot) {
      const std::size_t at = mom_equihash::slot_position<L>(bucket, slot);
      std::uint32_t fields[Spec::rounds];
      fields[0] = random() % bins;
      for (unsigned field = 1; field < Spec::rounds; ++field) fields[field] = random() & 0xffffffu;
      if constexpr (Level == 0) {
        mom_equihash::store_bucket_level0(s.level0[at], fields, bucket * L::bucket_slot_capacity + slot);
      } else {
        // The root round's input has two fields: four distinct final ones make many same-bin pairs roots.
        if constexpr (Level == 6) fields[1] = random() % 4;
        const std::uint32_t parent_bucket = random() % L::bucket_count;
        const std::uint32_t left = random() % L::bucket_slot_capacity;
        const std::uint32_t right = (left + 1 + random() % (L::bucket_slot_capacity - 1)) % L::bucket_slot_capacity;
        const auto store = [&](auto& record) {
          mom_equihash::store_bucket_collision(record, fields, parent_bucket, left, right);
        };
        if constexpr (Level == 1) store(s.round1[at]);
        if constexpr (Level == 2) store(s.round2[at]);
        if constexpr (Level == 3) {
          typename A::Round3Record record{};
          store(record);
          mom_equihash::store_bucket_record(
              mom_equihash::SplitRecordOutput{s.round3_heads.data(), s.round3_tails.data()}, at, record);
        }
        if constexpr (Level == 4) store(s.round4[at]);
        if constexpr (Level == 5) store(s.round5[at]);
        if constexpr (Level == 6) store(s.round6[at]);
      }
    }
  }
}

struct Input {
  unsigned skewed, skewed_bins, uniform;
};

struct Outcome {
  Records records; // every stored output record or root, sorted
  std::uint32_t overflow = 0;
};

// One round (6: the root round), flat or ranged, on fresh arenas.
template <typename A, unsigned Round, bool Ranged, bool Wide = false> Outcome run(const Input input) {
  using L = typename A::Layout;
  const auto s = std::make_unique<Arenas<A>>();
  load<A, Round>(*s, input.skewed, input.skewed_bins, input.uniform);
  s->template submit<Round, Ranged, Wide>();
  Outcome outcome;
  outcome.overflow = s->overflow;
  if constexpr (Round == 6) {
    require(s->root_count <= Arenas<A>::root_capacity, "the test's roots exceed their capacity");
    for (unsigned root = 0; root < s->root_count; ++root) outcome.records.push_back(record_words(*s, 7, root));
  } else {
    for (unsigned bucket = 0; bucket < L::bucket_count; ++bucket) {
      const unsigned count = s->counts[Round + 1][bucket * mom_equihash::bucket_count_stride];
      require(count <= L::bucket_slot_capacity, "the test's output exceeds a bucket");
      for (unsigned slot = 0; slot < count; ++slot)
        outcome.records.push_back(record_words(*s, Round + 1, mom_equihash::slot_position<L>(bucket, slot)));
    }
  }
  std::sort(outcome.records.begin(), outcome.records.end());
  return outcome;
}

template <typename A, unsigned Round, bool Wide = false> void check_round() {
  using L = typename A::Layout;
  constexpr unsigned parts = Ranges::cuda_range_partitions<A, Wide>(Round);
  // About two records per bin: the output of both buckets stays within one bucket's capacity.
  const Input uniform{L::bucket_slot_capacity * 5 / 8, L::local_bins, L::bucket_slot_capacity * 5 / 8};
  const Outcome flat = run<A, Round, false>(uniform);
  require(flat.overflow == 0 && flat.records.size() > 500, "the flat round found too few pairs");
  const Outcome ranged = run<A, Round, true, Wide>(uniform);
  require(ranged.overflow == 0 && ranged.records == flat.records, "the ranged round disagreed with the flat round");
  require(host::launch_local_bytes == mom_equihash::cached_collision_local_bytes<L, parts, 0u>,
          "the ranged round launched another kernel shape");

  // One bin range of bucket 0 with exactly its selected slots, then with one record more. The flat round has no
  // such bound.
  constexpr unsigned selected = mom_equihash::partitioned_collision_selected_capacity<L, parts>;
  constexpr unsigned range_bins = L::local_bins / parts;
  const Input full{selected, range_bins, 2000}, over{selected + 1, range_bins, 2000}, rest{0, range_bins, 2000};
  const Outcome fits = run<A, Round, true, Wide>(full);
  require(fits.overflow == 0 && fits.records == run<A, Round, false>(full).records,
          "a full bin range disagreed with the flat round");
  const Outcome spills = run<A, Round, true, Wide>(over);
  require(spills.overflow == 1, "a bin range past its selected slots was not counted once");
  require(spills.records == run<A, Round, false>(rest).records,
          "a bin range past its selected slots was joined, or cost another range its pairs");
}

template <typename A> void check_arena() {
  check_round<A, 0>();
  check_round<A, 1>();
  check_round<A, 2>();
  check_round<A, 3>();
  check_round<A, 4>();
  check_round<A, 5>();
  check_round<A, 6>();
  if constexpr (A::Layout::bucket_bits == 12) {
    check_round<A, 0, true>();
    check_round<A, 1, true>();
    check_round<A, 2, true>();
    check_round<A, 3, true>();
    check_round<A, 4, true>();
    check_round<A, 5, true>();
    check_round<A, 6, true>();
  }
}
} // namespace

// The ranges per level, 12-bit and 13-bit: 2^15 through round 3 and 2^14 behind it.
using Arena12 = TightArena<12, 9216>;
using Arena13 = TightArena<13, 4608>;
static_assert(Ranges::cuda_range_partitions<Arena12>(0) == 8 && Ranges::cuda_range_partitions<Arena12>(3) == 8 &&
              Ranges::cuda_range_partitions<Arena12>(4) == 4 && Ranges::cuda_range_partitions<Arena12>(6) == 4);
static_assert(Ranges::cuda_range_partitions<Arena13>(0) == 4 && Ranges::cuda_range_partitions<Arena13>(3) == 4 &&
              Ranges::cuda_range_partitions<Arena13>(4) == 2 && Ranges::cuda_range_partitions<Arena13>(6) == 2);
// Wide: the 12-bit layout on the 13-bit counts; the 13-bit layout keeps its own.
static_assert(Ranges::cuda_range_partitions<Arena12, true>(0) == 4 &&
              Ranges::cuda_range_partitions<Arena12, true>(3) == 4 &&
              Ranges::cuda_range_partitions<Arena12, true>(4) == 2 &&
              Ranges::cuda_range_partitions<Arena12, true>(6) == 2 &&
              Ranges::cuda_range_partitions<Arena13, true>(0) == 4 &&
              Ranges::cuda_range_partitions<Arena13, true>(6) == 2);
// The measured architectures only: SM 8.9 keeps its rounds; SM 7.5 and 8.6 take the Wide counts.
static_assert(Ranges::cuda_ranges_sm(61) && Ranges::cuda_ranges_sm(70) && Ranges::cuda_ranges_sm(75) &&
              Ranges::cuda_ranges_sm(86) && !Ranges::cuda_ranges_sm(60) && !Ranges::cuda_ranges_sm(89) &&
              !Ranges::cuda_ranges_sm(0));
static_assert(Ranges::cuda_wide_ranges_sm(75) && Ranges::cuda_wide_ranges_sm(86) && !Ranges::cuda_wide_ranges_sm(61) &&
              !Ranges::cuda_wide_ranges_sm(70) && !Ranges::cuda_wide_ranges_sm(89));
// Every ranged input has a non-coherent load.
template <typename A>
constexpr bool non_coherent_inputs =
    mom_equihash::non_coherent_load_shape<Spec, typename A::Level0Record> == 3 &&
    mom_equihash::non_coherent_load_shape<Spec, typename A::Round1Record> == 3 &&
    mom_equihash::non_coherent_load_shape<Spec, typename A::Round2Record> == 4 &&
    mom_equihash::non_coherent_load_shape<Spec, mom_equihash::SplitRecordHead> == 1 &&
    mom_equihash::non_coherent_load_shape<Spec, typename A::Round4Record> == 1 &&
    mom_equihash::non_coherent_load_shape<Spec, typename A::Round5Record> == 1 &&
    mom_equihash::non_coherent_load_shape<Spec, typename A::Round6Record> == 2;
static_assert(non_coherent_inputs<Arena12> && non_coherent_inputs<Arena13>);
// ZHash's plan keeps the loads it was measured with: only its four-word 16-byte records load non-coherently.
struct ThreeWords {
  alignas(16) std::uint32_t words[3];
};
static_assert(mom_equihash::non_coherent_load_shape<mom_equihash::ZHash144_5, mom_equihash::SplitRecordHead> == 1 &&
              mom_equihash::non_coherent_load_shape<mom_equihash::ZHash144_5, ThreeWords> == 0 &&
              mom_equihash::non_coherent_load_shape<Spec, ThreeWords> == 2);

int main() {
  alarm(1500); // a lane that skips a barrier or collective would otherwise hang the suite
  check_arena<Arena12>();
  check_arena<Arena13>();
  std::puts("Equihash 192,7 CUDA bin ranges: PASS");
}
