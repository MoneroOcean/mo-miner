// Equihash 192,7's CUDA bin ranges of the AdaptiveCpp CUDA build (sycl/equihash192-7/session.h, cuda_ranges_sm):
// every round with Session's cuda_range_partitions and non-coherent partner loads runs the production kernels on host
// work-groups, over two buckets of each production level (the 12-bit and the 13-bit layout's record shapes, local bins
// and slot capacity). Each must store exactly the records and roots of the flat round. A bin range with one record
// more than its selected slots must count as one arena overflow and join nothing. The 12-bit layout also runs every
// round on the Wide counts (the 13-bit layout's).
#include <unistd.h>
#include <memory>
#include <random>
#include <tuple>

#include "equihash-host.h"
#include "feature-cases.h"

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

namespace eq = mom_equihash;
namespace {
using host::require;

template <unsigned BucketBits, unsigned Slots, typename Level = host::TwoBuckets<Spec, BucketBits, Slots, 256>>
using TightArena = StagedArenaLayout<Level, Level, Level, Level, Level, Level, Level>;

// Each run needs only its two adjacent levels. Level 3 splits records into heads and tails, and level 7 stores
// roots in one flat output. Keep each level's record type, slot count and counters together.
template <typename A, unsigned Level> struct Arena {
  using Record = std::tuple_element_t<
      Level,
      std::tuple<typename A::Level0Record, typename A::Round1Record, typename A::Round2Record, typename A::Round3Record,
                 typename A::Round4Record, typename A::Round5Record, typename A::Round6Record, typename A::RootRecord>>;
  static constexpr unsigned capacity = Level == 7 ? 8192 : A::Layout::slot_count;
  using Head = std::conditional_t<Level == 3, eq::SplitRecordHead, Record>;
  std::array<Head, capacity> records{};
  std::array<uint32_t, Level == 3 ? capacity : 0> tails{};
  uint32_t counts[A::Layout::bucket_count * eq::bucket_count_stride]{};

  auto data() {
    if constexpr (Level == 3) return eq::SplitRecordOutput{records.data(), tails.data()};
    else return records.data();
  }

  std::vector<uint32_t> words(size_t at) const {
    const auto record = [&] {
      if constexpr (Level == 3) return eq::load_split_record<Record>(records.data(), tails.data(), at);
      else return records[at];
    }();
    return {std::begin(record.words), std::end(record.words)};
  }
};

// Fill a round's input level: bucket 0 holds `skewed` records in its first `skewed_bins` bins, bucket 1 `uniform`
// records over all bins. Each bucket has its own random stream, so one bucket's records do not depend on the other's.
template <typename A, unsigned Level>
void load(Arena<A, Level>& s, const unsigned skewed, const unsigned skewed_bins, const unsigned uniform) {
  using L = typename A::Layout;
  for (unsigned bucket = 0; bucket < L::bucket_count; ++bucket) {
    std::mt19937 random(7 + bucket);
    const unsigned count = bucket == 0 ? skewed : uniform, bins = bucket == 0 ? skewed_bins : L::local_bins;
    require(count <= L::bucket_slot_capacity, "a test bucket exceeds its capacity");
    s.counts[bucket * eq::bucket_count_stride] = count;
    for (unsigned slot = 0; slot < count; ++slot) {
      const size_t at = eq::slot_position<L>(bucket, slot);
      uint32_t fields[Spec::rounds];
      fields[0] = random() % bins;
      for (unsigned field = 1; field < Spec::rounds; ++field) fields[field] = random() & 0xffffffu;
      if constexpr (Level == 0) {
        eq::store_bucket_level0(s.records[at], fields, bucket * L::bucket_slot_capacity + slot);
      } else {
        // The root round's input has two fields: four distinct final ones make many same-bin pairs roots.
        if constexpr (Level == 6) fields[1] = random() % 4;
        const uint32_t parent_bucket = random() % L::bucket_count, left = random() % L::bucket_slot_capacity;
        const uint32_t right = (left + 1 + random() % (L::bucket_slot_capacity - 1)) % L::bucket_slot_capacity;
        typename Arena<A, Level>::Record record{};
        eq::store_bucket_collision(record, fields, parent_bucket, left, right);
        if constexpr (Level == 3) eq::store_bucket_record(s.data(), at, record);
        else s.records[at] = record;
      }
    }
  }
}

struct Input {
  unsigned skewed, skewed_bins, uniform;
};

struct Outcome {
  std::vector<std::vector<uint32_t>> records; // every stored output record or root, sorted
  uint32_t overflow = 0;
};

// One round (6: the root round), flat, ranged, or cached, on fresh arenas.
template <typename A, unsigned Round, bool Ranged, bool Wide = false, bool Cached = false>
Outcome run(const Input input) {
  using L = LaunchLayout<64, typename A::Layout>;
  using InputArena = Arena<A, Round>;
  using OutputArena = Arena<A, Round + 1>;
  using In = typename InputArena::Record;
  using Out = typename OutputArena::Record;
  const auto source = std::make_unique<InputArena>();
  const auto dest = std::make_unique<OutputArena>();
  load(*source, input.skewed, input.skewed_bins, input.uniform);
  Outcome outcome;
  sycl::queue queue;
  const auto in = source->data();
  const auto out = dest->data();
  const auto counts = source->counts;
  const auto results = dest->counts;
  auto* overflow = &outcome.overflow;
  constexpr unsigned parts = Cached   ? Ranges::cuda_cached_partitions(Round)
                             : Ranged ? Ranges::cuda_range_partitions<A, Wide>(Round)
                                      : 2u;
  constexpr bool non_coherent = Ranged && !Cached;
  if constexpr (Round == 0) {
    // The flat level-zero kernel always uses two ranges.
    eq::submit_bucket_round_bucketed_full<Spec, L, L, Out, parts, non_coherent, Cached, Cached>(queue, in, counts, out,
                                                                                                results, overflow);
  } else if constexpr (Round == 3) {
    if constexpr (Ranged || Cached)
      eq::submit_split_collision_round_bucketed_partitioned<Spec, L, L, In, Out, parts, Cached, Cached, non_coherent>(
          queue, in.heads, in.tails, counts, out, results, overflow);
    else
      eq::submit_split_collision_round_bucketed<Spec, L, L, In, Out>(queue, in.heads, in.tails, counts, out, results,
                                                                     overflow);
  } else if constexpr (Round == 6) {
    if constexpr (Ranged || Cached)
      eq::submit_zero_root_round_bucketed_partitioned<Spec, L, In, parts, Cached, true>(
          queue, in, counts, out, results, OutputArena::capacity, overflow);
    else eq::submit_zero_root_round_bucketed<Spec, L>(queue, in, counts, out, results, OutputArena::capacity);
  } else if constexpr (Ranged || Cached) {
    eq::submit_collision_round_bucketed_partitioned<Spec, Spec::rounds - Round, L, L, In, Out, parts, Cached, Cached,
                                                    non_coherent>(queue, in, counts, out, results, overflow);
  } else {
    eq::submit_collision_round_bucketed<Spec, Spec::rounds - Round, L, L, In, Out>(queue, in, counts, out, results,
                                                                                   overflow);
  }
  if constexpr (Round == 6) {
    require(results[0] <= OutputArena::capacity, "the test's roots exceed their capacity");
    for (unsigned root = 0; root < results[0]; ++root) outcome.records.push_back(dest->words(root));
  } else {
    for (unsigned bucket = 0; bucket < L::bucket_count; ++bucket) {
      const unsigned count = results[bucket * eq::bucket_count_stride];
      require(count <= L::bucket_slot_capacity, "the test's output exceeds a bucket");
      for (unsigned slot = 0; slot < count; ++slot)
        outcome.records.push_back(dest->words(eq::slot_position<L>(bucket, slot)));
    }
  }
  std::sort(outcome.records.begin(), outcome.records.end());
  return outcome;
}

template <typename A, unsigned Round, bool Wide = false, bool Cached = false> void check_round() {
  using L = typename A::Layout;
  constexpr unsigned parts =
      Cached ? Ranges::cuda_cached_partitions(Round) : Ranges::cuda_range_partitions<A, Wide>(Round);
  // Level zero caches six words, level three only the head, and the root round uses no word cache.
  constexpr unsigned cached_words = !Cached || Round == 6 ? 0
                                    : Round == 0          ? 6
                                    : Round == 3          ? 4
                                                          : Arena<A, Round>::Record::word_count;
  constexpr unsigned shapes[]{3, 3, 4, 1, 1, 1, 2};
  static_assert(eq::non_coherent_load_shape<Spec, typename Arena<A, Round>::Head> == shapes[Round]);
  if constexpr (Cached) {
    constexpr unsigned expected_parts[]{4, 5, 4, 3, 3, 3, 2};
    constexpr unsigned expected_bytes[]{48644, 47532, 48644, 43696, 43696, 43696};
    static_assert(parts == expected_parts[Round]);
    if constexpr (Round < 6)
      static_assert(eq::cached_collision_local_bytes<L, parts, cached_words> == expected_bytes[Round]);
  }
  // About two records per bin: the output of both buckets stays within one bucket's capacity.
  const Input uniform{L::bucket_slot_capacity * 5 / 8, L::local_bins, L::bucket_slot_capacity * 5 / 8};
  const Outcome flat = run<A, Round, false>(uniform);
  require(flat.overflow == 0 && flat.records.size() > 500, "the flat round found too few pairs");
  const Outcome ranged = run<A, Round, true, Wide, Cached>(uniform);
  require(ranged.overflow == 0 && ranged.records == flat.records, "the ranged round disagreed with the flat round");
  TEST_REQUIRE(host::launch_local_bytes == eq::cached_collision_local_bytes<L, parts, cached_words>);

  // One bin range of bucket 0 with exactly its selected slots, then with one record more. The flat round has no
  // such bound.
  constexpr unsigned selected = eq::partitioned_collision_selected_capacity<L, parts>;
  constexpr unsigned range_bins = eq::PartitionedCollisionScratch<L, parts>::partition_bins;
  const Input full{selected, range_bins, 2000}, over{selected + 1, range_bins, 2000}, rest{0, range_bins, 2000};
  const Outcome fits = run<A, Round, true, Wide, Cached>(full);
  require(fits.overflow == 0 && fits.records == run<A, Round, false>(full).records,
          "a full bin range disagreed with the flat round");
  const Outcome spills = run<A, Round, true, Wide, Cached>(over);
  require(spills.overflow == 1, "a bin range past its selected slots was not counted once");
  require(spills.records == run<A, Round, false>(rest).records,
          "a bin range past its selected slots was joined, or cost another range its pairs");
}

template <typename A, bool Wide = false, bool Cached = false> void check_arena() {
  []<size_t... Rounds>(std::index_sequence<Rounds...>) {
    (check_round<A, Rounds, Wide, Cached>(), ...);
  }(std::make_index_sequence<7>{});
}
} // namespace

// The 12-bit layout takes eight ranges through round 3 then four. Wide and 13-bit layouts take half as many.
using Arena12 = TightArena<12, 9216>;
using Arena13 = TightArena<13, 4608>;
static_assert([] {
  for (unsigned round = 0; round < 7; ++round) {
    const unsigned wide = round < 4 ? 4 : 2;
    if (Ranges::cuda_range_partitions<Arena12>(round) != 2 * wide ||
        Ranges::cuda_range_partitions<Arena12, true>(round) != wide ||
        Ranges::cuda_range_partitions<Arena13>(round) != wide ||
        Ranges::cuda_range_partitions<Arena13, true>(round) != wide)
      return false;
  }
  return true;
}());
// The measured architectures only: SM 8.9 keeps its rounds. SM 7.5 and 8.6 take the Wide counts.
static_assert(feature_cases<int>(Ranges::cuda_ranges_sm, {61, 70, 75, 86}, {60, 89, 0}));
static_assert(feature_cases<int>(Ranges::cuda_wide_ranges_sm, {75, 86}, {61, 70, 89}));
// ZHash's plan keeps the loads it was measured with: only its four-word 16-byte records load non-coherently.
struct ThreeWords {
  alignas(16) uint32_t words[3];
};
static_assert(eq::non_coherent_load_shape<eq::ZHash144_5, eq::SplitRecordHead> == 1 &&
              eq::non_coherent_load_shape<eq::ZHash144_5, ThreeWords> == 0 &&
              eq::non_coherent_load_shape<Spec, ThreeWords> == 2);

int main() {
  alarm(1500); // a lane that skips a barrier or collective would otherwise hang the suite
  check_arena<Arena12>();
  check_arena<Arena12, true>(); // Wide counts
  check_arena<Arena13>();
  check_arena<Arena13, false, true>(); // Cached
  std::puts("Equihash 192,7 CUDA bin ranges: PASS");
}
