// ZHash parent-bin records (sycl/zhash/session-layout.h ParentBinZHashArenaLayout, mom_equihash::ParentBinRecord):
// the bit budget of every backend that builds them, pack/unpack, and the recovery (submit_resolve_parent_bins) on host
// work-groups. Rounds one and two run twice over the same planted buckets, once with slot records and once with
// parent-bin records; the recovery must name exactly the slot records' parents, and a record with no unique pair
// (planted duplicates, a parent bucket cut short, a full tag list) must count a miss and name none.
#include <unistd.h>
#include <map>
#include <random>

#include "equihash-host.h"

#include "../../sycl/zhash/session-layout.h"

namespace eq = mom_equihash;
namespace {
using Spec = mom_zhash::ZHashSpec;
using eq::bucket_count_stride;
using eq::SplitRecordHead;

using host::require;

// The bit budget per backend: the parent-bin bits that fit beside the fields the slot records keep.
template <typename Record> constexpr bool fits(const unsigned bytes, const unsigned tag_bits) {
  return sizeof(Record) == bytes && Record::tag_bits == tag_bits &&
         Record::parent_bit + Record::parent_bucket_bits + Record::tag_bits <= 32 * Record::word_count;
}
using Parent = mom_zhash::ParentBinZHashArenaLayout;
using Slots = mom_zhash::FastZHashArenaLayout;
#ifdef MOM_ZHASH_INTEL_LATE_BUCKETS
// Intel: 13-bit buckets, the level-zero head keeps 21 bits of the last field; the whole 11-bit bin in round one, 3 bits
// of it in round two.
static_assert(Parent::final_field_bits == 21 && fits<Parent::Round1Record>(16, 11) &&
              fits<Parent::Round2Record>(12, 3));
static_assert(fits<mom_zhash::ParentBinTiledZHashArenaLayout::Round1Record>(16, 11) &&
              fits<mom_zhash::ParentBinTiledZHashArenaLayout::Round2Record>(12, 3));
#else
// HIP: 12-bit buckets, 20 bits of the last field; the whole 12-bit bin in round one, 4 bits of it in round two, 5 with
// the 13-bit later rounds (11-bit local keys).
static_assert(Parent::final_field_bits == 20 && fits<Parent::Round1Record>(16, 12) &&
              fits<Parent::Round2Record>(12, 4));
static_assert(fits<mom_zhash::ParentBinWideLaterZHashArenaLayout::Round2Record>(12, 5));
#endif
// A CUDA-like geometry (12-bit buckets, full 24-bit last field) would keep 8 and 0 bin bits: its round two would scan
// whole parent buckets.
static_assert(eq::ParentBinRecord<Spec, 5, 12, 24, 12, 12, 4>::tag_bits == 8 &&
              eq::ParentBinRecord<Spec, 4, 12, 24, 12, 12, 3>::tag_bits == 0);
static_assert(alignof(Parent::Round1Record) == 16 && alignof(Parent::Round2Record) == 4);
static_assert(Parent::parent_ref_bytes == Parent::max_candidate_roots * 56 * 4 && Parent::result_counts == 7 &&
              Slots::parent_ref_bytes == 0 && Slots::result_counts == 6);
static_assert(Parent::local_memory_bytes == Slots::local_memory_bytes && Parent::level0_bytes == Slots::level0_bytes);
static_assert(Parent::round1_bytes == Parent::InitialLayout::slot_count * 16 &&
              Parent::round2_bytes == Parent::LaterLayout::slot_count * 12);
static_assert(Parent::device_bytes == Slots::device_bytes - Parent::InitialLayout::slot_count * 4 -
                                          Parent::LaterLayout::slot_count * 4 + Parent::parent_ref_bytes + 4);

// The production bucket geometry of a level with few slots per bucket, so whole arenas stay small.
template <typename Production, unsigned Slots> struct TestLayout {
  static constexpr unsigned bucket_bits = Production::bucket_bits, bucket_count = Production::bucket_count;
  static constexpr unsigned local_bits = Production::local_bits, local_bins = Production::local_bins;
  static constexpr unsigned bucket_slot_capacity = Slots, collision_work_group = 64, tile_slots = 0;
  static constexpr size_t slot_count = size_t{bucket_count} * bucket_slot_capacity;
  static constexpr unsigned bucket_for(const uint32_t field) { return field >> local_bits; }
  static constexpr unsigned local_bin(const uint32_t field) { return field & (local_bins - 1u); }
};

template <typename Record> void pack_unpack() {
  std::mt19937 random(3);
  for (unsigned trial = 0; trial < 10000; ++trial) {
    uint32_t fields[Record::field_count];
    for (unsigned i = 0; i < Record::field_count; ++i) fields[i] = random() & 0xffffffu;
    fields[Record::field_count - 1] &= (1u << Record::final_bits) - 1u;
    const uint32_t bucket = fields[0] >> Record::local_bits,
                   parent = random() & ((1u << Record::parent_bucket_bits) - 1u);
    const uint32_t bin = random() & ((1u << Record::parent_local_bits) - 1u);
    Record record{};
    eq::store_parent_bin_record(record, fields, parent, bin);
    for (unsigned i = 0; i < Record::field_count; ++i)
      require(eq::load_bucket_field(record, bucket, i) == fields[i], "a field did not round-trip");
    TEST_REQUIRE(eq::load_parent_bin_bucket(record) == parent &&
                 eq::load_parent_bin_tag(record) == (bin & ((1u << Record::tag_bits) - 1u)));
  }
}

template <typename T> std::vector<T> arena(const size_t size) { return std::vector<T>(size); }
std::vector<uint32_t> counts(const unsigned buckets) {
  return std::vector<uint32_t>(size_t{buckets} * bucket_count_stride);
}

// A record's identity for matching the two runs: bucket and every field.
template <typename Record> std::vector<uint32_t> key(const Record& record, const uint32_t bucket) {
  std::vector<uint32_t> out{bucket};
  for (unsigned i = 0; i < Record::field_count; ++i) out.push_back(eq::load_bucket_field(record, bucket, i));
  return out;
}

// Run the recovery for every parent-bin record of `children` (one candidate each) and compare with the slot records'
// parents, matched by key. Returns the misses counted.
template <typename ChildLayout, typename ParentLayout, typename Child, typename SlotChild, typename Children,
          typename SlotChildren, typename Parents>
unsigned check_recovery(const Children children, const std::vector<uint32_t>& child_counts,
                        const SlotChildren slot_children, const std::vector<uint32_t>& slot_counts,
                        const Parents parents, const std::vector<uint32_t>& parent_counts,
                        const size_t slot_parent_capacity, unsigned& resolved) {
  std::map<std::vector<uint32_t>, std::vector<std::pair<uint32_t, uint32_t>>> truth;
  for (unsigned bucket = 0; bucket < ChildLayout::bucket_count; ++bucket)
    for (unsigned slot = 0;
         slot < std::min(slot_counts[bucket * bucket_count_stride], ChildLayout::bucket_slot_capacity); ++slot) {
      const SlotChild record = eq::load_parent_record(slot_children, eq::slot_position<ChildLayout>(bucket, slot));
      const auto to_test = [&](const uint32_t reference) {
        return uint32_t(reference / slot_parent_capacity * ParentLayout::bucket_slot_capacity +
                        reference % slot_parent_capacity);
      };
      truth[key(record, bucket)].emplace_back(to_test(eq::load_bucket_collision_parent(record, false)),
                                              to_test(eq::load_bucket_collision_parent(record, true)));
    }
  std::vector<uint32_t> refs;
  for (unsigned bucket = 0; bucket < ChildLayout::bucket_count; ++bucket)
    for (unsigned slot = 0;
         slot < std::min(child_counts[bucket * bucket_count_stride], ChildLayout::bucket_slot_capacity); ++slot)
      refs.push_back(bucket * ChildLayout::bucket_slot_capacity + slot);
  refs.push_back(~0u); // an earlier level's failure: no pair, no miss
  const uint32_t candidates = uint32_t(refs.size());
  std::vector<uint32_t> pairs(2 * refs.size(), 0x5a5a5a5au);
  uint32_t misses = 0;
  sycl::queue queue;
  eq::submit_resolve_parent_bins<Spec, ChildLayout, ParentLayout, 1, 64>(
      queue, children, parents, parent_counts.data(), refs.data(), pairs.data(), &candidates, &misses, 0, candidates);
  unsigned expected_misses = 0;
  resolved = 0;
  for (size_t i = 0; i + 1 < refs.size(); ++i) {
    const uint32_t bucket = refs[i] / ChildLayout::bucket_slot_capacity;
    const Child record = eq::load_parent_record(children, eq::reference_position<ChildLayout>(refs[i]));
    const auto found = truth.find(key(record, bucket));
    require(found != truth.end(), "a parent-bin record has no slot record twin");
    // A slot record can share its key with another bucket's or bin's record; only those of this record's parent
    // bucket and tag compete.
    std::vector<std::pair<uint32_t, uint32_t>> rivals;
    for (const auto& pair : found->second) {
      const uint32_t parent = pair.first / ParentLayout::bucket_slot_capacity;
      if (parent == eq::load_parent_bin_bucket(record)) rivals.push_back(pair);
    }
    if (rivals.size() == 1) {
      TEST_REQUIRE(pairs[2 * i] == rivals[0].first && pairs[2 * i + 1] == rivals[0].second);
      ++resolved;
    } else {
      require(rivals.size() > 1, "a record lost its parents");
      require(pairs[2 * i] == ~0u && pairs[2 * i + 1] == ~0u, "an ambiguous record named a pair");
      ++expected_misses;
    }
  }
  require(pairs[2 * refs.size() - 2] == ~0u && pairs[2 * refs.size() - 1] == ~0u, "a missing record named a pair");
  require(misses == expected_misses, "the misses do not count the records without one pair");
  return misses;
}

// Preserve each round's generator stream, including the parent keys drawn by put between rows.
// Draw x and y in pairs, then duplicate both rows in one separate bin to plant ambiguous children.
struct RowPattern {
  unsigned rows, bins, spacing, duplicate_bucket, duplicate_bin;
};
template <typename Initial, unsigned Fields, typename Put>
void plant_rows(std::mt19937& random, std::initializer_list<unsigned> buckets, RowPattern pattern, Put put) {
  for (unsigned bucket : buckets)
    for (unsigned i = 0; i < pattern.rows; ++i) {
      uint32_t fields[Fields];
      for (auto& field : fields) field = random() & 0xffffffu;
      fields[0] = (bucket << Initial::local_bits) | (random() % pattern.bins * pattern.spacing);
      put(bucket, fields);
    }
  uint32_t x[Fields], y[Fields];
  for (unsigned i = 0; i < Fields; ++i) {
    x[i] = random() & 0xffffffu;
    y[i] = random() & 0xffffffu;
  }
  x[0] = y[0] = (pattern.duplicate_bucket << Initial::local_bits) | pattern.duplicate_bin;
  for (unsigned copy = 0; copy < 2; ++copy) {
    put(pattern.duplicate_bucket, x);
    put(pattern.duplicate_bucket, y);
  }
}

// Round one: level-zero rows in four buckets of 16 bins (many same-bin pairs), and four copies of two rows in one bin:
// their pairs give four identical records, which must stay unresolved.
template <typename Layout> void round_one() {
  using Initial = TestLayout<typename Layout::InitialLayout, 64>;
  using L0 = typename Layout::Level0Record;
  using Bins = typename Layout::Round1Record;
  using SlotRecord = typename Slots::Round1Record;
  auto heads = arena<SplitRecordHead>(Initial::slot_count);
  auto tails = arena<uint32_t>(Initial::slot_count);
  auto level0_counts = counts(Initial::bucket_count);
  std::mt19937 random(11);
  uint32_t leaf = 0;
  const auto put = [&](const unsigned bucket, const uint32_t (&fields)[Spec::rounds]) {
    L0 record{};
    eq::store_bucket_level0(record, fields, leaf++);
    const uint32_t slot = level0_counts[bucket * bucket_count_stride]++;
    eq::store_bucket_record(eq::SplitRecordOutput{heads.data(), tails.data()}, eq::slot_position<Initial>(bucket, slot),
                            record);
  };
  plant_rows<Initial, Spec::rounds>(random, {1u, 2u, 3u, Initial::bucket_count - 1},
                                    {.rows = 64, .bins = 16, .spacing = 37, .duplicate_bucket = 7, .duplicate_bin = 5},
                                    put);

  sycl::queue queue;
  uint32_t overflow = 0;
  auto bin_heads = arena<SplitRecordHead>(Initial::slot_count);
  auto bin_counts = counts(Initial::bucket_count);
  eq::submit_split_collision_round_bucketed<Spec, Initial, Initial, L0, Bins>(
      queue, heads.data(), tails.data(), level0_counts.data(), eq::SplitRecordHeadOutput{bin_heads.data()},
      bin_counts.data(), &overflow);
  // The partitioned, cached form (HIP's) writes the same records.
  auto cached_heads = arena<SplitRecordHead>(Initial::slot_count);
  auto cached_counts = counts(Initial::bucket_count);
  eq::submit_split_collision_round_bucketed_partitioned<Spec, Initial, Initial, L0, Bins, 4, true>(
      queue, heads.data(), tails.data(), level0_counts.data(), eq::SplitRecordHeadOutput{cached_heads.data()},
      cached_counts.data(), &overflow);
  auto slot_heads = arena<SplitRecordHead>(Initial::slot_count);
  auto slot_tails = arena<uint32_t>(Initial::slot_count);
  auto slot_counts = counts(Initial::bucket_count);
  eq::submit_split_collision_round_bucketed<Spec, Initial, Initial, L0, SlotRecord>(
      queue, heads.data(), tails.data(), level0_counts.data(),
      eq::SplitRecordOutput{slot_heads.data(), slot_tails.data()}, slot_counts.data(), &overflow);
  require(overflow == 0 && bin_counts == slot_counts && cached_counts == bin_counts, "round one lost records");
  const auto records = [&](const std::vector<SplitRecordHead>& arena_heads) {
    std::vector<std::vector<uint32_t>> out;
    for (unsigned bucket = 0; bucket < Initial::bucket_count; ++bucket)
      for (unsigned slot = 0; slot < bin_counts[bucket * bucket_count_stride]; ++slot) {
        const SplitRecordHead& head = arena_heads[eq::slot_position<Initial>(bucket, slot)];
        out.emplace_back(std::begin(head.words), std::end(head.words));
        out.back().push_back(bucket);
      }
    std::sort(out.begin(), out.end());
    return out;
  };
  require(records(bin_heads) == records(cached_heads), "the cached round one wrote other records");

  unsigned resolved = 0;
  const unsigned misses = check_recovery<Initial, Initial, Bins, SlotRecord>(
      eq::SplitRecordInput<Bins>{bin_heads.data(), nullptr}, bin_counts,
      eq::SplitRecordInput<SlotRecord>{slot_heads.data(), slot_tails.data()}, slot_counts,
      eq::SplitRecordInput<L0>{heads.data(), tails.data()}, level0_counts, Slots::InitialLayout::bucket_slot_capacity,
      resolved);
  // x-y pairs: four identical records; x-x and y-y: two all-zero records.
  require(misses == 6 && resolved > 300, "round one's planted duplicates were not the only misses");
}

// Round two: parent-bin round-one records in three buckets of 32 bins (two per tag of 4 bits), and two copies of two
// records; then the parents of one bucket are cut off (count 0).
template <typename Layout> void round_two() {
  using Initial = TestLayout<typename Layout::InitialLayout, 256>;
  using Later = TestLayout<typename Layout::LaterLayout, 64>;
  using Round1 = typename Layout::Round1Record;
  using Bins = typename Layout::Round2Record;
  using SlotRecord = eq::PackedBucketCollisionRecord<Spec, 4, Later::local_bits, Initial::bucket_bits,
                                                     Slots::InitialLayout::bucket_slot_capacity>;
  auto heads = arena<SplitRecordHead>(Initial::slot_count);
  auto round1_counts = counts(Initial::bucket_count);
  std::mt19937 random(13);
  const auto put = [&](const unsigned bucket, uint32_t (&fields)[5]) {
    fields[4] &= (1u << Round1::final_bits) - 1u;
    Round1 record{};
    eq::store_parent_bin_record(record, fields, random(), random());
    const uint32_t slot = round1_counts[bucket * bucket_count_stride]++;
    eq::store_bucket_record(eq::SplitRecordHeadOutput{heads.data()}, eq::slot_position<Initial>(bucket, slot), record);
  };
  plant_rows<Initial, 5>(random, {2u, 9u, Initial::bucket_count - 2},
                         {.rows = 252, .bins = 32, .spacing = 3, .duplicate_bucket = 11, .duplicate_bin = 9}, put);

  sycl::queue queue;
  uint32_t overflow = 0;
  const eq::SplitRecordInput<Round1> round1{heads.data(), nullptr};
  auto bins = arena<Bins>(Later::slot_count);
  auto bin_counts = counts(Later::bucket_count);
  eq::submit_split_collision_round_bucketed<Spec, Initial, Later, Round1, Bins>(
      queue, heads.data(), nullptr, round1_counts.data(), bins.data(), bin_counts.data(), &overflow);
  auto slots = arena<SlotRecord>(Later::slot_count);
  auto slot_counts = counts(Later::bucket_count);
  eq::submit_split_collision_round_bucketed<Spec, Initial, Later, Round1, SlotRecord>(
      queue, heads.data(), nullptr, round1_counts.data(), slots.data(), slot_counts.data(), &overflow);
  require(overflow == 0 && bin_counts == slot_counts, "round two lost records");
  unsigned resolved = 0;
  unsigned misses = check_recovery<Later, Initial, Bins, SlotRecord>(
      bins.data(), bin_counts, static_cast<const SlotRecord*>(slots.data()), slot_counts, round1, round1_counts,
      Slots::InitialLayout::bucket_slot_capacity, resolved);
  // x-y pairs: four identical records; round two prunes the zero remainders of x-x and y-y.
  require(misses == 4 && resolved > 1000, "round two's planted duplicates were not the only misses");

  // Parents past the bucket's count are gone: every record of bucket 9's pairs misses.
  unsigned children_of_9 = 0;
  for (unsigned bucket = 0; bucket < Later::bucket_count; ++bucket)
    for (unsigned slot = 0; slot < bin_counts[bucket * bucket_count_stride]; ++slot)
      children_of_9 += eq::load_parent_bin_bucket(bins[eq::slot_position<Later>(bucket, slot)]) == 9;
  std::vector<uint32_t> refs, pairs;
  for (unsigned bucket = 0; bucket < Later::bucket_count; ++bucket)
    for (unsigned slot = 0; slot < bin_counts[bucket * bucket_count_stride]; ++slot)
      if (eq::load_parent_bin_bucket(bins[eq::slot_position<Later>(bucket, slot)]) == 9)
        refs.push_back(bucket * Later::bucket_slot_capacity + slot);
  pairs.resize(2 * refs.size());
  round1_counts[9 * bucket_count_stride] = 0;
  uint32_t lost = 0, candidates = uint32_t(refs.size());
  eq::submit_resolve_parent_bins<Spec, Later, Initial, 1, 64>(
      queue, bins.data(), round1, round1_counts.data(), refs.data(), pairs.data(), &candidates, &lost, 0, candidates);
  require(children_of_9 > 100 && lost == children_of_9 &&
              std::all_of(pairs.begin(), pairs.end(), [](const uint32_t ref) { return ref == ~0u; }),
          "records whose parents are gone were resolved");
}

// More records with one tag than the list holds: the record misses rather than resolving from a partial list.
template <typename Layout> void tag_list_overflow() {
  using Production = typename Layout::InitialLayout;
  using Initial = TestLayout<Production, 2048>; // lists 2048 / 16 + 512 = 640 records per tag of 4 bits
  using Round1 = eq::ParentBinRecord<Spec, 5, Initial::local_bits, 20, Initial::bucket_bits, Initial::local_bits, 4>;
  using Child = eq::ParentBinRecord<Spec, 4, 12, 20, Initial::bucket_bits, Initial::local_bits, 3>;
  static_assert(Child::tag_bits == 96 - 12 - 48 - 20 - Initial::bucket_bits);
  constexpr unsigned listed = (2048u >> Child::tag_bits) + 512u;
  struct ChildLayout : TestLayout<Production, 1> {};
  std::vector<SplitRecordHead> heads(Initial::slot_count);
  auto round1_counts = counts(Initial::bucket_count);
  std::mt19937 random(17);
  for (const unsigned total : {listed, listed + 1}) {
    for (unsigned slot = 0; slot < total; ++slot) {
      uint32_t fields[5];
      for (uint32_t& field : fields) field = random() & 0xfffffu;
      fields[0] = (3u << Initial::local_bits) | ((random() << Child::tag_bits) & (Initial::local_bins - 1u));
      Round1 record{};
      eq::store_parent_bin_record(record, fields, 0, 0);
      eq::store_bucket_record(eq::SplitRecordHeadOutput{heads.data()}, eq::slot_position<Initial>(3, slot), record);
    }
    round1_counts[3 * bucket_count_stride] = total;
    // The child of the first two records, so it resolves while the list holds every tagged record.
    const Round1 a = eq::load_split_record<Round1>(heads.data(), nullptr, eq::slot_position<Initial>(3, 0));
    Round1 b = eq::load_split_record<Round1>(heads.data(), nullptr, eq::slot_position<Initial>(3, 1));
    b.words[0] = (b.words[0] & ~((1u << Initial::local_bits) - 1u)) | (a.words[0] & ((1u << Initial::local_bits) - 1u));
    eq::store_bucket_record(eq::SplitRecordHeadOutput{heads.data()}, eq::slot_position<Initial>(3, 1), b);
    Child child{};
    uint32_t field = 0;
    require(eq::make_bucket_collision_unordered<Spec>(a, b, 3, 0, 1, Initial::bucket_slot_capacity, child, field),
            "the planted pair does not collide");
    const std::vector<Child> children(ChildLayout::bucket_count, child);
    const uint32_t ref = ChildLayout::bucket_for(field) * ChildLayout::bucket_slot_capacity, candidates = 1;
    uint32_t pair[2]{}, misses = 0;
    sycl::queue queue;
    eq::submit_resolve_parent_bins<Spec, ChildLayout, Initial, 1, 64>(
        queue, children.data(), eq::SplitRecordInput<Round1>{heads.data(), nullptr}, round1_counts.data(), &ref, pair,
        &candidates, &misses, 0, 1);
    const uint32_t base = 3 * Initial::bucket_slot_capacity;
    if (total == listed) require(misses == 0 && pair[0] == base && pair[1] == base + 1, "a full list missed its pair");
    else require(misses == 1 && pair[0] == ~0u && pair[1] == ~0u, "an overflowing tag list named a pair");
  }
}
} // namespace

int main() {
  alarm(600); // a lane that skips a barrier would otherwise hang the suite
  pack_unpack<Parent::Round1Record>();
  pack_unpack<Parent::Round2Record>();
  round_one<Parent>();
  round_two<Parent>();
#ifdef MOM_SYCL_HAS_HIP
  pack_unpack<mom_zhash::ParentBinWideLaterZHashArenaLayout::Round2Record>();
  round_two<mom_zhash::ParentBinWideLaterZHashArenaLayout>();
#endif
  tag_list_overflow<Parent>();
  std::puts("ZHash parent-bin records: PASS");
}
