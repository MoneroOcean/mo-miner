// ZHash parent-bin records (sycl/zhash/session-layout.h ParentBinZHashArenaLayout, mom_equihash::ParentBinRecord):
// the bit budget of every backend that builds them, pack/unpack, and the recovery (submit_resolve_parent_bins) on host
// work-groups. Rounds one and two run twice over the same planted buckets, once with slot records and once with
// parent-bin records; the recovery must name exactly the slot records' parents, and a record with no unique pair
// (planted duplicates, a parent bucket cut short, a full tag list) must count a miss and name none.
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <tuple>
#include <vector>

#include "host-sycl.h"

#define MOM_SYCL_KERNEL_ARGS_RESTRICT
#include "../../sycl/equihash-sycl.h"
#include "../../sycl/zhash/session-layout.h"

namespace {
using Spec = mom_zhash::ZHashSpec;
using mom_equihash::bucket_count_stride;
using mom_equihash::SplitRecordHead;

void require(const bool condition, const char* const message) {
  if (!condition) host::fail(message);
}

// The bit budget per backend: the parent-bin bits that fit beside the fields the slot records keep.
template <typename Record> constexpr bool fits(const unsigned bytes, const unsigned tag_bits) {
  return sizeof(Record) == bytes && Record::tag_bits == tag_bits &&
         Record::parent_bit + Record::parent_bucket_bits + Record::tag_bits <= 32 * Record::word_count;
}
using Parent = mom_zhash::ParentBinZHashArenaLayout;
#ifdef MOM_ZHASH_INTEL_LATE_BUCKETS
// Intel: 13-bit buckets, the level-zero head keeps 21 bits of the last field; the whole 11-bit bin in round one, 3 bits
// of it in round two.
using Slots = mom_zhash::FastZHashArenaLayout;
static_assert(Parent::final_field_bits == 21 && fits<Parent::Round1Record>(16, 11) &&
              fits<Parent::Round2Record>(12, 3));
static_assert(fits<mom_zhash::ParentBinTiledZHashArenaLayout::Round1Record>(16, 11) &&
              fits<mom_zhash::ParentBinTiledZHashArenaLayout::Round2Record>(12, 3));
#else
// HIP: 12-bit buckets, 20 bits of the last field; the whole 12-bit bin in round one, 4 bits of it in round two, 5 with
// the 13-bit later rounds (11-bit local keys).
using Slots = mom_zhash::FastZHashArenaLayout;
static_assert(Parent::final_field_bits == 20 && fits<Parent::Round1Record>(16, 12) &&
              fits<Parent::Round2Record>(12, 4));
static_assert(fits<mom_zhash::ParentBinWideLaterZHashArenaLayout::Round2Record>(12, 5));
#endif
// A CUDA-like geometry (12-bit buckets, full 24-bit last field) would keep 8 and 0 bin bits: its round two would scan
// whole parent buckets.
static_assert(mom_equihash::ParentBinRecord<Spec, 5, 12, 24, 12, 12, 4>::tag_bits == 8 &&
              mom_equihash::ParentBinRecord<Spec, 4, 12, 24, 12, 12, 3>::tag_bits == 0);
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
  static constexpr std::size_t slot_count = std::size_t{bucket_count} * bucket_slot_capacity;
  static constexpr unsigned bucket_for(const std::uint32_t field) { return field >> local_bits; }
  static constexpr unsigned local_bin(const std::uint32_t field) { return field & (local_bins - 1u); }
};

template <typename Record> void pack_unpack() {
  std::mt19937 random(3);
  for (unsigned trial = 0; trial < 10000; ++trial) {
    std::uint32_t fields[Record::field_count];
    for (unsigned i = 0; i < Record::field_count; ++i) fields[i] = random() & 0xffffffu;
    fields[Record::field_count - 1] &= (1u << Record::final_bits) - 1u;
    const std::uint32_t bucket = fields[0] >> Record::local_bits, parent = random() & ((1u << Record::parent_bucket_bits) - 1u);
    const std::uint32_t bin = random() & ((1u << Record::parent_local_bits) - 1u);
    Record record{};
    mom_equihash::store_parent_bin_record(record, fields, parent, bin);
    for (unsigned i = 0; i < Record::field_count; ++i)
      require(mom_equihash::load_bucket_field(record, bucket, i) == fields[i], "a field did not round-trip");
    require(mom_equihash::load_parent_bin_bucket(record) == parent &&
                mom_equihash::load_parent_bin_tag(record) == (bin & ((1u << Record::tag_bits) - 1u)),
            "the parent bucket or tag did not round-trip");
  }
}

template <typename T> std::vector<T> arena(const std::size_t size) { return std::vector<T>(size); }
std::vector<std::uint32_t> counts(const unsigned buckets) {
  return std::vector<std::uint32_t>(std::size_t{buckets} * bucket_count_stride);
}

// A record's identity for matching the two runs: bucket and every field.
template <typename Record> std::vector<std::uint32_t> key(const Record& record, const std::uint32_t bucket) {
  std::vector<std::uint32_t> out{bucket};
  for (unsigned i = 0; i < Record::field_count; ++i) out.push_back(mom_equihash::load_bucket_field(record, bucket, i));
  return out;
}

// Run the recovery for every parent-bin record of `children` (one candidate each) and compare with the slot records'
// parents, matched by key. Returns the misses counted.
template <typename ChildLayout, typename ParentLayout, typename Child, typename SlotChild, typename Children,
          typename SlotChildren, typename Parents>
unsigned check_recovery(const Children children, const std::vector<std::uint32_t>& child_counts,
                        const SlotChildren slot_children, const std::vector<std::uint32_t>& slot_counts,
                        const Parents parents, const std::vector<std::uint32_t>& parent_counts,
                        const std::size_t slot_parent_capacity, unsigned& resolved) {
  std::map<std::vector<std::uint32_t>, std::vector<std::pair<std::uint32_t, std::uint32_t>>> truth;
  for (unsigned bucket = 0; bucket < ChildLayout::bucket_count; ++bucket)
    for (unsigned slot = 0; slot < std::min(slot_counts[bucket * bucket_count_stride], ChildLayout::bucket_slot_capacity);
         ++slot) {
      const SlotChild record = mom_equihash::load_parent_record(slot_children, mom_equihash::slot_position<ChildLayout>(bucket, slot));
      const auto to_test = [&](const std::uint32_t reference) {
        return static_cast<std::uint32_t>(reference / slot_parent_capacity * ParentLayout::bucket_slot_capacity +
                                          reference % slot_parent_capacity);
      };
      truth[key(record, bucket)].emplace_back(to_test(mom_equihash::load_bucket_collision_parent(record, false)),
                                              to_test(mom_equihash::load_bucket_collision_parent(record, true)));
    }
  std::vector<std::uint32_t> refs;
  for (unsigned bucket = 0; bucket < ChildLayout::bucket_count; ++bucket)
    for (unsigned slot = 0; slot < std::min(child_counts[bucket * bucket_count_stride], ChildLayout::bucket_slot_capacity);
         ++slot)
      refs.push_back(bucket * ChildLayout::bucket_slot_capacity + slot);
  refs.push_back(~0u); // an earlier level's failure: no pair, no miss
  const std::uint32_t candidates = static_cast<std::uint32_t>(refs.size());
  std::vector<std::uint32_t> pairs(2 * refs.size(), 0x5a5a5a5au);
  std::uint32_t misses = 0;
  sycl::queue queue;
  mom_equihash::submit_resolve_parent_bins<Spec, ChildLayout, ParentLayout, 1, 64>(
      queue, children, parents, parent_counts.data(), refs.data(), pairs.data(), &candidates, &misses, 0, candidates);
  unsigned expected_misses = 0;
  resolved = 0;
  for (std::size_t i = 0; i + 1 < refs.size(); ++i) {
    const std::uint32_t bucket = refs[i] / ChildLayout::bucket_slot_capacity;
    const Child record = mom_equihash::load_parent_record(children, mom_equihash::reference_position<ChildLayout>(refs[i]));
    const auto found = truth.find(key(record, bucket));
    require(found != truth.end(), "a parent-bin record has no slot record twin");
    // A slot record can share its key with another bucket's or bin's record; only those of this record's parent
    // bucket and tag compete.
    std::vector<std::pair<std::uint32_t, std::uint32_t>> rivals;
    for (const auto& pair : found->second) {
      const std::uint32_t parent = pair.first / ParentLayout::bucket_slot_capacity;
      if (parent == mom_equihash::load_parent_bin_bucket(record)) rivals.push_back(pair);
    }
    if (rivals.size() == 1) {
      require(pairs[2 * i] == rivals[0].first && pairs[2 * i + 1] == rivals[0].second,
              "the recovery named another pair than the slot record");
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

// Round one: level-zero rows in four buckets of 16 bins (many same-bin pairs), and four copies of two rows in one bin:
// their pairs give four identical records, which must stay unresolved.
template <typename Layout> void round_one() {
  using Initial = TestLayout<typename Layout::InitialLayout, 64>;
  using L0 = typename Layout::Level0Record;
  using Bins = typename Layout::Round1Record;
  using SlotRecord = typename Slots::Round1Record;
  auto heads = arena<SplitRecordHead>(Initial::slot_count);
  auto tails = arena<std::uint32_t>(Initial::slot_count);
  auto level0_counts = counts(Initial::bucket_count);
  std::mt19937 random(11);
  std::uint32_t leaf = 0;
  const auto put = [&](const unsigned bucket, const std::uint32_t (&fields)[Spec::rounds]) {
    L0 record{};
    mom_equihash::store_bucket_level0(record, fields, leaf++);
    const std::uint32_t slot = level0_counts[bucket * bucket_count_stride]++;
    mom_equihash::store_bucket_record(mom_equihash::SplitRecordOutput{heads.data(), tails.data()},
                                      mom_equihash::slot_position<Initial>(bucket, slot), record);
  };
  for (const unsigned bucket : {1u, 2u, 3u, Initial::bucket_count - 1}) {
    for (unsigned i = 0; i < 64; ++i) {
      std::uint32_t fields[Spec::rounds];
      for (std::uint32_t& field : fields) field = random() & 0xffffffu;
      fields[0] = (bucket << Initial::local_bits) | (random() % 16 * 37);
      put(bucket, fields);
    }
  }
  std::uint32_t x[Spec::rounds], y[Spec::rounds];
  for (unsigned i = 0; i < Spec::rounds; ++i) x[i] = random() & 0xffffffu, y[i] = random() & 0xffffffu;
  x[0] = y[0] = (7u << Initial::local_bits) | 5u;
  for (unsigned copy = 0; copy < 2; ++copy) put(7, x), put(7, y);

  sycl::queue queue;
  std::uint32_t overflow = 0;
  auto bin_heads = arena<SplitRecordHead>(Initial::slot_count);
  auto bin_counts = counts(Initial::bucket_count);
  mom_equihash::submit_split_collision_round_bucketed<Spec, Initial, Initial, L0, Bins>(
      queue, heads.data(), tails.data(), level0_counts.data(), mom_equihash::SplitRecordHeadOutput{bin_heads.data()},
      bin_counts.data(), &overflow);
  // The partitioned, cached form (HIP's) writes the same records.
  auto cached_heads = arena<SplitRecordHead>(Initial::slot_count);
  auto cached_counts = counts(Initial::bucket_count);
  mom_equihash::submit_split_collision_round_bucketed_partitioned<Spec, Initial, Initial, L0, Bins, 4, true>(
      queue, heads.data(), tails.data(), level0_counts.data(),
      mom_equihash::SplitRecordHeadOutput{cached_heads.data()}, cached_counts.data(), &overflow);
  auto slot_heads = arena<SplitRecordHead>(Initial::slot_count);
  auto slot_tails = arena<std::uint32_t>(Initial::slot_count);
  auto slot_counts = counts(Initial::bucket_count);
  mom_equihash::submit_split_collision_round_bucketed<Spec, Initial, Initial, L0, SlotRecord>(
      queue, heads.data(), tails.data(), level0_counts.data(),
      mom_equihash::SplitRecordOutput{slot_heads.data(), slot_tails.data()}, slot_counts.data(), &overflow);
  require(overflow == 0 && bin_counts == slot_counts && cached_counts == bin_counts, "round one lost records");
  const auto records = [&](const std::vector<SplitRecordHead>& arena_heads) {
    std::vector<std::vector<std::uint32_t>> out;
    for (unsigned bucket = 0; bucket < Initial::bucket_count; ++bucket)
      for (unsigned slot = 0; slot < bin_counts[bucket * bucket_count_stride]; ++slot) {
        const SplitRecordHead& head = arena_heads[mom_equihash::slot_position<Initial>(bucket, slot)];
        out.emplace_back(std::begin(head.words), std::end(head.words));
        out.back().push_back(bucket);
      }
    std::sort(out.begin(), out.end());
    return out;
  };
  require(records(bin_heads) == records(cached_heads), "the cached round one wrote other records");

  unsigned resolved = 0;
  const unsigned misses = check_recovery<Initial, Initial, Bins, SlotRecord>(
      mom_equihash::SplitRecordInput<Bins>{bin_heads.data(), nullptr}, bin_counts,
      mom_equihash::SplitRecordInput<SlotRecord>{slot_heads.data(), slot_tails.data()}, slot_counts,
      mom_equihash::SplitRecordInput<L0>{heads.data(), tails.data()}, level0_counts,
      Slots::InitialLayout::bucket_slot_capacity, resolved);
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
  using SlotRecord = mom_equihash::PackedBucketCollisionRecord<Spec, 4, Later::local_bits, Initial::bucket_bits,
                                                               Slots::InitialLayout::bucket_slot_capacity>;
  auto heads = arena<SplitRecordHead>(Initial::slot_count);
  auto round1_counts = counts(Initial::bucket_count);
  std::mt19937 random(13);
  const auto put = [&](const unsigned bucket, const std::uint32_t (&fields)[5]) {
    Round1 record{};
    mom_equihash::store_parent_bin_record(record, fields, random(), random());
    const std::uint32_t slot = round1_counts[bucket * bucket_count_stride]++;
    mom_equihash::store_bucket_record(mom_equihash::SplitRecordHeadOutput{heads.data()},
                                      mom_equihash::slot_position<Initial>(bucket, slot), record);
  };
  for (const unsigned bucket : {2u, 9u, Initial::bucket_count - 2}) {
    for (unsigned i = 0; i < 252; ++i) {
      std::uint32_t fields[5];
      for (std::uint32_t& field : fields) field = random() & 0xffffffu;
      fields[0] = (bucket << Initial::local_bits) | (random() % 32 * 3);
      fields[4] &= (1u << Round1::final_bits) - 1u;
      put(bucket, fields);
    }
  }
  std::uint32_t x[5], y[5];
  for (unsigned i = 0; i < 5; ++i) x[i] = random() & 0xffffffu, y[i] = random() & 0xffffffu;
  x[0] = y[0] = (11u << Initial::local_bits) | 9u;
  x[4] &= (1u << Round1::final_bits) - 1u, y[4] &= (1u << Round1::final_bits) - 1u;
  for (unsigned copy = 0; copy < 2; ++copy) put(11, x), put(11, y);

  sycl::queue queue;
  std::uint32_t overflow = 0;
  const mom_equihash::SplitRecordInput<Round1> round1{heads.data(), nullptr};
  auto bins = arena<Bins>(Later::slot_count);
  auto bin_counts = counts(Later::bucket_count);
  mom_equihash::submit_split_collision_round_bucketed<Spec, Initial, Later, Round1, Bins>(
      queue, heads.data(), nullptr, round1_counts.data(), bins.data(), bin_counts.data(), &overflow);
  auto slots = arena<SlotRecord>(Later::slot_count);
  auto slot_counts = counts(Later::bucket_count);
  mom_equihash::submit_split_collision_round_bucketed<Spec, Initial, Later, Round1, SlotRecord>(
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
      children_of_9 += mom_equihash::load_parent_bin_bucket(bins[mom_equihash::slot_position<Later>(bucket, slot)]) == 9;
  std::vector<std::uint32_t> refs, pairs;
  for (unsigned bucket = 0; bucket < Later::bucket_count; ++bucket)
    for (unsigned slot = 0; slot < bin_counts[bucket * bucket_count_stride]; ++slot)
      if (mom_equihash::load_parent_bin_bucket(bins[mom_equihash::slot_position<Later>(bucket, slot)]) == 9)
        refs.push_back(bucket * Later::bucket_slot_capacity + slot);
  pairs.resize(2 * refs.size());
  round1_counts[9 * bucket_count_stride] = 0;
  std::uint32_t lost = 0, candidates = static_cast<std::uint32_t>(refs.size());
  mom_equihash::submit_resolve_parent_bins<Spec, Later, Initial, 1, 64>(queue, bins.data(), round1, round1_counts.data(),
                                                                     refs.data(), pairs.data(), &candidates, &lost, 0,
                                                                     candidates);
  require(children_of_9 > 100 && lost == children_of_9 &&
              std::all_of(pairs.begin(), pairs.end(), [](const std::uint32_t ref) { return ref == ~0u; }),
          "records whose parents are gone were resolved");
}

// More records with one tag than the list holds: the record misses rather than resolving from a partial list.
template <typename Layout> void tag_list_overflow() {
  using Production = typename Layout::InitialLayout;
  using Initial = TestLayout<Production, 2048>; // lists 2048 / 16 + 512 = 640 records per tag of 4 bits
  using Round1 = mom_equihash::ParentBinRecord<Spec, 5, Initial::local_bits, 20, Initial::bucket_bits,
                                               Initial::local_bits, 4>;
  using Child = mom_equihash::ParentBinRecord<Spec, 4, 12, 20, Initial::bucket_bits, Initial::local_bits, 3>;
  static_assert(Child::tag_bits == 96 - 12 - 48 - 20 - Initial::bucket_bits);
  constexpr unsigned listed = (2048u >> Child::tag_bits) + 512u;
  struct ChildLayout : TestLayout<Production, 1> {};
  std::vector<SplitRecordHead> heads(Initial::slot_count);
  auto round1_counts = counts(Initial::bucket_count);
  std::mt19937 random(17);
  for (const unsigned total : {listed, listed + 1}) {
    for (unsigned slot = 0; slot < total; ++slot) {
      std::uint32_t fields[5];
      for (std::uint32_t& field : fields) field = random() & 0xfffffu;
      fields[0] = (3u << Initial::local_bits) | ((random() << Child::tag_bits) & (Initial::local_bins - 1u));
      Round1 record{};
      mom_equihash::store_parent_bin_record(record, fields, 0, 0);
      mom_equihash::store_bucket_record(mom_equihash::SplitRecordHeadOutput{heads.data()},
                                        mom_equihash::slot_position<Initial>(3, slot), record);
    }
    round1_counts[3 * bucket_count_stride] = total;
    // The child of the first two records, so it resolves while the list holds every tagged record.
    const Round1 a = mom_equihash::load_split_record<Round1>(heads.data(), nullptr, mom_equihash::slot_position<Initial>(3, 0));
    Round1 b = mom_equihash::load_split_record<Round1>(heads.data(), nullptr, mom_equihash::slot_position<Initial>(3, 1));
    b.words[0] = (b.words[0] & ~((1u << Initial::local_bits) - 1u)) | (a.words[0] & ((1u << Initial::local_bits) - 1u));
    mom_equihash::store_bucket_record(mom_equihash::SplitRecordHeadOutput{heads.data()},
                                      mom_equihash::slot_position<Initial>(3, 1), b);
    Child child{};
    std::uint32_t field = 0;
    require(mom_equihash::make_bucket_collision_unordered<Spec>(a, b, 3, 0, 1, Initial::bucket_slot_capacity, child,
                                                                field),
            "the planted pair does not collide");
    const std::vector<Child> children(ChildLayout::bucket_count, child);
    const std::uint32_t ref = ChildLayout::bucket_for(field) * ChildLayout::bucket_slot_capacity, candidates = 1;
    std::uint32_t pair[2]{}, misses = 0;
    sycl::queue queue;
    mom_equihash::submit_resolve_parent_bins<Spec, ChildLayout, Initial, 1, 64>(
        queue, children.data(), mom_equihash::SplitRecordInput<Round1>{heads.data(), nullptr}, round1_counts.data(),
        &ref, pair, &candidates, &misses, 0, 1);
    const std::uint32_t base = 3 * Initial::bucket_slot_capacity;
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
