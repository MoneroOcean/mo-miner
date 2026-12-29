// Host C++17 regression for Equihash 192,7 compact parent-bin records, exact L1 codecs, scalar vs listed/by-slot
// resolver traversal, and continuation/selection bounds.

#include "test-common.h"

#include "sycl/equihash-core.h"

namespace eq = mom_equihash;
namespace {

using Spec = eq::Equihash192_7;

template <unsigned I, unsigned ChildLocalBits, unsigned ParentBucketBits, unsigned ParentLocalBits>
using Bin =
    eq::ParentBinRecord<Spec, 8 - I, ChildLocalBits, Spec::collision_bits, ParentBucketBits, ParentLocalBits, 7 - I>;

template <typename Record>
void record_roundtrip(const unsigned expected_bytes, const unsigned expected_align, const unsigned expected_tag) {
  static_assert(eq::keeps_parent_bin<Record>);
  assert(sizeof(Record) == expected_bytes);
  assert(alignof(Record) == expected_align);
  assert(Record::tag_bits == expected_tag);

  constexpr unsigned F = Record::field_count;
  const uint32_t max_bucket = (1u << (Spec::collision_bits - Record::local_bits)) - 1u;
  const uint32_t max_local = (1u << Record::local_bits) - 1u;
  const uint32_t max_parent = (1u << Record::parent_bucket_bits) - 1u;
  const uint32_t max_bin = (1u << Record::parent_local_bits) - 1u;
  const uint32_t tag_mask = Record::tag_bits ? ((1u << Record::tag_bits) - 1u) : 0u;

  const auto verify = [&](const uint32_t (&fields)[F], unsigned bucket, unsigned parent, unsigned bin) {
    Record record{};
    eq::store_parent_bin_record(record, fields, parent, bin);
    for (unsigned i = 0; i < F; ++i) assert(eq::load_bucket_collision_field(record, bucket, i) == fields[i]);
    assert(eq::load_parent_bin_bucket(record) == parent);
    assert(eq::load_parent_bin_tag(record) == (bin & tag_mask));
    return record;
  };
  const uint32_t patterns[] = {0u, 0xffffffu, 0xaaaaaau, 0x555555u};
  for (const uint32_t base_pat : patterns)
    for (const uint32_t out_bucket : {0u, max_bucket}) {
      for (const uint32_t parent_bucket : {0u, max_parent})
        for (const uint32_t parent_bin : {0u, max_bin, max_bin & ~tag_mask, 0x35au & max_bin}) {
          uint32_t fields[F]{};
          fields[0] = (out_bucket << Record::local_bits) | (base_pat & max_local);
          for (unsigned i = 1; i < F; ++i) fields[i] = (base_pat ^ (0x10101u * i)) & 0xffffffu;

          const auto clean = verify(fields, out_bucket, parent_bucket, parent_bin);
          Record dirty{};
          for (uint32_t& w : dirty.words) w = ~0u;
          eq::store_parent_bin_record(dirty, fields, parent_bucket, parent_bin);
          for (unsigned w = 0; w < Record::word_count; ++w) assert(clean.words[w] == dirty.words[w]);

          // High bin bits outside tag_bits must not affect the stored record.
          Record flipped{};
          eq::store_parent_bin_record(flipped, fields, parent_bucket, parent_bin ^ (max_bin & ~tag_mask));
          for (unsigned w = 0; w < Record::word_count; ++w) assert(clean.words[w] == flipped.words[w]);
        }
    }

  // One-hot bit check across every field.
  for (unsigned f = 0; f < F; ++f) {
    const unsigned width = f == 0 ? Record::local_bits : Spec::collision_bits;
    for (unsigned bit = 0; bit < width; ++bit) {
      uint32_t fields[F]{};
      fields[f] = 1u << bit;
      verify(fields, 0, 0, 0);
    }
  }

  // L4 ends exactly at bit 96: max fields + max parent bucket must fill all 3 words with ~0u for any bin.
  if constexpr (Record::field_count == 4 && Record::word_count == 3) {
    static_assert(Record::tag_bits == 0);
    uint32_t fields[4]{max_local, 0xffffffu, 0xffffffu, 0xffffffu};
    for (const uint32_t bin : {0u, max_bin, 0x2a5u & max_bin}) {
      Record rec{};
      eq::store_parent_bin_record(rec, fields, max_parent, bin);
      assert(rec.words[0] == ~0u && rec.words[1] == ~0u && rec.words[2] == ~0u);
    }
  }
}

void exact_l1() {
  // 13-bit HIP exact L1 (4616 slots, 32 B aligned on HIP, 28 B on Intel)
  using WideL1 = eq::PackedBucketCollisionRecord<Spec, 7, 11, 13, 4616>;
#ifdef MOM_SYCL_HAS_HIP
  static_assert(sizeof(WideL1) == 32);
#endif
  for (const unsigned left : {0u, 1023u, 4095u, 4614u}) {
    const unsigned right = left + 1;
    uint32_t fields[7]{(8191u << 11) | 0x5a5u, 0x112233u, 0x445566u, 0x778899u, 0xaabbccu, 0xddeeffu, 0x010203u};
    WideL1 rec{};
    eq::store_bucket_collision(rec, fields, 8191u, left, right);
    for (unsigned i = 0; i < 7; ++i) assert(eq::load_bucket_collision_field(rec, 8191u, i) == fields[i]);
    assert(eq::load_bucket_collision_parent(rec, false) == 8191u * 4616u + left);
    assert(eq::load_bucket_collision_parent(rec, true) == 8191u * 4616u + right);
  }

  // Intel tiled Hybrid L1 (14-bit, 2432 slots, exact two-slot 24 B)
  using IntelL1 = eq::PackedBucketCollisionRecord<Spec, 7, 10, 14, 2432>;
  static_assert(IntelL1::word_count == 6);
  uint32_t fields[7]{(16383u << 10) | 0x3ffu, 0xabcdefu, 0x123456u, 0x654321u, 0xfedcba, 0x0f0f0fu, 0xf0f0f0u};
  IntelL1 irec{};
  eq::store_bucket_collision(irec, fields, 16383u, 2430u, 2431u);
  for (unsigned i = 0; i < 7; ++i) assert(eq::load_bucket_collision_field(irec, 16383u, i) == fields[i]);
  assert(eq::load_bucket_collision_parent(irec, false) == 16383u * 2432u + 2430u);
  assert(eq::load_bucket_collision_parent(irec, true) == 16383u * 2432u + 2431u);

  // 25-bit level-0 leaf extrema
  using L0 = eq::PackedBucketLevel0Record<Spec, 11>;
  for (const uint32_t leaf : {0u, 1u, (1u << 24) - 1u, (1u << 25) - 1u}) {
    uint32_t row_fields[Spec::rounds]{};
    for (unsigned i = 0; i < Spec::rounds; ++i) row_fields[i] = (0x12345u * (i + 1)) & 0xffffffu;
    L0 rec{};
    eq::store_bucket_level0(rec, row_fields, leaf);
    assert(eq::load_bucket_level0_leaf(rec) == leaf);
    const uint32_t b = row_fields[0] >> 11;
    for (unsigned i = 0; i < Spec::rounds; ++i) assert(eq::load_bucket_level0_field(rec, b, i) == row_fields[i]);
  }
}

// The scalar oracle enumerates all pairs. The listed traversal filters by tag and links by the remaining bin bits.
// Both must recover the exact same ordered parent pairs, even with reverse insertion.
template <typename Child, typename Parent>
void check_resolver(const std::vector<Parent>& parents, const uint32_t parent_bucket, const Child& target,
                    const uint32_t target_bucket, unsigned expected_matches) {
  static_assert(Parent::local_bits == 11 && Child::local_bits == 11);
  using Pair = std::pair<unsigned, unsigned>;
  using Matches = std::vector<Pair>;
  const auto field = [&](unsigned slot, unsigned i) {
    return eq::load_bucket_collision_field(parents[slot], parent_bucket, i);
  };
  const auto bin = [&](unsigned slot) { return field(slot, 0) & ((1u << Parent::local_bits) - 1u); };
  const auto collect = [&](Matches& matches, unsigned a, unsigned b) {
    uint32_t values[Child::field_count];
    for (unsigned i = 0; i < Child::field_count; ++i) values[i] = field(a, i + 1) ^ field(b, i + 1);
    if ((values[0] >> Child::local_bits) != target_bucket ||
        std::all_of(std::begin(values), std::end(values), [](auto word) { return word == 0; }))
      return;
    Child rebuilt{};
    eq::store_parent_bin_record(rebuilt, values, parent_bucket, field(a, 0));
    if (std::equal(std::begin(rebuilt.words), std::end(rebuilt.words), target.words))
      matches.push_back(std::minmax(a, b));
  };

  Matches oracle;
  for (unsigned i = 0; i < parents.size(); ++i)
    for (unsigned j = i + 1; j < parents.size(); ++j)
      if (bin(i) == bin(j)) collect(oracle, i, j);
  assert(oracle.size() == expected_matches);
  if (expected_matches == 1) assert(oracle.front() == Pair(0, 1));

  for (const bool reverse : {false, true}) {
    constexpr unsigned bits = Child::tag_bits;
    const uint32_t tag = eq::load_parent_bin_tag(target);
    std::vector<uint32_t> head(1u << (Parent::local_bits - bits));
    std::vector<uint16_t> link, slots;
    assert(parents.size() <= UINT16_MAX);
    for (unsigned k = 0; k < parents.size(); ++k) {
      const unsigned slot = reverse ? parents.size() - 1 - k : k, key = bin(slot);
      if ((key & ((1u << bits) - 1u)) != tag) continue;
      slots.push_back(slot);
      link.push_back(head[key >> bits]);
      head[key >> bits] = slots.size();
    }
    Matches listed;
    for (unsigned i = 0; i < slots.size(); ++i)
      for (unsigned next = link[i]; next; next = link[next - 1]) collect(listed, slots[i], slots[next - 1]);
    std::sort(listed.begin(), listed.end());
    assert(listed == oracle);
  }
}

void resolve_pairs() {
  using L2 = Bin<2, 11, 13, 11>;
  using L3 = Bin<3, 11, 13, 11>;
  using L4 = Bin<4, 11, 13, 11>;
  constexpr unsigned pb = 42;
  // L3 over L2: slots 0-1 and 2-3 have distinct bins sharing tag 0x23. Slots 4-5 give the same low words
  // in a different child bucket. Form the target directly from the fixture's expected XOR fields.
  const auto make_l2 = [](unsigned bin, unsigned first, bool odd) {
    uint32_t fields[]{(pb << 11) | bin,
                      first,
                      odd ? 0x111111u : 0x100001u,
                      odd ? 0x222222u : 0x200002u,
                      odd ? 0x333333u : 0x300003u,
                      odd ? 0x444444u : 0x400004u};
    L2 record{};
    eq::store_parent_bin_record(record, fields, 7, 11);
    return record;
  };
  std::vector<L2> parents{make_l2(0x123, 0x005111, false), make_l2(0x123, 0x005222, true),
                          make_l2(0x323, 0x005111, false), make_l2(0x323, 0x005222, true),
                          make_l2(0x123, 0x009111, false), make_l2(0x123, 0x001222, true)};
  L3 target3{};
  const uint32_t fields3[]{0x333, 0x11110, 0x22220, 0x33330, 0x44440};
  eq::store_parent_bin_record(target3, fields3, pb, 0x123);
  check_resolver(parents, pb, target3, 0, 2);
  parents[3] = make_l2(0x323, 0x005223, true);
  check_resolver(parents, pb, target3, 0, 1);
  check_resolver(parents, pb, target3, 1, 0); // wrong bucket

  // L4 over L3: with zero tag bits the search scans every bin. The pair in bin 0x255 adds a duplicate match.
  const auto make_l3 = [](unsigned bin, unsigned first, bool odd) {
    uint32_t fields[]{(pb << 11) | bin, first, odd ? 0x020404u : 0x020202u, odd ? 0x030505u : 0x030303u,
                      odd ? 0x040606u : 0x040404u};
    L3 record{};
    eq::store_parent_bin_record(record, fields, 9, 5);
    return record;
  };
  std::vector<L3> next{make_l3(0x055, 0x010101, false), make_l3(0x055, 0x010303, true), make_l3(0x155, 0x010101, false),
                       make_l3(0x155, 0x010304, true)};
  L4 target4{};
  const uint32_t fields4[]{0x202, 0x606, 0x606, 0x202};
  eq::store_parent_bin_record(target4, fields4, pb, 0x055);
  check_resolver(next, pb, target4, 0, 1);
  check_resolver(next, pb, target4, 1, 0);
  next.push_back(make_l3(0x255, 0x010101, false));
  next.push_back(make_l3(0x255, 0x010303, true));
  check_resolver(next, pb, target4, 0, 2);
}

void bounds() {
  // Listed capacity for wide L2 (cap=4616, tag_bits=11): (4616 >> 11) + 512 = 514.
  constexpr unsigned listed_limit = std::min(4616u, (4616u >> 11) + 512u);
  static_assert(listed_limit == 514u);
  assert(514u <= listed_limit && !(515u <= listed_limit));

  // Capped L2 2-part selected capacity: 2496 passes, 2497 overflows/retries.
  constexpr unsigned sel_limit = std::min(2496u, (4616u + 1u) / 2u + 512u);
  static_assert(sel_limit == 2496u);
  assert(2496u <= sel_limit && !(2497u <= sel_limit));

  // Packed compact recovery slices: 64 packed candidates (248 words each) + 1024 raw roots (6 words each) = 22,016 words.
  constexpr size_t raw = 1024, packed = 64;
  constexpr size_t off_r4 = 0, off_r3 = 8 * packed, off_r2 = 24 * packed, off_r1 = 56 * packed, off_r0 = 120 * packed,
                   off_res6 = 248 * packed, off_res5 = off_res6 + 2 * raw;
  static_assert(off_r3 - off_r4 == 8 * packed && off_r2 - off_r3 == 16 * packed && off_r1 - off_r2 == 32 * packed &&
                off_r0 - off_r1 == 64 * packed && off_res6 - off_r0 == 128 * packed && off_res5 - off_res6 == 2 * raw &&
                off_res5 + 4 * raw == 22016);
  assert(off_res5 + (raw - 1) * 4 + 3 == 22015);
}

} // namespace

int main() {
  // Wide 13-bit HIP (RetryArena): L2=20B tag11, L3=16B tag8, L4=12B tag0
  record_roundtrip<Bin<2, 11, 13, 11>>(20, 4, 11);
  record_roundtrip<Bin<3, 11, 13, 11>>(16, 16, 8);
  record_roundtrip<Bin<4, 11, 13, 11>>(12, 4, 0);
  // 12-bit HIP (ProductionArena): L1=24B tag12, L2=20B tag12, L3=16B tag8, L4=12B tag0
  record_roundtrip<Bin<1, 12, 12, 12>>(24, 8, 12);
  record_roundtrip<Bin<2, 12, 12, 12>>(20, 4, 12);
  record_roundtrip<Bin<3, 12, 12, 12>>(16, 16, 8);
  record_roundtrip<Bin<4, 12, 12, 12>>(12, 4, 0);
  // Intel B580 Hybrid / TiledHybrid: L2=20B tag10 (14->14), L3=16B tag6 (14->12), L4=12B tag0 (12->12)
  record_roundtrip<Bin<2, 10, 14, 10>>(20, 4, 10);
  record_roundtrip<Bin<3, 12, 14, 10>>(16, 16, 6);
  record_roundtrip<Bin<4, 12, 12, 12>>(12, 4, 0);

  exact_l1();
  resolve_pairs();
  bounds();
  std::puts("Equihash 192,7 compact records: PASS");
}
