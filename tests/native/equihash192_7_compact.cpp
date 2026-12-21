// Host C++17 regression for Equihash 192,7 compact parent-bin records, exact L1 codecs, scalar vs listed/by-slot
// resolver traversal, and continuation/selection bounds.

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "sycl/equihash-core.h"

namespace {

using Spec = mom_equihash::Equihash192_7;

template <unsigned I, unsigned ChildLocalBits, unsigned ParentBucketBits, unsigned ParentLocalBits>
using Bin = mom_equihash::ParentBinRecord<Spec, 8 - I, ChildLocalBits, Spec::collision_bits, ParentBucketBits,
                                          ParentLocalBits, 7 - I>;

template <typename Record>
void record_roundtrip(const unsigned expected_bytes, const unsigned expected_align, const unsigned expected_tag) {
  static_assert(mom_equihash::keeps_parent_bin<Record>);
  assert(sizeof(Record) == expected_bytes);
  assert(alignof(Record) == expected_align);
  assert(Record::tag_bits == expected_tag);

  constexpr unsigned F = Record::field_count;
  const std::uint32_t max_bucket = (1u << (Spec::collision_bits - Record::local_bits)) - 1u;
  const std::uint32_t max_local = (1u << Record::local_bits) - 1u;
  const std::uint32_t max_parent = (1u << Record::parent_bucket_bits) - 1u;
  const std::uint32_t max_bin = (1u << Record::parent_local_bits) - 1u;
  const std::uint32_t tag_mask = Record::tag_bits ? ((1u << Record::tag_bits) - 1u) : 0u;

  const std::uint32_t patterns[] = {0u, 0xffffffu, 0xaaaaaau, 0x555555u};
  for (const std::uint32_t base_pat : patterns) {
    for (const std::uint32_t out_bucket : {0u, max_bucket}) {
      for (const std::uint32_t parent_bucket : {0u, max_parent}) {
        for (const std::uint32_t parent_bin : {0u, max_bin, max_bin & ~tag_mask, 0x35au & max_bin}) {
          std::uint32_t fields[F]{};
          fields[0] = (out_bucket << Record::local_bits) | (base_pat & max_local);
          for (unsigned i = 1; i < F; ++i) fields[i] = (base_pat ^ (0x10101u * i)) & 0xffffffu;

          Record clean{}, dirty{};
          for (std::uint32_t& w : dirty.words) w = ~0u;
          mom_equihash::store_parent_bin_record(clean, fields, parent_bucket, parent_bin);
          mom_equihash::store_parent_bin_record(dirty, fields, parent_bucket, parent_bin);
          for (unsigned w = 0; w < Record::word_count; ++w) assert(clean.words[w] == dirty.words[w]);

          // High bin bits outside tag_bits must not affect the stored record.
          Record flipped{};
          mom_equihash::store_parent_bin_record(flipped, fields, parent_bucket, parent_bin ^ (max_bin & ~tag_mask));
          for (unsigned w = 0; w < Record::word_count; ++w) assert(clean.words[w] == flipped.words[w]);

          for (unsigned i = 0; i < F; ++i)
            assert(mom_equihash::load_bucket_collision_field(clean, out_bucket, i) == fields[i]);
          assert(mom_equihash::load_parent_bin_bucket(clean) == parent_bucket);
          assert(mom_equihash::load_parent_bin_tag(clean) == (parent_bin & tag_mask));
        }
      }
    }
  }

  // One-hot bit check across every field.
  for (unsigned f = 0; f < F; ++f) {
    const unsigned width = f == 0 ? Record::local_bits : Spec::collision_bits;
    for (unsigned bit = 0; bit < width; ++bit) {
      std::uint32_t fields[F]{};
      fields[f] = 1u << bit;
      Record rec{};
      mom_equihash::store_parent_bin_record(rec, fields, 0u, 0u);
      for (unsigned i = 0; i < F; ++i)
        assert(mom_equihash::load_bucket_collision_field(rec, 0u, i) == fields[i]);
      assert(mom_equihash::load_parent_bin_bucket(rec) == 0u);
      assert(mom_equihash::load_parent_bin_tag(rec) == 0u);
    }
  }

  // L4 ends exactly at bit 96: max fields + max parent bucket must fill all 3 words with ~0u for any bin.
  if constexpr (Record::field_count == 4 && Record::word_count == 3) {
    static_assert(Record::tag_bits == 0);
    std::uint32_t fields[4]{max_local, 0xffffffu, 0xffffffu, 0xffffffu};
    for (const std::uint32_t bin : {0u, max_bin, 0x2a5u & max_bin}) {
      Record rec{};
      mom_equihash::store_parent_bin_record(rec, fields, max_parent, bin);
      assert(rec.words[0] == ~0u && rec.words[1] == ~0u && rec.words[2] == ~0u);
    }
  }
}

void exact_l1() {
  // 13-bit HIP exact L1 (4616 slots, 32 B aligned on HIP, 28 B on Intel)
  using WideL1 = mom_equihash::PackedBucketCollisionRecord<Spec, 7, 11, 13, 4616>;
#ifdef MOM_SYCL_HAS_HIP
  static_assert(sizeof(WideL1) == 32);
#endif
  const std::pair<std::uint32_t, std::uint32_t> wide_pairs[] = {
      {0u, 1u}, {1023u, 1024u}, {4095u, 4096u}, {4614u, 4615u},
  };
  for (const auto& [left, right] : wide_pairs) {
    std::uint32_t fields[7]{(8191u << 11) | 0x5a5u, 0x112233u, 0x445566u, 0x778899u, 0xaabbccu, 0xddeeffu, 0x010203u};
    WideL1 rec{};
    mom_equihash::store_bucket_collision(rec, fields, 8191u, left, right);
    for (unsigned i = 0; i < 7; ++i) assert(mom_equihash::load_bucket_collision_field(rec, 8191u, i) == fields[i]);
    assert(mom_equihash::load_bucket_collision_parent(rec, false) == 8191u * 4616u + left);
    assert(mom_equihash::load_bucket_collision_parent(rec, true) == 8191u * 4616u + right);
  }

  // Intel tiled Hybrid L1 (14-bit, 2432 slots, exact two-slot 24 B)
  using IntelL1 = mom_equihash::PackedBucketCollisionRecord<Spec, 7, 10, 14, 2432>;
  static_assert(IntelL1::word_count == 6);
  std::uint32_t fields[7]{(16383u << 10) | 0x3ffu, 0xabcdefu, 0x123456u, 0x654321u, 0xfedcba, 0x0f0f0fu, 0xf0f0f0u};
  IntelL1 irec{};
  mom_equihash::store_bucket_collision(irec, fields, 16383u, 2430u, 2431u);
  for (unsigned i = 0; i < 7; ++i) assert(mom_equihash::load_bucket_collision_field(irec, 16383u, i) == fields[i]);
  assert(mom_equihash::load_bucket_collision_parent(irec, false) == 16383u * 2432u + 2430u);
  assert(mom_equihash::load_bucket_collision_parent(irec, true) == 16383u * 2432u + 2431u);

  // 25-bit level-0 leaf extrema
  using L0 = mom_equihash::PackedBucketLevel0Record<Spec, 11>;
  for (const std::uint32_t leaf : {0u, 1u, (1u << 24) - 1u, (1u << 25) - 1u}) {
    std::uint32_t row_fields[Spec::rounds]{};
    for (unsigned i = 0; i < Spec::rounds; ++i) row_fields[i] = (0x12345u * (i + 1)) & 0xffffffu;
    L0 rec{};
    mom_equihash::store_bucket_level0(rec, row_fields, leaf);
    assert(mom_equihash::load_bucket_level0_leaf(rec) == leaf);
    const std::uint32_t b = row_fields[0] >> 11;
    for (unsigned i = 0; i < Spec::rounds; ++i)
      assert(mom_equihash::load_bucket_level0_field(rec, b, i) == row_fields[i]);
  }
}

// Simulate ResolveParentBinsKernel against an all-pairs scalar oracle.
template <typename Child, typename Parent, unsigned ParentLocalBits, unsigned ChildLocalBits>
void check_resolver(const std::vector<Parent>& parents, const std::uint32_t parent_bucket, const Child& target,
                    const std::uint32_t target_bucket, const bool expect_found, const std::uint32_t exp_a,
                    const std::uint32_t exp_b) {
  const auto bucket_for = [](const std::uint32_t field) { return field >> ChildLocalBits; };
  const auto local_bin = [](const std::uint32_t field) { return field & ((1u << ParentLocalBits) - 1u); };
  const auto collide = [&](const Parent& a, const Parent& b, Child& out, std::uint32_t& next_field) -> bool {
    std::uint32_t vals[Child::field_count]{};
    std::uint32_t nz = 0;
    for (unsigned i = 0; i < Child::field_count; ++i) {
      vals[i] = mom_equihash::load_bucket_collision_field(a, parent_bucket, i + 1) ^
                mom_equihash::load_bucket_collision_field(b, parent_bucket, i + 1);
      nz |= vals[i];
    }
    if (nz == 0) return false;
    next_field = vals[0];
    mom_equihash::store_parent_bin_record(out, vals, parent_bucket,
                                          mom_equihash::load_bucket_collision_field(a, parent_bucket, 0));
    return true;
  };

  // Scalar all-pairs oracle.
  unsigned oracle_matches = 0;
  std::uint32_t oracle_a = ~0u, oracle_b = ~0u;
  for (std::uint32_t i = 0; i < parents.size(); ++i) {
    const unsigned bi = local_bin(mom_equihash::load_bucket_collision_field(parents[i], parent_bucket, 0));
    for (std::uint32_t j = i + 1; j < parents.size(); ++j) {
      const unsigned bj = local_bin(mom_equihash::load_bucket_collision_field(parents[j], parent_bucket, 0));
      if (bi != bj) continue;
      Child rebuilt{};
      std::uint32_t field = 0;
      if (!collide(parents[i], parents[j], rebuilt, field) || bucket_for(field) != target_bucket) continue;
      bool same = true;
      for (unsigned w = 0; w < Child::word_count; ++w) same = same && rebuilt.words[w] == target.words[w];
      if (same) {
        if (oracle_matches == 0) {
          oracle_a = i;
          oracle_b = j;
        }
        ++oracle_matches;
      }
    }
  }

  // Test both forward and reversed insertion order into the hash table.
  for (const bool reverse_insert : {false, true}) {
    constexpr unsigned tag_bits = Child::tag_bits;
    constexpr unsigned tag_mask = tag_bits ? ((1u << tag_bits) - 1u) : 0u;
    constexpr unsigned heads = 1u << (ParentLocalBits - tag_bits);
    const std::uint32_t tag = mom_equihash::load_parent_bin_tag(target);
    std::vector<std::uint32_t> head(heads, 0u);
    std::vector<std::uint16_t> link(parents.size(), 0u), slot_of(parents.size(), 0u);
    std::uint32_t listed_count = 0;

    for (std::size_t k = 0; k < parents.size(); ++k) {
      const std::uint32_t slot = static_cast<std::uint32_t>(reverse_insert ? (parents.size() - 1 - k) : k);
      const unsigned bin = local_bin(mom_equihash::load_bucket_collision_field(parents[slot], parent_bucket, 0));
      if ((bin & tag_mask) != tag) continue;
      const std::uint32_t at = listed_count++;
      slot_of[at] = static_cast<std::uint16_t>(slot);
      link[at] = static_cast<std::uint16_t>(head[bin >> tag_bits]);
      head[bin >> tag_bits] = at + 1u;
    }

    const std::uint32_t total = listed_count;
    unsigned matches = 0;
    std::uint32_t out_a = ~0u, out_b = ~0u;
    for (std::uint32_t i = 0; i < total; ++i) {
      const std::uint32_t a_slot = slot_of[i];
      for (unsigned next = link[i]; next != 0; next = link[next - 1u]) {
        const std::uint32_t b_slot = slot_of[next - 1u];
        Child rebuilt{};
        std::uint32_t field = 0;
        if (!collide(parents[a_slot], parents[b_slot], rebuilt, field) || bucket_for(field) != target_bucket) continue;
        bool same = true;
        for (unsigned w = 0; w < Child::word_count; ++w) same = same && rebuilt.words[w] == target.words[w];
        if (same) {
          if (matches == 0) {
            out_a = std::min(a_slot, b_slot);
            out_b = std::max(a_slot, b_slot);
          }
          ++matches;
        }
      }
    }

    assert(matches == oracle_matches);
    const bool found = matches == 1;
    assert(found == expect_found);
    if (found) {
      assert(out_a == oracle_a && out_b == oracle_b);
      assert(out_a == exp_a && out_b == exp_b && out_a < out_b);
    }
  }
}

void resolve_pairs() {
  // L3 (16 B, tag_bits=8) over L2 (20 B, 11-bit bin) -> tests listed mode (BySlot=false).
  using L2 = Bin<2, 11, 13, 11>;
  using L3 = Bin<3, 11, 13, 11>;
  using L4 = Bin<4, 11, 13, 11>;
  const std::uint32_t pb = 42u;
  auto make_l2 = [&](std::uint32_t bin, std::uint32_t f1, std::uint32_t f2, std::uint32_t f3, std::uint32_t f4,
                     std::uint32_t f5) {
    std::uint32_t f[6]{(pb << 11) | bin, f1, f2, f3, f4, f5};
    L2 r{};
    mom_equihash::store_parent_bin_record(r, f, 7u, 11u);
    return r;
  };
  auto make_l3_from = [&](const L2& a, const L2& b, std::uint32_t& out_bucket) {
    std::uint32_t v[5]{};
    for (unsigned i = 0; i < 5; ++i)
      v[i] = mom_equihash::load_bucket_collision_field(a, pb, i + 1) ^
             mom_equihash::load_bucket_collision_field(b, pb, i + 1);
    out_bucket = v[0] >> 11;
    L3 r{};
    mom_equihash::store_parent_bin_record(r, v, pb, mom_equihash::load_bucket_collision_field(a, pb, 0));
    return r;
  };

  // Slots 0 & 1: unique match in bin 0x123 (tag 0x23).
  // Slots 2 & 3: different full bin 0x323 sharing the same 8-bit tag 0x23.
  // Slots 4 & 5: same bin 0x123, producing same low words in a DIFFERENT child bucket (f1 xor = 0x008333 vs 0x000333).
  std::vector<L2> parents = {
      make_l2(0x123u, 0x005111u, 0x100001u, 0x200002u, 0x300003u, 0x400004u),
      make_l2(0x123u, 0x005222u, 0x111111u, 0x222222u, 0x333333u, 0x444444u),
      make_l2(0x323u, 0x005111u, 0x100001u, 0x200002u, 0x300003u, 0x400004u),
      make_l2(0x323u, 0x005222u, 0x111111u, 0x222222u, 0x333333u, 0x444444u),
      make_l2(0x123u, 0x009111u, 0x100001u, 0x200002u, 0x300003u, 0x400004u),
      make_l2(0x123u, 0x001222u, 0x111111u, 0x222222u, 0x333333u, 0x444444u),
  };
  std::uint32_t out_b = 0;
  const L3 tgt = make_l3_from(parents[0], parents[1], out_b);
  // Slots 2 and 3 collide to the same fields in bin 0x323, which shares tag 0x23 -> 2 matches (ambiguous -> reject).
  check_resolver<L3, L2, 11, 11>(parents, pb, tgt, out_b, false, 0, 0);
  // Change slot 3's field 1 so bin 0x323 is a disjoint pair with the same tag -> unique match (0, 1).
  parents[3] = make_l2(0x323u, 0x005223u, 0x111111u, 0x222222u, 0x333333u, 0x444444u);
  check_resolver<L3, L2, 11, 11>(parents, pb, tgt, out_b, true, 0, 1);
  // Wrong child bucket -> 0 matches.
  check_resolver<L3, L2, 11, 11>(parents, pb, tgt, out_b ^ 1u, false, 0, 0);

  // L4 (12 B, tag_bits=0) over L3 (16 B, 11-bit bin).
  auto make_l3 = [&](std::uint32_t bin, std::uint32_t f1, std::uint32_t f2, std::uint32_t f3, std::uint32_t f4) {
    std::uint32_t f[5]{(pb << 11) | bin, f1, f2, f3, f4};
    L3 r{};
    mom_equihash::store_parent_bin_record(r, f, 9u, 5u);
    return r;
  };
  std::vector<L3> l3s = {
      make_l3(0x055u, 0x010101u, 0x020202u, 0x030303u, 0x040404u),
      make_l3(0x055u, 0x010303u, 0x020404u, 0x030505u, 0x040606u),
      make_l3(0x155u, 0x010101u, 0x020202u, 0x030303u, 0x040404u),
      make_l3(0x155u, 0x010304u, 0x020404u, 0x030505u, 0x040606u),
  };
  std::uint32_t v4[4]{};
  for (unsigned i = 0; i < 4; ++i)
    v4[i] = mom_equihash::load_bucket_collision_field(l3s[0], pb, i + 1) ^
            mom_equihash::load_bucket_collision_field(l3s[1], pb, i + 1);
  const std::uint32_t b4 = v4[0] >> 11;
  L4 tgt4{};
  mom_equihash::store_parent_bin_record(tgt4, v4, pb, 0x055u);
  check_resolver<L4, L3, 11, 11>(l3s, pb, tgt4, b4, true, 0, 1);
  check_resolver<L4, L3, 11, 11>(l3s, pb, tgt4, b4 ^ 1u, false, 0, 0);
  // Add a duplicate match in another bin (0x255) -> ambiguous.
  l3s.push_back(make_l3(0x255u, 0x010101u, 0x020202u, 0x030303u, 0x040404u));
  l3s.push_back(make_l3(0x255u, 0x010303u, 0x020404u, 0x030505u, 0x040606u));
  check_resolver<L4, L3, 11, 11>(l3s, pb, tgt4, b4, false, 0, 0);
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
  constexpr std::size_t raw = 1024, packed = 64;
  constexpr std::size_t off_r4 = 0, off_r3 = 8 * packed, off_r2 = 24 * packed, off_r1 = 56 * packed,
                        off_r0 = 120 * packed, off_res6 = 248 * packed, off_res5 = off_res6 + 2 * raw;
  static_assert(off_r3 - off_r4 == 8 * packed && off_r2 - off_r3 == 16 * packed && off_r1 - off_r2 == 32 * packed &&
                off_r0 - off_r1 == 64 * packed && off_res6 - off_r0 == 128 * packed &&
                off_res5 - off_res6 == 2 * raw && off_res5 + 4 * raw == 22016);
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
  return 0;
}
