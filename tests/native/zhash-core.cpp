// Host-only regression for the ZHash adapter.  It deliberately duplicates only the authoritative
// BTG fixture bytes; the validator implementation is the shared adapter under test.

#include "equihash-reference.h"
#include "equihash-proof.h"

namespace eq = mom_equihash;
namespace {

using namespace eq::reference;

template <unsigned Buckets, unsigned Slots, unsigned LocalBits> struct BucketsFor {
  static constexpr unsigned bucket_count = Buckets, bucket_slot_capacity = Slots;
  static constexpr unsigned bucket_for(uint32_t field) { return field >> LocalBits; }
};
using SmallBuckets = BucketsFor<2, 4, 2>;
using TinyScatter = BucketsFor<2, 2, 2>;
using SyntheticTree = BucketsFor<1, 64, 8>;

template <unsigned LocalBits> int test_bucket_level0_packing(const uint32_t local_mask, const uint32_t final_mask) {
  using Record = eq::PackedBucketLevel0Record<Spec, LocalBits>;
  const uint32_t fields[Spec::rounds] = {0x345abcu, 0x102030u, 0x405060u, 0x708090u, 0xa0b0c0u, 0xd0e0f0u};
  const uint32_t bucket = LocalBits == 12 ? 0x345u : fields[0] >> 11;
  constexpr uint32_t leaf = 0x1abcdeu;
  Record record{};
  eq::store_bucket_level0<Spec, LocalBits>(record, fields, leaf);

  for (unsigned field = 0; field < Spec::rounds - 1; ++field)
    if (eq::load_bucket_level0_field<Spec, LocalBits>(record, bucket, field) != fields[field])
      return 1 + static_cast<int>(field);
  const uint32_t expected_final =
      Record::compact_selection_head ? fields[Spec::rounds - 1] & final_mask : fields[Spec::rounds - 1];
  if (eq::load_bucket_level0_field<Spec, LocalBits>(record, bucket, Spec::rounds - 1) != expected_final) return 6;
  if (eq::load_bucket_level0_leaf<Spec, LocalBits>(record) != leaf) return 7;
  if constexpr (Record::compact_selection_head) {
    if ((record.words[0] & local_mask) != (fields[0] & local_mask)) return 8;
  }
  return 0;
}

template <unsigned LocalBits, unsigned ParentBucketBits, unsigned ParentSlots>
int test_round3_record(const uint32_t bucket) {
  using Record = eq::PackedBucketCollisionRecord<Spec, 3, LocalBits, ParentBucketBits, ParentSlots>;
  const uint32_t fields[3] = {(bucket << LocalBits) | 0x345u, 0x123456u, 0xfedcbau};
  constexpr uint32_t left = ParentSlots - 2, right = ParentSlots - 1;
  Record record{};
  eq::store_bucket_collision(record, fields, bucket, left, right);
  if (eq::load_bucket_collision_field(record, bucket, 0) != fields[0] ||
      eq::load_bucket_collision_field(record, bucket, 1) != fields[1])
    return 1;
  const uint32_t trailing_mask = uint32_t(eq::packed_mask(Spec::collision_bits - Record::trailing_bits_omitted));
  if (eq::load_bucket_collision_field(record, bucket, 2) != (fields[2] & trailing_mask)) return 2;
  if (eq::load_bucket_collision_parent(record, false) != bucket * ParentSlots + left ||
      eq::load_bucket_collision_parent(record, true) != bucket * ParentSlots + right)
    return 3;
  static_assert(sizeof(Record) == (eq::compact_zhash_records ? 12 : 16));
  return 0;
}

template <unsigned Fields>
bool parents_are(const eq::PackedCollisionRecord<Spec, Fields>& record, unsigned left, unsigned right) {
  return load_collision_left(record) == left && load_collision_right(record) == right;
}

int test_bucket_stage() {
  using Collision = eq::PackedCollisionRecord<Spec>;
  static_assert(sizeof(Level0) == 24 && sizeof(Collision) == 24);

  const uint32_t a[Spec::rounds] = {1, 0x010203, 0x112233, 0x445566, 0x778899, 0xaabbcc};
  const uint32_t b[Spec::rounds] = {1, 0x102030, 0x203040, 0x506070, 0x8090a0, 0xb0c0d0};
  const uint32_t c[Spec::rounds] = {2, 1, 2, 3, 4, 5}, d[Spec::rounds] = {5, 6, 7, 8, 9, 10};
  const uint32_t e[Spec::rounds] = {5, 0xfedcba, 0x13579b, 0x2468ac, 0xabcdef, 0x0badf0};
  Arena<SmallBuckets, 0> input;
  input.records[0] = level0(a, 100);
  input.records[1] = level0(b, 200);
  input.records[2] = level0(c, 300);
  input.records[4] = level0(d, 50);
  input.records[5] = level0(e, 40);
  input.counts[0] = 3;
  input.counts[1] = 2;
  Batch<Collision, 2> output;
  if (input.collide(output) != 2) return 1;
  if (!parents_are(output.records[0], 0, 1)) return 2;
  if (!parents_are(output.records[1], 5, 4)) return 3;
  for (unsigned i = 0; i < Spec::rounds - 1; ++i) {
    if (eq::load_collision_field<Spec>(output.records[0], i) != (a[i + 1] ^ b[i + 1])) return 4;
    if (eq::load_collision_field<Spec>(output.records[1], i) != (d[i + 1] ^ e[i + 1])) return 5;
  }

  Batch<Collision, 1> one;
  if (input.collide(one) != 2 || std::memcmp(one.records, output.records, sizeof(one.records))) return 6;
  return 0;
}

int test_scatter_overflow_and_two_rounds() {
  using First = eq::PackedCollisionRecord<Spec>;
  using Second = eq::PackedCollisionRecord<Spec, Spec::rounds - 2>;

  const uint32_t scatter_fields[4][Spec::rounds] = {
      {1, 10, 20, 30, 40, 50}, {2, 11, 21, 31, 41, 51}, {3, 12, 22, 32, 42, 52}, {4, 13, 23, 33, 43, 53}};
  Batch<Level0, 4> scatterInput;
  for (unsigned i = 0; i < 4; ++i) scatterInput.records[i] = level0(scatter_fields[i], 100 + i);
  Arena<TinyScatter, 0> scattered;
  if (scattered.scatter(scatterInput, 4) != 3 || scattered.overflow != 1 || scattered.counts[0] != 3 ||
      scattered.counts[1] != 1)
    return 1;
  if (leafIndex(scattered.records[0]) != 100 || leafIndex(scattered.records[1]) != 101 ||
      leafIndex(scattered.records[2]) != 103)
    return 2;

  const uint32_t round_fields[4][Spec::rounds] = {
      {1, 4, 10, 20, 30, 40}, {1, 6, 15, 25, 35, 45}, {2, 7, 8, 30, 40, 50}, {2, 5, 13, 35, 45, 55}};
  Arena<SmallBuckets, 0> input;
  for (unsigned i = 0; i < 4; ++i) input.records[i] = level0(round_fields[i], 100 + i * 100);
  input.counts[0] = 4;
  Batch<First, 8> first_round;
  if (input.collide(first_round) != 2) return 3;
  if (!parents_are(first_round.records[0], 0, 1) || !parents_are(first_round.records[1], 2, 3)) return 4;
  if (first_round.minima[0] != 100 || first_round.minima[1] != 300) return 10;
  Arena<SmallBuckets, 1> first;
  if (first.scatter(first_round, 2) != 2 || first.overflow != 0 || first.counts[0] != 2) return 5;
  Batch<Second, 2> second_round;
  if (first.collide(second_round) != 1) return 6;
  if (second_round.minima[0] != 100 || !parents_are(second_round.records[0], 0, 1)) return 7;
  for (unsigned i = 0; i < Spec::rounds - 2; ++i) {
    const auto expected = fieldAt(first.records[0], i + 1) ^ fieldAt(first.records[1], i + 1);
    if (fieldAt(second_round.records[0], i) != expected) return 8;
  }
  first.records[1] = first.records[0];
  first.minima[1] = 200;
  if (first.collide(second_round) != 0) return 9;
  return 0;
}

using Root = eq::EquihashRootRecord<Spec>;
using RootArena = Arena<SyntheticTree, Spec::k>;

// Recover all leaves before encoding, rejecting nonzero roots and invalid provenance.
bool recoverSolution(const RootArena& tree, const Root& root, uint32_t* leaves, uint8_t* solution) {
  Leaves recovered;
  if (fieldAt(root, 0) || !tree.recover(root, recovered) || recovered.size() != Spec::proof_indices) return false;
  std::copy(recovered.begin(), recovered.end(), leaves);
  eq::encode_indices<Spec>(leaves, solution);
  return true;
}

// Verify the complete proof and the same root with a changed remainder or a duplicated parent subtree.
int checkRoot(const RootArena& tree, const Root& root) {
  if (fieldAt(root, 0) != 0) return 10;
  uint32_t leaves[Spec::proof_indices]{};
  uint8_t solution[Spec::solution_length]{}, expected[Spec::solution_length]{};
  if (!recoverSolution(tree, root, leaves, solution)) return 11;
  for (unsigned i = 0; i < Spec::proof_indices; ++i)
    if (leaves[i] != i) return 12;
  // Big-endian concatenation of the integers 0 through 31, each exactly 25 bits wide.
  from_hex("0000000000004000004000003000002000001400000c000007000004000002400001400000b000006000003400001c00000f"
           "000008000004400002400001300000a000005400002c00001700000c000006400003400001b00000e000007400003c00001f",
           expected);
  if (std::memcmp(solution, expected, sizeof(solution)) != 0) return 13;

  Root nonzero = root;
  const uint32_t one[] = {1};
  eq::store_collision(nonzero, one, eq::load_collision_left(root), eq::load_collision_right(root));
  if (!fieldAt(nonzero, 0) || recoverSolution(tree, nonzero, leaves, solution)) return 14;
  // Reversed, identical, unreserved and out-of-arena parent slots must all fail before a proof is encoded.
  for (const auto& [left, right] : {std::pair{1u, 0u}, {0u, 0u}, {0u, 2u}, {0u, RootArena::capacity}}) {
    Root malformed{};
    const uint32_t zero[] = {0};
    eq::store_collision(malformed, zero, left, right);
    if (recoverSolution(tree, malformed, leaves, solution)) return 16;
  }
  auto parents = *tree.parents;
  parents.records[1] = parents.records[0];
  RootArena overlap;
  overlap.parents = &parents;
  if (recoverSolution(overlap, root, leaves, solution)) return 15;
  return 0;
}

// Keep every parent arena alive through recovery. Odd failure codes identify joins and even codes scatters.
template <unsigned Round> int checkRound(const Arena<SyntheticTree, Round>& input) {
  using Output = Arena<SyntheticTree, Round + 1>;
  constexpr unsigned expected = Spec::proof_indices >> (Round + 1);
  Batch<typename Output::Record, Output::capacity> flat;
  if (input.collide(flat, true) != expected) return 2 * Round + 1;
  Output output;
  output.parents = &input;
  if constexpr (Round + 1 == Spec::k) return checkRoot(output, flat.records[0]);
  else {
    if (output.scatter(flat, expected) != expected || output.overflow) return 2 * Round + 2;
    return checkRound(output);
  }
}

int test_complete_synthetic_tree() {
  static_assert(sizeof(Root) == 12 && Spec::solution_length == 100);
  // For field j, one designated leaf in each 2^j subtree carries the unique key of its parent
  // pair.  The sibling subtree carries the same key, so each of the five joins has exactly one
  // match per intended binary-tree node and no accidental cross-pair match.
  Arena<SyntheticTree, 0> input;
  for (uint32_t leaf = 0; leaf < Spec::proof_indices; ++leaf) {
    uint32_t fields[Spec::rounds]{};
    for (unsigned field = 0; field < Spec::rounds - 1; ++field) {
      const unsigned width = 1u << field;
      const bool designated = (leaf & (width - 1u)) == 0;
      fields[field] = designated ? (32u * (field + 1u) + (leaf >> (field + 1u)) + 1u) : 0u;
    }
    fields[Spec::rounds - 1] = 0;
    input.records[leaf] = level0(fields, leaf);
  }
  input.counts[0] = Spec::proof_indices;
  return checkRound(input);
}

} // namespace

int main() {
  static_assert(Spec::row_count == (1u << 25) && Spec::hash_count == 11184811);
  static_assert(Spec::level0_words == 6 && Spec::collision_record_words == 6);
  static_assert(eq::PackedCollisionRecord<Spec, Spec::rounds - 2>::word_count == 5);
  if (const int result = test_bucket_stage()) return 5 + result;
  if (const int result = test_bucket_level0_packing<12>(0xfffu, 0xfffffu)) return 80 + result;
  if (const int result = test_bucket_level0_packing<11>(0x7ffu, 0x1fffffu)) return 88 + result;
  if (const int result = test_round3_record<12, 12, 8704>(0x345u)) return 100 + result;
  if (const int result = test_round3_record<11, 13, 5632>(0x1234u)) return 110 + result;
  if (const int result = test_scatter_overflow_and_two_rounds()) return 20 + result;
  if (const int result = test_complete_synthetic_tree()) return 40 + result;
  uint8_t header[Spec::header_length], solution[Spec::solution_length];
  from_hex("0400000008e9694cc2120ec1b5733cc12687b609058eec4f7046a521ad1d1e3049b400003e7420ed6f40659"
           "de0305ef9b7ec037f4380ed9848bc1c015691c90aa16ff39300000000000000000000000000000000000000"
           "00000000000000000000000000c9310d5874e0001f000000000000000000000000000000010b00000000000"
           "0000000000000666666",
           header);
  from_hex("01629b3779fd498defb2b0a551f7e111a8a003711acfe129622eb80bc98df66b9d8178b9670bacdc972b250"
           "fcb6715f437eb0addf858f9419c03f93a1be742e6377d4dcc4b9196afd811592ee4589cecfa321e7a9d5675"
           "338e7834923fe12b49f743a8d4",
           solution);
  return check_proof<Spec>(header, solution, 2);
}
