// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#pragma once

// Scalar ZHash oracle for the small synthetic trees. Keep the unbucketed record encoding independent of the
// production bucket layouts and check each retained parent pair on the way back to the leaves.
#include "../../sycl/equihash-core.h"
#include "test-check.h"

namespace mom_equihash::reference {
using Spec = ZHash144_5;
using Leaves = std::vector<std::uint32_t>;

// Six 24-bit fields plus the 25-bit leaf index occupy 169 bits, so level zero fits in six words.
struct alignas(8) Level0 {
  std::uint32_t words[Spec::level0_words]{};
};

// Pack one input row, including its original leaf index.
inline Level0 level0(const std::uint32_t (&fields)[Spec::rounds], std::uint32_t leaf) {
  Level0 record{};
  for (unsigned i = 0; i < Spec::rounds; ++i)
    packed_store(record.words, Spec::level0_words, i * Spec::collision_bits, Spec::collision_bits, fields[i]);
  packed_store(record.words, Spec::level0_words, Spec::rounds * Spec::collision_bits, Spec::index_bits, leaf);
  return record;
}

inline std::uint32_t leafIndex(const Level0& record) {
  return packed_load(record.words, Spec::level0_words, Spec::rounds * Spec::collision_bits, Spec::index_bits);
}

inline std::uint32_t fieldAt(const Level0& record, unsigned field) {
  test::require(field < Spec::rounds, "invalid level-zero field");
  return packed_load(record.words, Spec::level0_words, field * Spec::collision_bits, Spec::collision_bits);
}

template <unsigned Fields> std::uint32_t fieldAt(const PackedCollisionRecord<Spec, Fields>& record, unsigned field) {
  test::require(field < Fields, "invalid collision field");
  return load_collision_field(record, field);
}

// Keep each flat output and its minimum-leaf array the same length, including for truncated output.
template <typename Record, unsigned N> struct Batch {
  Record records[N]{};
  std::uint32_t minima[N]{};
};

// A level owns its records and minimum-leaf indices. In the checked tree each level borrows the preceding
// arena, so the record type and number of fields are known throughout the recursive walk.
template <typename Layout, unsigned Round> struct Arena {
  static constexpr unsigned capacity = Layout::bucket_count * Layout::bucket_slot_capacity;
  static_assert(Round <= Spec::k);
  static constexpr unsigned fields = Spec::rounds - Round;
  using Record = std::conditional_t<Round == 0, Level0, CollisionRoundRecord<Spec, Round>>;
  using Next = CollisionRoundRecord<Spec, Round + 1>;
  Record records[capacity]{};
  std::uint32_t minima[capacity]{}, counts[Layout::bucket_count]{}, overflow = 0;
  const Arena<Layout, Round ? Round - 1 : 0>* parents = nullptr;

  // Count even reservations past the end of a bucket, but write only the records that fit.
  template <unsigned N> unsigned scatter(const Batch<Record, N>& input, unsigned count) {
    test::require(count <= N, "scatter exceeds flat input");
    unsigned stored = 0;
    for (unsigned i = 0; i < count; ++i) {
      const unsigned bucket = Layout::bucket_for(fieldAt(input.records[i], 0));
      test::require(bucket < Layout::bucket_count, "invalid scatter bucket");
      const unsigned slot = counts[bucket]++;
      if (slot >= Layout::bucket_slot_capacity) {
        ++overflow;
        continue;
      }
      const unsigned at = bucket * Layout::bucket_slot_capacity + slot;
      records[at] = input.records[i];
      if constexpr (Round != 0) minima[at] = input.minima[i];
      ++stored;
    }
    return stored;
  }

  bool contains(unsigned at) const {
    return at < capacity && at % Layout::bucket_slot_capacity < counts[at / Layout::bucket_slot_capacity];
  }

  // A valid node has two disjoint subtrees in minimum-leaf order, matching keys and the exact XOR remainder.
  bool recover(const Record& record, Leaves& leaves) const {
    if constexpr (Round == 0) {
      leaves = {leafIndex(record)};
    } else {
      const auto a = load_collision_left(record), b = load_collision_right(record);
      if (!parents || a == b || !parents->contains(a) || !parents->contains(b)) return false;
      const auto& left = parents->records[a];
      const auto& right = parents->records[b];
      if (fieldAt(left, 0) != fieldAt(right, 0)) return false;
      for (unsigned i = 0; i < fields; ++i)
        if (fieldAt(record, i) != (fieldAt(left, i + 1) ^ fieldAt(right, i + 1))) return false;
      Leaves other;
      if (!parents->recover(left, leaves) || !parents->recover(right, other) || leaves.front() >= other.front() ||
          leaves.size() + other.size() > Spec::proof_indices)
        return false;
      for (auto leaf : other)
        if (std::find(leaves.begin(), leaves.end(), leaf) != leaves.end()) return false;
      leaves.insert(leaves.end(), other.begin(), other.end());
    }
    return true;
  }

  // The unchecked path knows only immediate parents and minima. The checked path verifies the entire subtree.
  bool canPair(unsigned a, unsigned b, bool checked) const {
    if constexpr (Round != 0) {
      const auto al = load_collision_left(records[a]), ar = load_collision_right(records[a]);
      const auto bl = load_collision_left(records[b]), br = load_collision_right(records[b]);
      if (al == bl || al == br || ar == bl || ar == br) return false;
    }
    if (!checked) return true;
    Leaves left, right;
    if (!recover(records[a], left) || !recover(records[b], right) || left.front() != minimum(a) ||
        right.front() != minimum(b))
      return false;
    for (auto leaf : left)
      if (std::find(right.begin(), right.end(), leaf) != right.end()) return false;
    return true;
  }

  std::uint32_t minimum(unsigned at) const {
    if constexpr (Round == 0) return leafIndex(records[at]);
    else return minima[at];
  }

  // Walking earlier slots backwards reproduces the bin list's newest-first order for these tiny buckets.
  // Return the full reservation count even when the output array truncates the result.
  template <unsigned N> unsigned collide(Batch<Next, N>& out, bool checked = false) const {
    static_assert(fields > 1);
    unsigned emitted = 0;
    for (unsigned bucket = 0; bucket < Layout::bucket_count; ++bucket) {
      const unsigned base = bucket * Layout::bucket_slot_capacity;
      const unsigned count = std::min(counts[bucket], Layout::bucket_slot_capacity);
      for (unsigned a = base; a < base + count; ++a) {
        const auto key = fieldAt(records[a], 0);
        for (unsigned end = a; end > base;) {
          const unsigned b = --end;
          if (fieldAt(records[b], 0) != key || minimum(a) == minimum(b) || !canPair(a, b, checked)) continue;
          if (emitted < N) {
            std::uint32_t remainder[fields - 1];
            for (unsigned i = 0; i < fields - 1; ++i)
              remainder[i] = fieldAt(records[a], i + 1) ^ fieldAt(records[b], i + 1);
            const bool ordered = minimum(a) < minimum(b);
            store_collision(out.records[emitted], remainder, ordered ? a : b, ordered ? b : a);
            out.minima[emitted] = std::min(minimum(a), minimum(b));
          }
          ++emitted;
        }
      }
    }
    return emitted;
  }
};
} // namespace mom_equihash::reference
