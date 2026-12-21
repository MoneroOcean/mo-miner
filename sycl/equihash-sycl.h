#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "equihash-core.h"
#include "equihash-pow.h"
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) && defined(__acpp_if_target_sscp)
#include "nvidia-matrix.h"
#endif

namespace mom_equihash {

// Bounded generation tests use the solver's named kernel without allocating its arenas.
template <typename Kernel, std::size_t HeaderBytes, std::size_t ResultBytes, typename Write>
inline int generation_test(sycl::queue& queue, const std::uint8_t* input, std::uint8_t* output, Write write) {
  std::array<std::uint8_t, HeaderBytes> header;
  std::array<std::uint8_t, ResultBytes> rows{};
  std::memcpy(header.data(), input, header.size());
  {
    sycl::buffer<std::uint8_t> bytes(rows.data(), sycl::range<1>(rows.size()));
    queue.submit([&](sycl::handler& handler) {
      sycl::accessor result(bytes, handler, sycl::write_only, sycl::no_init);
      handler.single_task<Kernel>([=] { write(header.data(), result); });
    });
  } // Buffer destruction copies the bytes back before the worker reads them.
  pow::emit_test_rows(output, rows.data(), rows.size());
  return 1;
}

using global_atomic_u32 = sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                           sycl::access::address_space::global_space>;
using local_atomic_u32 = sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                          sycl::access::address_space::local_space>;

template <std::size_t Count>
// Reject non-final zero remainders that otherwise amplify duplicate-provenance candidates.
inline bool has_nonzero_remainder(const std::uint32_t (&values)[Count]) {
  std::uint32_t combined = 0;
  for (const std::uint32_t value : values) combined |= value;
  return combined != 0;
}

// Physical position of a logical bucket slot. A layout with tile_slots != 0 interleaves the buckets in
// tiles of that many slots: tile t of every bucket, then tile t + 1. Buckets fill at similar rates, so a
// round's scattered appends stay in a narrow moving address window (fewer DRAM page openings, better
// merged L2 write-backs) while each bucket is still read as whole tiles. Slot references stored in
// records remain logical (bucket * capacity + slot); only arena addressing changes.
template <typename Layout> inline std::size_t slot_position(const std::uint32_t bucket, const std::uint32_t slot) {
  if constexpr (Layout::tile_slots != 0) {
    static_assert(Layout::bucket_slot_capacity % Layout::tile_slots == 0, "tiles must divide the bucket capacity");
    return (static_cast<std::size_t>(slot / Layout::tile_slots) * Layout::bucket_count + bucket) * Layout::tile_slots +
           slot % Layout::tile_slots;
  } else {
    return static_cast<std::size_t>(bucket) * Layout::bucket_slot_capacity + slot;
  }
}

// Physical position of a logical reference (bucket * capacity + slot) into a Layout arena.
template <typename Layout> inline std::size_t reference_position(const std::uint32_t reference) {
  return slot_position<Layout>(reference / Layout::bucket_slot_capacity, reference % Layout::bucket_slot_capacity);
}

struct alignas(16) SplitRecordHead {
  std::uint32_t words[4];
};

struct SplitRecordOutput {
  SplitRecordHead* heads;
  std::uint32_t* tails;
};

template <typename Record>
// Separate the hot four-word head from cold trailing words without changing record contents.
inline void store_bucket_record(SplitRecordOutput output, const std::size_t index, const Record& record) {
  static_assert(Record::word_count == 5);
  output.heads[index].words[0] = record.words[0];
  output.heads[index].words[1] = record.words[1];
  output.heads[index].words[2] = record.words[2];
  output.heads[index].words[3] = record.words[3];
  output.tails[index] = record.words[4];
}

// Round-three heads without their tails (DPC++ CUDA): the tail word (the high left-slot bits and the right slot) is
// written for no record here; submit_resolve_split_tails rebuilds it for the records a root candidate's recovery reads.
// Removing the second scattered store per record: RTX 5060 Ti round 2 4.93 -> 3.76 ms.
struct SplitRecordHeadOutput {
  SplitRecordHead* heads;
};

// A four-word record (ParentBinRecord) is a whole head: one vector store.
template <typename Record>
inline void store_bucket_record(SplitRecordHeadOutput output, const std::size_t index, const Record& record) {
  static_assert(Record::word_count == 5 || Record::word_count == 4);
  if constexpr (Record::word_count == 4) {
    *reinterpret_cast<sycl::uint4*>(output.heads + index) =
        sycl::uint4(record.words[0], record.words[1], record.words[2], record.words[3]);
    return;
  }
  output.heads[index].words[0] = record.words[0];
  output.heads[index].words[1] = record.words[1];
  output.heads[index].words[2] = record.words[2];
  output.heads[index].words[3] = record.words[3];
}

template <typename Record>
// Reassemble the exact packed record from disjoint head and tail streams; a four-word record has no tail.
inline Record load_split_record(const SplitRecordHead* const heads, const std::uint32_t* const tails,
                                const std::size_t index) {
  static_assert(Record::word_count == 5 || Record::word_count == 4);
  Record record{};
  record.words[0] = heads[index].words[0];
  record.words[1] = heads[index].words[1];
  record.words[2] = heads[index].words[2];
  record.words[3] = heads[index].words[3];
  if constexpr (Record::word_count == 5) record.words[4] = tails[index];
  return record;
}

template <typename Record>
// Use vector stores only when the record's compile-time size/alignment supports them.
inline void store_bucket_record(Record* records, const std::size_t index, const Record& record) {
  auto* const output = records + index;
  if constexpr (sizeof(Record) == 32 && Record::word_count <= 7) {
    auto* const dst = reinterpret_cast<sycl::uint4*>(output);
    dst[0] = sycl::uint4(record.words[0], record.words[1], record.words[2], record.words[3]);
    dst[1] = sycl::uint4(record.words[4], Record::word_count > 5 ? record.words[5] : 0,
                         Record::word_count > 6 ? record.words[6] : 0, 0);
  } else if constexpr (sizeof(Record) == 16 && Record::word_count <= 4) {
    *reinterpret_cast<sycl::uint4*>(output) =
        sycl::uint4(record.words[0], record.words[1], record.words[2], Record::word_count > 3 ? record.words[3] : 0);
  } else if constexpr (sizeof(Record) == 24 && alignof(Record) >= alignof(std::uint64_t)) {
#if defined(__NVPTX__) && defined(MOM_SYCL_HAS_CUDA)
    // DPC++ CUDA: two store transactions per 24-byte record instead of three. Records are 8-byte aligned at a
    // 24-byte stride, so the 16-byte vector goes to whichever half of this record is 16-byte aligned.
    // RTX 5060 Ti Equihash 192,7 round 1: 5.91 -> 5.45 ms.
    using Half = std::uint32_t __attribute__((ext_vector_type(2)));
    using Full = std::uint32_t __attribute__((ext_vector_type(4)));
    auto* const dst = reinterpret_cast<std::uint32_t*>(output);
    const auto* const src = reinterpret_cast<const std::uint32_t*>(&record);
    if ((reinterpret_cast<std::uintptr_t>(output) & 8u) == 0) {
      *reinterpret_cast<Full*>(dst) = Full{src[0], src[1], src[2], src[3]};
      *reinterpret_cast<Half*>(dst + 4) = Half{src[4], src[5]};
    } else {
      *reinterpret_cast<Half*>(dst) = Half{src[0], src[1]};
      *reinterpret_cast<Full*>(dst + 2) = Full{src[2], src[3], src[4], src[5]};
    }
#else
    auto* const dst = reinterpret_cast<std::uint64_t*>(output);
    const auto* const src = reinterpret_cast<const std::uint64_t*>(&record);
    for (unsigned i = 0; i < 3; ++i) { dst[i] = src[i]; }
#endif
  } else {
    *output = record;
  }
}

// Keep the reservation count even when the row is dropped so retry decisions see every overflow.
template <typename Layout, typename Output, typename Record>
inline void append_bucket_record(Output output, std::uint32_t* counts, std::uint32_t* overflow,
                                 const std::uint32_t field, const Record& record) {
  const auto bucket = Layout::bucket_for(field);
  const auto slot = global_atomic_u32(counts[bucket * bucket_count_stride]).fetch_add(1u);
  if (slot < Layout::bucket_slot_capacity) store_bucket_record(output, slot_position<Layout>(bucket, slot), record);
  else global_atomic_u32(*overflow).fetch_add(1u);
}

template <typename Spec, unsigned FieldCount>
inline std::uint32_t load_bucket_field(const PackedCollisionRecord<Spec, FieldCount>& record, const std::uint32_t,
                                       const unsigned field) {
  return load_collision_field<Spec, FieldCount>(record, field);
}

template <typename Spec, unsigned LocalBits>
inline std::uint32_t load_generated_field(const PackedBucketLevel0Record<Spec, LocalBits>& record,
                                          const std::uint32_t bucket, const unsigned field) {
  return load_bucket_level0_field(record, bucket, field);
}

template <typename Spec, unsigned FieldCount>
inline std::uint32_t load_bucket_parent(const PackedCollisionRecord<Spec, FieldCount>& record, const bool right) {
  return right ? load_collision_right<Spec, FieldCount>(record) : load_collision_left<Spec, FieldCount>(record);
}

template <typename Spec, unsigned FieldCount, unsigned LocalBits, unsigned ParentBucketBits, unsigned ParentSlots>
inline std::uint32_t
load_bucket_field(const PackedBucketCollisionRecord<Spec, FieldCount, LocalBits, ParentBucketBits, ParentSlots>& record,
                  const std::uint32_t bucket, const unsigned field) {
  return load_bucket_collision_field(record, bucket, field);
}

template <typename Spec, unsigned FieldCount, unsigned LocalBits, unsigned ParentBucketBits, unsigned ParentSlots>
inline std::uint32_t load_bucket_parent(
    const PackedBucketCollisionRecord<Spec, FieldCount, LocalBits, ParentBucketBits, ParentSlots>& record,
    const bool right) {
  return load_bucket_collision_parent(record, right);
}

template <typename Spec, unsigned... Shape>
inline std::uint32_t load_bucket_field(const LeftParentRecord<Spec, Shape...>& record, const std::uint32_t bucket,
                                       const unsigned field) {
  return load_bucket_collision_field(record, bucket, field);
}

template <typename Spec, unsigned... Shape>
inline void store_bucket_output(LeftParentRecord<Spec, Shape...>& record, const std::uint32_t* const fields,
                                const std::uint32_t bucket, const std::uint32_t left_slot,
                                const std::uint32_t right_slot, const std::uint32_t) {
  store_bucket_collision(record, fields, bucket, left_slot, right_slot);
}

// Left-parent records show a shared left parent only; a pair that shares another one goes on as a duplicate.
template <typename Spec, unsigned... Shape>
inline bool bucket_parents_overlap(const LeftParentRecord<Spec, Shape...>& a,
                                   const LeftParentRecord<Spec, Shape...>& b) {
  return load_left_parent_bucket(a) == load_left_parent_bucket(b) &&
         load_left_parent_slot(a) == load_left_parent_slot(b);
}

template <typename Spec, unsigned... Shape>
inline std::uint32_t load_bucket_field(const ParentBinRecord<Spec, Shape...>& record, const std::uint32_t bucket,
                                       const unsigned field) {
  return load_bucket_collision_field(record, bucket, field);
}

// Parent-bin records cannot prove a shared parent: two records of one parent bin may come from disjoint pairs. Such a
// pair goes on, and a proof that repeats a leaf fails the distinct-leaf verification.
template <typename Spec, unsigned... Shape>
inline bool bucket_parents_overlap(const ParentBinRecord<Spec, Shape...>&, const ParentBinRecord<Spec, Shape...>&) {
  return false;
}

template <typename Spec, unsigned FieldCount, unsigned LocalBits, unsigned ParentBucketBits, unsigned ParentSlots>
// Detect shared immediate parents from bucket-relative provenance before generating another collision.
inline bool bucket_parents_overlap(
    const PackedBucketCollisionRecord<Spec, FieldCount, LocalBits, ParentBucketBits, ParentSlots>& a,
    const PackedBucketCollisionRecord<Spec, FieldCount, LocalBits, ParentBucketBits, ParentSlots>& b) {
  using Record = PackedBucketCollisionRecord<Spec, FieldCount, LocalBits, ParentBucketBits, ParentSlots>;
  constexpr unsigned parent = Record::parent_bit;
  const std::uint32_t a_bucket = packed_load(a.words, Record::word_count, parent, ParentBucketBits);
  const std::uint32_t b_bucket = packed_load(b.words, Record::word_count, parent, ParentBucketBits);
  if (a_bucket != b_bucket) return false;
  const std::uint32_t a_left =
      packed_load(a.words, Record::word_count, parent + ParentBucketBits, Record::parent_slot_bits);
  const std::uint32_t a_right = packed_load(
      a.words, Record::word_count, parent + ParentBucketBits + Record::parent_slot_bits, Record::parent_slot_bits);
  const std::uint32_t b_left =
      packed_load(b.words, Record::word_count, parent + ParentBucketBits, Record::parent_slot_bits);
  const std::uint32_t b_right = packed_load(
      b.words, Record::word_count, parent + ParentBucketBits + Record::parent_slot_bits, Record::parent_slot_bits);
  return a_left == b_left || a_left == b_right || a_right == b_left || a_right == b_right;
}

// Store a collision with absolute parent slots (bucket * input_slots + local slot).
template <typename Spec, unsigned FieldCount>
inline void store_bucket_output(PackedCollisionRecord<Spec, FieldCount>& record, const std::uint32_t fields[FieldCount],
                                const std::uint32_t bucket, const std::uint32_t left_slot,
                                const std::uint32_t right_slot, const std::uint32_t input_slots) {
  const std::uint32_t base = bucket * input_slots;
  store_collision(record, fields, base + left_slot, base + right_slot);
}

// Store a collision with bucket-relative parent references; input_slots is implied by the record.
template <typename Spec, unsigned FieldCount, unsigned LocalBits, unsigned ParentBucketBits, unsigned ParentSlots>
inline void
store_bucket_output(PackedBucketCollisionRecord<Spec, FieldCount, LocalBits, ParentBucketBits, ParentSlots>& record,
                    const std::uint32_t fields[FieldCount], const std::uint32_t bucket, const std::uint32_t left_slot,
                    const std::uint32_t right_slot, const std::uint32_t) {
  store_bucket_collision(record, fields, bucket, left_slot, right_slot);
}

template <typename Spec, typename InputRecord, typename OutputRecord>
// Build an initial collision with slot-ordered parents; full canonical leaf order is checked after recovery.
inline bool make_generated_collision_unordered(const InputRecord& a, const InputRecord& b, const std::uint32_t bucket,
                                               const std::uint32_t a_slot, const std::uint32_t b_slot,
                                               const std::uint32_t input_slots, OutputRecord& out,
                                               std::uint32_t& next_field) {
  std::uint32_t values[Spec::rounds - 1];
  for (unsigned i = 0; i < Spec::rounds - 1; ++i)
    values[i] = load_generated_field(a, bucket, i + 1) ^ load_generated_field(b, bucket, i + 1);
  // Optimized Equihash solvers prune a non-final zero remainder: it overwhelmingly comes from
  // duplicate provenance and otherwise multiplies into millions of unusable late-round trees.
  // Every emitted root is still reconstructed and independently verified before it is returned.
  if constexpr (!InputRecord::compact_selection_head) {
    if (!has_nonzero_remainder(values)) return false;
  }
  next_field = values[0];
  if constexpr (keeps_parent_bin<OutputRecord>) {
    store_parent_bin_record(out, values, bucket, load_generated_field(a, bucket, 0));
  } else if (a_slot < b_slot) {
    store_bucket_output(out, values, bucket, a_slot, b_slot, input_slots);
  } else {
    store_bucket_output(out, values, bucket, b_slot, a_slot, input_slots);
  }
  return true;
}

template <typename Spec, unsigned LocalBits, typename OutputRecord>
// Generate the first collision from hot heads, deferring omitted tail-bit validation to proof rehash.
inline bool make_split_generated_collision_unordered(const SplitRecordHead& a, const SplitRecordHead& b,
                                                     const std::uint32_t bucket, const std::uint32_t a_slot,
                                                     const std::uint32_t b_slot, const std::uint32_t input_slots,
                                                     OutputRecord& out, std::uint32_t& next_field) {
  using InputRecord = PackedBucketLevel0Record<Spec, LocalBits>;
  std::uint32_t values[Spec::rounds - 1];
#ifdef MOM_SYCL_HAS_HIP
  if constexpr (Spec::n == 144 && Spec::k == 5) {
    const std::uint32_t x0 = a.words[0] ^ b.words[0];
    const std::uint32_t x1 = a.words[1] ^ b.words[1];
    const std::uint32_t x2 = a.words[2] ^ b.words[2];
    const std::uint32_t x3 = a.words[3] ^ b.words[3];
    values[0] = (x0 >> 12) | ((x1 & 0xfu) << 20);
    values[1] = (x1 >> 4) & 0xffffffu;
    values[2] = (x1 >> 28) | ((x2 & 0xfffffu) << 4);
    values[3] = (x2 >> 20) | ((x3 & 0xfffu) << 12);
    values[4] = (x3 >> 12) & 0xfffffu;
  } else
#endif
  {
    if constexpr (InputRecord::compact_selection_head) {
      constexpr unsigned final_field_bit = LocalBits + (Spec::rounds - 2) * Spec::collision_bits;
      for (unsigned i = 0; i < Spec::rounds - 1; ++i) {
        const unsigned bit = LocalBits + i * Spec::collision_bits;
        const unsigned width = i == Spec::rounds - 2 ? 128 - final_field_bit : Spec::collision_bits;
        values[i] = packed_load(a.words, 4, bit, width) ^ packed_load(b.words, 4, bit, width);
      }
    } else {
      for (unsigned i = 0; i < Spec::rounds - 1; ++i)
        values[i] = packed_load(a.words, 4, i * Spec::collision_bits, Spec::collision_bits) ^
                    packed_load(b.words, 4, i * Spec::collision_bits, Spec::collision_bits);
      if (!has_nonzero_remainder(values)) return false;
    }
  }
  next_field = values[0];
  if constexpr (keeps_parent_bin<OutputRecord>) {
    static_assert(InputRecord::compact_selection_head, "the bin is read from the head's local key");
    store_parent_bin_record(out, values, bucket, a.words[0]);
  } else if (a_slot < b_slot) {
    store_bucket_output(out, values, bucket, a_slot, b_slot, input_slots);
  } else {
    store_bucket_output(out, values, bucket, b_slot, a_slot, input_slots);
  }
  return true;
}

template <typename Spec, unsigned FieldCount, unsigned LocalBits, typename InputRecord, bool CheckTies = true,
          typename OutputRecord>
// Join split records, consulting cold tails for parent overlap while XOR fields stay in hot heads. !CheckTies (no
// tails, SplitRecordHeadOutput) accepts a parent-bucket tie unchecked: a pair that shares a parent repeats a leaf, and
// verify_solution rejects repeated indices before any submit.
inline bool
make_split_bucket_collision_unordered(const SplitRecordHead& a, const SplitRecordHead& b, const std::uint32_t bucket,
                                      const std::uint32_t* tails, const std::size_t a_index, const std::size_t b_index,
                                      const std::uint32_t a_slot, const std::uint32_t b_slot,
                                      const std::uint32_t input_slots, OutputRecord& out, std::uint32_t& next_field) {
  static_assert(InputRecord::word_count == 5);
  static_assert(LocalBits + (FieldCount - 1) * Spec::collision_bits + InputRecord::parent_bucket_bits <= 128);
  constexpr unsigned parent_bit = LocalBits + (FieldCount - 1) * Spec::collision_bits;
  const std::uint32_t a_bucket = packed_load(a.words, 4, parent_bit, InputRecord::parent_bucket_bits);
  const std::uint32_t b_bucket = packed_load(b.words, 4, parent_bit, InputRecord::parent_bucket_bits);
  if (CheckTies && a_bucket == b_bucket) {
    InputRecord a_record{}, b_record{};
    for (unsigned i = 0; i < 4; ++i) {
      a_record.words[i] = a.words[i];
      b_record.words[i] = b.words[i];
    }
    a_record.words[4] = tails[a_index];
    b_record.words[4] = tails[b_index];
    const std::uint32_t a_left = load_bucket_parent(a_record, false), a_right = load_bucket_parent(a_record, true);
    const std::uint32_t b_left = load_bucket_parent(b_record, false), b_right = load_bucket_parent(b_record, true);
    if (a_left == b_left || a_left == b_right || a_right == b_left || a_right == b_right) return false;
  }
  std::uint32_t values[FieldCount - 1];
  if constexpr (Spec::collision_bits == 24 && FieldCount == 5 && LocalBits == 12 &&
                InputRecord::parent_bucket_bits == 12) {
    values[0] = ((a.words[0] >> 12) | ((a.words[1] & 0xfu) << 20)) ^ ((b.words[0] >> 12) | ((b.words[1] & 0xfu) << 20));
    values[1] = ((a.words[1] >> 4) & 0xffffffu) ^ ((b.words[1] >> 4) & 0xffffffu);
    values[2] =
        ((a.words[1] >> 28) | ((a.words[2] & 0xfffffu) << 4)) ^ ((b.words[1] >> 28) | ((b.words[2] & 0xfffffu) << 4));
    values[3] =
        ((a.words[2] >> 20) | ((a.words[3] & 0xfffu) << 12)) ^ ((b.words[2] >> 20) | ((b.words[3] & 0xfffu) << 12));
  } else {
    for (unsigned i = 0; i < FieldCount - 1; ++i)
      values[i] = packed_load(a.words, 4, LocalBits + i * Spec::collision_bits, Spec::collision_bits) ^
                  packed_load(b.words, 4, LocalBits + i * Spec::collision_bits, Spec::collision_bits);
  }
  if (!has_nonzero_remainder(values)) return false;
  next_field = values[0];
  if (a_slot < b_slot) {
    store_bucket_output(out, values, bucket, a_slot, b_slot, input_slots);
  } else {
    store_bucket_output(out, values, bucket, b_slot, a_slot, input_slots);
  }
  return true;
}

template <typename Spec, typename InputRecord, typename OutputRecord>
// Build a later collision after immediate-parent overlap rejection; rehash validates compact trailing fields.
inline bool make_bucket_collision_unordered(const InputRecord& a, const InputRecord& b, const std::uint32_t bucket,
                                            const std::uint32_t a_slot, const std::uint32_t b_slot,
                                            const std::uint32_t input_slots, OutputRecord& out,
                                            std::uint32_t& next_field) {
  constexpr unsigned fields = InputRecord::field_count;
  static_assert(OutputRecord::field_count + 1 == fields);
  if (bucket_parents_overlap(a, b)) return false;
  if constexpr (requires {
                  InputRecord::parent_slot_bits;
                  OutputRecord::parent_slot_bits;
                }) {
    if constexpr (Spec::n == 192 && fields == 7 && InputRecord::local_bits == 12 &&
                  InputRecord::parent_bucket_bits == 12 && InputRecord::parent_slot_bits == 14 &&
                  OutputRecord::local_bits == 12 && OutputRecord::parent_bucket_bits == 12 &&
                  OutputRecord::parent_slot_bits == 14) {
      std::uint32_t x[5];
      for (unsigned i = 0; i < 5; ++i) { x[i] = a.words[i] ^ b.words[i]; }
      const std::uint32_t v1 = (x[1] >> 4) & 0xffffffu;
      const std::uint32_t v2 = (x[1] >> 28) | ((x[2] & 0xfffffu) << 4);
      const std::uint32_t v3 = (x[2] >> 20) | ((x[3] & 0xfffu) << 12);
      const std::uint32_t v4 = (x[3] >> 12) | ((x[4] & 0xfu) << 20);
      const std::uint32_t v5 = (x[4] >> 4) & 0xffffffu;
      next_field = (x[0] >> 12) | ((x[1] & 0xfu) << 20);
      if ((next_field | v1 | v2 | v3 | v4 | v5) == 0) return false;
      out.words[0] = (next_field & 0xfffu) | (v1 << 12);
      out.words[1] = (v1 >> 20) | (v2 << 4) | (v3 << 28);
      out.words[2] = (v3 >> 4) | (v4 << 20);
      out.words[3] = (v4 >> 12) | (v5 << 12);
      const std::uint32_t left = a_slot < b_slot ? a_slot : b_slot;
      const std::uint32_t right = a_slot < b_slot ? b_slot : a_slot;
      out.words[4] = (v5 >> 20) | (bucket << 4) | (left << 16) | (right << 30);
      out.words[5] = right >> 2;
      return true;
    }
  }
  std::uint32_t values[fields - 1];
  for (unsigned i = 0; i < fields - 1; ++i)
    values[i] = load_bucket_field(a, bucket, i + 1) ^ load_bucket_field(b, bucket, i + 1);
  if constexpr (!InputRecord::compact_trailing_field) {
    if (!has_nonzero_remainder(values)) return false;
  }
  next_field = values[0];
  if constexpr (keeps_parent_bin<OutputRecord>)
    store_parent_bin_record(out, values, bucket, load_bucket_field(a, bucket, 0));
  else if (a_slot < b_slot) store_bucket_output(out, values, bucket, a_slot, b_slot, input_slots);
  else store_bucket_output(out, values, bucket, b_slot, a_slot, input_slots);
  return true;
}

template <typename Spec, typename InputRecord>
// Accept only zero-remainder final pairs with distinct immediate parents and retain their root references.
inline bool make_bucket_root_unordered(const InputRecord& a, const InputRecord& b, const std::uint32_t bucket,
                                       const std::uint32_t a_slot, const std::uint32_t b_slot,
                                       const std::uint32_t input_slots, EquihashRootRecord<Spec>& root) {
  const std::uint32_t field = load_bucket_field(a, bucket, 1) ^ load_bucket_field(b, bucket, 1);
  if (field != 0) return false;
  if constexpr (requires { InputRecord::left_parent_only; }) {
    // Only the left parents are stored: recovery applies root_parents_distinct once the right ones are resolved
    // (Equihash 192,7), or the proof's distinct-leaf check rejects a shared right parent (ZHash).
    if (bucket_parents_overlap(a, b)) return false;
  } else {
    const std::uint32_t a_left = load_bucket_parent(a, false), a_right = load_bucket_parent(a, true);
    const std::uint32_t b_left = load_bucket_parent(b, false), b_right = load_bucket_parent(b, true);
    if (!root_parents_distinct(a_left, a_right, b_left, b_right)) return false;
  }
  const std::uint32_t base = bucket * input_slots;
  if (a_slot < b_slot) {
    store_collision<Spec, 1>(root, &field, base + a_slot, base + b_slot);
  } else {
    store_collision<Spec, 1>(root, &field, base + b_slot, base + a_slot);
  }
  return true;
}

// Level zero is written directly into the selected bucket arena. Counts are reservation counts, not just stored counts:
// a slot at or beyond the bounded capacity is never written, and the separate overflow counter records every dropped
// row for a safe retry/scheduler decision. Session arenas are separate allocations and its counter pointers are
// disjoint slices, which permits the kernel argument restrict promise below.
template <typename Spec, typename Layout> class GenerateBucketedKernel;
template <typename Spec, typename Layout>
inline sycl::event submit_generation_bucketed(sycl::queue& queue, const std::uint64_t* device_midstate,
                                              const std::uint64_t tail_first, const std::uint32_t tail_second,
                                              SplitRecordHead* device_bucket_heads, std::uint32_t* device_bucket_tails,
                                              std::uint32_t* device_bucket_counts,
                                              std::uint32_t* device_overflow_count) {
#if defined(MOM_SYCL_HAS_HIP)
  // WG64 cuts RX 9060 XT generation from 8.57 to 8.08 ms and the full solve by 1.6%; other
  // compiler targets retain the existing WG128 layout.
  constexpr std::size_t work_group = 64;
  // Persistent scheduling cuts RX 9060 XT generation from 8.07 to 7.72 ms while each work-item
  // advances through several hashes; one million workers also outperformed the 524288-worker case.
  constexpr std::size_t global = 1u << 20;
#else
  constexpr std::size_t work_group = 128;
  constexpr std::size_t global =
      (static_cast<std::size_t>(Spec::hash_count) + work_group - 1) / work_group * work_group;
#endif
  static_assert(global % work_group == 0);
  // AdaptiveCpp's HIP JIT generates much slower code for this persistent loop when its step is a compile-time
  // constant (forbidding unrolling does not help). As a kernel argument (a non-const local is captured as one)
  // RX 9060 XT ZHash generation takes 5.3 instead of 6.05 ms. Other targets keep the constant.
#if defined(MOM_SYCL_HAS_HIP)
  std::uint32_t stride = static_cast<std::uint32_t>(global);
#else
  constexpr std::uint32_t stride = static_cast<std::uint32_t>(global);
#endif
  return queue.parallel_for<GenerateBucketedKernel<Spec, Layout>>(
      sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(work_group)),
      [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
    for (std::uint32_t hash = static_cast<std::uint32_t>(item.get_global_id(0)); hash < Spec::hash_count;
         hash += stride) {
      std::uint64_t digest[8];
      hash_words_from_tail<Spec>(device_midstate, tail_first, tail_second, hash, digest);
      for (unsigned segment = 0; segment < Spec::indices_per_hash; ++segment) {
        const unsigned row_index = hash * Spec::indices_per_hash + segment;
        if (row_index >= Spec::row_count) continue;
        std::uint32_t fields[Spec::rounds];
        const unsigned offset = segment * Spec::segment_bytes;
        for (unsigned field = 0; field < Spec::rounds; ++field) {
          const unsigned o = offset + field * Spec::collision_bytes;
          fields[field] = digest24(digest, o);
        }
        PackedBucketLevel0Record<Spec, Layout::local_bits> record{};
        store_bucket_level0(record, fields, row_index);
        append_bucket_record<Layout>(SplitRecordOutput{device_bucket_heads, device_bucket_tails}, device_bucket_counts,
                                     device_overflow_count, fields[0], record);
      }
    }
  });
}

template <typename Spec, typename Layout> class GenerateBucketedFullKernel;
template <typename Spec, typename Layout>
// Generate full level-zero records directly into bounded buckets with explicit overflow accounting.
inline sycl::event submit_generation_bucketed_full(sycl::queue& queue, const std::uint64_t* device_midstate,
                                                   const std::uint64_t* device_tail,
                                                   PackedBucketLevel0Record<Spec, Layout::local_bits>* device_bucket,
                                                   std::uint32_t* device_bucket_counts,
                                                   std::uint32_t* device_overflow_count) {
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  // One hash per work-item: the eight-hash loop compiled to 66 registers (one 512-lane group per
  // SM) and twice the 64-bit adds; RTX 5060 Ti Equihash 192,7 generation 6.7 -> 5.0 ms.
  constexpr std::size_t work_group = 256;
  constexpr std::size_t global =
      (static_cast<std::size_t>(Spec::hash_count) + work_group - 1) / work_group * work_group;
#else
  constexpr std::size_t work_group = 512;
  constexpr std::size_t global = 2097152;
#endif
  static_assert(global % work_group == 0);
  // The HIP step is a kernel argument as in submit_generation_bucketed: RX 9060 XT generation 10.2 -> 7.9 ms.
#if defined(MOM_SYCL_HAS_HIP)
  std::uint32_t stride = static_cast<std::uint32_t>(global);
#else
  constexpr std::uint32_t stride = static_cast<std::uint32_t>(global);
#endif
  return queue.parallel_for<GenerateBucketedFullKernel<Spec, Layout>>(
      sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(work_group)),
      [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
    for (std::uint32_t hash = static_cast<std::uint32_t>(item.get_global_id(0)); hash < Spec::hash_count;
         hash += stride) {
      std::uint64_t digest[8];
      hash_words_from_tail<Spec>(device_midstate, device_tail[0], static_cast<std::uint32_t>(device_tail[1]), hash,
                                 digest);
      for (unsigned segment = 0; segment < Spec::indices_per_hash; ++segment) {
        const unsigned row_index = hash * Spec::indices_per_hash + segment;
        if (row_index >= Spec::row_count) continue;
        std::uint32_t fields[Spec::rounds];
        const unsigned offset = segment * Spec::segment_bytes;
        for (unsigned field = 0; field < Spec::rounds; ++field)
          fields[field] = digest24(digest, offset + field * Spec::collision_bytes);
        PackedBucketLevel0Record<Spec, Layout::local_bits> record{};
        store_bucket_level0(record, fields, row_index);
        append_bucket_record<Layout>(device_bucket, device_bucket_counts, device_overflow_count, fields[0], record);
      }
    }
  });
}

// A partitioned round's 16-byte partner record through one read-only, non-coherent load (the NonCoherent kernels below,
// AdaptiveCpp CUDA only): SM 6.1 caches ordinary global loads in L2 only, so the pair loops' random partner loads never
// hit L1 otherwise. The round's input arena is not written during the kernel. Other targets and sizes load plainly.
// Shape 1 is that record. Equihash 192,7's CUDA bin ranges (sycl/equihash192-7/session.h) add their other inputs, which
// ZHash's measured plan does not get: 2, three words in a 16-byte-aligned slot (the vector also reads the slot's
// padding); 3, seven words in a 32-byte-aligned slot (two vectors); 4, six words at an 8-byte-aligned 24-byte stride
// (three word pairs: a 16-byte vector would need the slot's 16-byte-aligned half). 0 loads plainly.
template <typename Spec, typename Record>
inline constexpr unsigned non_coherent_load_shape =
    sizeof(Record) == 16 && sizeof(Record::words) == 16                             ? 1u
    : Spec::n != 192                                                                ? 0u
    : sizeof(Record) == 16 && alignof(Record) == 16 && sizeof(Record::words) == 12 ? 2u
    : sizeof(Record) == 32 && alignof(Record) == 32 && sizeof(Record::words) == 28 ? 3u
    : sizeof(Record) == 24 && alignof(Record) == 8 && sizeof(Record::words) == 24  ? 4u
                                                                                    : 0u;

template <typename Spec, typename Record> inline Record load_input_record(const Record* const record) {
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) && defined(__acpp_if_target_sscp)
  constexpr unsigned shape = non_coherent_load_shape<Spec, Record>;
  if constexpr (shape == 1) {
    __acpp_if_target_sscp(if (mom::nvidia::ptx_target_sm(60) != 0) {
      Record value;
      asm("ld.global.nc.v4.u32 %{%0, %1, %2, %3%}, [%4];"
          : "=r"(value.words[0]), "=r"(value.words[1]), "=r"(value.words[2]), "=r"(value.words[3])
          : "l"(record));
      return value;
    })
  } else if constexpr (shape == 2) {
    __acpp_if_target_sscp(if (mom::nvidia::ptx_target_sm(60) != 0) {
      Record value;
      [[maybe_unused]] std::uint32_t padding;
      asm("ld.global.nc.v4.u32 %{%0, %1, %2, %3%}, [%4];"
          : "=r"(value.words[0]), "=r"(value.words[1]), "=r"(value.words[2]), "=r"(padding)
          : "l"(record));
      return value;
    })
  } else if constexpr (shape == 3) {
    __acpp_if_target_sscp(if (mom::nvidia::ptx_target_sm(60) != 0) {
      Record value;
      [[maybe_unused]] std::uint32_t padding;
      asm("ld.global.nc.v4.u32 %{%0, %1, %2, %3%}, [%8];\n"
          "ld.global.nc.v4.u32 %{%4, %5, %6, %7%}, [%8+16];"
          : "=r"(value.words[0]), "=r"(value.words[1]), "=r"(value.words[2]), "=r"(value.words[3]),
            "=r"(value.words[4]), "=r"(value.words[5]), "=r"(value.words[6]), "=r"(padding)
          : "l"(record));
      return value;
    })
  } else if constexpr (shape == 4) {
    __acpp_if_target_sscp(if (mom::nvidia::ptx_target_sm(60) != 0) {
      Record value;
      asm("ld.global.nc.v2.u32 %{%0, %1%}, [%6];\n"
          "ld.global.nc.v2.u32 %{%2, %3%}, [%6+8];\n"
          "ld.global.nc.v2.u32 %{%4, %5%}, [%6+16];"
          : "=r"(value.words[0]), "=r"(value.words[1]), "=r"(value.words[2]), "=r"(value.words[3]),
            "=r"(value.words[4]), "=r"(value.words[5])
          : "l"(record));
      return value;
    })
  }
#endif
  return *record;
}

template <typename InputLayout, unsigned Partitions>
inline constexpr unsigned partitioned_collision_selected_capacity =
    (InputLayout::bucket_slot_capacity + Partitions - 1) / Partitions + 512;

template <typename InputLayout, unsigned Cap> struct CappedSelection : InputLayout {};
template <typename InputLayout, unsigned Cap, unsigned Partitions>
inline constexpr unsigned partitioned_collision_selected_capacity<CappedSelection<InputLayout, Cap>, Partitions> =
    std::min(Cap, partitioned_collision_selected_capacity<InputLayout, Partitions>);

template <typename InputLayout, unsigned Partitions> struct PartitionedCollisionScratch {
  // Ranges of ceil(bins / Partitions) bins; when Partitions does not divide the bins, the last range is shorter.
  static constexpr unsigned partition_bins = (InputLayout::local_bins + Partitions - 1) / Partitions;
  static constexpr unsigned selected_capacity = partitioned_collision_selected_capacity<InputLayout, Partitions>;

  sycl::local_accessor<std::uint32_t, 1> head;
  sycl::local_accessor<std::uint16_t, 1> selected;
  sycl::local_accessor<std::uint16_t, 1> next;
  sycl::local_accessor<std::uint32_t, 0> count;

  explicit PartitionedCollisionScratch(sycl::handler& handler)
      : head(sycl::range<1>(partition_bins), handler), selected(sycl::range<1>(selected_capacity), handler),
        next(sycl::range<1>(selected_capacity), handler), count(handler) {}

  // Whether `bin` lies in `partition`'s range, and its offset there. Uneven ranges test the offset (an unsigned
  // compare also rejects bins below the range); even ones keep the division, which divides by a power of two.
  static bool in_partition(const unsigned bin, const unsigned partition) {
    if constexpr (InputLayout::local_bins % Partitions == 0) return bin / partition_bins == partition;
    else return bin - partition * partition_bins < partition_bins;
  }
  static unsigned partition_offset(const unsigned bin, const unsigned partition) {
    if constexpr (InputLayout::local_bins % Partitions == 0) return bin % partition_bins;
    else return bin - partition * partition_bins;
  }

  void clear(sycl::nd_item<1> item) const {
    const unsigned lane = static_cast<unsigned>(item.get_local_id(0));
    const unsigned width = static_cast<unsigned>(item.get_local_range(0));
    for (unsigned i = lane; i < partition_bins; i += width) head[i] = 0;
    if (lane == 0) count = 0;
    sycl::group_barrier(item.get_group());
  }

  // Return capacity when the bin is elsewhere or its selected slot cannot be stored.
  unsigned select(unsigned index, unsigned bin, unsigned partition) const {
    if (!in_partition(bin, partition)) return selected_capacity;
    const unsigned slot = local_atomic_u32(count).fetch_add(1u);
    if (slot >= selected_capacity) return selected_capacity;
    selected[slot] = static_cast<std::uint16_t>(index);
    next[slot] = static_cast<std::uint16_t>(partition_offset(bin, partition));
    return slot;
  }

  // select() with one local reservation per sub-group instead of one same-address atomic per selected record. Every
  // lane of the work-group makes the same number of calls (a loop with a uniform trip count): `live` is false for
  // lanes past the end of the bucket.
  unsigned select_warp(sycl::nd_item<1> item, const bool live, unsigned index, unsigned bin, unsigned partition) const {
    const sycl::sub_group sg = item.get_sub_group();
    const std::uint32_t in = live && in_partition(bin, partition) ? 1u : 0u;
    std::uint32_t rank = 0, total = 0;
    bool ranked = false;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) && defined(__acpp_if_target_sscp)
    // NVIDIA: one ballot and two population counts instead of a five-step shuffle scan and a broadcast (V100 ZHash
    // cached rounds +4.1% and +4.3%). Every lane of the full 32-lane warp calls this (see above), so the mask is exact.
    __acpp_if_target_sscp(if (mom::nvidia::ptx_target_sm(60) != 0) {
      std::uint32_t members;
      asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %1, 0;\n vote.sync.ballot.b32 %0, p, 0xffffffff;\n }"
                   : "=r"(members)
                   : "r"(in));
      total = sycl::popcount(members);
      rank = sycl::popcount(members & ((1u << (sg.get_local_linear_id() & 31u)) - 1u));
      ranked = true;
    })
#endif
    if (!ranked) {
      rank = sycl::exclusive_scan_over_group(sg, in, sycl::plus<std::uint32_t>());
      const unsigned last = static_cast<unsigned>(sg.get_local_linear_range()) - 1u;
      total = sycl::select_from_group(sg, rank + in, last);
    }
    std::uint32_t base = 0;
    if (sg.get_local_linear_id() == 0 && total != 0) base = local_atomic_u32(count).fetch_add(total);
    base = sycl::select_from_group(sg, base, 0u);
    const unsigned slot = base + rank;
    if (!in || slot >= selected_capacity) return selected_capacity;
    selected[slot] = static_cast<std::uint16_t>(index);
    next[slot] = static_cast<std::uint16_t>(partition_offset(bin, partition));
    return slot;
  }

  // Once selection is complete, reuse each selected record's bin number as its link in that bin.
  // All lanes share the same count. On overflow none may consume the partial partition.
  unsigned link(sycl::nd_item<1> item, std::uint32_t* overflow_count) const {
    sycl::group_barrier(item.get_group());
    const unsigned selected_count = count;
    if (selected_count > selected_capacity) {
      if (item.get_local_id(0) == 0) global_atomic_u32(overflow_count[0]).fetch_add(1u);
      return 0;
    }
    for (unsigned i = item.get_local_id(0); i < selected_count; i += item.get_local_range(0)) {
      const unsigned bin = next[i];
      next[i] = static_cast<std::uint16_t>(local_atomic_u32(head[bin]).exchange(i + 1u));
    }
    sycl::group_barrier(item.get_group());
    return selected_count;
  }
};

template <bool Enabled> inline auto collision_cache(sycl::handler& handler, std::size_t words) {
  if constexpr (Enabled) return sycl::local_accessor<std::uint32_t, 1>(sycl::range<1>(words), handler);
  else return nullptr;
}

template <typename Spec, typename InputLayout, typename OutputLayout, typename OutputRecord, unsigned Partitions = 4>
class BucketCollisionDirectFullKernel;
// The same round with NonCoherent partner loads (the default round keeps its name).
template <typename Spec, typename InputLayout, typename OutputLayout, typename OutputRecord, unsigned Partitions>
class BucketCollisionNonCoherentFullKernel;
// The same round with LDS-cached hash words (omitting the unused leaf index word).
template <typename Spec, typename InputLayout, typename OutputLayout, typename OutputRecord, unsigned Partitions>
class BucketCollisionCachedFullKernel;
template <typename Spec, typename InputLayout, typename OutputLayout, typename OutputRecord, unsigned Partitions = 4,
          bool NonCoherent = false, bool CacheInput = false>
// Partition full-record first-round collisions into disjoint local-bin ranges, preserving bounded output.
// NonCoherent loads partner records through load_input_record; CacheInput caches only the collision hash words in LDS.
inline sycl::event
submit_bucket_round_bucketed_full(sycl::queue& queue,
                                  const PackedBucketLevel0Record<Spec, InputLayout::local_bits>* device_input,
                                  const std::uint32_t* device_input_counts, OutputRecord* device_output,
                                  std::uint32_t* device_output_counts, std::uint32_t* device_overflow_count) {
  using InputRecord = PackedBucketLevel0Record<Spec, InputLayout::local_bits>;
  static_assert(InputLayout::local_bins % Partitions == 0);
  constexpr unsigned WorkGroup = InputLayout::collision_work_group;
  using Scratch = PartitionedCollisionScratch<InputLayout, Partitions>;
  constexpr unsigned cached_words =
      InputRecord::compact_selection_head
          ? 4u
          : ((Spec::rounds - 1u) * Spec::collision_bits + InputLayout::local_bits + 31u) / 32u;
  static_assert(cached_words <= InputRecord::word_count);
  using Round = std::conditional_t<
      CacheInput, BucketCollisionCachedFullKernel<Spec, InputLayout, OutputLayout, OutputRecord, Partitions>,
      std::conditional_t<
          NonCoherent, BucketCollisionNonCoherentFullKernel<Spec, InputLayout, OutputLayout, OutputRecord, Partitions>,
          BucketCollisionDirectFullKernel<Spec, InputLayout, OutputLayout, OutputRecord, Partitions>>>;
  const size_t global = static_cast<size_t>(InputLayout::bucket_count) * Partitions * WorkGroup;
  return queue.submit([&](sycl::handler& h) {
    Scratch scratch(h);
    const auto cached_input = collision_cache<CacheInput>(h, Scratch::selected_capacity * cached_words);
    h.parallel_for<Round>(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(WorkGroup)),
        [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned group = static_cast<unsigned>(item.get_group(0));
      const unsigned bucket = group / Partitions;
      const unsigned partition = group % Partitions;
      const unsigned lane = static_cast<unsigned>(item.get_local_id(0));
      const unsigned width = static_cast<unsigned>(item.get_local_range(0));
      const auto count = std::min(device_input_counts[bucket * bucket_count_stride], InputLayout::bucket_slot_capacity);
      const auto at = [=](const std::uint32_t slot) { return slot_position<InputLayout>(bucket, slot); };
      scratch.clear(item);
      for (unsigned i = lane; i < count; i += width) {
        const unsigned bin = InputLayout::local_bin(load_bucket_level0_field(device_input[at(i)], bucket, 0));
        const unsigned slot = scratch.select(i, bin, partition);
        if constexpr (CacheInput) {
          if (slot < Scratch::selected_capacity) {
            const InputRecord& rec = device_input[at(i)];
            for (unsigned w = 0; w < cached_words; ++w)
              cached_input[w * Scratch::selected_capacity + slot] = rec.words[w];
          }
        }
      }
      const unsigned selected_size = scratch.link(item, device_overflow_count);
      const auto load_input = [&](const unsigned slot, const unsigned raw_slot) {
        if constexpr (CacheInput) {
          InputRecord rec{};
          for (unsigned w = 0; w < cached_words; ++w)
            rec.words[w] = cached_input[w * Scratch::selected_capacity + slot];
          return rec;
        } else if constexpr (NonCoherent) {
          return load_input_record<Spec>(device_input + at(raw_slot));
        } else {
          return device_input[at(raw_slot)];
        }
      };
      for (unsigned ai = lane; ai < selected_size; ai += width) {
        const unsigned a = scratch.selected[ai];
        const InputRecord a_record = load_input(ai, a);
        unsigned link = scratch.next[ai];
        while (link != 0) {
          const unsigned bi = link - 1u;
          link = scratch.next[bi];
          const unsigned b = scratch.selected[bi];
          const InputRecord b_record = load_input(bi, b);
          OutputRecord collision{};
          std::uint32_t next_field = 0;
          if (!make_generated_collision_unordered<Spec>(a_record, b_record, bucket, a, b,
                                                        InputLayout::bucket_slot_capacity, collision, next_field))
            continue;
          append_bucket_record<OutputLayout>(device_output, device_output_counts, device_overflow_count, next_field,
                                             collision);
        }
      }
    });
  });
}

// Cached heads and cached full rows use the same bin table, index lists, and reservation count.
template <typename Layout, unsigned Partitions, unsigned WordsPerRecord>
inline constexpr std::size_t cached_collision_local_bytes =
    (PartitionedCollisionScratch<Layout, Partitions>::partition_bins + 1) * sizeof(std::uint32_t) +
    partitioned_collision_selected_capacity<Layout, Partitions> *
        (2 * sizeof(std::uint16_t) + WordsPerRecord * sizeof(std::uint32_t));

// The local bin of the split record at `index`; only the original level-zero encoding reads its tail.
template <typename Spec, typename Record>
inline unsigned split_record_bin(const SplitRecordHead& head, const std::uint32_t* tails, const std::size_t index) {
  if constexpr (Record::field_count == Spec::rounds) {
    if constexpr (!Record::compact_selection_head) {
      // The original level-zero encoding splits the local key across the head and tail.
      return (head.words[3] >> 24) | ((tails[index] & ((1u << (Record::local_bits - 8)) - 1u)) << 8);
    }
  }
  return head.words[0] & ((1u << Record::local_bits) - 1u);
}

// A four-word input record (ParentBinRecord) is its whole head and has no tail.
template <typename Spec, typename Input, bool CheckTies = true, typename Output>
inline bool collide_split_records(const SplitRecordHead& a, const SplitRecordHead& b, const std::uint32_t* tails,
                                  unsigned bucket, std::size_t a_position, std::size_t b_position, unsigned left,
                                  unsigned right, unsigned slots, Output& out, std::uint32_t& field) {
  static_assert((Input::word_count == 5 || keeps_parent_bin<Input>) && Output::field_count + 1 == Input::field_count);
  if constexpr (Input::field_count == Spec::rounds)
    return make_split_generated_collision_unordered<Spec, Input::local_bits>(a, b, bucket, left, right, slots, out,
                                                                             field);
  else if constexpr (keeps_parent_bin<Input>) {
    static_assert(Input::word_count == 4);
    Input a_record, b_record;
    for (unsigned word = 0; word < 4; ++word) {
      a_record.words[word] = a.words[word];
      b_record.words[word] = b.words[word];
    }
    return make_bucket_collision_unordered<Spec>(a_record, b_record, bucket, left, right, slots, out, field);
  } else
    return make_split_bucket_collision_unordered<Spec, Input::field_count, Input::local_bits, Input, CheckTies>(
        a, b, bucket, tails, a_position, b_position, left, right, slots, out, field);
}

template <typename Spec, typename InputLayout, typename OutputLayout, typename InputRecord, typename OutputRecord,
          bool CheckTies, typename Output>
class SplitCollisionBucketKernel;

template <typename Spec, typename InputLayout, typename OutputLayout, typename InputRecord, typename OutputRecord,
          bool CheckTies = true, typename Output>
// Collide split input records per bucket, consulting cold tails only for exact parent-overlap checks (CheckTies;
// collide_split_records).
inline sycl::event submit_split_collision_round_bucketed(sycl::queue& queue, const SplitRecordHead* device_input_heads,
                                                         const std::uint32_t* device_input_tails,
                                                         const std::uint32_t* device_input_counts, Output device_output,
                                                         std::uint32_t* device_output_counts,
                                                         std::uint32_t* device_overflow_count) {
  const size_t global = static_cast<size_t>(InputLayout::bucket_count) * InputLayout::collision_work_group;
  return queue.submit([&](sycl::handler& h) {
    sycl::local_accessor<std::uint32_t, 1> bin_head(sycl::range<1>(InputLayout::local_bins), h);
    sycl::local_accessor<std::uint16_t, 1> bin_next(sycl::range<1>(InputLayout::bucket_slot_capacity), h);
    h.parallel_for<SplitCollisionBucketKernel<Spec, InputLayout, OutputLayout, InputRecord, OutputRecord, CheckTies,
                                              Output>>(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(InputLayout::collision_work_group)),
        [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned bucket = static_cast<unsigned>(item.get_group(0));
      const unsigned lane = static_cast<unsigned>(item.get_local_id(0));
      const unsigned width = static_cast<unsigned>(item.get_local_range(0));
      const auto count = std::min(device_input_counts[bucket * bucket_count_stride], InputLayout::bucket_slot_capacity);
      const auto at = [=](const std::uint32_t slot) { return slot_position<InputLayout>(bucket, slot); };
      for (unsigned i = lane; i < InputLayout::local_bins; i += width) { bin_head[i] = 0; }
      sycl::group_barrier(item.get_group());
      for (unsigned i = lane; i < count; i += width) {
        const unsigned bin = split_record_bin<Spec, InputRecord>(device_input_heads[at(i)], device_input_tails, at(i));
        bin_next[i] = static_cast<std::uint16_t>(local_atomic_u32(bin_head[bin]).exchange(i + 1u));
      }
      sycl::group_barrier(item.get_group());
      for (unsigned a = lane; a < count; a += width) {
        unsigned link = bin_next[a];
        while (link != 0) {
          const unsigned b = link - 1u;
          link = bin_next[b];
          OutputRecord collision{};
          std::uint32_t next_field = 0;
          if (!collide_split_records<Spec, InputRecord, CheckTies>(device_input_heads[at(a)], device_input_heads[at(b)],
                                                        device_input_tails, bucket, at(a), at(b), a, b,
                                                        InputLayout::bucket_slot_capacity, collision, next_field))
            continue;
          append_bucket_record<OutputLayout>(device_output, device_output_counts, device_overflow_count, next_field,
                                             collision);
        }
      }
    });
  });
}

template <typename Spec, typename InputLayout, typename OutputLayout, typename InputRecord, typename OutputRecord,
          unsigned Partitions, bool CacheHead, bool WarpSelect, bool NonCoherent, typename Output>
class SplitCollisionBucketPartitionedKernel;

// Preserve the same partition and overflow contract while converting split round-one records to
// the aligned representation used by the remaining rounds.
template <typename Spec, typename InputLayout, typename OutputLayout, typename InputRecord, typename OutputRecord,
          unsigned Partitions, bool CacheHead = false, bool WarpSelect = false, bool NonCoherent = false,
          typename Output>
// Partition split input collisions into disjoint bins; optional caching retains the same overflow contract.
// WarpSelect selects through PartitionedCollisionScratch::select_warp, caching each selected head as it goes;
// NonCoherent loads uncached partner heads through load_input_record.
inline sycl::event submit_split_collision_round_bucketed_partitioned(
    sycl::queue& queue, const SplitRecordHead* device_input_heads, const std::uint32_t* device_input_tails,
    const std::uint32_t* device_input_counts, Output device_output, std::uint32_t* device_output_counts,
    std::uint32_t* device_overflow_count) {
  static_assert(Partitions > 1);
  constexpr unsigned work_group = InputLayout::collision_work_group;
  using Scratch = PartitionedCollisionScratch<InputLayout, Partitions>;
  const std::size_t global = static_cast<std::size_t>(InputLayout::bucket_count) * Partitions * work_group;
  return queue.submit([&](sycl::handler& handler) {
    Scratch scratch(handler);
    const auto cached_heads = collision_cache<CacheHead>(handler, Scratch::selected_capacity * 4);
    handler
        .parallel_for<SplitCollisionBucketPartitionedKernel<Spec, InputLayout, OutputLayout, InputRecord, OutputRecord,
                                                            Partitions, CacheHead, WarpSelect, NonCoherent, Output>>(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(work_group)),
            [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned group = static_cast<unsigned>(item.get_group(0));
      const unsigned bucket = group / Partitions;
      const unsigned partition = group % Partitions;
      const unsigned lane = static_cast<unsigned>(item.get_local_id(0));
      const unsigned width = static_cast<unsigned>(item.get_local_range(0));
      const auto count = std::min(device_input_counts[bucket * bucket_count_stride], InputLayout::bucket_slot_capacity);
      const auto at = [=](const std::uint32_t slot) { return slot_position<InputLayout>(bucket, slot); };
      scratch.clear(item);
      if constexpr (WarpSelect) {
        for (unsigned base = 0; base < count; base += width) {
          const unsigned i = base + lane;
          const bool live = i < count;
          SplitRecordHead head{};
          unsigned bin = 0;
          if (live) {
            head = device_input_heads[at(i)];
            bin = split_record_bin<Spec, InputRecord>(head, device_input_tails, at(i));
          }
          const unsigned slot = scratch.select_warp(item, live, i, bin, partition);
          if constexpr (CacheHead) {
            if (slot < Scratch::selected_capacity)
              for (unsigned word = 0; word < 4; ++word)
                cached_heads[word * Scratch::selected_capacity + slot] = head.words[word];
          }
        }
      } else if constexpr (CacheHead) {
        // Every lane loads all of its heads before the first selection instead of one load round trip per record:
        // RX 9060 XT ZHash rounds 1-2 6.8 / 4.2 -> 6.5 / 3.9 ms. (The same batching slowed the whole-record rounds.)
        constexpr unsigned per_lane = (InputLayout::bucket_slot_capacity + work_group - 1u) / work_group;
        SplitRecordHead heads[per_lane];
#ifndef MOM_SYCL_PORTABLE_OPENCL
#pragma unroll
#endif
        for (unsigned j = 0; j < per_lane; ++j)
          if (lane + j * work_group < count) heads[j] = device_input_heads[at(lane + j * work_group)];
#ifndef MOM_SYCL_PORTABLE_OPENCL
#pragma unroll
#endif
        for (unsigned j = 0; j < per_lane; ++j) {
          const unsigned i = lane + j * work_group;
          if (i >= count) continue;
          const unsigned slot =
              scratch.select(i, split_record_bin<Spec, InputRecord>(heads[j], device_input_tails, at(i)), partition);
          if (slot < Scratch::selected_capacity)
            for (unsigned word = 0; word < 4; ++word)
              cached_heads[word * Scratch::selected_capacity + slot] = heads[j].words[word];
        }
      } else {
        for (unsigned i = lane; i < count; i += width) {
          const unsigned bin =
              split_record_bin<Spec, InputRecord>(device_input_heads[at(i)], device_input_tails, at(i));
          scratch.select(i, bin, partition);
        }
      }
      const unsigned selected_size = scratch.link(item, device_overflow_count);
      for (unsigned ai = lane; ai < selected_size; ai += width) {
        const unsigned a = scratch.selected[ai];
        SplitRecordHead a_head{};
        if constexpr (CacheHead) {
          for (unsigned word = 0; word < 4; ++word)
            a_head.words[word] = cached_heads[word * Scratch::selected_capacity + ai];
        } else if constexpr (NonCoherent) {
          a_head = load_input_record<Spec>(device_input_heads + at(a));
        } else {
          a_head = device_input_heads[at(a)];
        }
        unsigned link = scratch.next[ai];
        while (link != 0) {
          const unsigned bi = link - 1u;
          link = scratch.next[bi];
          const unsigned b = scratch.selected[bi];
          SplitRecordHead b_head{};
          if constexpr (CacheHead) {
            for (unsigned word = 0; word < 4; ++word)
              b_head.words[word] = cached_heads[word * Scratch::selected_capacity + bi];
          } else if constexpr (NonCoherent) {
            b_head = load_input_record<Spec>(device_input_heads + at(b));
          } else {
            b_head = device_input_heads[at(b)];
          }
          OutputRecord collision{};
          std::uint32_t next_field = 0;
          if (!collide_split_records<Spec, InputRecord>(a_head, b_head, device_input_tails, bucket, at(a), at(b), a, b,
                                                        InputLayout::bucket_slot_capacity, collision, next_field))
            continue;
          append_bucket_record<OutputLayout>(device_output, device_output_counts, device_overflow_count, next_field,
                                             collision);
        }
      }
    });
  });
}

template <typename Spec, unsigned FieldCount, typename InputLayout, typename OutputLayout, typename InputRecord,
          typename OutputRecord, typename Output>
class CollisionBucketDirectKernel;
template <typename Spec, unsigned FieldCount, typename InputLayout, typename OutputLayout, typename InputRecord,
          typename OutputRecord, typename Output>
// Collide materialized records per bucket, retaining bounded writes and immediate-parent overlap rejection.
inline sycl::event submit_collision_round_bucketed(sycl::queue& queue, const InputRecord* device_input,
                                                   const std::uint32_t* device_input_counts, Output device_output,
                                                   std::uint32_t* device_output_counts,
                                                   std::uint32_t* device_overflow_count) {
  static_assert(FieldCount > 1, "a bucketed collision round needs a next-round field");
  static_assert(InputRecord::field_count == FieldCount && OutputRecord::field_count + 1 == FieldCount);
  const size_t global = static_cast<size_t>(InputLayout::bucket_count) * InputLayout::collision_work_group;
  return queue.submit([&](sycl::handler& h) {
    sycl::local_accessor<std::uint32_t, 1> bin_head(sycl::range<1>(InputLayout::local_bins), h);
    sycl::local_accessor<std::uint16_t, 1> bin_next(sycl::range<1>(InputLayout::bucket_slot_capacity), h);
    h.parallel_for<
        CollisionBucketDirectKernel<Spec, FieldCount, InputLayout, OutputLayout, InputRecord, OutputRecord, Output>>(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(InputLayout::collision_work_group)),
        [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned bucket = static_cast<unsigned>(item.get_group(0));
      const unsigned lane = static_cast<unsigned>(item.get_local_id(0));
      const unsigned width = static_cast<unsigned>(item.get_local_range(0));
      const auto count = std::min(device_input_counts[bucket * bucket_count_stride], InputLayout::bucket_slot_capacity);
      const auto at = [=](const std::uint32_t slot) { return slot_position<InputLayout>(bucket, slot); };
      for (unsigned i = lane; i < InputLayout::local_bins; i += width) { bin_head[i] = 0; }
      sycl::group_barrier(item.get_group());
      for (unsigned i = lane; i < count; i += width) {
        const unsigned bin = InputLayout::local_bin(load_bucket_field(device_input[at(i)], bucket, 0));
        bin_next[i] = static_cast<std::uint16_t>(local_atomic_u32(bin_head[bin]).exchange(i + 1u));
      }
      sycl::group_barrier(item.get_group());
      for (unsigned a = lane; a < count; a += width) {
        const InputRecord a_record = device_input[at(a)];
        unsigned link = bin_next[a];
        while (link != 0) {
          const unsigned b = link - 1u;
          link = bin_next[b];
          const InputRecord b_record = device_input[at(b)];
          OutputRecord collision{};
          std::uint32_t next_field = 0;
          if (!make_bucket_collision_unordered<Spec>(a_record, b_record, bucket, a, b,
                                                     InputLayout::bucket_slot_capacity, collision, next_field))
            continue;
          append_bucket_record<OutputLayout>(device_output, device_output_counts, device_overflow_count, next_field,
                                             collision);
        }
      }
    });
  });
}

template <typename Spec, unsigned FieldCount, typename InputLayout, typename OutputLayout, typename InputRecord,
          typename OutputRecord, unsigned Partitions, bool CacheInput, bool WarpSelect, bool NonCoherent,
          typename Output>
class CollisionBucketPartitionedKernel;

// Split one bucket across disjoint local-bin ranges. Equal fields always select the same range, so
// no collision pair crosses workgroups. Report an unusually skewed range as overflow instead of
// silently dropping records; the owning solver can then retry with its alternative bucket layout. WarpSelect selects
// through PartitionedCollisionScratch::select_warp; NonCoherent loads uncached partners through load_input_record.
template <typename Spec, unsigned FieldCount, typename InputLayout, typename OutputLayout, typename InputRecord,
          typename OutputRecord, unsigned Partitions, bool CacheInput = false, bool WarpSelect = false,
          bool NonCoherent = false, typename Output>
inline sycl::event
submit_collision_round_bucketed_partitioned(sycl::queue& queue, const InputRecord* device_input,
                                            const std::uint32_t* device_input_counts, Output device_output,
                                            std::uint32_t* device_output_counts, std::uint32_t* device_overflow_count) {
  static_assert(FieldCount > 1 && Partitions > 1);
  static_assert(InputRecord::field_count == FieldCount && OutputRecord::field_count + 1 == FieldCount);
  constexpr unsigned work_group = InputLayout::collision_work_group;
  using Scratch = PartitionedCollisionScratch<InputLayout, Partitions>;
  const std::size_t global = static_cast<std::size_t>(InputLayout::bucket_count) * Partitions * work_group;
  return queue.submit([&](sycl::handler& handler) {
    Scratch scratch(handler);
    const auto cached_input =
        collision_cache<CacheInput>(handler, Scratch::selected_capacity * InputRecord::word_count);
    handler.parallel_for<
        CollisionBucketPartitionedKernel<Spec, FieldCount, InputLayout, OutputLayout, InputRecord, OutputRecord,
                                         Partitions, CacheInput, WarpSelect, NonCoherent, Output>>(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(work_group)),
        [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned group = static_cast<unsigned>(item.get_group(0));
      const unsigned bucket = group / Partitions;
      const unsigned partition = group % Partitions;
      const unsigned lane = static_cast<unsigned>(item.get_local_id(0));
      const unsigned width = static_cast<unsigned>(item.get_local_range(0));
      const auto count = std::min(device_input_counts[bucket * bucket_count_stride], InputLayout::bucket_slot_capacity);
      const auto at = [=](const std::uint32_t slot) { return slot_position<InputLayout>(bucket, slot); };
      scratch.clear(item);
      if constexpr (WarpSelect) {
        for (unsigned base = 0; base < count; base += width) {
          const unsigned i = base + lane;
          const bool live = i < count;
          InputRecord record{};
          unsigned bin = 0;
          if (live) {
            record = device_input[at(i)];
            bin = InputLayout::local_bin(load_bucket_field(record, bucket, 0));
          }
          const unsigned slot = scratch.select_warp(item, live, i, bin, partition);
          if constexpr (CacheInput) {
            if (slot < Scratch::selected_capacity)
              for (unsigned word = 0; word < InputRecord::word_count; ++word)
                cached_input[word * Scratch::selected_capacity + slot] = record.words[word];
          }
        }
      } else {
        for (unsigned i = lane; i < count; i += width) {
          const unsigned bin = InputLayout::local_bin(load_bucket_field(device_input[at(i)], bucket, 0));
          const unsigned slot = scratch.select(i, bin, partition);
          if (slot < Scratch::selected_capacity) {
            if constexpr (CacheInput) {
              for (unsigned word = 0; word < InputRecord::word_count; ++word)
                cached_input[word * Scratch::selected_capacity + slot] = device_input[at(i)].words[word];
            }
          }
        }
      }
      const unsigned selected_size = scratch.link(item, device_overflow_count);
      for (unsigned ai = lane; ai < selected_size; ai += width) {
        const unsigned a = scratch.selected[ai];
        InputRecord a_record{};
        if constexpr (CacheInput) {
          for (unsigned word = 0; word < InputRecord::word_count; ++word)
            a_record.words[word] = cached_input[word * Scratch::selected_capacity + ai];
        } else if constexpr (NonCoherent) {
          a_record = load_input_record<Spec>(device_input + at(a));
        } else {
          a_record = device_input[at(a)];
        }
        unsigned link = scratch.next[ai];
        while (link != 0) {
          const unsigned bi = link - 1u;
          link = scratch.next[bi];
          const unsigned b = scratch.selected[bi];
          InputRecord b_record{};
          if constexpr (CacheInput) {
            for (unsigned word = 0; word < InputRecord::word_count; ++word)
              b_record.words[word] = cached_input[word * Scratch::selected_capacity + bi];
          } else if constexpr (NonCoherent) {
            b_record = load_input_record<Spec>(device_input + at(b));
          } else {
            b_record = device_input[at(b)];
          }
          OutputRecord collision{};
          std::uint32_t next_field = 0;
          if (!make_bucket_collision_unordered<Spec>(a_record, b_record, bucket, a, b,
                                                     InputLayout::bucket_slot_capacity, collision, next_field))
            continue;
          append_bucket_record<OutputLayout>(device_output, device_output_counts, device_overflow_count, next_field,
                                             collision);
        }
      }
    });
  });
}

template <typename Spec, typename Layout, typename InputRecord, unsigned Partitions, bool WarpSelect, bool NonCoherent>
class ZeroRootBucketPartitionedKernel;
// The zero-root round over disjoint local-bin ranges, selecting and loading like
// submit_collision_round_bucketed_partitioned: a skewed range is reported through `device_overflow_count` instead of
// dropping pairs.
template <typename Spec, typename Layout, typename InputRecord, unsigned Partitions, bool WarpSelect = false,
          bool NonCoherent = false>
inline sycl::event
submit_zero_root_round_bucketed_partitioned(sycl::queue& queue, const InputRecord* device_input,
                                            const std::uint32_t* device_input_counts,
                                            EquihashRootRecord<Spec>* device_roots, std::uint32_t* device_root_count,
                                            const std::uint32_t root_capacity, std::uint32_t* device_overflow_count) {
  static_assert(Partitions > 1 && Layout::local_bins % Partitions == 0);
  using Scratch = PartitionedCollisionScratch<Layout, Partitions>;
  const std::size_t global = static_cast<std::size_t>(Layout::bucket_count) * Partitions * Layout::collision_work_group;
  return queue.submit([&](sycl::handler& handler) {
    Scratch scratch(handler);
    using Name = ZeroRootBucketPartitionedKernel<Spec, Layout, InputRecord, Partitions, WarpSelect, NonCoherent>;
    handler.parallel_for<Name>(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(Layout::collision_work_group)),
                               [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned group = static_cast<unsigned>(item.get_group(0));
      const unsigned bucket = group / Partitions;
      const unsigned partition = group % Partitions;
      const unsigned lane = static_cast<unsigned>(item.get_local_id(0));
      const unsigned width = static_cast<unsigned>(item.get_local_range(0));
      const auto count = std::min(device_input_counts[bucket * bucket_count_stride], Layout::bucket_slot_capacity);
      const auto at = [=](const std::uint32_t slot) { return slot_position<Layout>(bucket, slot); };
      scratch.clear(item);
      if constexpr (WarpSelect) {
        for (unsigned base = 0; base < count; base += width) {
          const unsigned i = base + lane;
          const bool live = i < count;
          const unsigned bin = live ? Layout::local_bin(load_bucket_field(device_input[at(i)], bucket, 0)) : 0u;
          scratch.select_warp(item, live, i, bin, partition);
        }
      } else {
        for (unsigned i = lane; i < count; i += width)
          scratch.select(i, Layout::local_bin(load_bucket_field(device_input[at(i)], bucket, 0)), partition);
      }
      const unsigned selected_size = scratch.link(item, device_overflow_count);
      for (unsigned ai = lane; ai < selected_size; ai += width) {
        const unsigned a = scratch.selected[ai];
        const InputRecord a_record = NonCoherent ? load_input_record<Spec>(device_input + at(a)) : device_input[at(a)];
        for (unsigned link = scratch.next[ai]; link != 0;) {
          const unsigned bi = link - 1u;
          link = scratch.next[bi];
          const unsigned b = scratch.selected[bi];
          const InputRecord b_record =
              NonCoherent ? load_input_record<Spec>(device_input + at(b)) : device_input[at(b)];
          EquihashRootRecord<Spec> root{};
          if (!make_bucket_root_unordered<Spec>(a_record, b_record, bucket, a, b, Layout::bucket_slot_capacity, root))
            continue;
          const std::uint32_t output = global_atomic_u32(device_root_count[0]).fetch_add(1u);
          if (output < root_capacity) device_roots[output] = root;
        }
      }
    });
  });
}

template <typename Spec, typename Layout, typename InputRecord> class ZeroRootBucketKernel;
template <typename Spec, typename Layout, typename InputRecord>
// Emit only zero-XOR root pairs; reservation counts may exceed capacity but writes never do.
inline sycl::event
submit_zero_root_round_bucketed(sycl::queue& queue, const InputRecord* device_input,
                                const std::uint32_t* device_input_counts, EquihashRootRecord<Spec>* device_roots,
                                std::uint32_t* device_root_count, const std::uint32_t root_capacity) {
  const size_t global = static_cast<size_t>(Layout::bucket_count) * Layout::collision_work_group;
  return queue.submit([&](sycl::handler& h) {
    sycl::local_accessor<std::uint32_t, 1> bin_head(sycl::range<1>(Layout::local_bins), h);
    sycl::local_accessor<std::uint16_t, 1> bin_next(sycl::range<1>(Layout::bucket_slot_capacity), h);
    h.parallel_for<ZeroRootBucketKernel<Spec, Layout, InputRecord>>(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(Layout::collision_work_group)),
        [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned bucket = static_cast<unsigned>(item.get_group(0));
      const unsigned lane = static_cast<unsigned>(item.get_local_id(0));
      const unsigned width = static_cast<unsigned>(item.get_local_range(0));
      const auto count = std::min(device_input_counts[bucket * bucket_count_stride], Layout::bucket_slot_capacity);
      const auto at = [=](const std::uint32_t slot) { return slot_position<Layout>(bucket, slot); };
      for (unsigned i = lane; i < Layout::local_bins; i += width) { bin_head[i] = 0; }
      sycl::group_barrier(item.get_group());
      for (unsigned i = lane; i < count; i += width) {
        const unsigned bin = Layout::local_bin(load_bucket_field(device_input[at(i)], bucket, 0));
        bin_next[i] = static_cast<std::uint16_t>(local_atomic_u32(bin_head[bin]).exchange(i + 1u));
      }
      sycl::group_barrier(item.get_group());
      for (unsigned a = lane; a < count; a += width) {
        unsigned link = bin_next[a];
        while (link != 0) {
          const unsigned b = link - 1u;
          link = bin_next[b];
          EquihashRootRecord<Spec> root{};
          if (!make_bucket_root_unordered<Spec>(device_input[at(a)], device_input[at(b)], bucket, a, b,
                                                Layout::bucket_slot_capacity, root))
            continue;
          const std::uint32_t output = global_atomic_u32(device_root_count[0]).fetch_add(1u);
          if (output < root_capacity) { device_roots[output] = root; }
        }
      }
    });
  });
}

template <typename Layout> class SumBucketCountsKernel;
template <typename Layout>
// Sum stored rows rather than overflow reservations for diagnostic round totals.
inline sycl::event submit_sum_bucket_counts(sycl::queue& queue, const std::uint32_t* device_counts,
                                            std::uint32_t* device_total) {
  constexpr unsigned width = 256;
  return queue.submit([&](sycl::handler& h) {
    sycl::local_accessor<std::uint32_t, 1> sums(sycl::range<1>(width), h);
    h.parallel_for<SumBucketCountsKernel<Layout>>(sycl::nd_range<1>(sycl::range<1>(width), sycl::range<1>(width)),
                                                  [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned lane = static_cast<unsigned>(item.get_local_id(0));
      std::uint32_t sum = 0;
      for (unsigned bucket = lane; bucket < Layout::bucket_count; bucket += width)
        sum += std::min(device_counts[bucket * bucket_count_stride], Layout::bucket_slot_capacity);
      sums[lane] = sum;
      for (unsigned stride = width / 2; stride != 0; stride /= 2) {
        sycl::group_barrier(item.get_group());
        if (lane < stride) { sums[lane] += sums[lane + stride]; }
      }
      if (lane == 0) { device_total[0] = sums[0]; }
    });
  });
}

template <typename Spec, typename InitialLayout, typename LaterLayout, typename Round1, typename Round2,
          typename Round3, typename Round4>
class RecoverRootLeavesKernel;
// Expand one provenance layer: replace each of `count` record slots by its two parent references,
// doubling `count`. A slot outside the arena rejects the candidate before it is dereferenced.
template <typename Layout, typename Record>
inline bool expand_recovery_round(const Record* records, std::uint32_t* current, std::uint32_t* next, unsigned& count) {
  for (unsigned i = 0; i < count; ++i) {
    if (current[i] >= Layout::slot_count) return false;
    const Record& record = records[reference_position<Layout>(current[i])];
    next[2 * i] = load_bucket_parent(record, false);
    next[2 * i + 1] = load_bucket_parent(record, true);
  }
  count *= 2;
  for (unsigned i = 0; i < count; ++i) { current[i] = next[i]; }
  return true;
}

// The same over left-parent records: each slot's stored left parent, then its resolved right one (resolved[i], ~0u
// when it was not found). `ParentLayout` addresses the parents.
template <typename Layout, typename ParentLayout, typename Record>
inline bool expand_left_parent_round(const Record* records, const std::uint32_t* resolved, std::uint32_t* current,
                                     std::uint32_t* next, unsigned& count) {
  for (unsigned i = 0; i < count; ++i) {
    if (current[i] >= Layout::slot_count || resolved[i] >= ParentLayout::slot_count) return false;
    const Record& record = records[reference_position<Layout>(current[i])];
    next[2 * i] = load_left_parent_bucket(record) * ParentLayout::bucket_slot_capacity + load_left_parent_slot(record);
    next[2 * i + 1] = resolved[i];
  }
  count *= 2;
  for (unsigned i = 0; i < count; ++i) { current[i] = next[i]; }
  return true;
}

template <typename Layout, typename Record>
// Expand one split-record provenance layer only after checking every parent reference.
inline bool expand_split_recovery_round(const SplitRecordHead* heads, const std::uint32_t* tails,
                                        std::uint32_t* current, std::uint32_t* next, unsigned& count) {
  for (unsigned i = 0; i < count; ++i) {
    if (current[i] >= Layout::slot_count) return false;
    const auto record = load_split_record<Record>(heads, tails, reference_position<Layout>(current[i]));
    next[2 * i] = load_bucket_collision_parent(record, false);
    next[2 * i + 1] = load_bucket_collision_parent(record, true);
  }
  count *= 2;
  for (unsigned i = 0; i < count; ++i) { current[i] = next[i]; }
  return true;
}

// A split parent round of Record (heads and tails) for submit_resolve_split_tails, which also takes a plain record
// array; ParentRecord names the record type of either form and load_parent_record reads it.
template <typename Record> struct SplitRecordInput {
  const SplitRecordHead* heads;
  const std::uint32_t* tails;
};
template <typename Parents> struct ParentRecord {
  using type = std::remove_cv_t<std::remove_pointer_t<Parents>>;
};
template <typename Record> struct ParentRecord<SplitRecordInput<Record>> {
  using type = Record;
};
template <typename Parent> inline Parent load_parent_record(const Parent* const parents, const std::size_t index) {
  return parents[index];
}
template <typename Parent>
inline Parent load_parent_record(const SplitRecordInput<Parent> parents, const std::size_t index) {
  return load_split_record<Parent>(parents.heads, parents.tails, index);
}
template <typename Spec, unsigned LocalBits>
inline std::uint32_t load_bucket_field(const PackedBucketLevel0Record<Spec, LocalBits>& record,
                                       const std::uint32_t bucket, const unsigned field) {
  return load_bucket_level0_field(record, bucket, field);
}

template <typename Spec, typename Layout, typename Record, typename ParentLayout, typename Parent>
class ResolveSplitTailsKernel;
// Rebuild the tails that SplitRecordHeadOutput leaves unwritten, for the records named in refs (refs_per_candidate per
// candidate; ~0u for none). A head keeps the fields, the parent bucket and the low bits of the left slot, so the
// left parent is one of at most `lefts` slots of that bucket; one work group per record scans the bucket for the
// right parent whose collision with it reproduces the head and stores that record's tail. A record without exactly
// one such pair gets all-ones parent slots: its candidate's leaves then fail host verification instead of naming a
// guessed pair. An all-ones slot is past the bucket's capacity, so its reference can name a record in the next parent
// bucket and pass the recovery's arena check; host verification still rejects those leaves, which is what keeps it
// safe. stats (diagnostics, may be null) counts resolved records, ambiguous ones and unmatched ones.
template <typename Spec, typename Layout, typename Record, typename ParentLayout, typename Parents,
          typename Parent = typename ParentRecord<Parents>::type>
inline sycl::event submit_resolve_split_tails(sycl::queue& queue, const Parents parents,
                                              const std::uint32_t* const parent_counts,
                                              const SplitRecordHead* const heads, std::uint32_t* const tails,
                                              const std::uint32_t* const refs,
                                              const std::uint32_t* const candidate_count,
                                              const std::uint32_t candidate_capacity, const unsigned refs_per_candidate,
                                              std::uint32_t* const stats = nullptr) {
  static_assert(Record::word_count == 5 && Parent::field_count == Record::field_count + 1);
  constexpr unsigned left_bit = Record::parent_bit + Record::parent_bucket_bits, slot_bits = Record::parent_slot_bits;
  static_assert(left_bit < 128 && left_bit + slot_bits > 128, "the left slot must straddle the head and the tail");
  constexpr unsigned low_bits = 128 - left_bit;
  constexpr unsigned lefts = (ParentLayout::bucket_slot_capacity + (1u << low_bits) - 1u) >> low_bits;
  constexpr unsigned groups = 256, width = 256;
  static_assert(lefts <= width);
  return queue.submit([&](sycl::handler& h) {
    sycl::local_accessor<std::uint32_t, 1> left_words(sycl::range<1>(lefts * Parent::word_count), h);
    sycl::local_accessor<std::uint32_t, 1> left_keys(sycl::range<1>(lefts), h);
    sycl::local_accessor<std::uint32_t, 1> found(sycl::range<1>(2), h);
    h.parallel_for<ResolveSplitTailsKernel<Spec, Layout, Record, ParentLayout, Parent>>(
        sycl::nd_range<1>(sycl::range<1>(groups * width), sycl::range<1>(width)),
        [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned lane = static_cast<unsigned>(item.get_local_id(0));
      const std::uint32_t total = std::min(candidate_count[0], candidate_capacity) * refs_per_candidate;
      for (std::uint32_t k = static_cast<std::uint32_t>(item.get_group(0)); k < total; k += groups) {
        const std::uint32_t ref = refs[k];
        if (ref >= Layout::slot_count) continue; // the same for the whole group
        const std::size_t position = reference_position<Layout>(ref);
        Record head{};
        for (unsigned w = 0; w < 4; ++w) head.words[w] = heads[position].words[w];
        const std::uint32_t bucket = ref / Layout::bucket_slot_capacity;
        const std::uint32_t parent = packed_load(head.words, 4, Record::parent_bit, Record::parent_bucket_bits);
        const std::uint32_t low = packed_load(head.words, 4, left_bit, low_bits);
        const std::uint32_t count =
            std::min(parent_counts[parent * bucket_count_stride], ParentLayout::bucket_slot_capacity);
        if (lane < lefts) {
          const std::uint32_t left = low + (lane << low_bits);
          if (left < count) {
            const Parent record = load_parent_record(parents, slot_position<ParentLayout>(parent, left));
            for (unsigned w = 0; w < Parent::word_count; ++w)
              left_words[lane * Parent::word_count + w] = record.words[w];
            left_keys[lane] = load_bucket_field(record, parent, 0);
          }
        }
        if (lane == 0) found[0] = 0;
        sycl::group_barrier(item.get_group());
        // A stored pair has its left (lower) slot first and the same first field (local bin) on both sides.
        for (std::uint32_t right_slot = lane; right_slot < count; right_slot += width) {
          const Parent right = load_parent_record(parents, slot_position<ParentLayout>(parent, right_slot));
          const std::uint32_t key = load_bucket_field(right, parent, 0);
          for (unsigned j = 0; j < lefts; ++j) {
            const std::uint32_t left_slot = low + (j << low_bits);
            if (left_slot >= right_slot) break;
            if (left_keys[j] != key) continue;
            Parent left{};
            for (unsigned w = 0; w < Parent::word_count; ++w) left.words[w] = left_words[j * Parent::word_count + w];
            std::uint32_t values[Record::field_count];
            for (unsigned f = 0; f < Record::field_count; ++f)
              values[f] = load_bucket_field(left, parent, f + 1) ^ load_bucket_field(right, parent, f + 1);
            if (Layout::bucket_for(values[0]) != bucket) continue;
            Record rebuilt{};
            store_bucket_collision(rebuilt, values, parent, left_slot, right_slot);
            if (rebuilt.words[0] == head.words[0] && rebuilt.words[1] == head.words[1] &&
                rebuilt.words[2] == head.words[2] && rebuilt.words[3] == head.words[3] &&
                local_atomic_u32(found[0]).fetch_add(1u) == 0)
              found[1] = rebuilt.words[4];
          }
        }
        sycl::group_barrier(item.get_group());
        if (lane == 0) {
          const std::uint32_t matches = found[0];
          Record unmatched = head;
          packed_store(unmatched.words, Record::word_count, left_bit, slot_bits, (1u << slot_bits) - 1u);
          packed_store(unmatched.words, Record::word_count, left_bit + slot_bits, slot_bits, (1u << slot_bits) - 1u);
          tails[position] = matches == 1 ? found[1] : unmatched.words[4];
          if (stats != nullptr) {
            global_atomic_u32(stats[0]).fetch_add(1u);
            if (matches > 1) global_atomic_u32(stats[1]).fetch_add(1u);
            if (matches == 0) global_atomic_u32(stats[2]).fetch_add(1u);
          }
        }
        // The next record reuses the local arrays.
        sycl::group_barrier(item.get_group());
      }
    });
  });
}

// The name leaves out the reference functor: each record pair, fan-out, work-group size and tag has one caller.
template <typename Spec, typename Layout, typename Parent, typename Child, typename ParentLayout, unsigned Fanout,
          unsigned WorkGroup, unsigned Tag = 0>
class ResolveRightParentsKernel;
// For records that keep only their left parent (LeftParentRecord), find each right parent: the parent-round record of
// the same bucket, in the left parent's bin and at a higher slot, whose collision with the left parent reproduces the
// stored record in the stored bucket. One work-group per record: reference(candidate, i) names the i-th of a
// candidate's Fanout records, and resolved[Fanout * candidate + i] gets the absolute parent reference, or ~0u when
// the record or its parent is not found. `Layout` addresses the records, `ParentLayout` their parents.
template <typename Spec, typename Layout, typename Parent, typename Child, typename ParentLayout, unsigned Fanout,
          unsigned WorkGroup, unsigned Tag = 0, typename Reference>
inline sycl::event submit_resolve_right_parents(sycl::queue& queue, const Parent* parents,
                                                const std::uint32_t* parent_counts, const Child* children,
                                                const Reference reference, const std::uint32_t* candidate_count,
                                                std::uint32_t* resolved, const std::uint32_t candidate_begin,
                                                const std::uint32_t candidate_size) {
  return queue.parallel_for<ResolveRightParentsKernel<Spec, Layout, Parent, Child, ParentLayout, Fanout, WorkGroup, Tag>>(
      sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(candidate_size) * Fanout * WorkGroup),
                        sycl::range<1>(WorkGroup)),
      [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
    const unsigned group = static_cast<unsigned>(item.get_group(0)), lane = static_cast<unsigned>(item.get_local_id(0));
    const unsigned candidate = candidate_begin + group / Fanout;
    if (candidate >= candidate_count[0]) return;
    std::uint32_t* const out = resolved + Fanout * candidate + group % Fanout;
    const std::uint32_t child = reference(candidate, group % Fanout);
    if (child >= Layout::slot_count) {
      if (lane == 0) *out = ~0u;
      return;
    }
    const Child record = children[reference_position<Layout>(child)];
    const std::uint32_t bucket = child / Layout::bucket_slot_capacity;
    const std::uint32_t parent_bucket = load_left_parent_bucket(record), left = load_left_parent_slot(record);
    const std::uint32_t count =
        std::min(parent_counts[parent_bucket * bucket_count_stride], ParentLayout::bucket_slot_capacity);
    if (lane == 0) *out = ~0u;
    sycl::group_barrier(item.get_group());
    if (left >= count) return;
    const Parent a = parents[slot_position<ParentLayout>(parent_bucket, left)];
    const std::uint32_t bin = load_bucket_field(a, parent_bucket, 0);
    for (std::uint32_t slot = left + 1 + lane; slot < count; slot += WorkGroup) {
      const Parent b = parents[slot_position<ParentLayout>(parent_bucket, slot)];
      if (load_bucket_field(b, parent_bucket, 0) != bin) continue;
      Child collision{};
      std::uint32_t next_field = 0;
      if (!make_bucket_collision_unordered<Spec>(a, b, parent_bucket, left, slot, ParentLayout::bucket_slot_capacity,
                                                 collision, next_field) ||
          Layout::bucket_for(next_field) != bucket)
        continue;
      bool same = true;
      for (unsigned word = 0; word < Child::word_count; ++word)
        same = same && collision.words[word] == record.words[word];
      if (same) *out = parent_bucket * ParentLayout::bucket_slot_capacity + slot;
    }
  });
}

// The local bin of the parent record at `position` of `bucket`; a split level-zero head holds its own.
template <typename Spec, typename ParentLayout, typename Parent>
inline unsigned parent_bin_at(const Parent* const parents, const std::size_t position, const std::uint32_t bucket) {
  return ParentLayout::local_bin(load_bucket_field(parents[position], bucket, 0));
}
template <typename Spec, typename ParentLayout, typename Parent>
inline unsigned parent_bin_at(const SplitRecordInput<Parent> parents, const std::size_t position, const std::uint32_t) {
  return split_record_bin<Spec, Parent>(parents.heads[position], parents.tails, position);
}

// The collision round's own join of two parents (level-zero rows or collision records), its pruning included.
template <typename Spec, typename Parent, typename Child>
inline bool collide_parents(const Parent& a, const Parent& b, const std::uint32_t bucket, const std::uint32_t a_slot,
                            const std::uint32_t b_slot, const std::uint32_t slots, Child& out,
                            std::uint32_t& next_field) {
  if constexpr (Parent::field_count == Spec::rounds)
    return make_generated_collision_unordered<Spec>(a, b, bucket, a_slot, b_slot, slots, out, next_field);
  else return make_bucket_collision_unordered<Spec>(a, b, bucket, a_slot, b_slot, slots, out, next_field);
}

template <typename Child, typename ParentLayout>
constexpr std::size_t resolve_parent_bins_local_bytes() {
  static_assert(keeps_parent_bin<Child>);
  constexpr unsigned heads = 1u << (ParentLayout::local_bits - Child::tag_bits);
  constexpr unsigned listed = std::min(ParentLayout::bucket_slot_capacity,
                                       (ParentLayout::bucket_slot_capacity >> Child::tag_bits) + 512u);
  return static_cast<std::size_t>(heads) * sizeof(std::uint32_t) +
         static_cast<std::size_t>(listed) * 2u * sizeof(std::uint16_t) + 3u * sizeof(std::uint32_t);
}

template <typename Spec, typename ChildLayout, typename ParentLayout, typename Child, typename Parent, unsigned Fanout,
          unsigned WorkGroup>
class ResolveParentBinsKernel;
// Find the parent pair of each parent-bin record (ParentBinRecord) again. One work-group per record lists the records
// of its parent bucket whose bin has the record's tag, links them per bin in local memory, and joins every same-bin
// pair with the collision round's own function: the pair whose collision reproduces the record in its bucket.
// child_refs[Fanout * candidate + i] names a candidate's i-th record (~0u: none, from a level that failed before);
// parent_refs[2 * (Fanout * candidate + i)] and the word after it get the pair's absolute references, lower slot
// first. A record with no such pair, with several, or with more tagged parents than the list holds gets ~0u and counts
// in `misses`: the caller solves the header again on slot records, so no guessed pair ever names leaves. `Children`
// and `Parents` are record arrays or SplitRecordInput; ChildLayout and ParentLayout address them.
template <typename Spec, typename ChildLayout, typename ParentLayout, unsigned Fanout, unsigned WorkGroup = 256,
          typename Children, typename Parents, typename Child = typename ParentRecord<Children>::type,
          typename Parent = typename ParentRecord<Parents>::type>
inline sycl::event submit_resolve_parent_bins(sycl::queue& queue, const Children children, const Parents parents,
                                              const std::uint32_t* const parent_counts,
                                              const std::uint32_t* const child_refs, std::uint32_t* const parent_refs,
                                              const std::uint32_t* const candidate_count, std::uint32_t* const misses,
                                              const std::uint32_t candidate_begin,
                                              const std::uint32_t candidate_size) {
  static_assert(WorkGroup >= 3);
  static_assert(keeps_parent_bin<Child> && Child::field_count + 1 == Parent::field_count &&
                Child::parent_local_bits == ParentLayout::local_bits &&
                Child::parent_bucket_bits == ParentLayout::bucket_bits);
  constexpr unsigned tag_bits = Child::tag_bits, tag_mask = (1u << tag_bits) - 1u;
  constexpr unsigned heads = 1u << (ParentLayout::local_bits - tag_bits);
  // A 2^-tag_bits share of a bucket plus the partitioned rounds' margin (partitioned_collision_selected_capacity).
  constexpr unsigned listed =
      std::min(ParentLayout::bucket_slot_capacity, (ParentLayout::bucket_slot_capacity >> tag_bits) + 512u);
  static_assert(ParentLayout::bucket_slot_capacity <= 65535, "slots and list links are 16-bit");
  return queue.submit([&](sycl::handler& h) {
    sycl::local_accessor<std::uint32_t, 1> head(sycl::range<1>(heads), h);
    // Links occupy [0, listed); slot_of occupies [listed, 2 * listed).
    sycl::local_accessor<std::uint16_t, 1> list(sycl::range<1>(listed * 2u), h);
    sycl::local_accessor<std::uint32_t, 1> state(sycl::range<1>(3), h); // listed, matches, matched pair
    h.parallel_for<ResolveParentBinsKernel<Spec, ChildLayout, ParentLayout, Child, Parent, Fanout, WorkGroup>>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(candidate_size) * Fanout * WorkGroup),
                          sycl::range<1>(WorkGroup)),
        [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned group = static_cast<unsigned>(item.get_group(0)), lane = static_cast<unsigned>(item.get_local_id(0));
      const std::uint32_t candidate = candidate_begin + group / Fanout, index = Fanout * candidate + group % Fanout;
      if (candidate >= candidate_count[0]) return;
      std::uint32_t* const out = parent_refs + 2 * static_cast<std::size_t>(index);
      const std::uint32_t child = child_refs[index];
      if (child >= ChildLayout::slot_count) {
        if (lane == 0) {
          out[0] = out[1] = ~0u;
          if (child != ~0u) global_atomic_u32(*misses).fetch_add(1u);
        }
        return;
      }
      const Child record = load_parent_record(children, reference_position<ChildLayout>(child));
      const std::uint32_t bucket = child / ChildLayout::bucket_slot_capacity;
      const std::uint32_t parent = load_parent_bin_bucket(record), tag = load_parent_bin_tag(record);
      const std::uint32_t count =
          std::min(parent_counts[parent * bucket_count_stride], ParentLayout::bucket_slot_capacity);
      for (unsigned i = lane; i < heads; i += WorkGroup) head[i] = 0;
      if (lane < 3) state[lane] = 0;
      sycl::group_barrier(item.get_group());
      for (std::uint32_t slot = lane; slot < count; slot += WorkGroup) {
        const unsigned bin = parent_bin_at<Spec, ParentLayout>(parents, slot_position<ParentLayout>(parent, slot), parent);
        if ((bin & tag_mask) != tag) continue;
        const std::uint32_t at = local_atomic_u32(state[0]).fetch_add(1u);
        if (at >= listed) continue;
        list[listed + at] = static_cast<std::uint16_t>(slot);
        list[at] = static_cast<std::uint16_t>(local_atomic_u32(head[bin >> tag_bits]).exchange(at + 1u));
      }
      sycl::group_barrier(item.get_group());
      const std::uint32_t total = state[0];
      // Each list entry walks to the entries of its bin listed before it: every pair once.
      for (std::uint32_t i = lane; total <= listed && i < total; i += WorkGroup) {
        const std::uint32_t a_slot = list[listed + i];
        const Parent a = load_parent_record(parents, slot_position<ParentLayout>(parent, a_slot));
        for (unsigned next = list[i]; next != 0; next = list[next - 1]) {
          const std::uint32_t b_slot = list[listed + next - 1u];
          const Parent b = load_parent_record(parents, slot_position<ParentLayout>(parent, b_slot));
          Child rebuilt{};
          std::uint32_t field = 0;
          if (!collide_parents<Spec>(a, b, parent, a_slot, b_slot, ParentLayout::bucket_slot_capacity, rebuilt,
                                     field) ||
              ChildLayout::bucket_for(field) != bucket)
            continue;
          bool same = true;
          for (unsigned word = 0; word < Child::word_count; ++word)
            same = same && rebuilt.words[word] == record.words[word];
          if (same && local_atomic_u32(state[1]).fetch_add(1u) == 0)
            state[2] = (std::min(a_slot, b_slot) << 16) | std::max(a_slot, b_slot);
        }
      }
      sycl::group_barrier(item.get_group());
      if (lane == 0) {
        const bool found = total <= listed && state[1] == 1;
        const std::uint32_t base = parent * ParentLayout::bucket_slot_capacity, pair = state[2];
        out[0] = found ? base + (pair >> 16) : ~0u;
        out[1] = found ? base + (pair & 0xffffu) : ~0u;
        if (!found) global_atomic_u32(*misses).fetch_add(1u);
      }
    });
  });
}

// ZHash: the two last-round records of each root candidate; `Layout` addresses rounds 3 and 4.
template <typename Spec, typename Layout, typename Round3, typename Round4>
inline sycl::event
submit_resolve_right_parents(sycl::queue& queue, const Round3* round3, const std::uint32_t* round3_counts,
                             const Round4* round4, const EquihashRootRecord<Spec>* roots,
                             const std::uint32_t* candidate_count, std::uint32_t* resolved,
                             const std::uint32_t candidate_begin, const std::uint32_t candidate_size) {
  const auto half = [=](const unsigned candidate, const unsigned index) {
    return index ? load_collision_right<Spec, 1>(roots[candidate]) : load_collision_left<Spec, 1>(roots[candidate]);
  };
  return submit_resolve_right_parents<Spec, Layout, Round3, Round4, Layout, 2, 256>(
      queue, round3, round3_counts, round4, half, candidate_count, resolved, candidate_begin, candidate_size);
}

// A candidate's leaves from its level-zero references, canonically ordered; false when a reference is out of range.
template <typename Spec, typename InitialLayout>
inline bool level0_leaves(const SplitRecordHead* level0_heads, const std::uint32_t* level0_tails,
                          const std::uint32_t* refs, std::uint32_t* leaves) {
  for (unsigned i = 0; i < Spec::proof_indices; ++i) {
    if (refs[i] >= InitialLayout::slot_count) return false;
    const auto record = load_split_record<PackedBucketLevel0Record<Spec, InitialLayout::local_bits>>(
        level0_heads, level0_tails, reference_position<InitialLayout>(refs[i]));
    leaves[i] = load_bucket_level0_leaf(record);
  }
  pow::canonicalize_leaves<Spec::k>(leaves);
  return true;
}

template <typename Spec, typename InitialLayout> class Level0LeavesKernel;
// The leaves of candidates [begin, begin + size) from Spec::proof_indices level-zero references each (refs, ~0u for
// an unrecoverable one), for parent-bin records (submit_resolve_parent_bins wrote the references).
template <typename Spec, typename InitialLayout>
inline sycl::event submit_level0_leaves(sycl::queue& queue, const SplitRecordHead* level0_heads,
                                        const std::uint32_t* level0_tails, const std::uint32_t* refs,
                                        const std::uint32_t* candidate_count, std::uint32_t* leaves,
                                        std::uint8_t* valid, const std::uint32_t candidate_begin,
                                        const std::uint32_t candidate_size) {
  return queue.parallel_for<Level0LeavesKernel<Spec, InitialLayout>>(
      sycl::range<1>(candidate_size), [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
    const unsigned candidate = candidate_begin + static_cast<unsigned>(id[0]);
    valid[candidate] = candidate < candidate_count[0] &&
                       level0_leaves<Spec, InitialLayout>(level0_heads, level0_tails,
                                                          refs + candidate * Spec::proof_indices,
                                                          leaves + candidate * Spec::proof_indices);
  });
}

template <typename Spec, typename InitialLayout, typename LaterLayout, typename Round1, typename Round2,
          typename Round3, typename Round4>
// Expand bounded parent trees and canonicalize recovered leaf subtrees before independent verification. With
// `round1_refs` it only writes each candidate's round-one references (Spec::proof_indices / 2 per candidate, ~0u for
// an unrecoverable one) at its index, for submit_resolve_split_tails; the recovery proper runs after that. Parent-bin
// round-two records (keeps_parent_bin) stop it one level earlier: it writes the Spec::proof_indices / 4 round-two
// references to `round1_refs` for submit_resolve_parent_bins, and submit_level0_leaves finishes.
inline sycl::event
submit_recover_root_leaves(sycl::queue& queue, const SplitRecordHead* level0_heads, const std::uint32_t* level0_tails,
                           const SplitRecordHead* round1_heads, const std::uint32_t* round1_tails, const Round2* round2,
                           const Round3* round3, const Round4* round4, const EquihashRootRecord<Spec>* roots,
                           const std::uint32_t* candidate_count, std::uint32_t* leaves, std::uint8_t* valid,
                           const std::uint32_t candidate_begin, const std::uint32_t candidate_size,
                           const std::uint32_t* resolved = nullptr, std::uint32_t* const round1_refs = nullptr) {
  return queue.parallel_for<
      RecoverRootLeavesKernel<Spec, InitialLayout, LaterLayout, Round1, Round2, Round3, Round4>>(
      sycl::range<1>(candidate_size), [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
    const unsigned candidate = candidate_begin + static_cast<unsigned>(id[0]);
    if (candidate >= candidate_count[0]) {
      valid[candidate] = 0;
      return;
    }
    std::uint32_t current[Spec::proof_indices], next[Spec::proof_indices];
    bool ok = true;
    const auto& root = roots[candidate];
    current[0] = load_collision_left<Spec, 1>(root);
    current[1] = load_collision_right<Spec, 1>(root);
    unsigned count = 2;
    if constexpr (requires { Round4::left_parent_only; }) {
      ok = expand_left_parent_round<LaterLayout, LaterLayout>(round4, resolved + 2 * candidate, current, next, count);
    } else {
      ok = ok && expand_recovery_round<LaterLayout>(round4, current, next, count);
    }
    ok = ok && expand_recovery_round<LaterLayout>(round3, current, next, count);
    if constexpr (keeps_parent_bin<Round2>) {
      constexpr unsigned refs = Spec::proof_indices / 4;
      for (unsigned i = 0; i < refs; ++i) round1_refs[candidate * refs + i] = ok ? current[i] : ~0u;
    } else {
      ok = ok && expand_recovery_round<LaterLayout>(round2, current, next, count);
      if (round1_refs != nullptr) {
        constexpr unsigned refs = Spec::proof_indices / 2;
        for (unsigned i = 0; i < refs; ++i) round1_refs[candidate * refs + i] = ok ? current[i] : ~0u;
        return;
      }
      ok = ok && expand_split_recovery_round<InitialLayout, Round1>(round1_heads, round1_tails, current, next, count);
      ok = ok && level0_leaves<Spec, InitialLayout>(level0_heads, level0_tails, current,
                                                    leaves + candidate * Spec::proof_indices);
      valid[candidate] = ok;
    }
  });
}

template <typename Spec> class HashRecoveredLeavesKernel;
template <typename Spec> class VerifyRecoveredLeavesKernel;
template <typename Spec>
// Rehash recovered leaves and verify their complete collision tree; invalid roots remain rejected.
inline sycl::event submit_verify_recovered_leaves(sycl::queue& queue, const std::uint8_t* header,
                                                  const std::uint64_t* midstate, const std::uint32_t* candidate_count,
                                                  const std::uint32_t* leaves, std::uint32_t* fields,
                                                  std::uint8_t* valid, const std::uint32_t candidate_begin,
                                                  const std::uint32_t candidate_size) {
  // Every caller's queue is in order, so the verify kernel below sees the fields this one writes.
  queue.parallel_for<HashRecoveredLeavesKernel<Spec>>(sycl::range<1>(candidate_size * Spec::proof_indices),
                                                      [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
    const unsigned local_item = static_cast<unsigned>(id[0]);
    const unsigned candidate = candidate_begin + local_item / Spec::proof_indices;
    const unsigned item = candidate * Spec::proof_indices + local_item % Spec::proof_indices;
    if (candidate >= candidate_count[0] || !valid[candidate]) return;
    Row<Spec> row{};
    row_from_index_midstate<Spec>(midstate, header, leaves[item], row);
    for (unsigned field = 0; field < Spec::rounds; ++field) fields[item * Spec::rounds + field] = row.fields[field];
  });
  return queue.parallel_for<VerifyRecoveredLeavesKernel<Spec>>(sycl::range<1>(candidate_size),
                                                               [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
    const unsigned candidate = candidate_begin + static_cast<unsigned>(id[0]);
    if (candidate >= candidate_count[0] || !valid[candidate]) return;
    const unsigned leaf_base = candidate * Spec::proof_indices;
    bool ok = pow::leaves_distinct(leaves + leaf_base, Spec::proof_indices);
    for (unsigned level = 0; ok && level < Spec::k; ++level) {
      const unsigned half = 1u << level, step = 2u * half;
      const unsigned active_fields = Spec::rounds - level;
      for (unsigned begin = 0; ok && begin < Spec::proof_indices; begin += step) {
        const unsigned left = (leaf_base + begin) * Spec::rounds;
        const unsigned right = (leaf_base + begin + half) * Spec::rounds;
        if (fields[left] != fields[right] || leaves[leaf_base + begin] >= leaves[leaf_base + begin + half]) {
          ok = false;
          break;
        }
        for (unsigned field = 0; field + 1 < active_fields; ++field)
          fields[left + field] = fields[left + field + 1] ^ fields[right + field + 1];
      }
    }
    if (ok) { ok = fields[leaf_base * Spec::rounds] == 0; }
    valid[candidate] = ok;
  });
}

} // namespace mom_equihash
