#pragma once

#include "host-sycl.h"

#define MOM_SYCL_KERNEL_ARGS_RESTRICT
#include "../../sycl/equihash-sycl.h"

namespace host {
// Run two buckets on CPU threads with each production record's local key width and tile size.
// Both input and output must use the same wrapping rule for the truncated bucket space.
template <typename Spec, unsigned BucketBits, unsigned Slots, unsigned TileSlots> struct TwoBuckets {
  static constexpr unsigned bucket_bits = BucketBits, bucket_count = 2;
  static constexpr unsigned local_bits = Spec::collision_bits - bucket_bits, local_bins = 1u << local_bits;
  static constexpr unsigned collision_work_group = 64, bucket_slot_capacity = Slots, tile_slots = TileSlots;
  static constexpr std::size_t slot_count = std::size_t{bucket_count} * bucket_slot_capacity;
  static constexpr std::size_t local_memory_bytes =
      local_bins * sizeof(std::uint32_t) + bucket_slot_capacity * sizeof(std::uint16_t);
  static constexpr unsigned bucket_for(const std::uint32_t field) { return (field >> local_bits) % bucket_count; }
  static constexpr unsigned local_bin(const std::uint32_t field) { return field & (local_bins - 1u); }
};
} // namespace host
