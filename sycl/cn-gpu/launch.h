// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

inline constexpr unsigned cn_gpu_lanes_per_hash = 16, cn_gpu_scratchpad_bytes = 2U << 20;

// Keep a required OpenCL transport first; unknown/mixed widths retain the portable L0 path.
inline constexpr const char* cn_gpu_intel_backend(const bool needs_opencl, const bool all_native_width8) {
  return needs_opencl ? "sycl-opencl" : all_native_width8 ? "sycl-native" : "sycl-l0";
}

// Zero means invalid: rounding UINT_MAX to an even batch would wrap to zero.
inline constexpr unsigned cn_gpu_padded_batch(const unsigned batch) {
  return batch && batch != std::numeric_limits<unsigned>::max() ? (batch + 1U) & ~1U : 0U;
}

// Clamp requested/default batches to even global-memory and individual-allocation budgets.
inline constexpr unsigned cn_gpu_intel_level_zero_batch(const unsigned compute_units, const bool native_width8,
                                                        const uint64_t global_mem, const uint64_t max_alloc,
                                                        const unsigned requested_batch = 0) {
  constexpr uint64_t reserve = 512ULL << 20;
  constexpr uint64_t bytes_per_hash = cn_gpu_scratchpad_bytes + 200 + 135 + 32;
  if (!compute_units || global_mem <= reserve || !max_alloc) return 0;

  // Budget every padded hash, not just its scratchpad; reported free memory is not reliable here.
  const uint64_t capacity =
      std::min(std::min((global_mem - reserve) / bytes_per_hash, max_alloc / cn_gpu_scratchpad_bytes),
               static_cast<uint64_t>(std::numeric_limits<unsigned>::max() - 1U));
  const unsigned even_capacity = static_cast<unsigned>(capacity) & ~1U;
  const uint64_t default_batch =
      std::max<uint64_t>(8, (static_cast<uint64_t>(compute_units) * (native_width8 ? 8U : 3U)) & ~7ULL);
  return static_cast<unsigned>(std::min<uint64_t>(requested_batch ? requested_batch : default_batch, even_capacity));
}

// A validated width-8 launch contains one hash team; the portable shape contains two.
inline constexpr unsigned cn_gpu_recurrence_group_size(const bool native_width8) {
  return cn_gpu_lanes_per_hash * (native_width8 ? 1U : 2U);
}

// The validated, even batch needs two AES rows unless it divides into four-row groups.
inline constexpr unsigned cn_gpu_aes_group_rows(const unsigned padded_batch) {
  return padded_batch % 4U == 0 ? 4U : 2U;
}

// Rows per work-group of the bank-replicated AES table (nvidia-features.h cn_gpu_banked_aes), which only batches of
// whole groups take.
inline constexpr unsigned cn_gpu_banked_rows = 64;

// A memory-bound default batch in whole 64-row groups, so the AES kernel runs four-row groups (or the banked table)
// instead of two-row ones: RTX 4060 Ti 8 GB, four tables, 2925 hashes 3.40 KH/s against 2880 at 3.60. Bounds under
// one group are kept.
inline constexpr unsigned cn_gpu_whole_aes_groups(const unsigned batch) {
  return batch >= cn_gpu_banked_rows ? batch / cn_gpu_banked_rows * cn_gpu_banked_rows : batch;
}
