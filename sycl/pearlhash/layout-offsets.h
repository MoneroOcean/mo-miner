// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#pragma once

#include <cstddef>
#include <cstdint>

// Inverse of the CUTE SM80 K32 fragment map used by the unified rank-128 CUDA payload. Every logical 64x32 tile remains
// 2048 bytes and every destination expression is size_t so the full B operand may end exactly at 2^32 bytes.
template <bool IsA> inline size_t nvidia_vector128_offset(size_t row, size_t depth, int k) {
  const size_t lane = 4U * (row & 7U) + ((depth >> 2U) & 3U);
  const size_t word = IsA ? ((row & 63U) >> 4U) * 4U + ((depth >> 4U) & 1U) * 2U + ((row >> 3U) & 1U)
                          : (((row & 63U) >> 3U) * 2U) + ((depth >> 4U) & 1U);
  return ((row / 64U) * static_cast<size_t>(k / 32) + depth / 32U) * 2048U + (word / 4U) * 512U + lane * 16U +
         (word % 4U) * 4U + (depth & 3U);
}

// The layout of the register-direct SM 7.0 search (tensor-search.inc). Every 64-row slab of A' (64-column slab
// of B') stores K16 blocks of 64 rows x 16 depth bytes, so a lane's FP16 WMMA fragment (one row, 16 depths) is one
// 16-byte word and a warp's fragment load reads 256 contiguous bytes. The search converts each byte to an exact FP16
// value with two byte permutes and a packed subtract per pair, which needs the byte biased (stored as x ^ 0x80); up to
// rank 128 it multiplies that biased byte as an FP16 subnormal instead.
// Requires rows % 64 == 0 and K % 16 == 0; every offset is size_t so B may end exactly at 2^32 bytes.
inline size_t volta_k16_offset(size_t row, size_t depth, int k) {
  return ((row / 64U) * static_cast<size_t>(k / 16) + depth / 16U) * 1024U + (row % 64U) * 16U + depth % 16U;
}
constexpr int kVoltaK16Bias = 0x80;

// Each Volta K8 panel holds 64 rows of eight scaled FP16 operands. A row fills one 16-byte load, and a warp covers
// whole 32-byte sectors.
inline size_t volta_k8_offset(size_t row, size_t depth, int k) {
  return ((row / 64U) * static_cast<size_t>(k / 8) + depth / 8U) * 512U + (row % 64U) * 8U + depth % 8U;
}

inline uint16_t volta_half_bits(const int8_t value) {
  // Signed FP16 subnormal encoding of value * 2^-24, exact even at -128.
  return static_cast<uint16_t>(value < 0 ? 0x8000 | -static_cast<int>(value) : value);
}

// Paired K16 fragments give each wave64 lane two scalar WMMA operands in one 64-bit load.
// Row/depth are canonical matrix coordinates; both producers must use this same byte layout.
inline size_t amd_wmma_offset(size_t row, size_t depth, int k, bool packed_k16 = false) {
  const size_t fragment = (row / 16 * static_cast<size_t>(k / 32) + depth / 32) * 512U;
  if (packed_k16) return fragment + (depth & 16) * 16U + (row & 15) * 16U + (depth & 15);
  const size_t lane = (row & 15) + (depth & 12) * 4U;
  return fragment + lane * 8U + (depth & 3) + ((depth & 16) >> 2);
}
