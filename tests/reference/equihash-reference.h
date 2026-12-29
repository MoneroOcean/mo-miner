#pragma once

// CPU reference code for the Zclassic and Bitcoin Gold vectors.
// Keep the oracle independent of the production Equihash implementation.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include "../common/rest-hash.h"
#include "vector-bytes.h"

namespace equihash_reference {

inline constexpr std::uint64_t BLAKE2B_IV[8] = {
    0x6a09e667f3bcc908ull, 0xbb67ae8584caa73bull, 0x3c6ef372fe94f82bull, 0xa54ff53a5f1d36f1ull,
    0x510e527fade682d1ull, 0x9b05688c2b3e6c1full, 0x1f83d9abfb41bd6bull, 0x5be0cd19137e2179ull,
};

inline constexpr std::uint8_t BLAKE2B_SIGMA[10][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4}, {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
    {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13}, {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
    {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11}, {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
    {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5}, {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
};

using reference::from_hex;

inline std::uint64_t rotate_right(const std::uint64_t x, const unsigned amount) {
  return (x >> amount) | (x << (64 - amount));
}

inline void mix(std::uint64_t& a, std::uint64_t& b, std::uint64_t& c, std::uint64_t& d, const std::uint64_t x,
                const std::uint64_t y) {
  a = a + b + x;
  d = rotate_right(d ^ a, 32);
  c += d;
  b = rotate_right(b ^ c, 24);
  a = a + b + y;
  d = rotate_right(d ^ a, 16);
  c += d;
  b = rotate_right(b ^ c, 63);
}

inline void compress(std::uint64_t h[8], const std::uint8_t block[128], const std::uint64_t count, const bool last) {
  std::uint64_t m[16], v[16];
  for (unsigned i = 0; i < 16; ++i) { m[i] = reference::load_le64(block + 8 * i); }
  for (unsigned i = 0; i < 8; ++i) {
    v[i] = h[i];
    v[i + 8] = BLAKE2B_IV[i];
  }
  v[12] ^= count;
  if (last) { v[14] ^= 0xffffffffffffffffull; }
  for (unsigned round = 0; round < 12; ++round) {
    const std::uint8_t* s = BLAKE2B_SIGMA[round % 10];
    mix(v[0], v[4], v[8], v[12], m[s[0]], m[s[1]]);
    mix(v[1], v[5], v[9], v[13], m[s[2]], m[s[3]]);
    mix(v[2], v[6], v[10], v[14], m[s[4]], m[s[5]]);
    mix(v[3], v[7], v[11], v[15], m[s[6]], m[s[7]]);
    mix(v[0], v[5], v[10], v[15], m[s[8]], m[s[9]]);
    mix(v[1], v[6], v[11], v[12], m[s[10]], m[s[11]]);
    mix(v[2], v[7], v[8], v[13], m[s[12]], m[s[13]]);
    mix(v[3], v[4], v[9], v[14], m[s[14]], m[s[15]]);
  }
  for (unsigned i = 0; i < 8; ++i) { h[i] ^= v[i] ^ v[i + 8]; }
}

template <std::size_t HashLength>
std::array<std::uint8_t, HashLength> hash_index(const std::array<std::uint8_t, 140>& header, const std::uint32_t index,
                                                const char (&prefix)[9], const std::uint32_t n, const std::uint32_t k) {
  static_assert(HashLength > 0 && HashLength <= 64, "invalid BLAKE2b digest length");
  std::uint8_t parameter[64] = {};
  parameter[0] = HashLength;
  parameter[2] = 1;
  parameter[3] = 1;
  // Equihash personalization is the eight-byte prefix followed by LE32(n) and LE32(k).
  std::memcpy(parameter + 48, prefix, 8);
  reference::store_le(parameter + 56, n);
  reference::store_le(parameter + 60, k);

  std::uint64_t h[8];
  for (unsigned i = 0; i < 8; ++i) { h[i] = BLAKE2B_IV[i] ^ reference::load_le64(parameter + 8 * i); }

  compress(h, header.data(), 128, false);
  std::uint8_t block[128]{};
  std::memcpy(block, header.data() + 128, 12);
  reference::store_le(block + 12, index);
  compress(h, block, 144, true);

  std::array<std::uint8_t, HashLength> digest{};
  std::uint8_t full_digest[64];
  for (unsigned i = 0; i < 8; ++i) { reference::store_le(full_digest + 8 * i, h[i]); }
  for (unsigned i = 0; i < HashLength; ++i) { digest[i] = full_digest[i]; }
  return digest;
}

template <std::size_t Count, unsigned Bits, std::size_t Bytes>
std::array<std::uint32_t, Count> decode_indices(const std::array<std::uint8_t, Bytes>& solution) {
  static_assert(Bits > 0 && Bits <= 32 && Count * Bits == Bytes * 8, "invalid packed index layout");
  std::array<std::uint32_t, Count> indices{};
  for (std::size_t i = 0; i < Count; ++i) {
    std::uint32_t value = 0;
    for (unsigned bit = 0; bit < Bits; ++bit) {
      const std::size_t position = i * Bits + bit;
      value = (value << 1) | ((solution[position / 8] >> (7 - position % 8)) & 1u);
    }
    indices[i] = value;
  }
  return indices;
}

constexpr std::uint32_t load24_le(const std::uint8_t* p) {
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16);
}

// Both vectors use 24-bit collision words and 25-bit indices. The prefix is supplied by each test.
using Header = std::array<std::uint8_t, 140>;

template <unsigned N, unsigned K> struct Scheme {
  static_assert(N % (K + 1) == 0 && N / (K + 1) == 24, "expected 24-bit collision words");
  static constexpr unsigned count = 1u << K, segment = N / 8, per_hash = 512 / N;
  static constexpr unsigned hash_length = per_hash * segment, solution_length = count * 25 / 8;
  using Solution = std::array<std::uint8_t, solution_length>;
  const char (&prefix)[9];

  auto digest(const Header& header, std::uint32_t index) const {
    return hash_index<hash_length>(header, index, prefix, N, K);
  }

  bool verify(const Header& header, const Solution& solution) const {
    const auto indices = decode_indices<count, 25>(solution);
    std::array<std::array<std::uint32_t, K + 1>, count> rows{};
    for (unsigned i = 0; i < count; ++i) {
      const auto index = indices[i];
      if (std::find(indices.begin(), indices.begin() + i, index) != indices.begin() + i) return false;
      const auto bytes = digest(header, index / per_hash);
      const auto* start = bytes.data() + (index % per_hash) * segment;
      for (unsigned j = 0; j <= K; ++j) rows[i][j] = load24_le(start + 3 * j);
    }

    // Reduce each pair at its leftmost leaf. Earlier levels have already cancelled,
    // so the original indices still identify the first leaf of each subtree.
    for (unsigned level = 0; level < K; ++level) {
      const unsigned half = 1u << level;
      for (unsigned left = 0; left < count; left += 2 * half) {
        const unsigned right = left + half;
        if (indices[left] >= indices[right] || rows[left][level] != rows[right][level]) return false;
        for (unsigned j = level + 1; j <= K; ++j) rows[left][j] ^= rows[right][j];
      }
    }
    return rows[0][K] == 0;
  }
};

} // namespace equihash_reference
