#pragma once

// Scalar test primitives only. The references supply their own domain padding, layouts
// and vectors and must stay independent of the miner and its device implementations.
#include <array>
#include <cstddef>
#include <cstdint>

namespace reference {

inline std::uint64_t load_le64(const std::uint8_t* p) {
  std::uint64_t value = 0;
  for (unsigned i = 0; i < 8; ++i) value |= std::uint64_t(p[i]) << (8 * i);
  return value;
}

inline std::uint64_t rotl(std::uint64_t x, unsigned n) { return n == 0 ? x : (x << n) | (x >> (64U - n)); }

using KeccakState = std::array<std::uint64_t, 25>;

inline void keccak_f(KeccakState& a) {
  static constexpr std::array<std::uint64_t, 24> rc{{
      0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL, 0x000000000000808bULL,
      0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL, 0x0000000000000088ULL,
      0x0000000080008009ULL, 0x000000008000000aULL, 0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
      0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
      0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL,
  }};
  static constexpr std::array<unsigned, 25> rho{{
      0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
  }};
  for (std::uint64_t round_constant : rc) {
    std::array<std::uint64_t, 5> c{}, d{};
    std::array<std::uint64_t, 25> b{};
    for (std::size_t x = 0; x < 5; ++x) c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
    for (std::size_t x = 0; x < 5; ++x) d[x] = c[(x + 4) % 5] ^ rotl(c[(x + 1) % 5], 1);
    for (std::size_t y = 0; y < 5; ++y)
      for (std::size_t x = 0; x < 5; ++x) a[x + 5 * y] ^= d[x];
    for (std::size_t y = 0; y < 5; ++y)
      for (std::size_t x = 0; x < 5; ++x) b[y + 5 * ((2 * x + 3 * y) % 5)] = rotl(a[x + 5 * y], rho[x + 5 * y]);
    for (std::size_t y = 0; y < 5; ++y)
      for (std::size_t x = 0; x < 5; ++x)
        a[x + 5 * y] = b[x + 5 * y] ^ ((~b[(x + 1) % 5 + 5 * y]) & b[(x + 2) % 5 + 5 * y]);
    a[0] ^= round_constant;
  }
}

struct SipHashState {
  std::uint64_t v0, v1, v2, v3;

  void round() {
    v0 += v1;
    v1 = rotl(v1, 13);
    v1 ^= v0;
    v0 = rotl(v0, 32);
    v2 += v3;
    v3 = rotl(v3, 16);
    v3 ^= v2;
    v0 += v3;
    v3 = rotl(v3, 21);
    v3 ^= v0;
    v2 += v1;
    v1 = rotl(v1, 17);
    v1 ^= v2;
    v2 = rotl(v2, 32);
  }

  // Both oracles continue from the updated state. C30 uses SipHash-4-8 and Octopus uses 2-4.
  void absorb(std::uint64_t nonce, unsigned compression, unsigned finalization) {
    v3 ^= nonce;
    for (unsigned i = 0; i < compression; ++i) round();
    v0 ^= nonce;
    v2 ^= 0xff;
    for (unsigned i = 0; i < finalization; ++i) round();
  }

  std::uint64_t value() const { return v0 ^ v1 ^ v2 ^ v3; }
};

} // namespace reference
