// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#pragma once

#include <cstdint>

namespace mom {

// These PoWs supply four already-keyed lanes. GPU paths select the portable SYCL rotate;
// the host verifier can use ordinary integer shifts without importing a device runtime.
template <auto Rotate, typename Word = std::uint64_t> struct SipHash {
  Word v0, v1, v2, v3;

  [[gnu::always_inline]] void round() {
    v0 = v0 + v1;
    v2 = v2 + v3;
    v1 = Rotate(v1, 13) ^ v0;
    v3 = Rotate(v3, 16) ^ v2;
    v0 = Rotate(v0, 32);
    v2 = v2 + v1;
    v0 = v0 + v3;
    v1 = Rotate(v1, 17) ^ v2;
    v3 = Rotate(v3, 21) ^ v0;
    v2 = Rotate(v2, 32);
  }

  Word value() const { return (v0 ^ v1) ^ (v2 ^ v3); }

  // Advance the live state by one nonce. Cuckoo edge blocks keep these lanes for the next nonce.
  template <unsigned Compress, unsigned Finalize>
  [[gnu::always_inline]] Word hash(Word nonce) {
    v3 = v3 ^ nonce;
    for (unsigned i = 0; i < Compress; ++i)
      round();
    v0 = v0 ^ nonce;
    v2 = v2 ^ Word{0xff};
    for (unsigned i = 0; i < Finalize; ++i)
      round();
    return value();
  }
};

// Intel GPU kernels keep the halves in separate 32-bit lanes to avoid partial-int64 additions.
struct SplitWord64 {
  std::uint32_t lo, hi;

  SplitWord64() = default;
  constexpr SplitWord64(std::uint32_t lo, std::uint32_t hi) : lo(lo), hi(hi) {}
  explicit constexpr SplitWord64(std::uint64_t value)
      : lo(static_cast<std::uint32_t>(value)), hi(static_cast<std::uint32_t>(value >> 32)) {}

  explicit constexpr operator std::uint64_t() const {
    return lo | (static_cast<std::uint64_t>(hi) << 32);
  }

  friend constexpr SplitWord64 operator+(SplitWord64 a, SplitWord64 b) {
    const std::uint32_t lo = a.lo + b.lo;
    return {lo, a.hi + b.hi + (lo < a.lo)};
  }

  friend constexpr SplitWord64 operator^(SplitWord64 a, SplitWord64 b) {
    return {a.lo ^ b.lo, a.hi ^ b.hi};
  }

  static constexpr SplitWord64 rotate_left(SplitWord64 word, unsigned bits) {
    if (bits & 32u)
      word = {word.hi, word.lo};
    const unsigned shift = bits & 31u;
    if (!shift)
      return word;
    return {(word.lo << shift) | (word.hi >> (32 - shift)),
            (word.hi << shift) | (word.lo >> (32 - shift))};
  }
};

using SplitSipHash = SipHash<SplitWord64::rotate_left, SplitWord64>;

} // namespace mom
