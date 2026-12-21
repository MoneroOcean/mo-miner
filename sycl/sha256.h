// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__clang__) || defined(__GNUC__)
#define MOM_SHA256_COMPRESS_INLINE inline __attribute__((always_inline))
#else
#define MOM_SHA256_COMPRESS_INLINE inline
#endif

// AdaptiveCpp compiles host and device code in one single-source clang pass that never defines __SYCL_DEVICE_ONLY__,
// so without this its HIP and CUDA JITs keep the 64 rounds rolled with the 16 schedule words in scratch memory
// (host-only GCC builds of the same sources keep the plain loop). Unrolled,
// NexaPoW's hash and finish stages on the RX 9060 XT take 62 -> 40 ms and 42 -> 35 ms per batch.
#if defined(__SYCL_DEVICE_ONLY__) || (defined(MOM_SYCL_ADAPTIVECPP) && defined(__clang__))
#define MOM_SHA256_UNROLL _Pragma("unroll")
#else
#define MOM_SHA256_UNROLL
#endif

namespace mom_sha256 {

// Namespace-scope constants keep device round data in read-only constant storage.
inline constexpr std::uint32_t kInitialState[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
};
inline constexpr std::uint32_t kRoundConstants[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline std::uint32_t rotr(const std::uint32_t value, const unsigned bits) {
  return (value >> bits) | (value << (32u - bits));
}

// The additions of rounds()/compress(). PlainOps adds. MultiplyAddOps computes a * one + b with a run-time one (a
// kernel argument, never a compile-time constant), which device compilers cannot fold back into an add: NVIDIA then
// issues it as IMAD on the multiply-add pipe instead of IADD3 on the integer ALU pipe, which SHA-256's rotations and
// logic otherwise saturate (91% of NexaPoW's hash-stage instructions; see nexapow_sha_multiply_add_class()).
struct PlainOps {
  static std::uint32_t add(const std::uint32_t a, const std::uint32_t b) { return a + b; }
};
struct MultiplyAddOps {
  std::uint32_t one = 1;
  std::uint32_t add(const std::uint32_t a, const std::uint32_t b) const { return a * one + b; }
};

inline void init(std::uint32_t state[8]) {
  for (unsigned i = 0; i < 8; ++i) state[i] = kInitialState[i];
}

// Preserve the working state between ranges so Nexa can hash the fixed part of a job once.
template <unsigned First, unsigned Last, class Ops = PlainOps, std::size_t Words>
MOM_SHA256_COMPRESS_INLINE void rounds(const std::uint32_t state[8], std::uint32_t (&w)[Words], std::uint32_t result[8],
                                       const Ops& ops = Ops{}) {
  static_assert(First <= Last && Last <= 64 && Words >= (Last < 16 ? Last : 16));
  std::uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
  std::uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
  MOM_SHA256_UNROLL
  for (unsigned i = First; i < Last; ++i) {
    const unsigned j = i & 15u;
    if (i >= 16) {
      const std::uint32_t x = w[(j + 1u) & 15u];
      const std::uint32_t y = w[(j + 14u) & 15u];
      const std::uint32_t s0 = rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3);
      const std::uint32_t s1 = rotr(y, 17) ^ rotr(y, 19) ^ (y >> 10);
      w[j] = ops.add(w[j], ops.add(ops.add(s0, w[(j + 9u) & 15u]), s1));
    }
    const std::uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
    const std::uint32_t t1 =
        ops.add(ops.add(ops.add(ops.add(h, s1), g ^ (e & (f ^ g))), kRoundConstants[i]), w[j]);
    const std::uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
    const std::uint32_t t2 = ops.add(s0, (a & b) | (c & (a | b)));
    h = g;
    g = f;
    f = e;
    e = ops.add(d, t1);
    d = c;
    c = b;
    b = a;
    a = ops.add(t1, t2);
  }
  const std::uint32_t working[] = {a, b, c, d, e, f, g, h};
  for (unsigned i = 0; i < 8; ++i) result[i] = working[i];
}

// Compress big-endian words with a rolling schedule to keep per-work-item storage small.
template <class Ops = PlainOps>
MOM_SHA256_COMPRESS_INLINE void compress(std::uint32_t state[8], const std::uint32_t block[16],
                                         const Ops& ops = Ops{}) {
  std::uint32_t w[16];
  MOM_SHA256_UNROLL
  for (unsigned i = 0; i < 16; ++i) w[i] = block[i];
  std::uint32_t result[8];
  rounds<0, 64>(state, w, result, ops);
  for (unsigned i = 0; i < 8; ++i) state[i] += result[i];
}

inline void compressBlock(std::uint32_t state[8], const std::uint8_t block[64]) {
  std::uint32_t words[16];
  for (unsigned i = 0; i < 16; ++i) {
    words[i] = (static_cast<std::uint32_t>(block[4 * i]) << 24) | (static_cast<std::uint32_t>(block[4 * i + 1]) << 16) |
               (static_cast<std::uint32_t>(block[4 * i + 2]) << 8) | static_cast<std::uint32_t>(block[4 * i + 3]);
  }
  compress(state, words);
}

inline void output(const std::uint32_t state[8], std::uint8_t digest[32]) {
  for (unsigned i = 0; i < 8; ++i) {
    digest[4 * i] = static_cast<std::uint8_t>(state[i] >> 24);
    digest[4 * i + 1] = static_cast<std::uint8_t>(state[i] >> 16);
    digest[4 * i + 2] = static_cast<std::uint8_t>(state[i] >> 8);
    digest[4 * i + 3] = static_cast<std::uint8_t>(state[i]);
  }
}

// Device callers with known input lengths retain compile-time padding and local buffer sizing.
template <unsigned Length> inline void hashFixed(const std::uint8_t* input, std::uint8_t digest[32]) {
  constexpr std::size_t blocks = (std::size_t{Length} + 9u + 63u) / 64u;
  std::uint8_t padded[blocks * 64u]{};
  for (unsigned i = 0; i < Length; ++i) padded[i] = input[i];
  padded[Length] = 0x80;
  const std::uint64_t bits = static_cast<std::uint64_t>(Length) * 8u;
  for (unsigned i = 0; i < 8; ++i) padded[blocks * 64u - 1u - i] = static_cast<std::uint8_t>(bits >> (8u * i));
  std::uint32_t state[8];
  init(state);
  for (std::size_t offset = 0; offset < blocks * 64u; offset += 64) compressBlock(state, padded + offset);
  output(state, digest);
}

template <unsigned Length> inline void hashDoubleFixed(const std::uint8_t* input, std::uint8_t digest[32]) {
  std::uint8_t first[32];
  hashFixed<Length>(input, first);
  hashFixed<32>(first, digest);
}

class Sha256 {
public:
  Sha256() { init(state_); }

  // Successive spans form one byte stream, including when a proof field ends mid-block.
  void update(const std::uint8_t* input, std::size_t size) {
    totalBytes_ += size;
    while (size) {
      const std::size_t count = std::min(size, sizeof(buffer_) - buffered_);
      std::memcpy(buffer_ + buffered_, input, count);
      buffered_ += count;
      input += count;
      size -= count;
      if (buffered_ == sizeof(buffer_)) {
        compressBlock(state_, buffer_);
        buffered_ = 0;
      }
    }
  }

  // Finalize after the last update; callers finish each streaming state once.
  void finish(std::uint8_t digest[32]) {
    const std::uint64_t bits = totalBytes_ * 8u;
    buffer_[buffered_++] = 0x80;
    if (buffered_ > 56) {
      while (buffered_ < 64) buffer_[buffered_++] = 0;
      compressBlock(state_, buffer_);
      buffered_ = 0;
    }
    while (buffered_ < 56) buffer_[buffered_++] = 0;
    for (unsigned i = 0; i < 8; ++i) buffer_[56 + i] = static_cast<std::uint8_t>(bits >> (56u - 8u * i));
    compressBlock(state_, buffer_);
    output(state_, digest);
  }

private:
  std::uint32_t state_[8]{};
  std::uint8_t buffer_[64]{};
  std::uint64_t totalBytes_ = 0;
  std::size_t buffered_ = 0;
};

inline void hash(const std::uint8_t* input, const std::size_t size, std::uint8_t digest[32]) {
  Sha256 sha;
  sha.update(input, size);
  sha.finish(digest);
}

} // namespace mom_sha256

#undef MOM_SHA256_COMPRESS_INLINE
