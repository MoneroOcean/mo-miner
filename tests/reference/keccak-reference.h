#pragma once

#include "../common/rest-hash.h"
#include "vector-bytes.h"

namespace reference {

// Both digest sizes fit in one squeeze. Octopus uses the Keccak suffix (01),
// while Verthash specifies the SHA-3 suffix (06) on the same permutation.
template <std::size_t Out, class Bytes> auto keccak(const Bytes& input, byte suffix = 0x01) {
  static_assert(Out == 32 || Out == 64);
  constexpr auto rate = 200 - 2 * Out;
  KeccakState state{};
  const auto absorb = [&](const byte* block) {
    for (std::size_t i = 0; i < rate / 8; ++i) state[i] ^= load_le64(block + 8 * i);
    keccak_f(state);
  };

  std::size_t pos = 0;
  while (input.size() - pos >= rate) {
    absorb(input.data() + pos);
    pos += rate;
  }
  std::array<byte, rate> tail{};
  for (std::size_t i = pos; i < input.size(); ++i) tail[i - pos] = input[i];
  tail[input.size() - pos] = suffix;
  tail.back() |= 0x80;
  absorb(tail.data());

  std::array<byte, Out> digest{};
  for (std::size_t i = 0; i < Out / 8; ++i) store_le(digest.data() + i * 8, state[i]);
  return digest;
}

} // namespace reference
