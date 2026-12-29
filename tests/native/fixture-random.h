#pragma once

#include <cstdint>

// Preserve each oracle's deterministic xorshift stream, including the low-word sample of the 64-bit stream.
inline uint32_t nextWord(uint32_t& state) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

inline uint32_t nextWord(uint64_t& state) {
  state ^= state << 7;
  state ^= state >> 9;
  state ^= state << 8;
  return static_cast<uint32_t>(state);
}

// The full-width stream used for floating-point vectors has its own shift sequence.
inline uint64_t nextWord64(uint64_t& state) {
  state ^= state << 13;
  state ^= state >> 7;
  state ^= state << 17;
  return state;
}
