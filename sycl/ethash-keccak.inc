// All Keccak rotation offsets are in [1, 63]. Portable OpenCL needs the translator-safe rotate.
inline uint64_t rotateKeccakLane(uint64_t value, unsigned shift) {
#if defined(MOM_SYCL_PORTABLE_OPENCL)
  return mom_rotate(value, static_cast<uint64_t>(shift));
#else
  return (value << shift) | (value >> (64U - shift));
#endif
}

#include "keccak-f1600.inc"

// Bind the header to its 64-bit suffix (an Etchash nonce or an Octopus polynomial hash).
inline void keccak512Header(const uint8_t header[32], const uint64_t value,
                            uint32_t out[16]) {
  uint64_t state[25]{};
  for (unsigned i = 0; i < 4; ++i)
    state[i] = load64_le_dev(header + i * 8);
  state[4] = value;
  state[5] = 1; // Keccak padding starts immediately after the 40-byte input.
  state[8] = 0x8000000000000000ULL;
  keccakF1600(state);
  for (unsigned i = 0; i < 8; ++i) {
    out[i * 2] = static_cast<uint32_t>(state[i]);
    out[i * 2 + 1] = static_cast<uint32_t>(state[i] >> 32);
  }
}

// Finalize the seed and compressed dataset mix into the pool-facing proof hash.
inline void keccak256SeedMix(const uint32_t seed[16], const uint32_t mix[8],
                             uint8_t out[32]) {
  uint64_t state[25]{};
  for (unsigned i = 0; i < 8; ++i)
    state[i] = static_cast<uint64_t>(seed[i * 2]) | (static_cast<uint64_t>(seed[i * 2 + 1]) << 32);
  for (unsigned i = 0; i < 4; ++i)
    state[8 + i] =
        static_cast<uint64_t>(mix[i * 2]) | (static_cast<uint64_t>(mix[i * 2 + 1]) << 32);
  state[12] = 1; // Keccak padding after the 96-byte input.
  state[16] = 0x8000000000000000ULL;
  keccakF1600(state);
  for (unsigned i = 0; i < 4; ++i) {
    store32_le_dev(out + i * 8, static_cast<uint32_t>(state[i]));
    store32_le_dev(out + i * 8 + 4, static_cast<uint32_t>(state[i] >> 32));
  }
}
