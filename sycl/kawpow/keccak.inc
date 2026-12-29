// Apply one 32-bit Keccak-f800 round used by the seal.
inline void keccak_f800_round_dev(uint32_t st[25], const unsigned round) {
  static constexpr uint32_t rndc[22] = {0x00000001, 0x00008082, 0x0000808a, 0x80008000, 0x0000808b, 0x80000001,
                                        0x80008081, 0x00008009, 0x0000008a, 0x00000088, 0x80008009, 0x8000000a,
                                        0x8000808b, 0x0000008b, 0x00008089, 0x00008003, 0x00008002, 0x00000080,
                                        0x0000800a, 0x8000000a, 0x80008081, 0x00008080};
  static constexpr uint32_t rotc[24] = {1,  3,  6,  10, 15, 21, 28, 36, 45, 55, 2,  14,
                                        27, 41, 56, 8,  25, 43, 62, 18, 39, 61, 20, 44};
  static constexpr uint32_t piln[24] = {10, 7,  11, 17, 18, 3, 5,  16, 8,  21, 24, 4,
                                        15, 23, 19, 13, 12, 2, 20, 14, 22, 9,  6,  1};

  uint32_t bc[5];
  for (unsigned i = 0; i < 5; ++i) { bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20]; }
  for (unsigned i = 0; i < 5; ++i) {
    const uint32_t t = bc[(i + 4) % 5] ^ rotl32_dev(bc[(i + 1) % 5], 1);
    for (unsigned j = 0; j < 25; j += 5) st[j + i] ^= t;
  }

  uint32_t t = st[1];
  for (unsigned i = 0; i < 24; ++i) {
    const uint32_t j = piln[i];
    bc[0] = st[j];
    st[j] = rotl32_dev(t, rotc[i]);
    t = bc[0];
  }

  for (unsigned j = 0; j < 25; j += 5) {
    for (unsigned i = 0; i < 5; ++i) bc[i] = st[j + i];
    for (unsigned i = 0; i < 5; ++i) st[j + i] ^= (~bc[(i + 1) % 5]) & bc[(i + 2) % 5];
  }
  st[0] ^= rndc[round];
}

// Run the 22-round seal permutation, distinct from 24-round Keccak-f1600.
inline void keccak_f800_dev(uint32_t st[25]) {
  for (unsigned round = 0; round < 22; ++round) keccak_f800_round_dev(st, round);
}

// `regs` is the active per-lane register count (32, or MeowPoW's 16); `mix` is sized at the 32-reg max by the caller.
// UNROLL fully unrolls the fill, so the AdaptiveCpp search keeps mix in registers instead of a 128-byte stack frame.
template <bool UNROLL = false>
inline void fill_mix_dev(const uint32_t seed0, const uint32_t seed1, const uint32_t lane, uint32_t* mix,
                         const uint32_t regs) {
  uint32_t fnv_hash = FNV_OFFSET_BASIS;
  Kiss99 st{};
  st.z = fnv1a(fnv_hash, seed0);
  st.w = fnv1a(fnv_hash, seed1);
  st.jsr = fnv1a(fnv_hash, lane);
  st.jcong = fnv1a(fnv_hash, lane);

  if constexpr (UNROLL) {
#pragma unroll
    for (unsigned i = 0; i < regs; ++i) mix[i] = kiss99(st);
  } else {
    for (unsigned i = 0; i < regs; ++i) mix[i] = kiss99(st);
  }
}
