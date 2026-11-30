// The caller supplies rotateKeccakLane for its host or device compiler. Octopus unrolls on NVPTX.
#ifndef MOM_KECCAK_UNROLL
#define MOM_KECCAK_UNROLL
#endif

// Apply one Keccak round with native 64-bit lanes.
inline void keccakRound(uint64_t st[25], const unsigned round) {
  static constexpr uint64_t rndc[24] = {
      0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
      0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
      0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
      0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
      0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
      0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};
  static constexpr unsigned rotc[24] = {1,  3,  6,  10, 15, 21, 28, 36, 45, 55, 2,  14,
                                        27, 41, 56, 8,  25, 43, 62, 18, 39, 61, 20, 44};
  static constexpr unsigned piln[24] = {10, 7,  11, 17, 18, 3, 5,  16, 8,  21, 24, 4,
                                        15, 23, 19, 13, 12, 2, 20, 14, 22, 9,  6,  1};

  uint64_t bc[5];
  MOM_KECCAK_UNROLL
  for (unsigned i = 0; i < 5; ++i)
    bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
  MOM_KECCAK_UNROLL
  for (unsigned i = 0; i < 5; ++i) {
    const uint64_t t = bc[(i + 4) % 5] ^ rotateKeccakLane(bc[(i + 1) % 5], 1);
    MOM_KECCAK_UNROLL
    for (unsigned j = 0; j < 25; j += 5)
      st[j + i] ^= t;
  }

  uint64_t t = st[1];
  MOM_KECCAK_UNROLL
  for (unsigned i = 0; i < 24; ++i) {
    const unsigned j = piln[i];
    bc[0] = st[j];
    st[j] = rotateKeccakLane(t, rotc[i]);
    t = bc[0];
  }

  MOM_KECCAK_UNROLL
  for (unsigned j = 0; j < 25; j += 5) {
    MOM_KECCAK_UNROLL
    for (unsigned i = 0; i < 5; ++i)
      bc[i] = st[j + i];
    MOM_KECCAK_UNROLL
    for (unsigned i = 0; i < 5; ++i)
      st[j + i] ^= (~bc[(i + 1) % 5]) & bc[(i + 2) % 5];
  }

  st[0] ^= rndc[round];
}

#undef MOM_KECCAK_UNROLL

// Run the complete 24-round native-lane permutation.
inline void keccakF1600(uint64_t st[25]) {
  for (unsigned round = 0; round < 24; ++round)
    keccakRound(st, round);
}
