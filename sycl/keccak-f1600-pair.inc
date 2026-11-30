// Paired 32-bit lanes for the Etchash and ProgPoW DAG kernels.
struct Uint2 {
  uint32_t x;
  uint32_t y;
};

inline Uint2 operator^(const Uint2 a, const Uint2 b) {
  return {a.x ^ b.x, a.y ^ b.y};
}

inline Uint2 operator&(const Uint2 a, const Uint2 b) {
  return {a.x & b.x, a.y & b.y};
}

inline Uint2 operator~(const Uint2 a) {
  return {~a.x, ~a.y};
}

inline Uint2& operator^=(Uint2& a, const Uint2 b) {
  a.x ^= b.x;
  a.y ^= b.y;
  return a;
}

// Scatter a 64-bit lane held as a Uint2 into two little-endian 32-bit words.
inline void store_pair_words_dev(uint32_t* const out, const unsigned lane, const Uint2 value) {
  out[lane * 2] = value.x;
  out[lane * 2 + 1] = value.y;
}

// Rotate a split lane with explicit zero and half-word shift handling.
inline Uint2 rotl64_pair_dev(const Uint2 value, const unsigned shift) {
  const unsigned s = shift & 63U;
  if (s == 0)
    return value;
  if (s < 32) {
    return {(value.x << s) | (value.y >> (32U - s)),
            (value.y << s) | (value.x >> (32U - s))};
  }
  if (s == 32)
    return {value.y, value.x};
  return {(value.y << (s - 32U)) | (value.x >> (64U - s)),
          (value.x << (s - 32U)) | (value.y >> (64U - s))};
}

// Read chi from a row snapshot to prevent in-place input corruption.
inline void keccakf1600_pair_chi_dev(Uint2 st[25], const unsigned row, const Uint2 t[25]) {
  st[row + 0] = t[row + 0] ^ ((~t[row + 1]) & t[row + 2]);
  st[row + 1] = t[row + 1] ^ ((~t[row + 2]) & t[row + 3]);
  st[row + 2] = t[row + 2] ^ ((~t[row + 3]) & t[row + 4]);
  st[row + 3] = t[row + 3] ^ ((~t[row + 4]) & t[row + 0]);
  st[row + 4] = t[row + 4] ^ ((~t[row + 0]) & t[row + 1]);
}

// Apply one Keccak round to paired 32-bit lanes.
inline void keccakf1600_pair_round_dev(Uint2 st[25], const unsigned round) {
  static constexpr Uint2 rndc[24] = {
      {0x00000001, 0x00000000}, {0x00008082, 0x00000000}, {0x0000808a, 0x80000000},
      {0x80008000, 0x80000000}, {0x0000808b, 0x00000000}, {0x80000001, 0x00000000},
      {0x80008081, 0x80000000}, {0x00008009, 0x80000000}, {0x0000008a, 0x00000000},
      {0x00000088, 0x00000000}, {0x80008009, 0x00000000}, {0x8000000a, 0x00000000},
      {0x8000808b, 0x00000000}, {0x0000008b, 0x80000000}, {0x00008089, 0x80000000},
      {0x00008003, 0x80000000}, {0x00008002, 0x80000000}, {0x00000080, 0x80000000},
      {0x0000800a, 0x00000000}, {0x8000000a, 0x80000000}, {0x80008081, 0x80000000},
      {0x00008080, 0x80000000}, {0x80000001, 0x00000000}, {0x80008008, 0x80000000}};

  Uint2 t[25];
  Uint2 u;

  t[0] = st[0] ^ st[5] ^ st[10] ^ st[15] ^ st[20];
  t[1] = st[1] ^ st[6] ^ st[11] ^ st[16] ^ st[21];
  t[2] = st[2] ^ st[7] ^ st[12] ^ st[17] ^ st[22];
  t[3] = st[3] ^ st[8] ^ st[13] ^ st[18] ^ st[23];
  t[4] = st[4] ^ st[9] ^ st[14] ^ st[19] ^ st[24];

  u = t[4] ^ rotl64_pair_dev(t[1], 1);
  st[0] ^= u;
  st[5] ^= u;
  st[10] ^= u;
  st[15] ^= u;
  st[20] ^= u;
  u = t[0] ^ rotl64_pair_dev(t[2], 1);
  st[1] ^= u;
  st[6] ^= u;
  st[11] ^= u;
  st[16] ^= u;
  st[21] ^= u;
  u = t[1] ^ rotl64_pair_dev(t[3], 1);
  st[2] ^= u;
  st[7] ^= u;
  st[12] ^= u;
  st[17] ^= u;
  st[22] ^= u;
  u = t[2] ^ rotl64_pair_dev(t[4], 1);
  st[3] ^= u;
  st[8] ^= u;
  st[13] ^= u;
  st[18] ^= u;
  st[23] ^= u;
  u = t[3] ^ rotl64_pair_dev(t[0], 1);
  st[4] ^= u;
  st[9] ^= u;
  st[14] ^= u;
  st[19] ^= u;
  st[24] ^= u;

  t[0] = st[0];
  t[10] = rotl64_pair_dev(st[1], 1);
  t[20] = rotl64_pair_dev(st[2], 62);
  t[5] = rotl64_pair_dev(st[3], 28);
  t[15] = rotl64_pair_dev(st[4], 27);

  t[16] = rotl64_pair_dev(st[5], 36);
  t[1] = rotl64_pair_dev(st[6], 44);
  t[11] = rotl64_pair_dev(st[7], 6);
  t[21] = rotl64_pair_dev(st[8], 55);
  t[6] = rotl64_pair_dev(st[9], 20);

  t[7] = rotl64_pair_dev(st[10], 3);
  t[17] = rotl64_pair_dev(st[11], 10);
  t[2] = rotl64_pair_dev(st[12], 43);
  t[12] = rotl64_pair_dev(st[13], 25);
  t[22] = rotl64_pair_dev(st[14], 39);

  t[23] = rotl64_pair_dev(st[15], 41);
  t[8] = rotl64_pair_dev(st[16], 45);
  t[18] = rotl64_pair_dev(st[17], 15);
  t[3] = rotl64_pair_dev(st[18], 21);
  t[13] = rotl64_pair_dev(st[19], 8);

  t[14] = rotl64_pair_dev(st[20], 18);
  t[24] = rotl64_pair_dev(st[21], 2);
  t[9] = rotl64_pair_dev(st[22], 61);
  t[19] = rotl64_pair_dev(st[23], 56);
  t[4] = rotl64_pair_dev(st[24], 14);

  keccakf1600_pair_chi_dev(st, 0, t);
  st[0] ^= rndc[round];
  keccakf1600_pair_chi_dev(st, 5, t);
  keccakf1600_pair_chi_dev(st, 10, t);
  keccakf1600_pair_chi_dev(st, 15, t);
  keccakf1600_pair_chi_dev(st, 20, t);
}

// IGC 2.36.3 miscompiles this permutation when inlined into the Xe2 DAG loop.
// The separately probed Etchash search may inline the rounds; DAG generation always uses this entry.
#if !defined(__NVPTX__)
__attribute__((noinline))
#endif
inline void keccakf1600_pair_dev(Uint2 st[25]) {
  for (unsigned round = 0; round < 24; ++round)
    keccakf1600_pair_round_dev(st, round);
}

// Hash one DAG node in place with legacy Keccak padding.
inline void keccak_512_words_dev(uint32_t words[16]) {
  Uint2 st[25]{};
  for (unsigned i = 0; i < 8; ++i)
    st[i] = {words[i * 2], words[i * 2 + 1]};
  st[8] = {0x00000001, 0x80000000};
  keccakf1600_pair_dev(st);
  for (unsigned i = 0; i < 8; ++i)
    store_pair_words_dev(words, i, st[i]);
}
