R"MOM_PEARL(
constexpr int kTranscriptWords = 16;

// Reorder full CTA grids in 16-row groups so neighbouring blocks reuse A and B through L2.
// Leave incomplete grids at their launch coordinates for the caller's tail policy.
__device__ __forceinline__ bool swizzle_full_grid(int& block_m, int& block_n,
                                                  int grid_m, int grid_n, int swizzle_n) {
  constexpr int swizzle_m = 16;
  if (grid_m % swizzle_m != 0 || grid_n % swizzle_n != 0)
    return false;
  const int linear = block_n * grid_m + block_m;
  const int supertile = linear / (swizzle_m * swizzle_n);
  const int local = linear % (swizzle_m * swizzle_n);
  const int supertiles_n = grid_n / swizzle_n;
  block_m = (supertile / supertiles_n) * swizzle_m + local / swizzle_n;
  block_n = (supertile % supertiles_n) * swizzle_n + local % swizzle_n;
  return true;
}

// Mirrors the host Result layout in matrix.inc: up to four distinct winning tiles per attempt.
constexpr int kPearlHashWinners = 4;
struct PearlHashWinner {
  uint32_t row;
  uint32_t col;
  unsigned char jackpot[32];
};
struct PearlHashResult {
  int found;
  uint32_t seed;
  uint32_t chk;
  PearlHashWinner winners[kPearlHashWinners];
};

__device__ __forceinline__ uint32_t load32(const unsigned char* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
         (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

__device__ __forceinline__ uint32_t rotr32(uint32_t x, int n) {
  return (x >> n) | (x << (32 - n));
}

// BLAKE3 quarter-round on state words a,b,c,d with message words x,y (32-bit wraparound).
__device__ __forceinline__ void b3_g(uint32_t* s, int a, int b, int c, int d,
                                     uint32_t x, uint32_t y) {
  s[a] += s[b] + x;
  s[d] = rotr32(s[d] ^ s[a], 16);
  s[c] += s[d];
  s[b] = rotr32(s[b] ^ s[c], 12);
  s[a] += s[b] + y;
  s[d] = rotr32(s[d] ^ s[a], 8);
  s[c] += s[d];
  s[b] = rotr32(s[b] ^ s[c], 7);
}

// One BLAKE3 round; the caller permutes msg between rounds.
__device__ __forceinline__ void b3_round(uint32_t* s, const uint32_t* msg) {
  b3_g(s, 0, 4, 8, 12, msg[0], msg[1]);
  b3_g(s, 1, 5, 9, 13, msg[2], msg[3]);
  b3_g(s, 2, 6, 10, 14, msg[4], msg[5]);
  b3_g(s, 3, 7, 11, 15, msg[6], msg[7]);
  b3_g(s, 0, 5, 10, 15, msg[8], msg[9]);
  b3_g(s, 1, 6, 11, 12, msg[10], msg[11]);
  b3_g(s, 2, 7, 8, 13, msg[12], msg[13]);
  b3_g(s, 3, 4, 9, 14, msg[14], msg[15]);
}

// Debug-only position-salted checksum of one transcript, summed across the launch when
// MOM_PEARLHASH_CHK is set. It is not part of consensus.
__device__ __forceinline__ uint32_t tile_mix(uint32_t row, uint32_t col,
                                              const uint32_t* transcript) {
  uint32_t h = row * 2654435761u + col * 2246822519u + 0x9e3779b9u;
#pragma unroll
  for (int word = 0; word < kTranscriptWords; ++word)
    h = (h ^ transcript[word]) * 16777619u + uint32_t(word);
  return h;
}

// Compress the canonical 64-byte transcript and compare its little-endian jackpot inclusively.
__device__ __forceinline__ bool transcript_wins(uint32_t* state, uint32_t* message,
                                                 const unsigned char* key, const unsigned char* target) {
#pragma unroll
  for (int i = 0; i < 8; ++i)
    state[i] = load32(key + i * 4);
  state[8] = 0x6a09e667u;
  state[9] = 0xbb67ae85u;
  state[10] = 0x3c6ef372u;
  state[11] = 0xa54ff53au;
  state[12] = 0;
  state[13] = 0;
  state[14] = 64;
  state[15] = 27; // KEYED_HASH | CHUNK_START | CHUNK_END | ROOT
  constexpr int permutation[16] =
      {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
#pragma unroll
  for (int round = 0; round < 7; ++round) {
    b3_round(state, message);
    if (round != 6) {
      uint32_t permuted[16];
#pragma unroll
      for (int i = 0; i < 16; ++i)
        permuted[i] = message[permutation[i]];
#pragma unroll
      for (int i = 0; i < 16; ++i)
        message[i] = permuted[i];
    }
  }

  bool wins = true;
#pragma unroll
  for (int i = 7; i >= 0; --i) {
    const uint32_t jackpot = state[i] ^ state[i + 8];
    const uint32_t bound = load32(target + i * 4);
    if (jackpot != bound) {
      wins = jackpot < bound;
      break;
    }
  }

  return wins;
}

// Both layouts report physical proof coordinates and the original, unpermuted transcript.
__device__ __forceinline__ void record_tile(const uint32_t* transcript_words, const uint32_t* state,
                                            bool wins, PearlHashResult* result, uint32_t seed,
                                            uint32_t row, uint32_t col, int debug_checksum) {
  if (debug_checksum)
    atomicAdd(&result->chk, tile_mix(row, col, transcript_words));
  // Every distinct winning tile is a pool share; claim a slot rather than only the first win.
  if (wins) {
    const int slot = atomicAdd(&result->found, 1);
    if (slot < kPearlHashWinners) {
      PearlHashWinner& winner = result->winners[slot];
      result->seed = seed;
      winner.row = row;
      winner.col = col;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint32_t word = state[i] ^ state[i + 8];
        winner.jackpot[i * 4] = static_cast<unsigned char>(word);
        winner.jackpot[i * 4 + 1] = static_cast<unsigned char>(word >> 8);
        winner.jackpot[i * 4 + 2] = static_cast<unsigned char>(word >> 16);
        winner.jackpot[i * 4 + 3] = static_cast<unsigned char>(word >> 24);
      }
    }
  }
}
)MOM_PEARL"
