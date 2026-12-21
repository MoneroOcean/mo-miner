
// ---- BeamHash III parameters (beamHashIII.h) ----
constexpr unsigned WORK_BIT_SIZE = 448;
constexpr unsigned COLLISION_BIT_SIZE = 24;
constexpr unsigned NUM_ROUNDS = 5;                      // Wagner k=5 -> 2^5 = 32 leaves
constexpr unsigned NUM_LEAVES = 1u << NUM_ROUNDS;       // 32
constexpr unsigned INDEX_BITS = COLLISION_BIT_SIZE + 1; // 25-bit indices (index space 2^25)
constexpr uint32_t INDEX_SPACE_BITS = 25;
constexpr uint64_t NUM_ENTRIES = 1ull << INDEX_SPACE_BITS; // 2^25 leaves

constexpr unsigned WORK_WORDS = 7; // 448 bits = 7 u64 words (w[0] = least-significant)

// blob layout (host-side, passed in `input`): prework(32) || nonce(8) || extranonce(4) = 44 bytes.
constexpr unsigned PREWORK_BYTES = 32;
constexpr unsigned NONCE_BYTES = 8;
constexpr unsigned EXTRANONCE_BYTES = 4;
constexpr unsigned BLOB_BYTES = PREWORK_BYTES + NONCE_BYTES + EXTRANONCE_BYTES; // 44

// Generation-validation dump: the first BEAMHASH3_TEST_ROWS leaves' raw 448-bit rows, 7 LE u64 words each.
constexpr unsigned BEAMHASH3_TEST_ROWS = 64;
constexpr unsigned ROW_BYTES = WORK_WORDS * 8; // 56
static_assert(BEAMHASH3_TEST_ROWS * ROW_BYTES <= SMALL_BLOB_SOL_LEN, "generation dump must fit the small-blob buffer");

// ===========================================================================================
// SipHash-2-4 (device + host). prePow[0..3] are v0..v3 directly (already xored into the magic by the
// blake2b output, per beam). nonce = the 64-bit counter (index<<3)+i. Mirrors the JS oracle exactly.
// ===========================================================================================
inline uint64_t rotl64(uint64_t x, unsigned b) { return mom_rotate(x, static_cast<uint64_t>(b)); }

#if defined(MOM_BEAMHASH3_INTEL_PAIR32)
inline mom::SplitSipHash beam_split_key(const uint64_t prePow[4]) {
  return {mom::SplitWord64{prePow[0]}, mom::SplitWord64{prePow[1]}, mom::SplitWord64{prePow[2]},
          mom::SplitWord64{prePow[3]}};
}

// Each leaf hashes offsets 0..6 from a fresh copy of the key. The three low bits are free.
inline mom::SplitWord64 beam_leaf_word(mom::SplitSipHash state, uint32_t index, unsigned offset) {
  return state.hash<2, 4>({(index << 3) | offset, index >> 29});
}
#endif

// =========================================================================================== StepElem on the device: a
// row carries WORK_WORDS u64 work bits (w[0]=LSB) + an index tree. The index tree at level L holds 2^L indices
// (lowest-index-first within each merge). For applyMix we only ever need the FIRST padNum (<=9) indices of the tree.
// ===========================================================================================

// makeLeaf: workBits word i = siphash24(prePow, (index<<3)+i). indexTree=[index].
// Build the 448-bit Beam leaf work from its SipHash index-derived nonce sequence. Unrolled is the NVPTX form below for
// a compiler that does not define __NVPTX__: AdaptiveCpp's CUDA worker.
template <bool Unrolled = false>
inline void make_leaf(const uint64_t prePow[4], uint32_t index, uint64_t w[WORK_WORDS]) {
#if defined(MOM_BEAMHASH3_INTEL_PAIR32)
  const auto key = beam_split_key(prePow);
  for (unsigned i = 0; i < WORK_WORDS; ++i) w[i] = static_cast<uint64_t>(beam_leaf_word(key, index, i));
#else
  const uint64_t base = ((uint64_t)index << 3);
  if constexpr (Unrolled) {
#pragma unroll
    for (unsigned i = 0; i < WORK_WORDS; ++i)
      w[i] = DeviceSipHash{prePow[0], prePow[1], prePow[2], prePow[3]}.hash<2, 4>(base + i);
    return;
  }
#if defined(__NVPTX__)
  // Unrolled, the seven words drop the loop's register moves and the work array's local memory: RTX 5060 Ti seed
  // 7.17 -> 6.68 ms (the seed is ALU-bound; SHF and LOP3 issue at half rate on SM 12.0).
#pragma unroll
#endif
  for (unsigned i = 0; i < WORK_WORDS; ++i)
    w[i] = DeviceSipHash{prePow[0], prePow[1], prePow[2], prePow[3]}.hash<2, 4>(base + i);
#endif
}

// 448-bit right shift by COLLISION_BIT_SIZE (24) across WORK_WORDS u64 words, then mask to remLen bits.
// XOR child work and discard the collision prefix before the next mixing stage.
inline void merge_workbits(const uint64_t a[WORK_WORDS], const uint64_t b[WORK_WORDS], unsigned remLen,
                           uint64_t out[WORK_WORDS]) {
  uint64_t x[WORK_WORDS];
  for (unsigned i = 0; i < WORK_WORDS; ++i) x[i] = a[i] ^ b[i];
  // shift right by 24 bits (logical, 448-bit).
  constexpr unsigned SH = COLLISION_BIT_SIZE; // 24
  for (unsigned i = 0; i < WORK_WORDS; ++i) {
    uint64_t lo = x[i] >> SH, hi = (i + 1 < WORK_WORDS) ? (x[i + 1] << (64 - SH)) : 0ull;
    out[i] = lo | hi;
  }
  // mask to low remLen bits.
  for (unsigned i = 0; i < WORK_WORDS; ++i) {
    const unsigned bit0 = i * 64;
    if (bit0 >= remLen) {
      out[i] = 0;
      continue;
    }
    const unsigned rem = remLen - bit0;
    if (rem < 64) out[i] &= ((rem == 0) ? 0ull : ((uint64_t)~0ull >> (64 - rem)));
  }
}

// applyMix: in-place modify w[] using the first `padNum` indices of the index tree.
//   tempBits(512) = workBits (8 u64 words, words 7 = 0).
//   padNum = min( ((512-remLen)+24)/25 , treeLen )
//   for i in 0..padNum-1: tempBits |= indexTree[i] << (remLen + i*25)   (512-bit shift)
//   result = sum_{i=0..7} rotl64(word_i, (29*(i+1))&63); result = rotl64(result, 24)
//   w[0] = result (low 64 work bits replaced).
inline void apply_mix(uint64_t w[WORK_WORDS], const uint32_t* tree, unsigned treeLen, unsigned remLen) {
  uint64_t t[8];
  for (unsigned i = 0; i < WORK_WORDS; ++i) t[i] = w[i];
  t[7] = 0;

  unsigned padNum = ((512u - remLen) + COLLISION_BIT_SIZE) / (COLLISION_BIT_SIZE + 1); // /25
  if (padNum > treeLen) padNum = treeLen;
  for (unsigned i = 0; i < padNum; ++i) {
    const unsigned bitpos = remLen + i * (COLLISION_BIT_SIZE + 1); // remLen + i*25
    const uint64_t val = (uint64_t)tree[i];
    // OR `val << bitpos` into the 512-bit t[] (val is <=25 bits, spans at most 2 words).
    const unsigned word = bitpos >> 6;
    const unsigned off = bitpos & 63;
    if (word < 8) t[word] |= (val << off);
    if (off != 0 && word + 1 < 8) t[word + 1] |= (val >> (64 - off));
  }

  uint64_t result = 0;
  for (unsigned i = 0; i < 8; ++i) result += rotl64(t[i], (29u * (i + 1)) & 0x3f);
  result = rotl64(result, 24);
  w[0] = result;
}

inline uint32_t collision_bits(const uint64_t w[WORK_WORDS]) {
  return (uint32_t)(w[0] & ((1u << COLLISION_BIT_SIZE) - 1u));
}
