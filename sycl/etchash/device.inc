constexpr uint32_t ETCHASH_FORK_BLOCK = 11700000;
constexpr uint32_t ETHASH_EPOCH = 30000;
constexpr uint32_t ETCHASH_EPOCH = 60000;
constexpr uint32_t ETHASH_NODE_WORDS = 16, ETHASH_MIX_WORDS = ETHASH_MIX_BYTES / sizeof(uint32_t);
constexpr uint32_t ETHASH_DATASET_PARENTS2 = 256;
constexpr uint32_t FNV_PRIME = 0x01000193U;

// Target hits plus the mix hash each share submits.
struct EtchashResult : PowHits<> {
  uint8_t mix_hash[GPU_MAX_HITS][HASH_LEN];
};

inline uint32_t fnv_dev(const uint32_t x, const uint32_t y) { return x * FNV_PRIME ^ y; }

// Collapse four mix words in the consensus FNV order.
inline uint32_t fnv_fold4_dev(const uint32_t* const v) { return fnv_dev(fnv_dev(fnv_dev(v[0], v[1]), v[2]), v[3]); }

#include "../little-endian.inc"
#include "../ethash-keccak.inc"

#include "../keccak-f1600-pair.inc"

// Selects the pair permutation for a search-kernel instantiation. INLINE_PAIR=true expands the 24
// rounds IN PLACE (the fast pre-0.7.0 path, miscompiled on the affected IGC); false calls the single
// out-of-line keccakf1600_pair_dev reference. Inlining the rounds directly -- rather than via a second
// identical always_inline function -- keeps the noinline path's codegen byte-identical to 0.7.0 (an
// identical-bodied always_inline twin made IGC miscompile the *noinline* path even on a good IGC).
template <bool INLINE_PAIR> inline void keccakf1600_pair_sel_dev(Uint2 st[25]) {
  if constexpr (INLINE_PAIR) {
    for (unsigned round = 0; round < 24; ++round) keccakf1600_pair_round_dev(st, round);
  } else {
    keccakf1600_pair_dev(st);
  }
}

template <bool INLINE_PAIR>
// Derive the seed with paired lanes and the compiler-safe permutation selection.
inline void keccak_512_header_nonce_pair_dev(const uint8_t* const header_hash, const uint64_t nonce, uint32_t out[16]) {
  Uint2 st[25]{};
  for (unsigned i = 0; i < 4; ++i) {
    st[i] = {load32_le_dev(header_hash + i * 8), load32_le_dev(header_hash + i * 8 + 4)};
  }
  st[4] = {static_cast<uint32_t>(nonce), static_cast<uint32_t>(nonce >> 32)};
  st[5] = {0x00000001, 0x00000000};
  st[8] = {0x00000000, 0x80000000};
  keccakf1600_pair_sel_dev<INLINE_PAIR>(st);
  for (unsigned i = 0; i < 8; ++i) store_pair_words_dev(out, i, st[i]);
}

template <bool INLINE_PAIR>
// Seal seed and mix with the selected paired-lane permutation.
inline void keccak_256_seed_mix_pair_dev(const uint32_t seed[16], const uint32_t mix[8], uint8_t out[32]) {
  Uint2 st[25]{};
  for (unsigned i = 0; i < 8; ++i) st[i] = {seed[i * 2], seed[i * 2 + 1]};
  for (unsigned i = 0; i < 4; ++i) st[8 + i] = {mix[i * 2], mix[i * 2 + 1]};
  st[12] = {0x00000001, 0x00000000};
  st[16] = {0x00000000, 0x80000000};
  keccakf1600_pair_sel_dev<INLINE_PAIR>(st);
  for (unsigned i = 0; i < 4; ++i) {
    store32_le_dev(out + i * 8, st[i].x);
    store32_le_dev(out + i * 8 + 4, st[i].y);
  }
}

// Record a target hit with its mix hash; hits past the slot capacity are dropped.
inline void store_etchash_result(EtchashResult* const result, const uint64_t nonce, const uint8_t output[32],
                                 const uint32_t mix_hash_words[8]) {
  const uint32_t slot = mom_store_pow_hit<uint8_t>(result, nonce, output);
  if (slot >= GPU_MAX_HITS) return;
  for (unsigned i = 0; i < 8; ++i) store32_le_dev(result->mix_hash[slot] + i * 4, mix_hash_words[i]);
}

// Apply doubled DAG epochs after the fork while retaining pre-fork Ethash epochs.
inline uint32_t etchash_epoch(const uint32_t height) {
  // ETC doubled the epoch length at the ECIP-1099 fork: 30000 blocks before, 60000 after.
  // The two divisors differ (ETHASH_EPOCH vs ETCHASH_EPOCH) despite their similar names.
  return height < ETCHASH_FORK_BLOCK ? height / ETHASH_EPOCH : height / ETCHASH_EPOCH;
}

// The seed chain keeps 30,000-block steps, but ECIP-1099 seeds a doubled epoch from its first block
// (epoch * 60000 + 1), so post-fork seed indices are always even.
inline uint32_t etchash_seed_epoch(const uint32_t height) {
  return height < ETCHASH_FORK_BLOCK ? height / ETHASH_EPOCH : height / ETCHASH_EPOCH * 2;
}

// Treat an all-zero pool seed as absent for height-based selection.
bool is_zero_hash(const uint8_t* const hash) {
  for (unsigned i = 0; i < HASH_LEN; ++i)
    if (hash[i]) return false;
  return true;
}

// Resolve a pool seed through the bounded consensus seed chain, walked once: each seed is the Keccak-256 of the one
// before (ethash_get_seedhash per epoch would cost 8.4 million hashes for an unknown seed).
uint32_t seed_epoch_from_hash(const uint8_t* const seed_hash) {
  constexpr uint32_t max_seed_epoch = 4096;
  ethash_h256_t current = ethash_get_seedhash(0);
  for (uint32_t seed_epoch = 0; seed_epoch != max_seed_epoch; ++seed_epoch) {
    if (std::memcmp(current.b, seed_hash, HASH_LEN) == 0) return seed_epoch;
    if (seed_epoch + 1 != max_seed_epoch) sha3_HashBuffer(256, SHA3_FLAGS_KECCAK, current.b, HASH_LEN, current.b, HASH_LEN);
  }
  throw std::string(JOB_REFUSED) + "unknown etchash seed hash";
}
