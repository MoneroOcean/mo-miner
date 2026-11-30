// ---- One-shot BLAKE3 (keyed + unkeyed) for host and SYCL device code ----
// Used by the PearlHash kernel for matrix-commitment roots, commitment hashes, the noise PRNG and the
// PoW jackpot. Ported from the BLAKE3 reference impl; validated against the python verifier.
// Device-friendly: no std::, no heap, no recursion; cv_stack is a fixed array.
// Shares the BLAKE3 compression schedule and little-endian word encoding with the single-chunk miners.
namespace pearlhash_b3 {

constexpr uint32_t B3_CHUNK_START = 1u << 0;
constexpr uint32_t B3_CHUNK_END = 1u << 1;
constexpr uint32_t B3_PARENT = 1u << 2;
constexpr uint32_t B3_ROOT = 1u << 3;
constexpr uint32_t B3_KEYED = 1u << 4;
constexpr uint32_t B3_CHUNK_LEN = 1024;

// Serialize a chaining value as the 32 little-endian bytes BLAKE3 tree nodes exchange.
inline void cv_to_bytes(const uint32_t cv[8], uint8_t out[32]) {
  for (int i = 0; i < 8; i++)
    store32_le_dev(out + i * 4, cv[i]);
}

// Pearl jackpots hash exactly one keyed 64-byte block, already stored as little-endian words.
// This is the root compression itself, not a chaining value or a second hash of that value.
inline void b3_keyed_64_words(const uint32_t words[16], const uint8_t key32[32], uint8_t out[32]) {
  uint32_t key[8], compressed[16];
  for (int i = 0; i < 8; ++i)
    key[i] = load32_le_dev(key32 + i * 4);
  b3_compress_words(key, words, 0, 64, B3_KEYED | B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, compressed);
  cv_to_bytes(compressed, out);
}

// Decode a partial block into zero-padded little-endian BLAKE3 words.
inline void words_from_le(const uint8_t* b, uint32_t len, uint32_t out[16]) {
  for (int i = 0; i < 16; i++) {
    uint32_t w = 0;
    for (int j = 0; j < 4; j++) {
      uint32_t idx = i * 4 + j;
      if (idx < len)
        w |= (uint32_t)b[idx] << (8 * j);
    }
    out[i] = w;
  }
}

// Initialize the chaining value for a keyed or ordinary hash.
inline void load_key(const uint8_t* key32, uint32_t key[8], uint32_t& base_flags) {
  base_flags = key32 ? B3_KEYED : 0;
  for (int i = 0; i < 8; ++i)
    key[i] = key32 ? load32_le_dev(key32 + i * 4) : B3_IV[i];
}

// Hash one chunk (at most 1024 bytes). ROOT applies to a chunk only when it is the entire input.
inline void chunk_cv(const uint8_t* data, uint32_t len, uint64_t chunkIndex, const uint8_t* key32,
                     uint8_t out[32], bool isRoot = false) {
  uint32_t cv[8], base;
  load_key(key32, cv, base);
  const uint32_t blocks = len ? (len + 63) / 64 : 1;
  for (uint32_t bi = 0; bi < blocks; bi++) {
    const uint32_t bstart = bi * 64, blen = len - bstart < 64 ? len - bstart : 64;
    uint32_t flags = base;
    if (bi == 0)
      flags |= B3_CHUNK_START;
    if (bi == blocks - 1)
      flags |= B3_CHUNK_END | (isRoot ? B3_ROOT : 0);
    uint32_t words[16], compressed[16];
    words_from_le(data + bstart, blen, words);
    b3_compress_words(cv, words, chunkIndex, blen, flags, compressed);
    for (int i = 0; i < 8; i++)
      cv[i] = compressed[i];
  }
  cv_to_bytes(cv, out);
}

// Parent CV of two child CVs; isRoot applies the ROOT flag (top of tree).
inline void parent_cv(const uint8_t l[32], const uint8_t r[32], const uint8_t* key32, bool isRoot,
                      uint8_t out[32]) {
  uint32_t key[8], base;
  load_key(key32, key, base);
  uint32_t block[16];
  for (int i = 0; i < 8; i++) {
    block[i] = load32_le_dev(l + i * 4);
    block[8 + i] = load32_le_dev(r + i * 4);
  }
  uint32_t t[16];
  b3_compress_words(key, block, 0, 64, base | B3_PARENT | (isRoot ? B3_ROOT : 0), t);
  cv_to_bytes(t, out);
}
// Merge adjacent subtrees of equal height as leaves arrive. Before the last leaf the
// stack holds one left subtree for each set bit in the processed count, largest first.
template <typename Leaf>
inline void reduce_chunks(uint32_t count, const uint8_t* key32, uint8_t out[32], Leaf leaf) {
  uint8_t stack[32][32], cv[32]; // a 32-bit chunk count has at most 32 occupied heights
  unsigned depth = 0;
  for (uint32_t i = 0; i + 1 < count; ++i) {
    leaf(i, cv);
    for (uint32_t prior = i; prior & 1; prior >>= 1)
      parent_cv(stack[--depth], cv, key32, false, cv);
    for (unsigned j = 0; j < 32; ++j)
      stack[depth][j] = cv[j];
    ++depth;
  }

  leaf(count - 1, cv);
  while (depth) {
    --depth;
    parent_cv(stack[depth], cv, key32, depth == 0, cv);
  }
  for (unsigned j = 0; j < 32; ++j)
    out[j] = cv[j];
}

// Hash raw input, including an empty single chunk. Leave the last parent for ROOT.
inline void b3(const uint8_t* input, uint32_t len, const uint8_t* key32, uint8_t out[32]) {
  if (len <= B3_CHUNK_LEN) {
    chunk_cv(input, len, 0, key32, out, true);
    return;
  }
  const uint32_t count = 1 + (len - 1) / B3_CHUNK_LEN;
  reduce_chunks(count, key32, out, [&](uint32_t i, uint8_t cv[32]) {
    const uint32_t offset = i * B3_CHUNK_LEN;
    const uint32_t left = len - offset;
    chunk_cv(input + offset, left < B3_CHUNK_LEN ? left : B3_CHUNK_LEN, i, key32, cv);
  });
}

// Merge one or more precomputed leaf values. A solitary leaf is returned verbatim.
inline void merge_root(const uint8_t* cvs, uint32_t count, const uint8_t* key32, uint8_t out[32]) {
  reduce_chunks(count, key32, out, [&](uint32_t i, uint8_t cv[32]) {
    const uint8_t* leaf = cvs + static_cast<size_t>(i) * 32;
    for (unsigned j = 0; j < 32; ++j)
      cv[j] = leaf[j];
  });
}

} // namespace pearlhash_b3
