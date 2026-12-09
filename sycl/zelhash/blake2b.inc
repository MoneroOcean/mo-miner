#include "../little-endian.inc"

// The personalized blake2b base state after absorbing the full 140-byte header: 8 chain words +
// the 12 trailing pending bytes (header[128..139]) that have not yet been compressed. t0 is fixed at
// 128 (exactly one full block was compressed). Per-index work appends htole32(g) -> 16 pending bytes.
struct BaseState {
  uint64_t h[8];
  uint8_t pending[12]; // header bytes 128..139
};

// Personalize BLAKE2b as "ZelProof" || le32(N) || le32(K) on the host, compress the first header
// block and retain the 12-byte tail for indexed generation.
static BaseState make_base_state(const uint8_t* header140) {
  uint8_t personal[16];
  mom_blake2b::equihash_personal("ZelProof", N, K, personal);
  BaseState st;
  mom_blake2b::init(st.h, HASH_OUTPUT, personal);
  mom_blake2b::compress_bytes(st.h, header140, 128, false);
  for (unsigned i = 0; i < 12; ++i) st.pending[i] = header140[128 + i];
  return st;
}

// ---- Device-side stock hash: blake2b( base || htole32(g) ), 64 bytes -> 16 LE u32 lanes (acc[16]).
// base->pending(12) + 4 nonce-index bytes = 16 pending bytes, then finalize (t0 = 128 + 16 = 144).
// Hash one indexed header before applying ZelHash's stateful twist.
inline void stock_hash_words(const uint64_t base_h[8], const uint8_t base_pending[12], uint32_t g, uint32_t out[16]) {
  uint8_t blk[128];
  for (unsigned i = 0; i < 12; ++i) blk[i] = base_pending[i];
  blk[12] = (uint8_t)(g & 0xFF);
  blk[13] = (uint8_t)((g >> 8) & 0xFF);
  blk[14] = (uint8_t)((g >> 16) & 0xFF);
  blk[15] = (uint8_t)((g >> 24) & 0xFF);
  for (unsigned i = 16; i < 128; ++i) blk[i] = 0;

  uint64_t h[8];
  for (unsigned i = 0; i < 8; ++i) h[i] = base_h[i];
  mom_blake2b::compress_bytes(h, blk, 144, true); // 128 base + 16 pending bytes; last block

  // Emit the 64-byte digest as 16 little-endian u32 words.
  for (unsigned w = 0; w < 8; ++w) {
    out[2 * w] = (uint32_t)(h[w] & 0xffffffffull);
    out[2 * w + 1] = (uint32_t)(h[w] >> 32);
  }
}

// ---- 32-bit-pair (Uint2) BLAKE2b for the device gen-fill hot path. Xe (B580/Xe2) has no native 64-bit
// integer ALU: the scalar uint64_t stock_hash_words above lowers every add/rotr/xor to emulated 64-bit
// ops. Splitting each 64-bit word into a {lo, hi} 32-bit pair lets the EU run native 32-bit ALU (rotr by
// 32 -> half-swap, by 24/16/63 -> shift pairs, add -> add-with-carry). Same technique as autolykos2's
// prehash (~1.7x there). Bit-identical to stock_hash_words; the gen output is the 16 LE u32 lanes
// out[2w]=h[w].lo, out[2w+1]=h[w].hi -- so the pair form maps to the output with NO recombination.
using B2bPair = mom_blake2b::Word;

// Select message word I of the final block; only words 0 and 1 are non-zero.
template <uint8_t I> inline B2bPair b2b_message_pair(const B2bPair m0, const B2bPair m1) {
  if constexpr (I == 0) return m0;
  if constexpr (I == 1) return m1;
  return B2bPair{0u, 0u};
}

#if defined(__NVPTX__)
// One G per asm block, like mom_blake2b::mix, but without the add/carry pair of a message word that is known to be
// zero: only m0 and m1 are non-zero in this final block, so 28 of a round's 32 message additions disappear. ptxas
// keeps a zero register's add as a carry chain (IADD RZ + a three-input IADD3.X); dropping it in the source cut the
// RTX 5060 Ti gen-fill from 5.82 to 5.43 ms (splitting the G into smaller asm statements instead had lost).
#define ZEL_G_HEAD "{ .reg .u32 t0, t1;\n add.cc.u32 %0, %0, %2; addc.u32 %1, %1, %3;\n"
#define ZEL_G_X    "add.cc.u32 %0, %0, %8; addc.u32 %1, %1, %9;\n"
#define ZEL_G_MID                                                             \
  "xor.b32 t0, %6, %0; xor.b32 t1, %7, %1; mov.b32 %6, t1; mov.b32 %7, t0;\n" \
  "add.cc.u32 %4, %4, %6; addc.u32 %5, %5, %7;\n"                             \
  "xor.b32 t0, %2, %4; xor.b32 t1, %3, %5;\n"                                 \
  "shf.r.wrap.b32 %2, t0, t1, 24; shf.r.wrap.b32 %3, t1, t0, 24;\n"           \
  "add.cc.u32 %0, %0, %2; addc.u32 %1, %1, %3;\n"
#define ZEL_G_Y "add.cc.u32 %0, %0, %10; addc.u32 %1, %1, %11;\n"
#define ZEL_G_TAIL                                                  \
  "xor.b32 t0, %6, %0; xor.b32 t1, %7, %1;\n"                       \
  "shf.r.wrap.b32 %6, t0, t1, 16; shf.r.wrap.b32 %7, t1, t0, 16;\n" \
  "add.cc.u32 %4, %4, %6; addc.u32 %5, %5, %7;\n"                   \
  "xor.b32 t0, %2, %4; xor.b32 t1, %3, %5;\n"                       \
  "shf.l.wrap.b32 %2, t1, t0, 1; shf.l.wrap.b32 %3, t0, t1, 1;\n"   \
  "}\n"
#define ZEL_G_OUT : "+&r"(al), "+&r"(ah), "+&r"(bl), "+&r"(bh), "+&r"(cl), "+&r"(ch), "+&r"(dl), "+&r"(dh)
#define ZEL_G_IN  : "r"(x.lo), "r"(x.hi), "r"(y.lo), "r"(y.hi)
template <bool HasX, bool HasY>
[[gnu::always_inline]] inline void zel_mix(B2bPair& a, B2bPair& b, B2bPair& c, B2bPair& d, const B2bPair x,
                                           const B2bPair y) {
  uint32_t al = a.lo, ah = a.hi, bl = b.lo, bh = b.hi, cl = c.lo, ch = c.hi, dl = d.lo, dh = d.hi;
  if constexpr (HasX && HasY) asm volatile(ZEL_G_HEAD ZEL_G_X ZEL_G_MID ZEL_G_Y ZEL_G_TAIL ZEL_G_OUT ZEL_G_IN);
  else if constexpr (HasX) asm volatile(ZEL_G_HEAD ZEL_G_X ZEL_G_MID ZEL_G_TAIL ZEL_G_OUT ZEL_G_IN);
  else if constexpr (HasY) asm volatile(ZEL_G_HEAD ZEL_G_MID ZEL_G_Y ZEL_G_TAIL ZEL_G_OUT ZEL_G_IN);
  else asm volatile(ZEL_G_HEAD ZEL_G_MID ZEL_G_TAIL ZEL_G_OUT ZEL_G_IN);
  a = {al, ah};
  b = {bl, bh};
  c = {cl, ch};
  d = {dl, dh};
}
#undef ZEL_G_HEAD
#undef ZEL_G_X
#undef ZEL_G_MID
#undef ZEL_G_Y
#undef ZEL_G_TAIL
#undef ZEL_G_OUT
#undef ZEL_G_IN
// G on the four state words A..D with round R's message words I and I + 1.
template <unsigned R, unsigned A, unsigned B, unsigned C, unsigned D, unsigned I>
[[gnu::always_inline]] inline void zel_g(B2bPair (&v)[16], const B2bPair m0, const B2bPair m1) {
  constexpr uint8_t X = mom_blake2b::SIGMA[R][I], Y = mom_blake2b::SIGMA[R][I + 1];
  zel_mix<(X < 2), (Y < 2)>(v[A], v[B], v[C], v[D], b2b_message_pair<X>(m0, m1), b2b_message_pair<Y>(m0, m1));
}
#endif

// Make both the round and every sigma/message index a template constant. This removes the tiny
// indexed loop from the 2^24-invocation generator while keeping b2b_g_pair and all arithmetic common
// across backends. It cuts Arc B580 gen-fill from roughly 20 to 12--13 ms.
template <unsigned R>
// Unroll the final two-word BLAKE2b block using paired arithmetic for the device hashing path.
inline void b2b_rounds_pair(B2bPair (&v)[16], const B2bPair m0, const B2bPair m1) {
  static_assert(R < 12);
#if defined(__NVPTX__)
  zel_g<R, 0, 4, 8, 12, 0>(v, m0, m1);
  zel_g<R, 1, 5, 9, 13, 2>(v, m0, m1);
  zel_g<R, 2, 6, 10, 14, 4>(v, m0, m1);
  zel_g<R, 3, 7, 11, 15, 6>(v, m0, m1);
  zel_g<R, 0, 5, 10, 15, 8>(v, m0, m1);
  zel_g<R, 1, 6, 11, 12, 10>(v, m0, m1);
  zel_g<R, 2, 7, 8, 13, 12>(v, m0, m1);
  zel_g<R, 3, 4, 9, 14, 14>(v, m0, m1);
#else
  mom_blake2b::mix(v[0], v[4], v[8], v[12], b2b_message_pair<mom_blake2b::SIGMA[R][0]>(m0, m1),
                   b2b_message_pair<mom_blake2b::SIGMA[R][1]>(m0, m1));
  mom_blake2b::mix(v[1], v[5], v[9], v[13], b2b_message_pair<mom_blake2b::SIGMA[R][2]>(m0, m1),
                   b2b_message_pair<mom_blake2b::SIGMA[R][3]>(m0, m1));
  mom_blake2b::mix(v[2], v[6], v[10], v[14], b2b_message_pair<mom_blake2b::SIGMA[R][4]>(m0, m1),
                   b2b_message_pair<mom_blake2b::SIGMA[R][5]>(m0, m1));
  mom_blake2b::mix(v[3], v[7], v[11], v[15], b2b_message_pair<mom_blake2b::SIGMA[R][6]>(m0, m1),
                   b2b_message_pair<mom_blake2b::SIGMA[R][7]>(m0, m1));
  mom_blake2b::mix(v[0], v[5], v[10], v[15], b2b_message_pair<mom_blake2b::SIGMA[R][8]>(m0, m1),
                   b2b_message_pair<mom_blake2b::SIGMA[R][9]>(m0, m1));
  mom_blake2b::mix(v[1], v[6], v[11], v[12], b2b_message_pair<mom_blake2b::SIGMA[R][10]>(m0, m1),
                   b2b_message_pair<mom_blake2b::SIGMA[R][11]>(m0, m1));
  mom_blake2b::mix(v[2], v[7], v[8], v[13], b2b_message_pair<mom_blake2b::SIGMA[R][12]>(m0, m1),
                   b2b_message_pair<mom_blake2b::SIGMA[R][13]>(m0, m1));
  mom_blake2b::mix(v[3], v[4], v[9], v[14], b2b_message_pair<mom_blake2b::SIGMA[R][14]>(m0, m1),
                   b2b_message_pair<mom_blake2b::SIGMA[R][15]>(m0, m1));
#endif
  if constexpr (R + 1 < 12) b2b_rounds_pair<R + 1>(v, m0, m1);
}

// Pair-form stock hash. The message block is base_pending[0..11] || htole32(g) || zeros, so only the
// first two message words are non-zero: m0={pending[0..3], pending[4..7]}, m1={pending[8..11], g}.
// Pass those two precomputed (loop-invariant across the 16-block) as m0/m1.
// Generate the stock indexed digest with paired words, matching native 64-bit BLAKE2b.
inline void stock_hash_words_pair(const B2bPair base_h[8], B2bPair m0, B2bPair m1, uint32_t g, uint32_t out[16]) {
  m1.hi = g; // bytes 12..15 of the block (htole32(g)); pending fills lo + m0
  B2bPair v[16];
  for (unsigned i = 0; i < 8; ++i) v[i] = base_h[i];
  for (unsigned i = 0; i < 8; ++i)
    v[i + 8] = B2bPair{(uint32_t)(mom_blake2b::IV[i] & 0xffffffffull), (uint32_t)(mom_blake2b::IV[i] >> 32)};
  v[12].lo ^= 144u; // t0 = 144; t1 = 0
  v[14].lo = ~v[14].lo;
  v[14].hi = ~v[14].hi; // last block
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  // AdaptiveCpp/CUDA's generic optimizer expands the template form into a larger register-live
  // region: RTX 5060 Ti fell 3.9% (26.62 -> 25.57 Sol/s), while its indexed form remained fastest.
  // Intel gains about 12% from compile-time expansion, DPC++/CUDA gains 2.2%, and HIP is neutral, so
  // retain only this measured compiler/backend exception rather than forfeiting the portable win.
  const B2bPair zero{0u, 0u};
  auto mw = [&](unsigned i) -> B2bPair { return i == 0 ? m0 : (i == 1 ? m1 : zero); };
  for (unsigned r = 0; r < 12; ++r) {
    const uint8_t* s = mom_blake2b::SIGMA[r];
    mom_blake2b::mix(v[0], v[4], v[8], v[12], mw(s[0]), mw(s[1]));
    mom_blake2b::mix(v[1], v[5], v[9], v[13], mw(s[2]), mw(s[3]));
    mom_blake2b::mix(v[2], v[6], v[10], v[14], mw(s[4]), mw(s[5]));
    mom_blake2b::mix(v[3], v[7], v[11], v[15], mw(s[6]), mw(s[7]));
    mom_blake2b::mix(v[0], v[5], v[10], v[15], mw(s[8]), mw(s[9]));
    mom_blake2b::mix(v[1], v[6], v[11], v[12], mw(s[10]), mw(s[11]));
    mom_blake2b::mix(v[2], v[7], v[8], v[13], mw(s[12]), mw(s[13]));
    mom_blake2b::mix(v[3], v[4], v[9], v[14], mw(s[14]), mw(s[15]));
  }
#else
  b2b_rounds_pair<0>(v, m0, m1);
#endif
  for (unsigned w = 0; w < 8; ++w) {
    out[2 * w] = base_h[w].lo ^ v[w].lo ^ v[w + 8].lo;
    out[2 * w + 1] = base_h[w].hi ^ v[w].hi ^ v[w + 8].hi;
  }
}

// Each 128-bit sub-element contributes five 25-bit fields. Clear its final three bits in byte order.
inline void maskTwist(uint32_t acc[16]) {
  for (unsigned word = 3; word < 16; word += 4) acc[word] &= 0xf8ffffffu;
}

// Sum the stock hashes in this aligned 16-hash prefix, wrapping each 32-bit lane independently.
inline void zelhash_twist_naive(const uint64_t base_h[8], const uint8_t base_pending[12], uint32_t g,
                                uint32_t acc[16]) {
  const uint32_t start = g & 0xFFFFFFF0u;
  for (unsigned i = 0; i < 16; ++i) acc[i] = 0;
  for (uint32_t g2 = start; g2 <= g; ++g2) {
    uint32_t tmp[16];
    stock_hash_words(base_h, base_pending, g2, tmp);
    for (unsigned i = 0; i < 16; ++i) acc[i] += tmp[i]; // lane-wise u32 add, wraparound
  }
  maskTwist(acc);
}

// Zcash ExpandArray reads the little-endian digest bytes as a big-endian bitstream.
// Emit five consecutive 25-bit fields in padded four-byte big-endian slots.
inline void expandRow25(const uint32_t* words, uint8_t out[HASH_LENGTH]) {
  constexpr unsigned BIT_LEN = COLLISION_BIT_LENGTH;  // 25
  constexpr unsigned OUT_WIDTH = (BIT_LEN + 7) >> 3;  // 4
  constexpr uint32_t BIT_MASK = (1u << BIT_LEN) - 1u; // 0x1FFFFFF
  uint32_t acc_value = 0;
  unsigned acc_bits = 0, j = 0;
  for (unsigned i = 0; i < SUB_ELEMENT_BYTES; ++i) {
    const uint32_t byte = (words[i / 4] >> (8 * (i % 4))) & 0xffu;
    acc_value = (acc_value << 8) | byte;
    acc_bits += 8;
    if (acc_bits >= BIT_LEN) {
      acc_bits -= BIT_LEN;
      for (unsigned x = 0; x < OUT_WIDTH; ++x) {
        const unsigned shift = acc_bits + 8u * (OUT_WIDTH - x - 1);
        out[j + x] = (uint8_t)((acc_value >> shift) & ((BIT_MASK >> (8u * (OUT_WIDTH - x - 1))) & 0xFFu));
      }
      j += OUT_WIDTH;
    }
  }
}

// Build the reference Flux leaf row from its stock hash segment and scalar twist.
inline void entry_row_naive(const uint64_t base_h[8], const uint8_t base_pending[12], uint32_t e,
                            uint8_t row[HASH_LENGTH]) {
  uint32_t acc[16];
  zelhash_twist_naive(base_h, base_pending, e / INDICES_PER_HASH, acc);
  expandRow25(acc + (e % INDICES_PER_HASH) * (SUB_ELEMENT_BYTES / 4), row);
}

// Decode the padded big-endian row into the solver's collision fields.
inline void row_to_fields(const uint8_t row[HASH_LENGTH], uint32_t f[NLEVELS]) {
  for (unsigned k = 0; k < NLEVELS; ++k) {
    const unsigned o = k * COLLISION_BYTE_LENGTH;
    f[k] = ((uint32_t)row[o] << 24) | ((uint32_t)row[o + 1] << 16) | ((uint32_t)row[o + 2] << 8) | (uint32_t)row[o + 3];
  }
}

// Slice four little-endian words directly into five big-endian fields using fixed shifts.
inline void words_to_fields_25(const uint32_t* w, uint32_t f[NLEVELS]) {
#if defined(__NVPTX__)
  const uint32_t q0 = __builtin_bswap32(w[0]);
  const uint32_t q1 = __builtin_bswap32(w[1]);
  const uint32_t q2 = __builtin_bswap32(w[2]);
  const uint32_t q3 = __builtin_bswap32(w[3]);
  f[0] = q0 >> 7;
  f[1] = ((q0 & 0x7fu) << 18) | (q1 >> 14);
  f[2] = ((q1 & 0x3fffu) << 11) | (q2 >> 21);
  f[3] = ((q2 & 0x1fffffu) << 4) | (q3 >> 28);
  f[4] = (q3 >> 3) & 0x1ffffffu;
#else
  const auto b = [=](unsigned i) { return (w[i >> 2] >> (8u * (i & 3u))) & 0xffu; };
  f[0] = (b(0) << 17) | (b(1) << 9) | (b(2) << 1) | (b(3) >> 7);
  f[1] = ((b(3) & 0x7fu) << 18) | (b(4) << 10) | (b(5) << 2) | (b(6) >> 6);
  f[2] = ((b(6) & 0x3fu) << 19) | (b(7) << 11) | (b(8) << 3) | (b(9) >> 5);
  f[3] = ((b(9) & 0x1fu) << 20) | (b(10) << 12) | (b(11) << 4) | (b(12) >> 4);
  f[4] = ((b(12) & 0x0fu) << 21) | (b(13) << 13) | (b(14) << 5) | (b(15) >> 3);
#endif
}

// ===========================================================================================
// Generation-kernel validation: compute the first EQUIHASH_TEST_ROWS entries' 20-byte expanded rows.
// NAIVE_TWIST=true uses the per-entry naive twist; false uses the sub-group inclusive-scan over the
// 16-aligned block (one sub-group per block prefix-sums the 16 stock hashes). Both must produce
// identical rows; the entrypoint runs both so hash-vector tests cover both implementations.
