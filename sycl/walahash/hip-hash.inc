// Runtime-compiled gfx12 and gfx11 WalaHash (included by amd-hash.inc), one kernel: BLAKE3 -> SHA3-256 -> WMMA
// HeavyHash mix -> BLAKE3 -> target test. WALAHASH_GFX11, defined by the host for gfx11, selects that WMMA operand
// layout; the rest is common.
R"===HIP(
#ifndef WALAHASH_GFX11
#define WALAHASH_GFX11 0
#endif
typedef unsigned u32;
typedef unsigned long long u64;
typedef int v2i __attribute__((ext_vector_type(2)));
#if WALAHASH_GFX11
typedef int v4i __attribute__((ext_vector_type(4)));
#endif
typedef int v8i __attribute__((ext_vector_type(8)));
#define DEV __device__ __forceinline__

struct WalaJob {
  u32 cv[8];    // BLAKE3 chaining value of the header's first 64 bytes
  u32 tail[2];  // header bytes 64..71
};

constexpr unsigned char B3_MSG[7][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
    {3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1}, {10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
    {12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4}, {9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
    {11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13}};
constexpr u32 B3_IV[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
                          0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};

DEV u32 rotr(u32 x, u32 n) { return (x >> n) | (x << (32 - n)); }
DEV u32 rotl(u32 x, u32 n) { return n ? (x << n) | (x >> (32 - n)) : x; }
// One V_XOR3. LLVM shares each Keccak theta term across its five lanes and then cannot form XOR3 for the lane
// updates (10 extra XORs per round per half); writing the three-input form directly keeps them fused.
DEV u32 xor3(u32 a, u32 b, u32 c) {
  u32 r;
  asm("v_xor3_b32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
  return r;
}

DEV void b3_g(u32* s, int a, int b, int c, int d, u32 x, u32 y) {
  s[a] = s[a] + s[b] + x; s[d] = rotr(s[d] ^ s[a], 16); s[c] = s[c] + s[d]; s[b] = rotr(s[b] ^ s[c], 12);
  s[a] = s[a] + s[b] + y; s[d] = rotr(s[d] ^ s[a], 8);  s[c] = s[c] + s[d]; s[b] = rotr(s[b] ^ s[c], 7);
}
// One BLAKE3 compression of a single block, all rounds unrolled with the compile-time message schedule.
DEV void b3_block(u32 out[8], const u32 cv[8], const u32 m[16], u32 len, u32 flags) {
  u32 s[16] = {cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
               B3_IV[0], B3_IV[1], B3_IV[2], B3_IV[3], 0, 0, len, flags};
  #pragma unroll
  for (int r = 0; r < 7; ++r) {
    b3_g(s, 0, 4, 8, 12, m[B3_MSG[r][0]], m[B3_MSG[r][1]]);
    b3_g(s, 1, 5, 9, 13, m[B3_MSG[r][2]], m[B3_MSG[r][3]]);
    b3_g(s, 2, 6, 10, 14, m[B3_MSG[r][4]], m[B3_MSG[r][5]]);
    b3_g(s, 3, 7, 11, 15, m[B3_MSG[r][6]], m[B3_MSG[r][7]]);
    b3_g(s, 0, 5, 10, 15, m[B3_MSG[r][8]], m[B3_MSG[r][9]]);
    b3_g(s, 1, 6, 11, 12, m[B3_MSG[r][10]], m[B3_MSG[r][11]]);
    b3_g(s, 2, 7, 8, 13, m[B3_MSG[r][12]], m[B3_MSG[r][13]]);
    b3_g(s, 3, 4, 9, 14, m[B3_MSG[r][14]], m[B3_MSG[r][15]]);
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) out[i] = s[i] ^ s[i + 8];
}

// SHA3-256 of one 32-byte message on 64-bit lanes kept as (lo, hi) 32-bit halves. A rotation is two V_ALIGNBIT;
// the bit-interleaved form saves one per theta term but spends about 330 VALU per hash converting in and out. Lanes
// 1, 2, 8, 12, 17 and 20 stay complemented between rounds (the lane-complement chi of device.inc).
struct KW { u32 lo, hi; };
DEV KW operator^(KW a, KW b) { return {a.lo ^ b.lo, a.hi ^ b.hi}; }
DEV KW operator&(KW a, KW b) { return {a.lo & b.lo, a.hi & b.hi}; }
DEV KW operator|(KW a, KW b) { return {a.lo | b.lo, a.hi | b.hi}; }
DEV KW operator~(KW a) { return {~a.lo, ~a.hi}; }
template <unsigned N> DEV KW krotl(KW a) {
  if constexpr (N == 0) return a;
  else if constexpr (N == 32) return {a.hi, a.lo};
  else if constexpr (N < 32)
    return {__builtin_amdgcn_alignbit(a.lo, a.hi, 32 - N), __builtin_amdgcn_alignbit(a.hi, a.lo, 32 - N)};
  else return {__builtin_amdgcn_alignbit(a.hi, a.lo, 64 - N), __builtin_amdgcn_alignbit(a.lo, a.hi, 64 - N)};
}
DEV KW kxor3(KW a, KW b, KW c) { return {xor3(a.lo, b.lo, c.lo), xor3(a.hi, b.hi, c.hi)}; }
constexpr u32 KRC_LO[24] = {0x00000001, 0x00008082, 0x0000808a, 0x80008000, 0x0000808b, 0x80000001,
                            0x80008081, 0x00008009, 0x0000008a, 0x00000088, 0x80008009, 0x8000000a,
                            0x8000808b, 0x0000008b, 0x00008089, 0x00008003, 0x00008002, 0x00000080,
                            0x0000800a, 0x8000000a, 0x80008081, 0x00008080, 0x80000001, 0x80008008};
constexpr u32 KRC_HI[24] = {0x00000000, 0x00000000, 0x80000000, 0x80000000, 0x00000000, 0x00000000,
                            0x80000000, 0x80000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
                            0x00000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
                            0x00000000, 0x80000000, 0x80000000, 0x80000000, 0x00000000, 0x80000000};

DEV void kround(KW* a, KW rc) {
  const KW c0 = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20], c1 = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21],
           c2 = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22], c3 = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23],
           c4 = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24];
  const KW r1 = krotl<1>(c1), r2 = krotl<1>(c2), r3 = krotl<1>(c3), r4 = krotl<1>(c4), r0 = krotl<1>(c0);
  #pragma unroll
  for (int y = 0; y < 25; y += 5) {
    a[y] = kxor3(a[y], c4, r1);
    a[y + 1] = kxor3(a[y + 1], c0, r2);
    a[y + 2] = kxor3(a[y + 2], c1, r3);
    a[y + 3] = kxor3(a[y + 3], c2, r4);
    a[y + 4] = kxor3(a[y + 4], c3, r0);
  }
  const KW t = a[1];
  a[1] = krotl<44>(a[6]); a[6] = krotl<20>(a[9]); a[9] = krotl<61>(a[22]); a[22] = krotl<39>(a[14]);
  a[14] = krotl<18>(a[20]); a[20] = krotl<62>(a[2]); a[2] = krotl<43>(a[12]); a[12] = krotl<25>(a[13]);
  a[13] = krotl<8>(a[19]); a[19] = krotl<56>(a[23]); a[23] = krotl<41>(a[15]); a[15] = krotl<27>(a[4]);
  a[4] = krotl<14>(a[24]); a[24] = krotl<2>(a[21]); a[21] = krotl<55>(a[8]); a[8] = krotl<45>(a[16]);
  a[16] = krotl<36>(a[5]); a[5] = krotl<28>(a[3]); a[3] = krotl<21>(a[18]); a[18] = krotl<15>(a[17]);
  a[17] = krotl<10>(a[11]); a[11] = krotl<6>(a[7]); a[7] = krotl<3>(a[10]); a[10] = krotl<1>(t);
  const KW b0 = a[0], b1 = a[1], b5 = a[5], b6 = a[6], b10 = a[10], b11 = a[11], b15 = a[15], b16 = a[16],
           b20 = a[20], b21 = a[21];
  a[0] = a[0] ^ (a[1] | a[2]);   a[1] = a[1] ^ (~a[2] | a[3]);  a[2] = a[2] ^ (a[3] & a[4]);
  a[3] = a[3] ^ (a[4] | b0);     a[4] = a[4] ^ (b0 & b1);
  a[5] = a[5] ^ (a[6] | a[7]);   a[6] = a[6] ^ (a[7] & a[8]);   a[7] = a[7] ^ (a[8] | ~a[9]);
  a[8] = a[8] ^ (a[9] | b5);     a[9] = a[9] ^ (b5 & b6);
  a[10] = a[10] ^ (a[11] | a[12]); a[11] = a[11] ^ (a[12] & a[13]); a[12] = a[12] ^ (~a[13] & a[14]);
  a[13] = ~a[13] ^ (a[14] | b10);  a[14] = a[14] ^ (b10 & b11);
  a[15] = a[15] ^ (a[16] & a[17]); a[16] = a[16] ^ (a[17] | a[18]); a[17] = a[17] ^ (~a[18] | a[19]);
  a[18] = ~a[18] ^ (a[19] & b15);  a[19] = a[19] ^ (b15 | b16);
  a[20] = a[20] ^ (~a[21] & a[22]); a[21] = ~a[21] ^ (a[22] | a[23]); a[22] = a[22] ^ (a[23] & a[24]);
  a[23] = a[23] ^ (a[24] | b20);    a[24] = a[24] ^ (b20 & b21);
  a[0] = a[0] ^ rc;
}

DEV void sha3_32(u32 io[8]) {
  const KW ones{~0u, ~0u};
  KW a[25];
  #pragma unroll
  for (int i = 0; i < 25; ++i) a[i] = KW{0, 0};
  a[0] = KW{io[0], io[1]};
  a[1] = ~KW{io[2], io[3]};
  a[2] = ~KW{io[4], io[5]};
  a[3] = KW{io[6], io[7]};
  a[4] = KW{6, 0};                 // SHA3 domain/padding byte 0x06
  a[8] = ones; a[12] = ones; a[16] = KW{0, 0x80000000u}; a[17] = ones; a[20] = ones;
  kround(a, KW{KRC_LO[0], KRC_HI[0]});
  #pragma unroll 1
  for (int r = 1; r < 23; ++r) kround(a, KW{KRC_LO[r], KRC_HI[r]});
  // Round 24 only for the four output lanes.
  const KW c0 = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20], c1 = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21],
           c2 = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22], c3 = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23],
           c4 = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24];
  const KW x0 = a[0] ^ c4 ^ krotl<1>(c1), x1 = krotl<44>(a[6] ^ c0 ^ krotl<1>(c2)),
           x2 = krotl<43>(a[12] ^ c1 ^ krotl<1>(c3)), x3 = krotl<21>(a[18] ^ c2 ^ krotl<1>(c4)),
           x4 = krotl<14>(a[24] ^ c3 ^ krotl<1>(c0));
  const KW o0 = x0 ^ (x1 | x2) ^ KW{KRC_LO[23], KRC_HI[23]}, o1 = ~(x1 ^ (~x2 | x3)), o2 = ~(x2 ^ (x3 & x4)),
           o3 = x3 ^ (x4 | x0);
  io[0] = o0.lo; io[1] = o0.hi; io[2] = o1.lo; io[3] = o1.hi; io[4] = o2.lo; io[5] = o2.hi; io[6] = o3.lo;
  io[7] = o3.hi;
}

// One hash word's eight nibbles in K order (high nibble of each byte first) as WMMA bytes.
DEV v2i nibble_operand(u32 x) {
  const u32 lo = x & 0x0f0f0f0fu, hi = (x >> 4) & 0x0f0f0f0fu;
  return {(int)(__builtin_amdgcn_perm(hi, lo, 0x01050004u)), (int)(__builtin_amdgcn_perm(hi, lo, 0x03070206u))};
}
// HeavyHash fold of two products (each below 2^14) to the byte (even row nibble << 4) | odd row nibble, in byte 0
// of the result (bits 8-31 are don't-care). The odd row sits in bits 0-13 and the even row's low 12 bits in bits
// 20-31, so one shift-xor fold leaves the two nibbles in bits 0-3 and 20-23.
DEV u32 fold_pair(int even, int odd) {
  const u32 v = (u32)odd | ((u32)even << 20);
  const u32 f = v ^ (v >> 4) ^ (v >> 8);
  return ((f >> 16) & 0xf0u) | (f & ~0xf0u);
}
DEV u32 swap_halves(u32 x) { return __builtin_amdgcn_permlanex16(0u, x, 0x76543210u, 0xfedcba98u, false, false); }

// Lane l of a wave hashes nonce first + 32 * wave + l. The two 16-lane halves form the two WMMA column tiles, and the
// matrix rows are permuted so that lane half h gets back result rows 32h..32h+31 = hash words 4h..4h+3 of a tile's
// nonce. gfx12 WMMA takes eight K bytes per lane: the K order of each 16-nibble step is permuted so that lane half h
// feeds those same words. gfx11 WMMA takes a row's or a column's 16 K bytes in one lane, the same in both halves, and
// returns row 2e + h of a 16-row tile in element e: its lanes hold all eight hash words of both tiles' nonces (K step
// t = words 2t and 2t + 1) and whole matrix rows. Every lane runs to the end: a per-lane exit would be hoisted above
// the WMMA and the lane exchanges, which need all 32 lanes, so padding nonces past the batch are hashed too and the
// host drops their hits.
#if WALAHASH_GFX11
// The host launches 256 threads. Without this bound the gfx11 parts with 1,024 VGPRs per SIMD (Navi 33, the APUs)
// compile for 1,024-thread groups, 128 VGPRs, and spill.
#define WALAHASH_BOUNDS __launch_bounds__(256)
#else
#define WALAHASH_BOUNDS
#endif
extern "C" __global__ WALAHASH_BOUNDS void walahash_hip(const signed char* A, const WalaJob job, const u32* target,
                                                        u32* hit_count, u64* hit_nonce, u32* hit_hash, u64 first,
                                                        unsigned padded, unsigned max_hits, int is_test) {
  const unsigned lane = threadIdx.x & 31, h = lane >> 4, rc = lane & 15;
  const unsigned wave = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (wave >= padded / 32) return;
  const u64 nonce = first + wave * 32 + lane;
  u32 pow[8];
  {
    const u32 m[16] = {job.tail[0], job.tail[1], (u32)nonce, (u32)(nonce >> 32), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    b3_block(pow, job.cv, m, 16, 10);
  }
  sha3_32(pow);
#if WALAHASH_GFX11
  // kw[j][q]: hash word q of the tile-j nonce 16j + rc, in both lane halves.
  u32 kw[2][8];
  #pragma unroll
  for (int q = 0; q < 8; ++q) {
    const u32 mine = pow[q], other = swap_halves(mine);
    kw[0][q] = h ? other : mine;
    kw[1][q] = h ? mine : other;
  }
#endif
  // words[j][q]: hash word 4h + q of the tile-j nonce 16j + rc; tile h is this lane's own nonce.
  u32 words[2][4];
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
#if WALAHASH_GFX11
    words[0][q] = h ? kw[0][4 + q] : kw[0][q];
    words[1][q] = h ? kw[1][4 + q] : kw[1][q];
#else
    const u32 mine = h ? pow[4 + q] : pow[q], other = swap_halves(h ? pow[q] : pow[4 + q]);
    words[0][q] = h ? other : mine;
    words[1][q] = h ? mine : other;
#endif
  }
  const int* aw = (const int*)A;
#if WALAHASH_GFX11
  // Lane rc feeds row 32 * (rc % 2) + 8i + rc / 2 of row tile i, so element e of half h is row 32h + 8i + e.
  v4i a[4][4];
  #pragma unroll
  for (unsigned i = 0; i < 4; ++i)
    #pragma unroll
    for (unsigned t = 0; t < 4; ++t) {
      const unsigned row = 32 * (rc & 1) + 8 * i + (rc >> 1), word = row * 16 + 4 * t;
      a[i][t] = {aw[word], aw[word + 1], aw[word + 2], aw[word + 3]};
    }
#else
  v2i a[4][4];
  #pragma unroll
  for (unsigned i = 0; i < 4; ++i)
    #pragma unroll
    for (unsigned t = 0; t < 4; ++t) {
      const unsigned row = 32 * (rc >> 3) + 8 * i + (rc & 7), word = row * 16 + 2 * (4 * h + t);
      a[i][t] = {aw[word], aw[word + 1]};
    }
#endif
  u32 mixed[2][4];
  #pragma unroll
  for (unsigned j = 0; j < 2; ++j) {
    v8i acc[4] = {};
    #pragma unroll
    for (unsigned t = 0; t < 4; ++t) {
#if WALAHASH_GFX11
      const v2i lo = nibble_operand(kw[j][2 * t]), hi = nibble_operand(kw[j][2 * t + 1]);
      const v4i b = {lo[0], lo[1], hi[0], hi[1]};
      #pragma unroll
      for (unsigned i = 0; i < 4; ++i)
        acc[i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a[i][t], true, b, acc[i], false);
#else
      const v2i b = nibble_operand(words[j][t]);
      #pragma unroll
      for (unsigned i = 0; i < 4; ++i)
        acc[i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a[i][t], true, b, acc[i], false);
#endif
    }
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
      // Result rows 8w + e of word w: byte b holds rows 2b (high nibble) and 2b + 1.
      const u32 b0 = fold_pair(acc[i][0], acc[i][1]), b1 = fold_pair(acc[i][2], acc[i][3]),
                b2 = fold_pair(acc[i][4], acc[i][5]), b3 = fold_pair(acc[i][6], acc[i][7]);
      const u32 packed = __builtin_amdgcn_perm(b1, b0, 0x0c0c0400u) | __builtin_amdgcn_perm(b3, b2, 0x04000c0cu);
      mixed[j][i] = words[j][i] ^ packed;
    }
  }
  u32 m[8];
  #pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    const u32 other = swap_halves(h ? mixed[0][i] : mixed[1][i]);
    m[i] = h ? other : mixed[0][i];
    m[4 + i] = h ? mixed[1][i] : other;
  }
  {
    u32 mm[16] = {m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], 0, 0, 0, 0, 0, 0, 0, 0};
    b3_block(pow, B3_IV, mm, 32, 11);
  }
  bool meets = true;
  #pragma unroll
  for (int i = 7; i >= 0; --i)
    if (pow[i] != target[i]) {
      meets = pow[i] < target[i];
      break;
    }
  if (!(meets || (is_test && nonce == first))) return;
  const u32 slot = atomicAdd(hit_count, 1u);
  if (slot >= max_hits) return;
  hit_nonce[slot] = nonce;
  #pragma unroll
  for (unsigned i = 0; i < 8; ++i) hit_hash[slot * 8 + i] = pow[i];
}
)===HIP"
