R"HIP(
// Persistent Octopus search for gfx12 and, with OCTOPUS_DOT4, for wave32 GPUs with packed int8 dot products (HIP source
// compiled at run time; the host prepends OCTOPUS_PAGES, OCTOPUS_MAX_HITS and OCTOPUS_DOT4). One 512-lane workgroup per
// compute unit loops over batches of 16 nonce groups (512 nonces, one WMMA row tile). While its 16 waves walk the DAG
// for batch b (wave = nonce group, two 16-lane teams per wave), they evaluate batch b+1's polynomials: after each
// dependent page load is issued and before it is consumed, a wave runs one K step of its 64 product columns (four
// 16x16x16 int8 WMMAs), so the WMMA work fills the load latency instead of competing with the walk as a separate
// kernel. Batch b+1's coefficients live in LDS as three signed 7-bit limbs (48 KiB); its products go to one of two
// per-workgroup buffers that batch b+1's walk reads back, laid out per nonce ([group][nonce lane][point]) so a
// page-index lane loads its four points of the current hash in one 16-byte read.
// RX 9060 XT, 32 workgroups: walk alone 38.4 MH/s, walk + interleaved GEMM 36.3, the same GEMM after the walk 27.2.
// The packed-dot GEMM (OCTOPUS_DOT4) keeps its A planes in global memory instead of LDS; see its Gemm below.
// OCTOPUS_GFX11 runs the WMMA GEMM with gfx11's operand layout (RDNA3).
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int a_line __attribute__((ext_vector_type(16), aligned(4)));

// 0: gfx12 WMMA; 1 (v_dot4_i32_i8) or 2 (v_dot4_i32_iu8): packed int8 dot products (mom::hip_int8_kernel kinds).
#ifndef OCTOPUS_DOT4
#define OCTOPUS_DOT4 0
#endif
// gfx11 WMMA (RDNA3) takes a row's or column's 16 K bytes in one lane, the same in both half-waves, and returns rows
// 2e + half; gfx12 splits the 16 bytes across the half-waves and returns rows 8 * half + e.
#ifndef OCTOPUS_GFX11
#define OCTOPUS_GFX11 0
#endif
#if OCTOPUS_GFX11
typedef v4i frag;
#else
typedef v2i frag;
#endif
typedef unsigned long long u64;
typedef unsigned u32;

typedef unsigned u32x4 __attribute__((ext_vector_type(4)));

constexpr u32 MOD = 1032193u, FNV = 0x01000193u;
constexpr u32 ROWS = 16, N = 1024, K = 1024, LIMB = ROWS * K, PLANE = N * K;
// Radix-128 plane weights of native_weight() reduced mod MOD: |w| < 2^15.
constexpr int WEIGHT[6] = {-16511, -16510, 16126, 128, 16384, 32766};

struct Hits {
  u32 count;
  u64 nonce[OCTOPUS_MAX_HITS];
  unsigned char hash[OCTOPUS_MAX_HITS][32];
};

__device__ __forceinline__ u32 fnv(u32 x, u32 y) { return x * FNV ^ y; }
// 64-bit rotate by a constant as two 32-bit funnel shifts: Keccak rounds 506 -> 265 VALU with the BFI below.
__device__ __forceinline__ u64 rotl(u64 x, u32 r) {
  const u32 lo = (u32)x, hi = (u32)(x >> 32);
  u32 l, h;
  if (r == 32) {
    l = hi;
    h = lo;
  } else if (r < 32) {
    l = __builtin_amdgcn_alignbit(lo, hi, 32 - r);
    h = __builtin_amdgcn_alignbit(hi, lo, 32 - r);
  } else {
    l = __builtin_amdgcn_alignbit(hi, lo, 64 - r);
    h = __builtin_amdgcn_alignbit(lo, hi, 64 - r);
  }
  return ((u64)h << 32) | l;
}

// ~b & c in one BFI per half (the and-not form otherwise costs a separate NOT).
__device__ __forceinline__ u64 andnot(u64 b, u64 c) {
  u32 l, h;
  asm("v_bfi_b32 %0, %1, 0, %2" : "=v"(l) : "v"((u32)b), "v"((u32)c));
  asm("v_bfi_b32 %0, %1, 0, %2" : "=v"(h) : "v"((u32)(b >> 32)), "v"((u32)(c >> 32)));
  return ((u64)h << 32) | l;
}

// Lane `source` of each 16-lane team (one permlane16 row). The empty asm keeps the compiler from sinking the
// permlane (and the copy of its tied operand) into a lane-divergent branch such as `if (team_lane == first)`, where
// the source lanes would be inactive: ROCm 7.1 does that, and the hash came out wrong.
__device__ __forceinline__ u32 team_lane_value(u32 v, u32 source) {
  const u32 select = source * 0x11111111u;
  u32 r = __builtin_amdgcn_permlane16(v, v, select, select, true, false);
  asm volatile("" : "+v"(r));
  return r;
}

__device__ __forceinline__ void sip_round(u64& v0, u64& v1, u64& v2, u64& v3) {
  v0 += v1; v2 += v3;
  v1 = rotl(v1, 13) ^ v0; v3 = rotl(v3, 16) ^ v2;
  v0 = rotl(v0, 32);
  v2 += v1; v0 += v3;
  v1 = rotl(v1, 17) ^ v2; v3 = rotl(v3, 21) ^ v0;
  v2 = rotl(v2, 32);
}

__device__ void keccak_f(u64 st[25]) {
  constexpr u64 rc[24] = {
      0x0000000000000001ull, 0x0000000000008082ull, 0x800000000000808aull, 0x8000000080008000ull,
      0x000000000000808bull, 0x0000000080000001ull, 0x8000000080008081ull, 0x8000000000008009ull,
      0x000000000000008aull, 0x0000000000000088ull, 0x0000000080008009ull, 0x000000008000000aull,
      0x000000008000808bull, 0x800000000000008bull, 0x8000000000008089ull, 0x8000000000008003ull,
      0x8000000000008002ull, 0x8000000000000080ull, 0x000000000000800aull, 0x800000008000000aull,
      0x8000000080008081ull, 0x8000000000008080ull, 0x0000000080000001ull, 0x8000000080008008ull};
  constexpr u32 rotc[24] = {1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44};
  constexpr u32 piln[24] = {10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1};
#pragma unroll 1
  for (u32 round = 0; round < 24; ++round) {
    u64 bc[5];
#pragma unroll
    for (u32 i = 0; i < 5; ++i) bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
#pragma unroll
    for (u32 i = 0; i < 5; ++i) {
      const u64 t = bc[(i + 4) % 5] ^ rotl(bc[(i + 1) % 5], 1);
#pragma unroll
      for (u32 j = 0; j < 25; j += 5) st[j + i] ^= t;
    }
    u64 t = st[1];
#pragma unroll
    for (u32 i = 0; i < 24; ++i) {
      const u64 next = st[piln[i]];
      st[piln[i]] = rotl(t, rotc[i]);
      t = next;
    }
#pragma unroll
    for (u32 j = 0; j < 25; j += 5) {
#pragma unroll
      for (u32 i = 0; i < 5; ++i) bc[i] = st[j + i];
#pragma unroll
      for (u32 i = 0; i < 5; ++i) st[j + i] ^= andnot(bc[(i + 1) % 5], bc[(i + 2) % 5]);
    }
    st[0] ^= rc[round];
  }
}

// Byte-wise signed add of packed limbs whose sums stay within int8 (limbs are in [-64, 63]).
__device__ __forceinline__ int add_i8x4(int a, int b) {
  const u32 ua = (u32)a, ub = (u32)b;
  return (int)(((ua & 0x7f7f7f7fu) + (ub & 0x7f7f7f7fu)) ^ ((ua ^ ub) & 0x80808080u));
}

// (total + dot * WEIGHT[plane]) mod MOD for total in [0, MOD) and |dot| <= 2^24. The float quotient is within one of
// the true one, so the 32-bit remainder lies in [-MOD, 3 MOD) before the corrections.
__device__ __forceinline__ u32 fold(u32 total, int dot, int weight, float scale) {
  const int q = (int)floorf((float)dot * scale);
  int r = (int)((u32)dot * (u32)weight - (u32)q * MOD + total);
  r += r < 0 ? (int)MOD : 0;
  r -= r >= (int)MOD ? (int)MOD : 0;
  r -= r >= (int)MOD ? (int)MOD : 0;
  return (u32)r;
}

#if OCTOPUS_DOT4
__device__ __forceinline__ int dot4(int a, int b, int c) {
#if OCTOPUS_DOT4 == 1
  return __builtin_amdgcn_sdot4(a, b, c, false);
#else
  return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#endif
}

// Packed int8 dot products instead of WMMA (gfx103x and other wave32 GPUs without it): lane l owns columns
// 64 * wave + 2l and 2l + 1 for all 16 rows of the batch (32 outputs). Per K step it loads its two columns' 16 K bytes
// of B (two 16-byte loads in tile order); the A bytes are the same in every lane, so make_a writes all six planes to
// the workgroup's buffer in global memory and each row octet arrives as two s_load_dwordx16 into SGPRs, the products'
// scalar operands. W6800: 16 LDS broadcasts per K step instead cost about 2 nJ each (35.3 against 36.3 MH/s at 213 W).
struct Gemm {
  const int* a;          // the workgroup's six A planes (make_a), read as wave-uniform scalars
  const signed char* b;  // B + column tile of 2l, lane offset applied
  u32 lane;
  int acc[16][2];
  u32 total[16][2];
  v4i blo, bhi;          // B bytes k0-7 and k8-15 of the two columns for the next K step

  __device__ __forceinline__ void fetch(u32 step) {
    const signed char* p = b + (u64)(step >> 6) * PLANE + (step & 63) * 256;
    blo = *(const v4i*)p;
    bhi = *(const v4i*)(p + 128);
  }

  // K step kk of plane p: rows 8h..8h+7 take K bytes 0-7 from one 64-byte line and 8-15 from the line 128 bytes on.
  __device__ __forceinline__ void mma(u32 p, u32 kk) {
    const int* block = a + p * (LIMB / 4) + kk * 64;
#pragma unroll
    for (u32 h = 0; h < 2; ++h) {
      // Two scalar lines at a time; the barriers keep the compiler from requesting the next pair early.
      __builtin_amdgcn_sched_barrier(0);
      const a_line lo = *(const a_line*)(block + h * 16), hi = *(const a_line*)(block + 32 + h * 16);
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (u32 e = 0; e < 8; ++e) {
        const u32 r = 8 * h + e;
        acc[r][0] = dot4(hi[2 * e + 1], bhi.y,
                         dot4(hi[2 * e], bhi.x, dot4(lo[2 * e + 1], blo.y, dot4(lo[2 * e], blo.x, acc[r][0]))));
        acc[r][1] = dot4(hi[2 * e + 1], bhi.w,
                         dot4(hi[2 * e], bhi.z, dot4(lo[2 * e + 1], blo.w, dot4(lo[2 * e], blo.z, acc[r][1]))));
        // Pin the products here, as the WMMA path does: otherwise they sink past the walk with their operands spilled.
        asm volatile("" : "+v"(acc[r][0]), "+v"(acc[r][1]));
      }
    }
  }

  __device__ __forceinline__ void fold_plane(u32 p) {
    const int weight = WEIGHT[p];
    const float scale = (float)weight / (float)MOD;
#pragma unroll
    for (u32 r = 0; r < 16; ++r)
#pragma unroll
      for (u32 c = 0; c < 2; ++c) {
        total[r][c] = fold(total[r][c], acc[r][c], weight, scale);
        acc[r][c] = 0;
      }
  }

  __device__ __forceinline__ void reset() {
#pragma unroll
    for (u32 r = 0; r < 16; ++r)
#pragma unroll
      for (u32 c = 0; c < 2; ++c) {
        acc[r][c] = 0;
        total[r][c] = 0;
      }
  }

  // Column 64 * wave + 2l + c = point * 32 + nonce lane: point 2 * wave + (l >> 4), nonce lane 2 (l & 15) + c.
  __device__ __forceinline__ void store(int* c, u32 wave) const {
#pragma unroll
    for (u32 r = 0; r < 16; ++r)
#pragma unroll
      for (u32 j = 0; j < 2; ++j) c[r * N + (2 * (lane & 15) + j) * 32 + 2 * wave + (lane >> 4)] = (int)total[r][j];
  }
};
#else
struct Gemm {
  const int* limbs;
  const signed char* b;  // this wave's first column tile, lane offset applied
  u32 lane;
  v8i acc[4];
#if OCTOPUS_GFX11
  // gfx11's 16-byte fragments need more registers: the running totals wait in memory between planes (32 words per
  // lane in the workgroup's third buffer), so the walk steps do not spill.
  int* tot;
#else
  u32 total[4][8];
#endif
  frag bf[4];  // B fragments of the next K step

  // Load the B fragments of K step `step` (plane * 64 + kk). B is in gfx12 tile order (octopus_wmma_tile_index):
  // gfx11 joins a column's two eight-byte halves 128 bytes apart.
  __device__ __forceinline__ void fetch(u32 step) {
    const signed char* p = b + (u64)(step >> 6) * PLANE + (step & 63) * 256;
#pragma unroll
    for (u32 t = 0; t < 4; ++t) {
#if OCTOPUS_GFX11
      const v2i low = *(const v2i*)(p + t * (K / 16) * 256), high = *(const v2i*)(p + t * (K / 16) * 256 + 128);
      bf[t] = (v4i){low.x, low.y, high.x, high.y};
#else
      bf[t] = *(const v2i*)(p + t * (K / 16) * 256);
#endif
    }
  }

  // Four WMMAs of K step kk in plane p with the fragments fetched for it.
  __device__ __forceinline__ void mma(u32 p, u32 kk) {
#if OCTOPUS_GFX11
    const u32 w = kk * 64 + (lane & 15) * 4;  // row lane & 15: 16 contiguous K bytes (make_a's gfx11 order)
#else
    const u32 w = kk * 64 + lane * 2;
#endif
    const u32 qa = p < 3 ? p : (p == 5 ? 1 : 0), qb = p == 3 ? 1 : 2;
    frag a = *(const frag*)(limbs + qa * (LIMB / 4) + w);
    if (p >= 3) {
      const frag o = *(const frag*)(limbs + qb * (LIMB / 4) + w);
      a.x = add_i8x4(a.x, o.x);
      a.y = add_i8x4(a.y, o.y);
#if OCTOPUS_GFX11
      a.z = add_i8x4(a.z, o.z);
      a.w = add_i8x4(a.w, o.w);
#endif
    }
#pragma unroll
    for (u32 t = 0; t < 4; ++t) {
#if OCTOPUS_GFX11
      acc[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, bf[t], acc[t], false);
#else
      acc[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, bf[t], acc[t], false);
#endif
      // Pin the WMMA here: otherwise the compiler sinks all of a hash's WMMAs to their next use after the walk and
      // keeps every prefetched fragment live (spilled) until then.
      asm volatile("" : "+v"(acc[t]));
    }
  }

  __device__ __forceinline__ void fold_plane(u32 p) {
    const int weight = WEIGHT[p];
    const float scale = (float)weight / (float)MOD;
#if OCTOPUS_GFX11
    u32 total[4][8];
    if (p == 0) {
#pragma unroll
      for (u32 t = 0; t < 4; ++t)
#pragma unroll
        for (u32 e = 0; e < 8; ++e) total[t][e] = 0;
    } else {
#pragma unroll
      for (u32 q = 0; q < 8; ++q) {
        const uint4 v = ((const uint4*)tot)[q];
        total[q >> 1][(q & 1) * 4] = v.x;
        total[q >> 1][(q & 1) * 4 + 1] = v.y;
        total[q >> 1][(q & 1) * 4 + 2] = v.z;
        total[q >> 1][(q & 1) * 4 + 3] = v.w;
      }
    }
#endif
#pragma unroll
    for (u32 t = 0; t < 4; ++t) {
#pragma unroll
      for (u32 e = 0; e < 8; ++e) total[t][e] = fold(total[t][e], acc[t][e], weight, scale);
      acc[t] = (v8i){0, 0, 0, 0, 0, 0, 0, 0};
    }
#if OCTOPUS_GFX11
#pragma unroll
    for (u32 q = 0; q < 8; ++q)
      ((uint4*)tot)[q] = (uint4){total[q >> 1][(q & 1) * 4], total[q >> 1][(q & 1) * 4 + 1],
                                 total[q >> 1][(q & 1) * 4 + 2], total[q >> 1][(q & 1) * 4 + 3]};
#endif
  }

  __device__ __forceinline__ void reset() {
#pragma unroll
    for (u32 t = 0; t < 4; ++t) {
      acc[t] = (v8i){0, 0, 0, 0, 0, 0, 0, 0};
#if !OCTOPUS_GFX11
#pragma unroll
      for (u32 e = 0; e < 8; ++e) total[t][e] = 0;
#endif
    }
  }

  // D layout: lane l holds column 64 * wave + 16 * t + (l & 15) of tile t, rows 8 * (l >> 4) + e (gfx11:
  // 2e + (l >> 4)). Column point * 32 + nonce lane goes to c[row][nonce lane][point].
  __device__ __forceinline__ void store(int* c, u32 wave) const {
#if OCTOPUS_GFX11
    const int* const total4 = tot;
#define TOTAL(t, e) ((u32)total4[(t) * 8 + (e)])
#else
#define TOTAL(t, e) total[t][e]
#endif
#pragma unroll
    for (u32 t = 0; t < 4; ++t)
#pragma unroll
      for (u32 e = 0; e < 8; ++e) {
        const u32 row = OCTOPUS_GFX11 ? 2 * e + (lane >> 4) : 8 * (lane >> 4) + e;
        c[row * N + (16 * (t & 1) + (lane & 15)) * 32 + 2 * wave + (t >> 1)] = (int)TOTAL(t, e);
      }
#undef TOTAL
  }
};
#endif

// The 32 dependent page reads of one hash per team (hash `first` of each 16-lane team). With MMA, each step also
// runs K step first * 32 + a of the next batch's GEMM between issuing its page load and consuming it.
// `points` holds this lane's points 4 * (team_lane & 7) .. + 3 of the hash: lane a >> 2 forms step a's page index.
template <bool MMA>
__device__ __forceinline__ void walk_hash(const uint4* dag, u32 team_lane, u32 first, u32 initial, u32 mix[4],
                                          const uint4 points, Gemm& g) {
#pragma unroll
  for (u32 a = 0; a < 32; ++a) {
    // Steps stay in order: hoisting later steps' independent work would only add live registers.
    __builtin_amdgcn_sched_barrier(0);
    const u32 point = (a & 3) == 0 ? points.x : (a & 3) == 1 ? points.y : (a & 3) == 2 ? points.z : points.w;
    const u32 page = team_lane_value(fnv(initial ^ a ^ point, mix[a & 3]) % OCTOPUS_PAGES, a >> 2);
    // Each page is read once: a non-temporal load keeps the B fragments and products cached instead of the DAG
    // stream (walk alone 37.85 -> 38.43 MH/s, with the GEMM 35.03 -> 36.31).
    const u32x4 d = __builtin_nontemporal_load((const u32x4*)(dag + (u64)page * 16 + team_lane));
    if (MMA) {
      __builtin_amdgcn_sched_barrier(0);
      const u32 step = first * 32 + a;
      g.mma(step >> 6, step & 63);
      // The next K step's fragments load behind this page. Loads retire in order, so the page's wait leaves them in
      // flight, and they arrive before the next step consumes them (the last step reloads its own).
      g.fetch(step + 1 < 384 ? step + 1 : step);
      __builtin_amdgcn_sched_barrier(0);
    }
    mix[0] = fnv(mix[0], d.x);
    mix[1] = fnv(mix[1], d.y);
    mix[2] = fnv(mix[2], d.z);
    mix[3] = fnv(mix[3], d.w);
  }
}

// Coefficients of one nonce group (this wave) for the batch: lane l produces K entries row * 32 + l, written as three
// signed limbs in WMMA tile order (octopus_wmma_tile_index with the group as the row).
__device__ __forceinline__ void make_a(int* limbs, const u64 key[4], u64 nonce, u32 wave, u32 lane) {
  u64 v0 = key[0], v1 = key[1], v2 = key[2], v3 = key[3] ^ nonce;
  sip_round(v0, v1, v2, v3);
  sip_round(v0, v1, v2, v3);
  v0 ^= nonce;
  v2 ^= 0xffull;
#pragma unroll
  for (u32 i = 0; i < 4; ++i) sip_round(v0, v1, v2, v3);
  // Lane l's entries have K step 2 * row + l / 16 and K byte l & 15: gfx12 tiles put bytes 8..15 of a row 128 bytes
  // after bytes 0..7, gfx11 keeps a row's 16 bytes together.
#if OCTOPUS_GFX11
  signed char* const lb = (signed char*)limbs + ((lane & 16) ? 256 : 0) + wave * 16 + (lane & 15);
#else
  signed char* const lb =
      (signed char*)limbs + ((lane & 16) ? 256 : 0) + ((lane & 8) ? 128 : 0) + wave * 8 + (lane & 7);
#endif
#pragma unroll 2
  for (u32 row = 0; row < 32; ++row) {
    sip_round(v0, v1, v2, v3);
    u32 remaining = (u32)(v0 ^ v1 ^ v2 ^ v3) % MOD;
#if OCTOPUS_DOT4
    // All six planes (limbs and their pairwise sums), so the packed-dot GEMM reads every operand as a scalar.
    int limb[3];
#pragma unroll
    for (u32 q = 0; q < 3; ++q) {
      int digit = (int)(remaining & 127u);
      if (digit >= 64) digit -= 128;
      remaining = (u32)(((int)remaining - digit) / 128);
      limb[q] = digit;
    }
    const int planes[6] = {limb[0], limb[1], limb[2], limb[0] + limb[1], limb[0] + limb[2], limb[1] + limb[2]};
#pragma unroll
    for (u32 q = 0; q < 6; ++q) lb[q * LIMB + row * 512] = (signed char)planes[q];
#else
#pragma unroll
    for (u32 q = 0; q < 3; ++q) {
      int digit = (int)(remaining & 127u);
      if (digit >= 64) digit -= 128;
      remaining = (u32)(((int)remaining - digit) / 128);
      lb[q * LIMB + row * 512] = (signed char)digit;
    }
#endif
  }
}

// gfx12 also caps the walk at 192 VGPRs outright: the Windows HIP SDK's compiler (clang 21) does not hold
// waves_per_eu(8) to that budget and gave the walk 240 VGPRs without spills, 34.56 MH/s on the RX 9060 XT against 36.30
// at 192; Linux (ROCm 7.1) already allocates 192, and 240 there runs 34.84.
#if !OCTOPUS_DOT4 && !OCTOPUS_GFX11
#define OCTOPUS_WALK_VGPRS __attribute__((amdgpu_num_vgpr(192)))
#else
#define OCTOPUS_WALK_VGPRS
#endif
extern "C" __global__ __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8))) OCTOPUS_WALK_VGPRS
void octopus_walk(
    const unsigned char* header, const uint4* dag, const signed char* B, int* products, u64 start, u32 count,
    const unsigned char* target, Hits* hits, u32 is_test
#if OCTOPUS_DOT4
    // The same buffer as products: restrict lets the compiler read A with scalar loads (s_dcache_inv below keeps
    // them coherent with make_a's vector stores).
    , const int* __restrict__ a_in
#endif
    ) {
#if OCTOPUS_DOT4
  int* const products_wg = products + blockIdx.x * (2 * ROWS * N + 6 * LIMB / 4);
  int* const limbs = products_wg + 2 * ROWS * N;
#else
  __shared__ int limbs[3 * LIMB / 4];
#endif
#if OCTOPUS_GFX11
  // gfx11 keeps the hashes' final mix words in the remaining 16 KiB of LDS instead of 8 registers per lane.
  __shared__ u32 final_mix_lds[16 * 8 * 32];
#endif
  const u32 lane = threadIdx.x & 31, wave = threadIdx.x >> 5, team_lane = lane & 15;
#if !OCTOPUS_DOT4
  // Two product buffers per workgroup (gfx11: and the running totals).
  int* const products_wg = products + blockIdx.x * ((OCTOPUS_GFX11 ? 3 : 2) * ROWS * N);
#endif
  const u64 first_nonce = start & ~31ull;
  const u64 groups = ((start & 31) + count + 31) / 32;
  const u32 batches = (u32)((groups + ROWS - 1) / ROWS);
  if (blockIdx.x >= batches) return;
  const u32 mine = (batches - blockIdx.x + gridDim.x - 1) / gridDim.x;
  u64 key[4];
#pragma unroll
  for (u32 w = 0; w < 4; ++w) {
    u64 v = 0;
#pragma unroll
    for (u32 i = 0; i < 8; ++i) v |= (u64)header[w * 8 + i] << (8 * i);
    key[w] = v;
  }
  Gemm g;
#if !OCTOPUS_DOT4
  g.limbs = limbs;
#endif
#if OCTOPUS_DOT4
  g.b = B + (u64)(4 * wave + (lane >> 3)) * (K / 16) * 256 + 16 * (lane & 7);
  g.a = a_in + blockIdx.x * (2 * ROWS * N + 6 * LIMB / 4) + 2 * ROWS * N;
#elif OCTOPUS_GFX11
  g.b = B + (u64)wave * 4 * (K / 16) * 256 + (lane & 15) * 8;
#else
  g.b = B + (u64)wave * 4 * (K / 16) * 256 + lane * 8;
#endif
  g.lane = lane;
#if OCTOPUS_GFX11
  g.tot = products_wg + 2 * ROWS * N + (wave * 32 + lane) * 32;
#endif

  // Prologue: products of this workgroup's first batch.
  make_a(limbs, key, first_nonce + (u64)(blockIdx.x * ROWS + wave) * 32 + lane, wave, lane);
  __syncthreads();
#if OCTOPUS_DOT4
  // The scalar cache does not see vector stores: drop A lines read before make_a rewrote them.
  __builtin_amdgcn_s_dcache_inv();
#endif
  g.reset();
#pragma unroll 1
  for (u32 p = 0; p < 6; ++p) {
#if OCTOPUS_DOT4
#pragma unroll 1
#else
#pragma unroll 4
#endif
    for (u32 kk = 0; kk < 64; ++kk) {
      g.fetch(p * 64 + kk);
      g.mma(p, kk);
    }
    g.fold_plane(p);
  }
  g.store(products_wg, wave);
  __syncthreads();

#pragma unroll 1
  for (u32 iteration = 0; iteration < mine; ++iteration) {
    const u32 batch = blockIdx.x + iteration * gridDim.x;
    const bool next = iteration + 1 < mine;
    const u64 nonce = first_nonce + (u64)(batch * ROWS + wave) * 32 + lane;
    const int* const c = products_wg + (iteration & 1) * (ROWS * N);
    int* const c_next = products_wg + ((iteration + 1) & 1) * (ROWS * N);
    const uint4* const own = (const uint4*)(c + wave * N + lane * 32);
    u64 poly_hash = 0;
#pragma unroll
    for (u32 q = 0; q < 8; ++q) {
      const uint4 v = own[q];
      poly_hash = poly_hash * FNV ^ v.x;
      poly_hash = poly_hash * FNV ^ v.y;
      poly_hash = poly_hash * FNV ^ v.z;
      poly_hash = poly_hash * FNV ^ v.w;
    }
    u32 seed[16];
    {
      u64 st[25];
#pragma unroll
      for (u32 i = 0; i < 4; ++i) st[i] = key[i];
      st[4] = poly_hash;
      st[5] = 1;
#pragma unroll
      for (u32 i = 6; i < 25; ++i) st[i] = 0;
      st[8] = 0x8000000000000000ull;
      keccak_f(st);
#pragma unroll
      for (u32 i = 0; i < 8; ++i) {
        seed[2 * i] = (u32)st[i];
        seed[2 * i + 1] = (u32)(st[i] >> 32);
      }
    }
    if (next) make_a(limbs, key, first_nonce + (u64)((batch + gridDim.x) * ROWS + wave) * 32 + lane, wave, lane);
    __syncthreads();
#if OCTOPUS_DOT4
    __builtin_amdgcn_s_dcache_inv();
#endif
    // Unconditional, so the GEMM state is dead (not spilled) across the Keccak phases.
    g.reset();
    g.fetch(0);

    // Points 4 * (team_lane & 7) .. + 3 of the team's hash `first`, loaded one hash ahead.
    const uint4* const team_points = (const uint4*)(c + wave * N + (lane & 16) * 32) + (team_lane & 7);
    uint4 points = team_points[0];
#if OCTOPUS_GFX11
    u32* const final_mix = final_mix_lds + wave * 8 * 32;  // [word][lane]
#define FINAL_MIX(word, l) final_mix[(word) * 32 + (l)]
#else
    u32 final_mix[8];
#define FINAL_MIX(word, l) final_mix[word]
#endif
#pragma unroll 1
    for (u32 first = 0; first < 16; ++first) {
      const u32 initial = team_lane_value(seed[0], first);
      u32 mix[4];
#pragma unroll
      for (u32 part = 0; part < 4; ++part)
#pragma unroll
        for (u32 j = 0; j < 4; ++j) {
          const u32 v = team_lane_value(seed[part * 4 + j], first);
          if ((team_lane & 3) == part) mix[j] = v;
        }
      const uint4 current = points;
      points = team_points[(first < 15 ? first + 1 : first) * 8];
      // Batch b+1's 1,536 WMMAs per wave run four per step in hashes 0..11 (plane first / 2). Separate instantiations
      // keep the page-load wait exact: a join of the two paths would make the compiler wait for the B fragment loads
      // issued behind the page as well.
      const bool mma = next && first < 12;
      if (mma)
        walk_hash<true>(dag, team_lane, first, initial, mix, current, g);
      else
        walk_hash<false>(dag, team_lane, first, initial, mix, current, g);
      if (mma && (first & 1)) g.fold_plane(first >> 1);
      const u32 reduced = fnv(fnv(fnv(mix[0], mix[1]), mix[2]), mix[3]);
#pragma unroll
      for (u32 word = 0; word < 8; ++word) {
        const u32 compressed = fnv(team_lane_value(reduced, word), team_lane_value(reduced, word + 8));
        if (team_lane == first) FINAL_MIX(word, lane) = compressed;
      }
    }
    // After the walk: inside it, the compiler would hoist the 32 store addresses out of the hash loop.
    if (next) g.store(c_next, wave);

    {
      u64 st[25];
#pragma unroll
      for (u32 i = 0; i < 8; ++i) st[i] = (u64)seed[2 * i] | ((u64)seed[2 * i + 1] << 32);
#pragma unroll
      for (u32 i = 0; i < 4; ++i)
        st[8 + i] = (u64)FINAL_MIX(2 * i, lane) | ((u64)FINAL_MIX(2 * i + 1, lane) << 32);
#undef FINAL_MIX
      st[12] = 1;
#pragma unroll
      for (u32 i = 13; i < 25; ++i) st[i] = 0;
      st[16] = 0x8000000000000000ull;
      keccak_f(st);
      unsigned char out[32];
#pragma unroll
      for (u32 i = 0; i < 4; ++i)
#pragma unroll
        for (u32 j = 0; j < 8; ++j) out[i * 8 + j] = (unsigned char)(st[i] >> (8 * j));
      bool hit;
      if (is_test) {
        hit = nonce == start;
      } else {
        hit = true;
        for (u32 i = 0; i < 32; ++i)
          if (out[i] != target[i]) {
            hit = out[i] < target[i];
            break;
          }
      }
      if (hit && nonce >= start && nonce - start < count) {
        const u32 slot = atomicAdd(&hits->count, 1u);
        if (slot < OCTOPUS_MAX_HITS) {
          hits->nonce[slot] = nonce;
#pragma unroll
          for (u32 i = 0; i < 32; ++i) hits->hash[slot][i] = out[i];
        }
      }
    }
    __syncthreads();
  }
}
)HIP"
