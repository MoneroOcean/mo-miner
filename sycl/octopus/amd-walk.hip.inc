R"HIP(
// Persistent Octopus search for gfx12 and, with OCTOPUS_DOT4, for wave32 GPUs with packed int8 dot products (HIP source
// compiled at run time; the host prepends OCTOPUS_PAGES, OCTOPUS_MAX_HITS and OCTOPUS_DOT4). One 512-lane workgroup per
// compute unit loops over batches of 16 nonce groups (512 nonces, one WMMA row tile). While its 16 waves walk the DAG
// for batch b (wave = nonce group, two 16-lane teams per wave), they evaluate batch b+1's polynomials: after each
// dependent page load is issued and before it is consumed, a wave runs one K step of its 64 product columns (four
// 16x16x16 int8 WMMAs), so the WMMA work fills the load latency instead of competing with the walk as a separate
// kernel. Batch b+1's coefficients live in LDS as three int8 planes (48 KiB); its products go to one of two
// per-workgroup buffers that batch b+1's walk reads back, laid out per nonce ([group][nonce lane][point]) so a
// page-index lane loads its four points of the current hash in one 16-byte read.
// RX 9060 XT, 32 workgroups: walk alone 38.4 MH/s, walk + interleaved GEMM 36.3, the same GEMM after the walk 27.2.
// The packed-dot GEMM (OCTOPUS_DOT4) keeps its A planes in global memory instead of LDS; see its Gemm below.
// OCTOPUS_GFX11 selects gfx11's WMMA operand layout. OCTOPUS_TOOM selects five Toom-3 planes on Navi 31/32.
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
#ifndef OCTOPUS_TOOM
#define OCTOPUS_TOOM 0
#endif
// Producer/walker split of the packed-dot walk (needs OCTOPUS_DOT4 and OCTOPUS_TOOM; see its kernel below).
#ifndef OCTOPUS_SPLIT
#define OCTOPUS_SPLIT 0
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
constexpr u32 PLANES = OCTOPUS_TOOM ? 5 : 6, MMA_STEPS = PLANES * (K / 16);
// The WMMA GEMM leaves its running total in the accumulators: after slot s they hold center((carry + dot) * CARRY[s]
// mod MOD). CARRY[s] is the ratio of consecutive slot weights, and the final slot uses its own weight, so the last
// fold leaves sum(w * dot) mod MOD.
#if OCTOPUS_TOOM
// Toom-3 interpolation weights, ordered 3, 4, 0, 1, 2 by plane_of(). The first slot's dot can reach 2^24,
// with no carry. Subsequent |carry + dot| bounds are 16773120, 4710400, 9564160 and 17032192.
constexpr int WEIGHT[PLANES] = {-64, -16384, -8063, -341376, 349504};
constexpr int CARRY[PLANES] = {48008, -5461, -4032, -254, -8063};
constexpr u32 plane_of(u32 slot) { return slot < 2 ? slot + 3 : slot - 2; }
#else
// Radix-128 weights from native_weight() reduced mod MOD. The first slot's dot can reach 2^24, with no carry.
// Every later operand has magnitude <= 126, so 1024 * 126^2 + (MOD - 1) / 2 < 2^24.
constexpr int WEIGHT[PLANES] = {-16511, -16510, 16126, 128, 16384, 32766};
constexpr int CARRY[PLANES] = {-8064, -8064, 90833, 436573, 24194, 16126};
constexpr u32 plane_of(u32 slot) { return slot < 3 ? slot + 3 : slot - 3; }
#endif
constexpr bool carry_matches() {
  for (u32 s = 0; s + 1 < PLANES; ++s) {
    if (((long long)CARRY[s] * WEIGHT[plane_of(s + 1)] - WEIGHT[plane_of(s)]) % (long long)MOD != 0) return false;
  }
  return CARRY[PLANES - 1] == WEIGHT[plane_of(PLANES - 1)];
}
static_assert(carry_matches(), "CARRY must be the ratios of consecutive plane weights");
// CARRY / MOD, rounded once at compile time.
constexpr float carry_scale(u32 s) { return (float)CARRY[s] / (float)MOD; }
constexpr float CARRY_SCALE[PLANES] = {
    carry_scale(0), carry_scale(1), carry_scale(2), carry_scale(3), carry_scale(4),
#if !OCTOPUS_TOOM
    carry_scale(5),
#endif
};

struct Hits {
  u32 count;
  u64 nonce[OCTOPUS_MAX_HITS];
  unsigned char hash[OCTOPUS_MAX_HITS][32];
};

// The 16-byte quad q (points 4q .. 4q + 3) of nonce lane n in product row r. gfx11 groups four nonces: their quads
// interleave, so the product stores of a column fill whole lines and the hash loop's team reads spread over them
// (RX 7900 XT probe +5.4 %, RX 7800 XT flat; on gfx12 the plain c[row][nonce lane][point] order is 0.9 % faster).
#if OCTOPUS_GFX11
__device__ __forceinline__ u32 c_quad(u32 r, u32 n, u32 q) { return 256 * r + 32 * (n >> 2) + 4 * q + (n & 3); }
#endif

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

// Add independent bytes modulo 256.
__device__ __forceinline__ int add_i8x4(int a, int b) {
  const u32 ua = (u32)a, ub = (u32)b;
  return (int)(((ua & 0x7f7f7f7fu) + (ub & 0x7f7f7f7fu)) ^ ((ua ^ ub) & 0x80808080u));
}

#if OCTOPUS_TOOM
// Twice a packed low-seven-bit sum, less the third operand, independently modulo 256 in each byte.
__device__ __forceinline__ int toom_plane(int base, int c, int subtrahend) {
  const u32 lo = 0x7f7f7f7fu, hi = 0x80808080u;
  const u32 sum = ((u32)base & lo) + ((u32)c & lo), sub = (u32)subtrahend;
  const u32 twice = (sum & lo) << 1;
  return (int)(((twice | hi) - (sub & lo)) ^ ((twice ^ ~sub) & hi));
}

// Evaluate the first three planes with the same centered radix-128 digits as native_split_field().
__device__ __forceinline__ void split_toom(u32 value, int out[3]) {
  const int z = (int)value - (value > MOD / 2 ? (int)MOD : 0);
  int a = ((z + 64) & 127) - 64;
  const int q = (z - a) >> 7, low = (a - 126) >> 1;
  const int b = low + ((q - low) & 127);
  int c = (q - b) >> 7;
  const int two = a + 2 * b + 4 * c;
  const int k = (two < -126) - (two > 126);
  a += k;
  c += 63 * k;
  out[0] = a;
  out[1] = c;
  out[2] = a + b + c;
}
#endif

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

// x * multiplier mod MOD, centered in [-(MOD - 1) / 2, (MOD - 1) / 2], with scale = multiplier / MOD rounded to float.
// The float quotient gives |x * multiplier - q * MOD| < 1.5 MOD over each slot's entire input range, including
// Toom-3's final slot where float conversion of x can round. One correction each way then centers the remainder.
__device__ __forceinline__ int fold_carry(int x, int multiplier, float scale) {
  const int q = (int)rintf((float)x * scale);
  int r = (int)((u32)x * (u32)multiplier - (u32)q * MOD);
  r += r < -(int)(MOD / 2) ? (int)MOD : 0;
  r -= r > (int)(MOD / 2) ? (int)MOD : 0;
  return r;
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
// It takes the planes in the order 0..5 (slot = plane) and keeps running totals beside its accumulators.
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
  __device__ __forceinline__ void mma(u32 p, u32 kk) { mma(p, kk, blo, bhi); }

  __device__ __forceinline__ void mma(u32 p, u32 kk, const v4i blo, const v4i bhi) {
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

#if OCTOPUS_SPLIT
  // The split walk keeps the running total in the accumulators (CARRY, plane_of order) instead of in `total`.
  __device__ __forceinline__ void fold_slot(u32 slot) {
    const int multiplier = CARRY[slot];
    const float scale = CARRY_SCALE[slot];
#pragma unroll
    for (u32 r = 0; r < 16; ++r)
#pragma unroll
      for (u32 c = 0; c < 2; ++c) acc[r][c] = fold_carry(acc[r][c], multiplier, scale);
  }

  // Lane = point p: nonce (row r, nonce column j) lands at word p * 32 + ((2r + j) ^ p) of the wave's 4 KiB, so the
  // stores (consecutive lanes, one (r, j)) and the reads of one nonce's 32 points (lanes (r, j)) avoid bank conflicts.
  __device__ __forceinline__ void store_lds(int* wave_words) const {
    u32 p = lane;
#pragma unroll
    for (u32 r = 0; r < 16; ++r)
#pragma unroll
      for (u32 j = 0; j < 2; ++j) {
        // Opaque per store: otherwise the compiler forms all 32 addresses ahead of the turn loop and spills them.
        asm volatile("" : "+v"(p));
        const int v = acc[r][j];
        wave_words[p * 32 + ((2 * r + j) ^ p)] = v + (v < 0 ? (int)MOD : 0);
      }
  }
#endif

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
  v8i acc[4];  // the planes' dots on top of the folded carry of the earlier ones (CARRY)
  frag bf[4];  // B fragments of the next K step

  // Load the B fragments of K step `step` (slot * 64 + kk). B is in gfx12 tile order (octopus_wmma_tile_index):
  // gfx11 joins a column's two eight-byte halves 128 bytes apart.
  __device__ __forceinline__ void fetch(u32 step) {
    const signed char* p = b + (u64)plane_of(step >> 6) * PLANE + (step & 63) * 256;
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

  // Four WMMAs of K step kk of plane slot `slot` with the fragments fetched for it.
  __device__ __forceinline__ void mma(u32 slot, u32 kk) {
#if OCTOPUS_GFX11
    const u32 w = kk * 64 + (lane & 15) * 4;  // row lane & 15: 16 contiguous K bytes (make_a's gfx11 order)
#else
    const u32 w = kk * 64 + lane * 2;
#endif
    const u32 p = plane_of(slot);
#if OCTOPUS_TOOM
    // LDS holds a, c, one = a + b + c and plane 3 = 2(a + c) - one, which toom_plane4 turns into plane 4 =
    // 2(one + c) - a once slot 0 (plane 3) is folded.
    const frag a = *(const frag*)(limbs + (p < 3 ? p : 3) * (LIMB / 4) + w);
#else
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
#endif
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

  __device__ __forceinline__ void fold_plane(u32 slot) {
    const int multiplier = CARRY[slot];
    const float scale = CARRY_SCALE[slot];
#pragma unroll
    for (u32 t = 0; t < 4; ++t)
#pragma unroll
      for (u32 e = 0; e < 8; ++e) acc[t][e] = fold_carry(acc[t][e], multiplier, scale);
  }

  __device__ __forceinline__ void reset() {
#pragma unroll
    for (u32 t = 0; t < 4; ++t) acc[t] = (v8i){0, 0, 0, 0, 0, 0, 0, 0};
  }

  // After the last fold. D layout: lane l holds column 64 * wave + 16 * t + (l & 15) of tile t, rows 8 * (l >> 4) + e
  // (gfx11: 2e + (l >> 4)). Column point * 32 + nonce lane goes to c[row][nonce lane][point], in [0, MOD)
  // (gfx11 groups four nonces, see c_quad).
  __device__ __forceinline__ void store(int* c, u32 wave) const {
    // Every store goes to a wave-uniform address plus this one lane offset (in bytes). The barrier makes the compiler
    // form the offset here; it otherwise forms all 32 store offsets ahead of the batch loop and keeps them in scratch
    // memory, reloaded for every batch (spill slots, gfx11: 46 -> 14, gfx12: 16 -> 0).
#if OCTOPUS_GFX11
    // Word 4 c_quad(row, n, p >> 2) + (p & 3) with p = 2 wave + (t >> 1), n = 16 (t & 1) + (lane & 15) and row
    // 2e + (lane >> 4): the lane and wave part here, the rest per store.
    u32 at = 4 * ((lane >> 4) * N + 128 * ((lane & 15) >> 2) + 4 * (lane & 3) + 16 * (wave >> 1) + 2 * (wave & 1));
#else
    u32 at = 4 * ((OCTOPUS_GFX11 ? 1 : 8) * (lane >> 4) * N + (lane & 15) * 32 + 2 * wave);
#endif
    asm volatile("" : "+v"(at));
#pragma unroll
    for (u32 t = 0; t < 4; ++t)
#pragma unroll
      for (u32 e = 0; e < 8; ++e) {
        const int v = acc[t][e];
#if OCTOPUS_GFX11
        int* const p = (int*)((char*)(c + 2 * e * N + 512 * (t & 1) + (t >> 1)) + at);
#else
        int* const p = (int*)((char*)(c + (OCTOPUS_GFX11 ? 2 : 1) * e * N + 16 * (t & 1) * 32 + (t >> 1)) + at);
#endif
        *p = v + (v < 0 ? (int)MOD : 0);
      }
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
      g.fetch(step + 1 < MMA_STEPS ? step + 1 : step);
      __builtin_amdgcn_sched_barrier(0);
    }
    mix[0] = fnv(mix[0], d.x);
    mix[1] = fnv(mix[1], d.y);
    mix[2] = fnv(mix[2], d.z);
    mix[3] = fnv(mix[3], d.w);
  }
}

// Coefficients of one nonce group (this wave) for the batch: lane l produces K entries row * 32 + l, written as three
// signed planes in WMMA tile order (octopus_wmma_tile_index with the group as the row).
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
#if OCTOPUS_TOOM
    int planes[3];
    split_toom(remaining, planes);
#pragma unroll
    for (u32 q = 0; q < 3; ++q) lb[q * LIMB + row * 512] = (signed char)planes[q];
    lb[3 * LIMB + row * 512] = (signed char)(2 * (planes[0] + planes[1]) - planes[2]);  // modulo 256, as toom_plane
#if OCTOPUS_DOT4
    // The packed-dot GEMM reads every plane from global memory as scalars: plane 4 here, no later LDS rewrite.
    lb[4 * LIMB + row * 512] = (signed char)(2 * (planes[2] + planes[1]) - planes[0]);
#endif
#elif OCTOPUS_DOT4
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

#if OCTOPUS_TOOM && !OCTOPUS_DOT4
// After every wave folded slot 0, rewrite LDS plane 3 as plane 4 (eight words per thread). One shared evaluation
// replaces each wave's per-K-step reconstruction from three planes and frees the walk's spill slots (probe: RX 7800 XT
// +1.9 %, RX 7900 XT +0.3 %).
__device__ __forceinline__ void toom_plane4(int* limbs) {
  __syncthreads();
#pragma unroll
  for (u32 j = 0; j < 8; ++j) {
    const u32 i = threadIdx.x + 512 * j;
    limbs[3 * (LIMB / 4) + i] = toom_plane(limbs[2 * (LIMB / 4) + i], limbs[LIMB / 4 + i], limbs[i]);
  }
  __syncthreads();
}
#endif

// gfx12 also caps the walk at 192 VGPRs outright: the Windows HIP SDK's compiler (clang 21) does not hold
// waves_per_eu(8) to that budget and gave the walk 240 VGPRs without spills, 34.56 MH/s on the RX 9060 XT against 36.30
// at 192; Linux (ROCm 7.1) already allocates 192, and 240 there runs 34.84.
#if !OCTOPUS_DOT4 && !OCTOPUS_GFX11
#define OCTOPUS_WALK_VGPRS __attribute__((amdgpu_num_vgpr(192)))
#else
#define OCTOPUS_WALK_VGPRS
#endif
#if !OCTOPUS_SPLIT
extern "C" __global__ __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8))) OCTOPUS_WALK_VGPRS
void octopus_walk(
    const unsigned char* header, const uint4* dag, const signed char* B, int* products, u64 start, u32 count,
    const unsigned char* target, Hits* hits, u32 flags, u64 next_first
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
  // Toom adds a fourth plane (plane 3, then plane 4): 64 KiB.
  __shared__ int limbs[(OCTOPUS_TOOM ? 4 : 3) * LIMB / 4];
#endif
#if OCTOPUS_GFX11 && !OCTOPUS_TOOM
  // gfx11 keeps the hashes' final mix words in the remaining 16 KiB of LDS instead of 8 registers per lane.
  __shared__ u32 final_mix_lds[16 * 8 * 32];
#endif
  const u32 lane = threadIdx.x & 31, wave = threadIdx.x >> 5, team_lane = lane & 15;
#if !OCTOPUS_DOT4
  // Two product buffers per workgroup.
  int* const products_wg = products + blockIdx.x * (2 * ROWS * N);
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

  // Prologue: products of this workgroup's first batch (skipped when flags & 2 adopts Buffer 0 carried by the prior launch).
  if (!(flags & 2u)) {
    make_a(limbs, key, first_nonce + (u64)(blockIdx.x * ROWS + wave) * 32 + lane, wave, lane);
    __syncthreads();
#if OCTOPUS_DOT4
    // The scalar cache does not see vector stores: drop A lines read before make_a rewrote them.
    __builtin_amdgcn_s_dcache_inv();
#endif
    g.reset();
#pragma unroll 1
    for (u32 slot = 0; slot < PLANES; ++slot) {
#if OCTOPUS_DOT4
#pragma unroll 1
#else
#pragma unroll 4
#endif
      for (u32 kk = 0; kk < 64; ++kk) {
        g.fetch(slot * 64 + kk);
        g.mma(slot, kk);
      }
      g.fold_plane(slot);
#if OCTOPUS_TOOM && !OCTOPUS_DOT4
      if (slot == 0) toom_plane4(limbs);
#endif
    }
    g.store(products_wg, wave);
    __syncthreads();
  }

  const bool is_test = (flags & 1u) != 0u;
#pragma unroll 1
  for (u32 iteration = 0; iteration < mine; ++iteration) {
    const u32 batch = blockIdx.x + iteration * gridDim.x;
    const bool in_call = iteration + 1 < mine;
    const bool carry = !in_call && (flags & 4u);
    const bool next = in_call || carry;
    const u64 nonce = first_nonce + (u64)(batch * ROWS + wave) * 32 + lane;
    const int* const c = products_wg + (iteration & 1) * (ROWS * N);
    int* const c_next = products_wg + ((iteration + 1) & 1) * (ROWS * N);
#if OCTOPUS_GFX11
    const uint4* const own = (const uint4*)c + c_quad(wave, lane, 0);
#define OWN_QUAD(q) own[4 * (q)]
#else
    const uint4* const own = (const uint4*)(c + wave * N + lane * 32);
#define OWN_QUAD(q) own[q]
#endif
    u64 poly_hash = 0;
#pragma unroll
    for (u32 q = 0; q < 8; ++q) {
      const uint4 v = OWN_QUAD(q);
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
    if (next) {
      const u64 next_nonce = in_call ? first_nonce + (u64)((batch + gridDim.x) * ROWS + wave) * 32 + lane
                                     : next_first + (u64)(blockIdx.x * ROWS + wave) * 32 + lane;
      make_a(limbs, key, next_nonce, wave, lane);
    }
    __syncthreads();
#if OCTOPUS_DOT4
    __builtin_amdgcn_s_dcache_inv();
#endif
    // Unconditional, so the GEMM state is dead (not spilled) across the Keccak phases.
    g.reset();
    g.fetch(0);

    // Points 4 * (team_lane & 7) .. + 3 of the team's hash `first`, loaded one hash ahead.
#if OCTOPUS_GFX11
    const uint4* const team_points = (const uint4*)c + c_quad(wave, lane & 16, team_lane & 7);
#define TEAM_QUAD(h) team_points[c_quad(0, h, 0)]
#else
    const uint4* const team_points = (const uint4*)(c + wave * N + (lane & 16) * 32) + (team_lane & 7);
#define TEAM_QUAD(h) team_points[(h) * 8]
#endif
    uint4 points = team_points[0];
#if OCTOPUS_GFX11 && !OCTOPUS_TOOM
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
      points = TEAM_QUAD(first < 15 ? first + 1 : first);
      // Batch b+1's WMMAs run four per step, two hashes per plane. Separate instantiations keep the page-load wait
      // exact: a join of the two paths would make the compiler wait for the B fragments issued behind the page.
      const bool mma = next && first < MMA_STEPS / 32;
      if (mma)
        walk_hash<true>(dag, team_lane, first, initial, mix, current, g);
      else
        walk_hash<false>(dag, team_lane, first, initial, mix, current, g);
      if (mma && (first & 1)) g.fold_plane(first >> 1);
#if OCTOPUS_TOOM && !OCTOPUS_DOT4
      if (next && first == 1) toom_plane4(limbs);  // workgroup-uniform: every wave just folded slot 0
#endif
      const u32 reduced = fnv(fnv(fnv(mix[0], mix[1]), mix[2]), mix[3]);
#pragma unroll
      for (u32 word = 0; word < 8; ++word) {
        const u32 compressed = fnv(team_lane_value(reduced, word), team_lane_value(reduced, word + 8));
        if (team_lane == first) FINAL_MIX(word, lane) = compressed;
      }
    }
    // After the walk: inside it, the compiler would hoist the 32 store addresses out of the hash loop.
    // On the final iteration when carrying into Buffer 0 (workgroup-uniform), finish reading `c` across all waves
    // before `g.store` scatters into Buffer 0 (which aliases `c` whenever `mine` is odd).
    if (carry) __syncthreads();
    if (next) g.store(carry ? products_wg : c_next, wave);

    {
      u64 st[25];
#pragma unroll
      for (u32 i = 0; i < 8; ++i) st[i] = (u64)seed[2 * i] | ((u64)seed[2 * i + 1] << 32);
#pragma unroll
      for (u32 i = 0; i < 4; ++i)
        st[8 + i] = (u64)FINAL_MIX(2 * i, lane) | ((u64)FINAL_MIX(2 * i + 1, lane) << 32);
#undef FINAL_MIX
#undef OWN_QUAD
#undef TEAM_QUAD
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
#else
// Producer/walker split of the packed-dot walk (Navi 21): waves 0-7 produce, waves 8-15 walk, one barrier per turn. A turn
// is 256 nonces: nonce columns 16h .. 16h + 15 of all 16 rows of a batch (two turns per batch). Producer wave w owns nonce
// columns 16h + 2w + j (j = 0, 1); its lane p is point p, so a lane holds 16 rows x 2 columns = 32 accumulators and B
// column 32p + 16h + 2w + j sits at 64 (8h + w) + 2p + j (native_make_b with split columns). In turn t a producer
//   - finalizes turn t - 2 (final Keccak and target test; its slot is reused below), then
//   - runs the five-plane GEMM for turn t into LDS (the Keccaks stay outside the accumulators' lifetime), hashes its two
//     nonces' points into the seed Keccak (seeds go to global memory, slot t & 1) and
//   - evaluates its row 8h + w of the next batch's coefficients (A, global, double-buffered per batch);
// while a walker team (row g, nonce columns 16h .. 16h + 15, one lane per nonce) walks turn t - 1: four hashes in
// lockstep per team, all four page loads of a step in flight before any is consumed, and leaves each hash's compressed
// mix in global memory (slot (t - 1) & 1) for its finalization in turn t + 1.
constexpr u32 TURN = 256, SPLIT_CHAINS = 4, A_INTS = PLANES * LIMB / 4, SEED_INTS = 2 * TURN * 16, MIX_INTS = 2 * TURN * 8;
static_assert(OCTOPUS_DOT4 && OCTOPUS_TOOM, "the split walk is the packed-dot Toom-3 walk");
static_assert(2 * A_INTS + SEED_INTS + MIX_INTS <= 2 * ROWS * N + 6 * LIMB / 4, "workgroup buffer too small");

// Lane i (< 8) of each 16-lane team: the compressed mix word i, fnv(reduced of lane i, reduced of lane i + 8).
__device__ __forceinline__ u32 team_compress(u32 v) {
  u32 lo = __builtin_amdgcn_permlane16(v, v, 0x76543210u, 0x76543210u, true, false);
  u32 hi = __builtin_amdgcn_permlane16(v, v, 0xfedcba98u, 0xfedcba98u, true, false);
  asm volatile("" : "+v"(lo), "+v"(hi));
  return fnv(lo, hi);
}

extern "C" __global__ __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8)))
void octopus_walk(
    const unsigned char* header, const uint4* dag, const signed char* B, int* products, u64 start, u32 count,
    const unsigned char* target, Hits* hits, u32 flags, u64 /*next_first*/,
    const int* __restrict__ a_in) {  // the same buffer as products, read as scalars (s_dcache_inv below)
  __shared__ int lds[2][TURN * 32];  // [turn parity][wave][point][(2 row + column) ^ point]
  const u32 lane = threadIdx.x & 31, wave = threadIdx.x >> 5, team_lane = lane & 15;
  constexpr u32 wg_ints = 2 * ROWS * N + 6 * LIMB / 4;
  int* const wg = products + blockIdx.x * wg_ints;
  const int* const a_wg = a_in + blockIdx.x * wg_ints;
  u32* const seeds = (u32*)wg + 2 * A_INTS;  // [turn parity][row][nonce column][16 words]
  u32* const mixes = seeds + SEED_INTS;      // [turn parity][row][nonce column][8 words]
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
  const bool producer = wave < 8;
  // A producer lane is nonce (row pr, column 2 wave + pj) of the turn's half; slot = its index in the seed and mix arrays.
  const u32 pr = lane & 15, pj = lane >> 4;
  const u64 batch_nonce = first_nonce + (u64)blockIdx.x * ROWS * 32;

  const auto make_next_a = [&](u32 batch_index, u32 row) {
    make_a(wg + (batch_index & 1) * A_INTS, key,
           first_nonce + (u64)((blockIdx.x + batch_index * gridDim.x) * ROWS + row) * 32 + lane, row, lane);
  };
  if (producer) {
    make_next_a(0, wave);
    make_next_a(0, wave + 8);
  }
  __syncthreads();

  // Turn t of this workgroup: batch t >> 1, nonce columns 16 (t & 1) ..; products into lds[t & 1], seeds into slot t & 1.
  const auto produce = [&](u32 t) {
    const u32 b = t >> 1, h = t & 1, slot = h * TURN + pr * 16 + 2 * wave + pj;
    {
      Gemm g;
      g.a = a_wg + (b & 1) * A_INTS;
      g.b = B + (u64)(4 * (8 * h + wave) + (lane >> 3)) * (K / 16) * 256 + 16 * (lane & 7);
      g.lane = lane;
      g.reset();
#pragma unroll 1
      for (u32 s = 0; s < PLANES; ++s) {
        const u32 plane = plane_of(s);
        g.fetch(plane * 64);
        // The next K step's B bytes load behind this step's dot products.
#pragma unroll 2
        for (u32 kk = 0; kk < 64; ++kk) {
          const v4i lo = g.blo, hi = g.bhi;
          g.fetch(plane * 64 + (kk < 63 ? kk + 1 : kk));
          g.mma(plane, kk, lo, hi);
        }
        g.fold_slot(s);
      }
      g.store_lds(lds[h] + wave * 1024);
    }
    __builtin_amdgcn_wave_barrier();
    // Opaque: the 32 conflict-free read offsets (point ^ column) stay out of registers between turns.
    u32 column = 2 * pr + pj;
    asm volatile("" : "+v"(column));
    const int* const own = lds[h] + wave * 1024;
    u64 poly_hash = 0;
#pragma unroll
    for (u32 p = 0; p < 32; ++p) poly_hash = poly_hash * FNV ^ (u32)own[p * 32 + (column ^ p)];
    u64 st[25];
#pragma unroll
    for (u32 i = 0; i < 4; ++i) st[i] = key[i];
    st[4] = poly_hash;
    st[5] = 1;
#pragma unroll
    for (u32 i = 6; i < 25; ++i) st[i] = 0;
    st[8] = 0x8000000000000000ull;
    keccak_f(st);
    uint4* const out = (uint4*)(seeds + slot * 16);
#pragma unroll
    for (u32 q = 0; q < 4; ++q)
      out[q] = make_uint4((u32)st[2 * q], (u32)(st[2 * q] >> 32), (u32)st[2 * q + 1], (u32)(st[2 * q + 1] >> 32));
    if (b + 1 < mine) make_next_a(b + 1, 8 * h + wave);
  };

  // Final Keccak and target test of turn t.
  const auto finalize = [&](u32 t) {
    const u32 b = t >> 1, h = t & 1, slot = h * TURN + pr * 16 + 2 * wave + pj;
    const u64 nonce = batch_nonce + (u64)b * gridDim.x * ROWS * 32 + pr * 32 + 16 * h + 2 * wave + pj;
    u64 st[25];
    const uint4* const sp = (const uint4*)(seeds + slot * 16);
    const uint4* const mp = (const uint4*)(mixes + slot * 8);
#pragma unroll
    for (u32 q = 0; q < 4; ++q) {
      const uint4 v = sp[q];
      st[2 * q] = (u64)v.x | ((u64)v.y << 32);
      st[2 * q + 1] = (u64)v.z | ((u64)v.w << 32);
    }
#pragma unroll
    for (u32 q = 0; q < 2; ++q) {
      const uint4 v = mp[q];
      st[8 + 2 * q] = (u64)v.x | ((u64)v.y << 32);
      st[9 + 2 * q] = (u64)v.z | ((u64)v.w << 32);
    }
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
    if (flags & 1u) {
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
      const u32 hit_slot = atomicAdd(&hits->count, 1u);
      if (hit_slot < OCTOPUS_MAX_HITS) {
        hits->nonce[hit_slot] = nonce;
#pragma unroll
        for (u32 i = 0; i < 32; ++i) hits->hash[hit_slot][i] = out[i];
      }
    }
  };

  // Walk turn t: team g = row g's 16 nonces (lane = nonce column), SPLIT_CHAINS hashes at a time.
  const auto walk = [&](u32 t) {
    // Opaque, so the per-lane point addresses below are formed here and not kept in registers through the producers' phases.
    u32 walk_lane = lane;
    asm volatile("" : "+v"(walk_lane));
    const u32 h = t & 1, g = (wave - 8) * 2 + (walk_lane >> 4), team_lane = walk_lane & 15, column = 4 * (team_lane & 7);
    const int* const points = lds[h];
    u32 seed[16];
    {
      const uint4* const sp = (const uint4*)(seeds + (h * TURN + g * 16 + team_lane) * 16);
#pragma unroll
      for (u32 q = 0; q < 4; ++q) {
        const uint4 v = sp[q];
        seed[4 * q] = v.x;
        seed[4 * q + 1] = v.y;
        seed[4 * q + 2] = v.z;
        seed[4 * q + 3] = v.w;
      }
    }
#pragma unroll 1
    for (u32 first0 = 0; first0 < 16; first0 += SPLIT_CHAINS) {
      u32 initial[SPLIT_CHAINS], mix[SPLIT_CHAINS][4], point[SPLIT_CHAINS][4];
#pragma unroll
      for (u32 c = 0; c < SPLIT_CHAINS; ++c) {
        const u32 first = first0 + c;
        initial[c] = team_lane_value(seed[0], first);
#pragma unroll
        for (u32 part = 0; part < 4; ++part)
#pragma unroll
          for (u32 j = 0; j < 4; ++j) {
            const u32 v = team_lane_value(seed[part * 4 + j], first);
            if ((team_lane & 3) == part) mix[c][j] = v;
          }
        // Hash `first` is nonce column first: wave first >> 1, column first & 1 (= c & 1) of the producer's layout.
        const int* const hash_points = points + (first >> 1) * 1024;
#pragma unroll
        for (u32 e = 0; e < 4; ++e) point[c][e] = hash_points[(column + e) * 32 + ((2 * g + (c & 1)) ^ (column + e))];
      }
#pragma unroll
      for (u32 a = 0; a < 32; ++a) {
        __builtin_amdgcn_sched_barrier(0);
        u32x4 d[SPLIT_CHAINS];
#pragma unroll
        for (u32 c = 0; c < SPLIT_CHAINS; ++c) {
          const u32 page = team_lane_value(fnv(initial[c] ^ a ^ point[c][a & 3], mix[c][a & 3]) % OCTOPUS_PAGES, a >> 2);
          d[c] = __builtin_nontemporal_load((const u32x4*)(dag + (u64)page * 16 + team_lane));
        }
#pragma unroll
        for (u32 c = 0; c < SPLIT_CHAINS; ++c) {
          mix[c][0] = fnv(mix[c][0], d[c].x);
          mix[c][1] = fnv(mix[c][1], d[c].y);
          mix[c][2] = fnv(mix[c][2], d[c].z);
          mix[c][3] = fnv(mix[c][3], d[c].w);
        }
      }
#pragma unroll
      for (u32 c = 0; c < SPLIT_CHAINS; ++c) {
        const u32 compressed = team_compress(fnv(fnv(fnv(mix[c][0], mix[c][1]), mix[c][2]), mix[c][3]));
        if (team_lane < 8) mixes[(h * TURN + g * 16 + first0 + c) * 8 + team_lane] = compressed;
      }
    }
  };

  // Two more turns than there are batches' halves: turn t is produced in step t, walked in t + 1, finalized in t + 2.
  const u32 turns = 2 * mine;
#pragma unroll 1
  for (u32 t = 0; t < turns + 2; ++t) {
    if (producer) {
      __builtin_amdgcn_s_dcache_inv();  // the scalar cache does not see make_a's vector stores
      if (t >= 2) finalize(t - 2);
      if (t < turns) produce(t);
    } else if (t >= 1 && t <= turns) {
      walk(t - 1);
    }
    __syncthreads();
  }
}
#endif
)HIP"
