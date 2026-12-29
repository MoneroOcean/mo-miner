// Runtime-compiled matrix/transcript loop (gfx12 or gfx11 wave64 WMMA, or dot4); producers and proofs remain shared SYCL.
R"===HIP(

typedef unsigned char      uint8_t;
typedef signed char        int8_t;
typedef unsigned int       uint32_t;
typedef unsigned long long uint64_t;
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(4)));

#ifndef PEARLHASH_ER
#define PEARLHASH_ER 12
#endif
#ifndef PEARLHASH_EC
#define PEARLHASH_EC 4
#endif
#ifndef PEARLHASH_K
#define PEARLHASH_K 4096
#endif
#ifndef PEARLHASH_RANK
#define PEARLHASH_RANK 256
#endif
#ifndef PEARLHASH_K_UNROLL
#define PEARLHASH_K_UNROLL 1
#endif
// 1: v_dot4_i32_i8 (gfx906, gfx1011, gfx1012, gfx103x), 2: v_dot4_i32_iu8 (gfx11, gfx12), 0: WMMA.
#ifndef PEARLHASH_DOT4
#define PEARLHASH_DOT4 0
#endif
// 1: the packed-dot kernel of wave32 GPUs, whose A operands are wave-uniform scalars (second kernel below).
#ifndef PEARLHASH_SCALAR_A
#define PEARLHASH_SCALAR_A 0
#endif

// Mirrors the host Result layout in matrix.inc: up to 64 distinct winning tiles per attempt.
constexpr int kPearlHashWinners = 64;
struct PearlHashWinner {
  uint32_t row, col;
  uint8_t jackpot[32];
};
struct PearlHashResult {
  int found;
  uint32_t seed, chk;
  PearlHashWinner winners[kPearlHashWinners];
};

#define DEV __device__ __forceinline__

DEV uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
DEV uint32_t rotl32(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

// BLAKE3 quarter-round on state words a,b,c,d with message words mx,my (32-bit wraparound).
DEV void b3_g(uint32_t* s, int a, int b, int c, int d, uint32_t mx, uint32_t my) {
  s[a] = s[a] + s[b] + mx;
  s[d] = rotr32(s[d] ^ s[a], 16);
  s[c] = s[c] + s[d];
  s[b] = rotr32(s[b] ^ s[c], 12);
  s[a] = s[a] + s[b] + my;
  s[d] = rotr32(s[d] ^ s[a], 8);
  s[c] = s[c] + s[d];
  s[b] = rotr32(s[b] ^ s[c], 7);
}

// One BLAKE3 round; the caller permutes m between rounds.
DEV void b3_round(uint32_t* s, const uint32_t* m) {
  b3_g(s, 0, 4, 8, 12, m[0], m[1]);
  b3_g(s, 1, 5, 9, 13, m[2], m[3]);
  b3_g(s, 2, 6, 10, 14, m[4], m[5]);
  b3_g(s, 3, 7, 11, 15, m[6], m[7]);
  b3_g(s, 0, 5, 10, 15, m[8], m[9]);
  b3_g(s, 1, 6, 11, 12, m[10], m[11]);
  b3_g(s, 2, 7, 8, 13, m[12], m[13]);
  b3_g(s, 3, 4, 9, 14, m[14], m[15]);
}

// PearlHash's jackpot input is exactly one 64-byte block. Specializing the general BLAKE3 routine to
// that fixed keyed/root case saves the chunk-state machinery in every 16x16 output tile.
DEV void b3_keyed_64(const uint32_t block[16], const uint8_t* key, uint32_t out[8]) {
  const int perm[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
  uint32_t cv[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i)
    cv[i] = (uint32_t)key[i * 4] | ((uint32_t)key[i * 4 + 1] << 8) |
            ((uint32_t)key[i * 4 + 2] << 16) | ((uint32_t)key[i * 4 + 3] << 24);
  uint32_t s[16] = {cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
                    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                    0u, 0u, 64u, 27u}; // CHUNK_START | CHUNK_END | ROOT | KEYED_HASH
  uint32_t m[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    m[i] = block[i];
  }
  #pragma unroll
  for (int r = 0; r < 7; ++r) {
    b3_round(s, m);
    if (r != 6) {
      uint32_t p[16];
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        p[i] = m[perm[i]];
      }
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        m[i] = p[i];
      }
    }
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    out[i] = s[i] ^ s[i + 8];
  }
}

// Keyed-BLAKE3 one 16-word transcript and test the little-endian jackpot <= target inclusively.
DEV bool tile_wins(const uint32_t tr[16], const uint8_t* key, const uint8_t* target,
                   uint32_t jackpot[8]) {
  b3_keyed_64(tr, key, jackpot);
#if defined(PEARLHASH_GFX12_PIPELINE) && __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b64)
  // Most significant word first. Assemble from bytes so no target alignment is required.
  #pragma unroll
  for (int i = 7; i >= 0; --i) {
    const uint32_t word = (uint32_t)target[4 * i] | ((uint32_t)target[4 * i + 1] << 8) |
                          ((uint32_t)target[4 * i + 2] << 16) | ((uint32_t)target[4 * i + 3] << 24);
    if (jackpot[i] != word) return jackpot[i] < word;
  }
#else
  for (int i = 31; i >= 0; --i) {
    const uint8_t byte = (uint8_t)(jackpot[i >> 2] >> ((i & 3) * 8));
    if (byte < target[i]) return true;
    if (byte > target[i]) return false;
  }
#endif
  return true;
}


// Debug-only position-salted transcript checksum (MOM_PEARLHASH_CHK); not part of consensus.
DEV uint32_t tile_mix(uint32_t row, uint32_t col, const uint32_t tr[16]) {
  uint32_t h = row * 2654435761u + col * 2246822519u + 0x9e3779b9u;
  #pragma unroll
  for (int w = 0; w < 16; ++w) {
    h = (h ^ tr[w]) * 16777619u + (uint32_t)w;
  }
  return h;
}

// Atomically record debug checksum and claim a bounded winner slot if the tile jackpot passes.
DEV void record_tile(uint32_t proof_row, uint32_t proof_col, const uint32_t tr_hash[16], const uint8_t* key,
                     const uint8_t* target, PearlHashResult* result, uint32_t seed, int debug_checksum) {
  if (debug_checksum) atomicAdd(&result->chk, tile_mix(proof_row, proof_col, tr_hash));
  uint32_t jackpot[8];
  if (!tile_wins(tr_hash, key, target, jackpot)) return;
  const int slot = atomicAdd(&result->found, 1);
  if (slot >= kPearlHashWinners) return;
  PearlHashWinner& winner = result->winners[slot];
  if (slot == 0) result->seed = seed;
  winner.row = proof_row;
  winner.col = proof_col;
  #pragma unroll
  for (int w = 0; w < 8; ++w) {
    winner.jackpot[w * 4] = (uint8_t)jackpot[w];
    winner.jackpot[w * 4 + 1] = (uint8_t)(jackpot[w] >> 8);
    winner.jackpot[w * 4 + 2] = (uint8_t)(jackpot[w] >> 16);
    winner.jackpot[w * 4 + 3] = (uint8_t)(jackpot[w] >> 24);
  }
}

// The host slices launches by the same A band height in row groups.
#ifndef PEARLHASH_CACHE_ROWS
#define PEARLHASH_CACHE_ROWS (131072 / PEARLHASH_K < 16 ? 16 : 131072 / PEARLHASH_K > 64 ? 64 : 131072 / PEARLHASH_K)
#endif
// Map a wave index to its (ER*16)x(EC*16) output block. Grids that are multiples of the cache
// block walk rows inside column bands for L2 reuse; others fall back to row-major order.
DEV void wave_groups(uint32_t wave, int m, int n, int* row_group, int* col_group) {
  const int blocks_m = m / (16 * PEARLHASH_ER) + (m % (16 * PEARLHASH_ER) != 0);
  const int blocks_n = n / (16 * PEARLHASH_EC) + (n % (16 * PEARLHASH_EC) != 0);
  // By default a 24-MiB A band (192*K bytes per row group), with bounded B reuse/launch sizes.
  constexpr int cache_rows = PEARLHASH_CACHE_ROWS;
  constexpr int cache_columns = 8;
  if (blocks_m % cache_rows == 0 && blocks_n % cache_columns == 0) {
    const int block_area = cache_rows * cache_columns;
    const uint32_t block = wave / (uint32_t)block_area;
    const uint32_t inner = wave - block * (uint32_t)block_area;
    const int blocks_w = blocks_n / cache_columns;
    *row_group = (int)(block / (uint32_t)blocks_w) * cache_rows +
                 (int)(inner / cache_columns);
    *col_group = (int)(block % (uint32_t)blocks_w) * cache_columns +
                 (int)(inner % cache_columns);
  } else {
    *row_group = (int)(wave / (uint32_t)blocks_n);
    *col_group = (int)(wave - (uint32_t)*row_group * (uint32_t)blocks_n);
  }
}

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#define PEARLHASH_GFX11 1
#else
#define PEARLHASH_GFX11 0
#endif
#if PEARLHASH_DOT4 || PEARLHASH_GFX11 || defined(__gfx1200__) || defined(__gfx1201__)
#if PEARLHASH_DOT4
#define PEARLHASH_RAW_BUFFER 0
// Signed int8 dot product of four packed bytes, accumulated into c.
DEV int pearlhash_dot4(int a, int b, int c) {
#if PEARLHASH_DOT4 == 1
  return __builtin_amdgcn_sdot4(a, b, c, false);
#else
  return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#endif
}
#elif PEARLHASH_GFX11
#define PEARLHASH_RAW_BUFFER 0
// gfx11 WMMA takes one row's 16 K bytes per lane, the same in all four 16-lane groups. In the shared packed layout
// (amd_wmma_offset) a row's 32-byte K group is four 8-byte pieces 128 bytes apart, each holding four K bytes of
// both 16-K phases, so a lane gathers one phase as four words.
DEV v4i pearlhash_gfx11_operand(const int8_t* group, uint32_t row, int phase) {
  const int* const words = reinterpret_cast<const int*>(group + row * 8u) + phase;
  return v4i{words[0], words[32], words[64], words[96]};
}
// PEARLHASH_GFX11_BUFFER (host-selected): 0 loads through per-tile 64-bit addresses and splits each 13x4 group over two
// units. Mode 2 uses buffer resources and one unit per group on parts with a 1,536-entry VGPR file. Mode 3 packs
// a whole K16 row for one vector load. Descriptor flags match gfx12 and out-of-range offsets read zero.
#ifndef PEARLHASH_GFX11_BUFFER
#define PEARLHASH_GFX11_BUFFER 0
#endif
#if PEARLHASH_GFX11_BUFFER
template <int Tiles>
DEV __amdgpu_buffer_rsrc_t pearlhash_gfx11_resource(const int8_t* base, int tile, int available) {
  constexpr uint64_t tile_bytes = (uint64_t)PEARLHASH_K * 16u;
  static_assert(tile_bytes * Tiles <= 0x7fffffffu, "PearlHash buffer offsets exceed signed range");
  const int first = __builtin_amdgcn_readfirstlane(tile);
  const int count = __builtin_amdgcn_readfirstlane(available < 0 ? 0 : (available < Tiles ? available : Tiles));
  return __builtin_amdgcn_make_buffer_rsrc((void*)(base + (uint64_t)first * tile_bytes), (short)0,
                                           tile_bytes * (uint64_t)count, 0x31004000u);
}
// PEARLHASH_GFX11_PREFETCH (host-selected, unit-per-group kernel only): how many A tiles ahead of the multiplying one a
// wave loads. 0 loads each tile just before its four WMMAs, and the compiler then waits out every load (vmcnt(0)
// thirteen times per phase), leaving each SIMD's three waves to cover the latency with 4 x 32 cycles of WMMA each.
// At 2 or more the piece offsets 128/256/384 move from per-lane to scalar offsets, twelve VGPRs fewer: HIPRTC 7.1.1
// allocates 250 VGPRs at 0, 254 at 1, 246 at 2 and 250 at 3 (without the move 2 spills), all at 3 waves per SIMD.
#ifndef PEARLHASH_GFX11_PREFETCH
#define PEARLHASH_GFX11_PREFETCH 0
#endif
// pearlhash_gfx11_operand through the resource: the same four words, at lane offsets 0/128/256/384 of the K group.
DEV v4i pearlhash_gfx11_operand_buffer(__amdgpu_buffer_rsrc_t resource, int tile, int kk, uint32_t row, int phase) {
  const int scalar = __builtin_amdgcn_readfirstlane(tile * (PEARLHASH_K * 16) + kk * 16);
#if PEARLHASH_GFX11_BUFFER == 3
  return __builtin_amdgcn_raw_buffer_load_b128(resource, (int)(row * 16u) + phase * 256, scalar, 0);
#else
  const int lane = (int)(row * 8u) + phase * 4;
#if PEARLHASH_GFX11_PREFETCH >= 2
  return v4i{(int)__builtin_amdgcn_raw_buffer_load_b32(resource, lane, scalar, 0),
             (int)__builtin_amdgcn_raw_buffer_load_b32(resource, lane, scalar + 128, 0),
             (int)__builtin_amdgcn_raw_buffer_load_b32(resource, lane, scalar + 256, 0),
             (int)__builtin_amdgcn_raw_buffer_load_b32(resource, lane, scalar + 384, 0)};
#else
  return v4i{(int)__builtin_amdgcn_raw_buffer_load_b32(resource, lane, scalar, 0),
             (int)__builtin_amdgcn_raw_buffer_load_b32(resource, lane + 128, scalar, 0),
             (int)__builtin_amdgcn_raw_buffer_load_b32(resource, lane + 256, scalar, 0),
             (int)__builtin_amdgcn_raw_buffer_load_b32(resource, lane + 384, scalar, 0)};
#endif
#endif
}
#endif
#elif __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b64)
#define PEARLHASH_RAW_BUFFER 1
// A wave-uniform, bounded group keeps 64-bit allocation addresses out of per-lane load offsets.
// gfx12 needs the same format/OOB descriptor flags used by ROCm's composable-kernel implementation;
// a zero flags word can compile successfully but return incorrect matrix data.
template <int Tiles>
DEV __amdgpu_buffer_rsrc_t pearlhash_input_resource(const int8_t* base, int tile, int available = Tiles) {
  constexpr uint64_t tile_bytes = (uint64_t)PEARLHASH_K * 16u;
  static_assert(tile_bytes * Tiles <= 0x7fffffffu, "PearlHash buffer offsets exceed signed range");
  const int first = __builtin_amdgcn_readfirstlane(tile);
  const int count = __builtin_amdgcn_readfirstlane(
      available < 0 ? 0 : (available < Tiles ? available : Tiles));
  return __builtin_amdgcn_make_buffer_rsrc(
      (void*)(base + (uint64_t)first * tile_bytes), (short)0, tile_bytes * (uint64_t)count, 0x31004000u);
}
#else
#define PEARLHASH_RAW_BUFFER 0
#endif
#if !PEARLHASH_SCALAR_A
// One wave64 per (ER*16)x(EC*16) block of K-packed A/B: accumulate int8 WMMA tiles, fold each
// rank checkpoint into the lane's own 52x4 proof transcript, then hash it in-kernel and publish
// the winners. Every lane owns one proof, so no cross-lane reduction is needed; split kernels
// (two units per block) only XOR their halves once through LDS.
extern "C" __global__ __launch_bounds__(256)
void pearlhash_wmma_hash_fused(const int8_t* A, const int8_t* B,
                               const uint8_t* key, const uint8_t* target,
                               PearlHashResult* result, uint32_t seed, int m, int n,
                               int row_offset, int debug_checksum) {
  const int lane = (int)(threadIdx.x & 63);
  static_assert(PEARLHASH_K > 0 && PEARLHASH_RANK > 0,
                "PearlHash dimensions must be positive");
  static_assert(PEARLHASH_ER == 13 && PEARLHASH_EC == 4,
                "the host opens 52x4 lane proofs over 13x4 tiles (kAmdLaneRows/kAmdLaneCols)");
#define PEARLHASH_SPLIT (PEARLHASH_DOT4 || (PEARLHASH_GFX11 && !PEARLHASH_GFX11_BUFFER))
#if PEARLHASH_SPLIT
  // Two 64-lane units per 13x4 group: unit half h multiplies column tiles 2h and 2h+1, so a lane holds 104 accumulators
  // of its opening. The rolling transcript fold is linear over XOR, so the halves' transcripts XOR into the opening's.
  const uint32_t unit = (uint32_t)(blockIdx.x * (blockDim.x / 64) + threadIdx.x / 64);
  const uint32_t wave = unit >> 1, half = unit & 1u;
  constexpr int lane_columns = PEARLHASH_EC / 2;
#else
  const uint32_t wave = (uint32_t)(blockIdx.x * (blockDim.x / 64) + threadIdx.x / 64);
  constexpr int lane_columns = PEARLHASH_EC;
#endif
  const uint32_t groups_m = m / (16 * PEARLHASH_ER) + (m % (16 * PEARLHASH_ER) != 0);
  const uint32_t groups_n = n / (16 * PEARLHASH_EC) + (n % (16 * PEARLHASH_EC) != 0);
  const bool active_wave = wave < (uint64_t)groups_m * groups_n;
  int row_group, col_group;
  wave_groups(active_wave ? wave : 0, m, n, &row_group, &col_group);
  const int tile_row = active_wave ? row_group * PEARLHASH_ER : 0;
  const int tile_col = active_wave ? col_group * PEARLHASH_EC : 0;
  // Lane-private transcripts; the 17-word stride spreads one slot's stores across LDS banks.
  __shared__ uint32_t lane_transcript[256 * 17];
  uint32_t* const transcript = &lane_transcript[threadIdx.x * 17u];
  // A lane holds rows 4q..4q+3 of every A tile (WMMA wave64 C layout) and column lane%16 of
  // every B tile: exactly its 52x4 opening, whose origin is the first of each.
#if !PEARLHASH_DOT4 && !PEARLHASH_GFX11
  const uint32_t proof_quarter =
      ((uint32_t)(lane >> 4) & 1u) * 2u + (uint32_t)(lane >> 5);
#elif PEARLHASH_DOT4
  // Without matrix cores each lane computes its own opening directly: rows 4q..4q+3 of each A tile.
  const uint32_t proof_quarter = (uint32_t)lane >> 4;
  const uint32_t a_lane = proof_quarter * 32u, b_lane = (uint32_t)(lane & 15) * 8u;
#else
  // gfx11 returns row 4e+g of a tile in lane group g, register e. Lane l feeds row 4(l%4)+(l%16)/4 instead, so the
  // product rows arrive as 4g+e: the gfx12 ownership of four consecutive rows per lane group.
  const uint32_t proof_quarter = (uint32_t)lane >> 4;
  const uint32_t a_row = 4u * (lane & 3) + ((lane & 15) >> 2), b_col = lane & 15;
#endif
#if PEARLHASH_DOT4 || PEARLHASH_GFX11
  // Wave-uniform tile origins; tail accumulators own no proof and reuse the first tile instead of reading past A/B.
  const int a_tiles = __builtin_amdgcn_readfirstlane(m / 16 - tile_row);
  const int b_tiles = __builtin_amdgcn_readfirstlane(n / 16 - tile_col);
  const int8_t* const a_wave = A + (uint64_t)__builtin_amdgcn_readfirstlane(tile_row) * PEARLHASH_K * 16u;
  const int8_t* const b_wave = B + (uint64_t)__builtin_amdgcn_readfirstlane(tile_col) * PEARLHASH_K * 16u;
#if PEARLHASH_GFX11 && PEARLHASH_GFX11_BUFFER
  const auto a_resource11 = pearlhash_gfx11_resource<PEARLHASH_ER>(A, tile_row, a_tiles);
  const auto b_resource11 = pearlhash_gfx11_resource<PEARLHASH_EC>(B, tile_col, b_tiles);
#endif
#endif
#if PEARLHASH_RAW_BUFFER
  // Tail accumulators have no proof owner; reuse a valid tile rather than issue any OOB load.
  // These values are wave-uniform. Make that explicit so raw descriptor/scalar offsets do not
  // become per-load waterfall loops after LLVM's conservative work-item divergence analysis.
  const int a_tiles = __builtin_amdgcn_readfirstlane(m / 16 - tile_row);
  const int b_tiles = __builtin_amdgcn_readfirstlane(n / 16 - tile_col);
  const auto a_resource = pearlhash_input_resource<PEARLHASH_ER>(A, tile_row, a_tiles);
  const auto b_resource = pearlhash_input_resource<PEARLHASH_EC>(B, tile_col, b_tiles);
#endif
  v8i acc[PEARLHASH_ER][lane_columns] = {};

  static_assert(PEARLHASH_K % 32 == 0 && PEARLHASH_RANK % 32 == 0,
                "paired WMMA loads require complete 32-byte rank groups");
#if defined(PEARLHASH_GFX12_PIPELINE) && PEARLHASH_RAW_BUFFER
  static_assert(PEARLHASH_ER == 13 && PEARLHASH_EC == 4, "gfx12 rolling pipeline requires 13x4 tiles");
  // Split 13 rows as 4, 5, 4. While one batch multiplies, load the next. The last
  // batch overlaps the next K pair's B and first four A tiles.
  constexpr int first = 4, last = 9;
  v2i a[PEARLHASH_ER], b[PEARLHASH_EC];
  const auto load_a = [&](int i, int offset) {
    return __builtin_amdgcn_raw_buffer_load_b64(
        a_resource, offset, (i < a_tiles ? i : 0) * (PEARLHASH_K * 16), 0);
  };
  const auto load_b = [&](int j, int offset) {
    return __builtin_amdgcn_raw_buffer_load_b64(
        b_resource, offset, (j < b_tiles ? j : 0) * (PEARLHASH_K * 16), 0);
  };
  #pragma unroll
  for (int j = 0; j < PEARLHASH_EC; ++j) b[j] = load_b(j, lane * 8);
  #pragma unroll
  for (int i = 0; i < first; ++i) a[i] = load_a(i, lane * 8);
  // A two-step loop avoids copying live B operands at each backedge.
  #pragma unroll 2
#else
  #if defined(PEARLHASH_K_UNROLL)
  #pragma unroll PEARLHASH_K_UNROLL
  #else
  #pragma unroll 1
  #endif
#endif
  for (int kk = 0; kk < PEARLHASH_K; kk += 32) {
#if PEARLHASH_DOT4
    // A row's 32-byte K group is four 8-byte pieces 128 bytes apart in the packed layout (amd_wmma_offset); piece g
    // holds K bytes 4g..4g+3 and 16+4g..19+4g. Each lane multiplies its own opening rows (4 per tile) by its unit's two
    // columns. Tile addresses are wave-uniform (scalar base, immediate piece offsets) so the accumulators keep the vector
    // registers.
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      v2i b[lane_columns];
      #pragma unroll
      for (int j = 0; j < lane_columns; ++j) {
        const int column = (int)half * lane_columns + j;
        b[j] = *reinterpret_cast<const v2i*>(
            b_wave + ((uint64_t)(column < b_tiles ? column : 0) * PEARLHASH_K + kk) * 16u + b_lane + g * 128);
      }
      // Rows of tile i+1 load while tile i multiplies; the barriers keep later loads from piling up registers.
      v2i a[2][4];
      #pragma unroll
      for (int i = 0; i <= PEARLHASH_ER; ++i) {
        if (i < PEARLHASH_ER) {
          const int8_t* const a_tile =
              a_wave + ((uint64_t)(i < a_tiles ? i : 0) * PEARLHASH_K + kk) * 16u + a_lane + g * 128;
          #pragma unroll
          for (int e = 0; e < 4; ++e) a[i & 1][e] = *reinterpret_cast<const v2i*>(a_tile + e * 8);
        }
        __builtin_amdgcn_sched_barrier(0);
        if (i > 0) {
          #pragma unroll
          for (int e = 0; e < 4; ++e) {
            #pragma unroll
            for (int j = 0; j < lane_columns; ++j)
              acc[i - 1][j][e] = pearlhash_dot4(a[(i - 1) & 1][e].y, b[j].y,
                                                pearlhash_dot4(a[(i - 1) & 1][e].x, b[j].x, acc[i - 1][j][e]));
          }
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
#elif PEARLHASH_GFX11
    // One phase at a time with streamed A tiles keeps the operands small.
    #pragma unroll
    for (int phase = 0; phase < 2; ++phase) {
      v4i b[lane_columns];
      #pragma unroll
      for (int j = 0; j < lane_columns; ++j) {
#if PEARLHASH_SPLIT
        const int column = (int)half * lane_columns + j;
#else
        const int column = j;
#endif
#if PEARLHASH_GFX11_BUFFER
        b[j] = pearlhash_gfx11_operand_buffer(b_resource11, column < b_tiles ? column : 0, kk, b_col, phase);
#else
        b[j] = pearlhash_gfx11_operand(b_wave + ((uint64_t)(column < b_tiles ? column : 0) * PEARLHASH_K + kk) * 16u,
                                       b_col, phase);
#endif
      }
      __builtin_amdgcn_sched_barrier(0);
#if PEARLHASH_GFX11_BUFFER && PEARLHASH_GFX11_PREFETCH
      // A tiles rotate through prefetch + 1 operands: tile i + prefetch loads while tile i multiplies, and slot
      // t % (prefetch + 1) holds tile t.
      constexpr int prefetch = PEARLHASH_GFX11_PREFETCH;
      v4i a[prefetch + 1];
      #pragma unroll
      for (int i = 0; i < prefetch; ++i)
        a[i] = pearlhash_gfx11_operand_buffer(a_resource11, i < a_tiles ? i : 0, kk, a_row, phase);
      #pragma unroll
      for (int i = 0; i < PEARLHASH_ER; ++i) {
        const int next = i + prefetch;
        if (next < PEARLHASH_ER)
          a[next % (prefetch + 1)] =
              pearlhash_gfx11_operand_buffer(a_resource11, next < a_tiles ? next : 0, kk, a_row, phase);
        // The barriers keep each load ahead of the WMMAs it overlaps.
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int j = 0; j < lane_columns; ++j)
          acc[i][j] =
              __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64(true, a[i % (prefetch + 1)], true, b[j], acc[i][j], false);
        __builtin_amdgcn_sched_barrier(0);
      }
#else
      #pragma unroll
      for (int i = 0; i < PEARLHASH_ER; ++i) {
        const v4i a =
#if PEARLHASH_GFX11_BUFFER
            pearlhash_gfx11_operand_buffer(a_resource11, i < a_tiles ? i : 0, kk, a_row, phase);
#else
            pearlhash_gfx11_operand(a_wave + ((uint64_t)(i < a_tiles ? i : 0) * PEARLHASH_K + kk) * 16u, a_row, phase);
#endif
        #pragma unroll
        for (int j = 0; j < lane_columns; ++j)
          acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64(true, a, true, b[j], acc[i][j], false);
      }
#endif
    }
#elif defined(PEARLHASH_GFX12_PIPELINE) && PEARLHASH_RAW_BUFFER
    v2i current_b[PEARLHASH_EC];
    #pragma unroll
    for (int j = 0; j < PEARLHASH_EC; ++j) current_b[j] = b[j];
    const int offset = (kk / 32) * 512 + lane * 8;
    #pragma unroll
    for (int batch = 0; batch < 3; ++batch) {
      const int begin = batch == 0 ? 0 : batch == 1 ? first : last;
      const int end = batch == 0 ? first : batch == 1 ? last : PEARLHASH_ER;
      __builtin_amdgcn_sched_barrier(0);
      if (batch < 2) {
        #pragma unroll
        for (int i = end; i < (batch == 0 ? last : PEARLHASH_ER); ++i) a[i] = load_a(i, offset);
      } else {
        // The final unused prefetch wraps to K=0 within the same clamped tiles.
        const int next = ((kk + 32) % PEARLHASH_K / 32) * 512 + lane * 8;
        #pragma unroll
        for (int j = 0; j < PEARLHASH_EC; ++j) b[j] = load_b(j, next);
        #pragma unroll
        for (int i = 0; i < first; ++i) a[i] = load_a(i, next);
      }
      __builtin_amdgcn_sched_barrier(0);
      #pragma unroll
      for (int phase = 0; phase < 2; ++phase) {
        #pragma unroll
        for (int i = begin; i < end; ++i) {
          #pragma unroll
          for (int j = 0; j < PEARLHASH_EC; ++j)
            acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64_gfx12(
                true, a[i][phase], true, current_b[j][phase], acc[i][j], false);
        }
      }
    }
#else
    v2i a[PEARLHASH_ER], b[PEARLHASH_EC];
    #pragma unroll
    for (int i = 0; i < PEARLHASH_ER; ++i) {
#if PEARLHASH_RAW_BUFFER
      a[i] = __builtin_amdgcn_raw_buffer_load_b64(
          a_resource, (kk / 32) * 512 + lane * 8,
          (i < a_tiles ? i : 0) * (PEARLHASH_K * 16), 0);
#else
      const uint64_t fragment =
          ((uint64_t)(tile_row + i) * (PEARLHASH_K / 32) + kk / 32) * 512u;
      a[i] = tile_row + i < m / 16
          ? *reinterpret_cast<const v2i*>(A + fragment + (uint32_t)lane * 8u) : v2i{};
#endif
    }
    #pragma unroll
    for (int j = 0; j < PEARLHASH_EC; ++j) {
#if PEARLHASH_RAW_BUFFER
      b[j] = __builtin_amdgcn_raw_buffer_load_b64(
          b_resource, (kk / 32) * 512 + lane * 8,
          (j < b_tiles ? j : 0) * (PEARLHASH_K * 16), 0);
#else
      const uint64_t fragment =
          ((uint64_t)(tile_col + j) * (PEARLHASH_K / 32) + kk / 32) * 512u;
      b[j] = tile_col + j < n / 16
          ? *reinterpret_cast<const v2i*>(B + fragment + (uint32_t)lane * 8u) : v2i{};
#endif
    }
    #pragma unroll
    for (int phase = 0; phase < 2; ++phase) {
      __builtin_amdgcn_sched_barrier(0);
      #pragma unroll
      for (int i = 0; i < PEARLHASH_ER; ++i) {
        #pragma unroll
        for (int j = 0; j < PEARLHASH_EC; ++j)
          acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64_gfx12(
              true, a[i][phase], true, b[j][phase], acc[i][j], false);
      }
    }
#endif

    if ((kk + 32) % PEARLHASH_RANK == 0) {
      // RDNA4 issues this VALU work in the WMMA pipe, so keep it minimal: XOR the lane's 208
      // accumulators as thirteen independent row chains, not one serial chain, then tree them.
      uint32_t part[PEARLHASH_ER];
#if PEARLHASH_SPLIT
      #pragma unroll
      for (int i = 0; i < PEARLHASH_ER; ++i) {
        part[i] = 0;
        #pragma unroll
        for (int j = 0; j < lane_columns; ++j)
          part[i] ^= (uint32_t)acc[i][j][0] ^ (uint32_t)acc[i][j][1] ^ (uint32_t)acc[i][j][2] ^ (uint32_t)acc[i][j][3];
      }
#else
      #pragma unroll
      for (int i = 0; i < PEARLHASH_ER; ++i) {
        uint32_t p0 = (uint32_t)acc[i][0][0] ^ (uint32_t)acc[i][0][1] ^ (uint32_t)acc[i][0][2];
        uint32_t p1 = (uint32_t)acc[i][0][3] ^ (uint32_t)acc[i][1][0] ^ (uint32_t)acc[i][1][1];
        p0 = p0 ^ (uint32_t)acc[i][1][2] ^ (uint32_t)acc[i][1][3];
        p1 = p1 ^ (uint32_t)acc[i][2][0] ^ (uint32_t)acc[i][2][1];
        p0 = p0 ^ (uint32_t)acc[i][2][2] ^ (uint32_t)acc[i][2][3];
        p1 = p1 ^ (uint32_t)acc[i][3][0] ^ (uint32_t)acc[i][3][1];
        part[i] = p0 ^ p1 ^ (uint32_t)acc[i][3][2] ^ (uint32_t)acc[i][3][3];
      }
#endif
      #pragma unroll
      for (int step = 1; step < PEARLHASH_ER; step *= 2) {
        #pragma unroll
        for (int i = 0; i + step < PEARLHASH_ER; i += 2 * step)
          part[i] ^= part[i + step];
      }
      // The verifier's slots start at zero, so a first visit is just the XOR.
      const int checkpoint = kk / PEARLHASH_RANK;
      uint32_t& slot = transcript[checkpoint & 15];
      slot = checkpoint < 16 ? part[0] : rotl32(slot, 13) ^ part[0];
    }
  }

  // Tail groups reuse clamped tiles (see a_tiles) and own no complete opening.
  const uint32_t proof_row = (uint32_t)row_offset + (uint32_t)tile_row * 16u + proof_quarter * 4u;
  const uint32_t proof_col = (uint32_t)tile_col * 16u + (uint32_t)(lane & 15);
#if PEARLHASH_SPLIT
  // The second unit of each pair follows the first in the block; its transcripts complete the first's.
  __syncthreads();
  if (half) return;
#endif
  if (active_wave && tile_row + PEARLHASH_ER <= m / 16 && tile_col + PEARLHASH_EC <= n / 16) {
    uint32_t tr_hash[16];
    #pragma unroll
    for (int w = 0; w < 16; ++w)
#if PEARLHASH_SPLIT
      tr_hash[w] = transcript[w] ^ lane_transcript[(threadIdx.x + 64u) * 17u + w];
#else
      tr_hash[w] = transcript[w];
#endif
    record_tile(proof_row, proof_col, tr_hash, key, target, result, seed, debug_checksum);
  }
}
#else
// Packed-dot kernel for wave32 GPUs. Every streamed operand line is a cache miss, and a wave of the kernel above waits
// out each one with 166 vector registers held (five waves per SIMD32, mostly idle), every wave gathering the same B
// lines. Here a work-group is one quarter pair (rows 8qp..8qp+7 of each A tile) of a 13-tile row group against a pair
// of adjacent 4-tile column groups, one A tile per wave:
// - A wave's A line (64 bytes: its tile's eight rows of one 8-byte K piece, amd_wmma_offset) is the same in all its
//   lanes, so it loads as scalars (one s_load_dwordx16) and multiplies from SGPRs.
// - Its lane (column, column group) multiplies the line by that column of all four column tiles: 64 dot products per
//   scalar load on 32 accumulators. The kernel stays under 64 vector registers, so two work-groups (26 waves) share a
//   compute unit.
// - The work-group copies its B operands into LDS once per K group with coalesced loads, since the card is power-bound
//   and a vector gather costs about seven dot products of energy. The packed layout puts a lane's two words of a tile
//   piece in LDS banks 2c and 2c + 1, so the sixteen columns of a read never share a bank.
// - A lane holds parts of two openings (quarters 2qp and 2qp + 1 of its column). The verifier's fold
//   slot = rotl(slot, 13) ^ part is linear over XOR, so the thirteen waves XOR their parts into the opening's LDS
//   transcript atomically, each part carrying the rotations its slot still has ahead; waves 0 and 1 then hash.
// A and B are restrict: otherwise the scheduling barriers count as possible writers and the compiler refuses scalar
// loads.
typedef int a_line __attribute__((ext_vector_type(16), aligned(4)));
typedef int b_run __attribute__((ext_vector_type(4), aligned(4)));   // 16 copied bytes: two columns of a tile piece
typedef int b_words __attribute__((ext_vector_type(2), aligned(4))); // one column's two K words of a tile piece
extern "C" __global__ __launch_bounds__(PEARLHASH_ER * 32)
void pearlhash_wmma_hash_fused(const int8_t* __restrict__ A, const int8_t* __restrict__ B,
                               const uint8_t* key, const uint8_t* target,
                               PearlHashResult* result, uint32_t seed, int m, int n,
                               int row_offset, int debug_checksum) {
  static_assert(PEARLHASH_ER == 13 && PEARLHASH_EC == 4,
                "the host opens 52x4 lane proofs over 13x4 tiles (kAmdLaneRows/kAmdLaneCols)");
  static_assert(PEARLHASH_K % 32 == 0 && PEARLHASH_RANK % 32 == 0, "complete 32-byte rank groups");
  // Block: (row group, column-group pair) and quarter pair. Wave: A tile. Lane: column and column group of the pair.
  const uint32_t tile = (uint32_t)__builtin_amdgcn_readfirstlane((int)(threadIdx.x / 32));
  const uint32_t unit = blockIdx.x >> 1, quarter_pair = blockIdx.x & 1u;
  const uint32_t column = threadIdx.x & 15u, slot = (threadIdx.x >> 4) & 1u;
  const uint32_t groups_m = m / (16 * PEARLHASH_ER) + (m % (16 * PEARLHASH_ER) != 0);
  const uint32_t pairs_n = (n / (16 * PEARLHASH_EC) + (n % (16 * PEARLHASH_EC) != 0) + 1) / 2;
  const bool active = unit < (uint64_t)groups_m * pairs_n;
  int row_group, col_pair;
  // The cache walk of wave_groups with a column-group pair as its column.
  wave_groups(active ? unit : 0, m, (int)pairs_n * (16 * PEARLHASH_EC), &row_group, &col_pair);
  const int tile_row = row_group * PEARLHASH_ER, tile_col = col_pair * 2 * PEARLHASH_EC;
  // Tail groups and launch padding own no complete opening: nothing to compute, and no read past A/B.
  if (!active || tile_row + PEARLHASH_ER > m / 16 || tile_col + PEARLHASH_EC > n / 16) return;
  // A lone last column group leaves the pair's second slot without openings; its lanes and copies reuse the first.
  const bool paired = tile_col + 2 * PEARLHASH_EC <= n / 16;
  // One 16-word transcript per opening (column group, quarter, column), and the eight column tiles of one K group.
  __shared__ uint32_t opening_transcript[64 * 16];
  __shared__ int b_stage[2 * PEARLHASH_EC * 128];
  // Waves 0..7 zero the transcripts and copy B: wave w owns column tile w, its lanes 16 bytes each.
  if (tile < 8u) {
    #pragma unroll
    for (int w = 0; w < 4; ++w) opening_transcript[threadIdx.x * 4u + w] = 0;
  }
  const int8_t* const a_wave =
      A + (uint64_t)__builtin_amdgcn_readfirstlane(tile_row + (int)tile) * PEARLHASH_K * 16u + quarter_pair * 64u;
  const int8_t* const b_pair = B + (uint64_t)__builtin_amdgcn_readfirstlane(tile_col) * PEARLHASH_K * 16u;
  const int8_t* const b_copy =
      b_pair + (uint64_t)(paired || tile < 4u ? tile : tile - 4u) * PEARLHASH_K * 16u + (threadIdx.x & 31u) * 16u;
  int* const staged = &b_stage[(threadIdx.x & 255u) * 4u];
  // The lane's words of column tile j, piece g: b_stage[b_word + j * 128 + g * 32].
  const uint32_t b_word = slot * 512u + column * 2u;
  uint32_t* const transcripts = &opening_transcript[(slot * 32u + column) * 16u];
  int acc[8][PEARLHASH_EC] = {};

  #pragma unroll PEARLHASH_K_UNROLL
  for (int kk = 0; kk < PEARLHASH_K; kk += 32) {
    // The first barrier ends the previous K group's readers (and the zeroing); the second publishes this group's B.
    __syncthreads();
    if (tile < 8u) *reinterpret_cast<b_run*>(staged) = *reinterpret_cast<const b_run*>(b_copy + (uint64_t)kk * 16u);
    __syncthreads();
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      b_words b[PEARLHASH_EC];
      #pragma unroll
      for (int j = 0; j < PEARLHASH_EC; ++j)
        b[j] = *reinterpret_cast<const b_words*>(&b_stage[b_word + j * 128 + g * 32]);
      const a_line a = *reinterpret_cast<const a_line*>(a_wave + (uint64_t)kk * 16u + g * 128);
      // The barriers keep the next piece's requests from piling up registers.
      __builtin_amdgcn_sched_barrier(0);
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        #pragma unroll
        for (int j = 0; j < PEARLHASH_EC; ++j)
          acc[r][j] = pearlhash_dot4(a[2 * r + 1], b[j].y, pearlhash_dot4(a[2 * r], b[j].x, acc[r][j]));
      }
      __builtin_amdgcn_sched_barrier(0);
    }

    if ((kk + 32) % PEARLHASH_RANK) continue;
    // Rank checkpoint: fold the lane's part of each of its two openings, pre-rotated (not at all for K/rank 16).
    const int checkpoint = kk / PEARLHASH_RANK;
    const int rotation = 13 * ((PEARLHASH_K / PEARLHASH_RANK - 1 - checkpoint) / 16) & 31;
    #pragma unroll
    for (int quarter = 0; quarter < 2; ++quarter) {
      uint32_t part = 0;
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        #pragma unroll
        for (int j = 0; j < PEARLHASH_EC; ++j) part ^= (uint32_t)acc[4 * quarter + e][j];
      }
      part = part << rotation | part >> (-rotation & 31);
      __atomic_fetch_xor(&transcripts[quarter * 256 + (checkpoint & 15)], part, __ATOMIC_RELAXED);
    }
  }

  // Every wave has folded its tile in; wave w < 2 hashes quarter 2qp + w of each column and column group.
  __syncthreads();
  if (tile >= 2u || (slot && !paired)) return;
  const uint32_t proof_quarter = quarter_pair * 2u + tile;
  const uint32_t proof_row = (uint32_t)row_offset + (uint32_t)tile_row * 16u + proof_quarter * 4u;
  const uint32_t proof_col = (uint32_t)tile_col * 16u + slot * (16u * PEARLHASH_EC) + column;
  uint32_t tr_hash[16];
  #pragma unroll
  for (int w = 0; w < 16; ++w) tr_hash[w] = transcripts[tile * 256u + w];
  record_tile(proof_row, proof_col, tr_hash, key, target, result, seed, debug_checksum);
}
#endif
#endif


)===HIP"
