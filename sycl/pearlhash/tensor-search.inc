#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
// ---- NVIDIA below SM 8.0 (AdaptiveCpp CUDA worker) ----

// Cache blocking defaults to 16 tiles per side for byte panels and 64 for the Volta FP16 search.
// MOM_PEARLHASH_CU_BLK overrides the size in tiles. Zero or a malformed value disables blocking.
static int pearlhash_cuda_legacy_cache_block(const int default_tiles = 16) {
  unsigned long configured = 0;
  if (mom_parse_env_ulong("MOM_PEARLHASH_CU_BLK", configured) &&
      configured <= static_cast<unsigned long>(std::numeric_limits<int>::max()))
    return static_cast<int>(configured);
#if defined(__linux__)
  if (!std::getenv("MOM_PEARLHASH_CU_BLK")) return default_tiles;
#else
  (void)default_tiles;
#endif
  return 0;
}

// Four consecutive packed A'/B' words: one 16-byte depth slice of a matrix row.
struct alignas(16) PearlWords4 {
  uint32_t w[4];
};

// Each shared int8 row slice starts at a multiple of four words from the aligned panel base.
static inline PearlWords4 pearl_shared_load4(const uint32_t* source) {
  PearlWords4 packet;
  __builtin_memcpy(&packet, __builtin_assume_aligned(source, alignof(PearlWords4)), sizeof(packet));
  return packet;
}

static inline void pearl_shared_store4(uint32_t* destination, const PearlWords4& packet) {
  using Vector = uint32_t __attribute__((ext_vector_type(4)));
  const Vector words = sycl::bit_cast<Vector>(packet);
  __builtin_memcpy_inline(__builtin_assume_aligned(destination, alignof(Vector)), &words, sizeof(words));
}

// Shared-panel search. Each group computes a Block x Block area of 16x16 proof tiles (64 by default). Every
// 64-deep stage copies the block's A' rows and B' columns once into shared 16x16 depth tiles,
// so the warps share each panel; one tile per warp re-read both panels from L2 per tile and stayed near a tenth of
// Volta's Tensor Core rate. Turing and newer multiply the int8 limbs. Volta multiplies exact FP16 copies and
// accumulates each rank chunk in FP32 (at most rank * 2^14 <= 2^24 in magnitude) before adding it to the 32-bit cells.
// An unknown JIT target computes the same chunks with exact DP4A from the int8 tiles.
constexpr int kPearlTensorBlock = 64, kPearlTensorDepth = 64;

static bool pearlhash_tensor_search_supports(const Buffers& b, const int m, const int n, const int k, const int rank) {
  return b.proof_rows == kSquareAxis && b.proof_cols == kSquareAxis && m > 0 && n > 0 && m % kPearlTensorBlock == 0 &&
         n % kPearlTensorBlock == 0 && rank > 0 && rank <= 1024 && rank % kPearlTensorDepth == 0 && k % rank == 0;
}

// With side = Block / 16, each warp owns TR x TC of the block's side x side tiles, so a group has
// side * side / (TR * TC) warps. On the V100S's production job, 2x2 (4 warps) ran 19.54 TH/s, 1x2 (8 warps)
// 16.17 and 1x1 (16 warps) 12.62: the shared fragment loads per multiply outweigh the extra resident warps.
template <int TR, int TC, bool DotOnly = false, bool CompactInt8 = false, int Block = kPearlTensorBlock>
static void search_tensor_shape(sycl::queue& q, const Buffers& bb, const uint32_t seed, const int m, const int n,
                                const int k, const int rank, const bool dbg) {
  constexpr int side = Block / 16;
  constexpr int tiles = TR * TC, warp_cols = side / TC, group_size = side * side / tiles * 32;
  // Tile t's transcript word w lives in lane t * lanes + w % lanes, register w / lanes.
  constexpr int lanes = 32 / tiles, regs = 16 / lanes;
  constexpr int copies = (4 * Block + group_size - 1) / group_size;
  // The rank fold's exchanges map each tile to one group of lanes, so the tiles must split the warp exactly.
  static_assert(side % TR == 0 && side % TC == 0 && tiles >= 2 && tiles * lanes == 32 && group_size <= 1024,
                "warp tiles must split the block within one work-group and the warp into lane groups");
  const Buffers B = bb;
  const uint32_t blocks_h = static_cast<uint32_t>(m / Block), blocks_w = static_cast<uint32_t>(n / Block);
  const int stages = k / kPearlTensorDepth, stages_per_rank = rank / kPearlTensorDepth;
  const size_t slices_per_row = static_cast<size_t>(k) / 16;
  // The tile-block size counts 16-cell tiles; a group block spans `side` of them per side.
  uint32_t super = static_cast<uint32_t>(pearlhash_cuda_legacy_cache_block() / side);
  if (super < 2 || blocks_h % super != 0 || blocks_w % super != 0) super = 1;
  const uint32_t supers_w = blocks_w / super;
  // One FP16 operand panel: side x 4 depth tiles of 128 words; int8 tiles use half of it.
  constexpr int panel_words = Block * kPearlTensorDepth / 2;
  // Pascal alternates two A/B panel pairs so a single publish barrier also retires the previous reads.
  // This shape receives packed B even when the JIT cannot reflect the target.
  constexpr bool paired_fold = TR == 4 && TC == 4 && Block == 128;
  constexpr int pascal_panel = side * 4 * 72;
  constexpr int shared_words = CompactInt8 ? panel_words : paired_fold ? 4 * pascal_panel : 2 * panel_words;
  q.submit([&](sycl::handler& h) {
    // ACPP's dynamic shared base is only 4-byte aligned; eight spare words allow 32-byte tiles.
    sycl::local_accessor<uint32_t, 1> shared(sycl::range<1>(shared_words + 8), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(blocks_h) * blocks_w * group_size, group_size),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const auto sg = it.get_sub_group();
      const int local = static_cast<int>(it.get_local_linear_id());
      const int lane = local % 32, warp = local / 32;
      const uint32_t g = static_cast<uint32_t>(it.get_group(0)), area = super * super;
      const uint32_t block_row = g / area / supers_w * super + g % area / super;
      const uint32_t block_col = g / area % supers_w * super + g % area % super;
      const size_t row_base = static_cast<size_t>(block_row) * Block;
      const size_t col_base = static_cast<size_t>(block_col) * Block;
      const int warp_row = warp / warp_cols * TR, warp_col = warp % warp_cols * TC; // in tiles
      uint32_t* const base = shared.get_multi_ptr<sycl::access::decorated::no>().get();
      const bool vector_shared = paired_fold || (!DotOnly && !CompactInt8 && mom::nvidia::ptx_target_sm(60) == 61);
      // Each K8 plane stores two words per row. Four words of padding keep every vector aligned
      // and skew successive K16 stores by eight shared banks.
      constexpr int plane_words = 2 * Block + 4;
      // Round up by whole words so the vector copies retain the shared allocation as their base. Turing's compact
      // panels gain from the same provenance: RTX 2080 Ti, 128-square group at 32768 square, 38.96 vs 38.17 TH/s.
      uint32_t* const a_tiles =
          vector_shared || CompactInt8
              ? base + ((-reinterpret_cast<uintptr_t>(base) / sizeof(uint32_t)) & 7u)
              : reinterpret_cast<uint32_t*>((reinterpret_cast<uintptr_t>(base) + 31) & ~static_cast<uintptr_t>(31));
      // A compact panel only fits int8, so use DP4A if int8 WMMA is unavailable.
      const bool s8 = !DotOnly && mom::nvidia::wmma_s8_target();
      const bool f16 = !DotOnly && !s8 && !CompactInt8 && mom::nvidia::wmma_f16_target();
      // The ordinary SM 6.1 layout skews each slice by eight banks to spread vector stores.
      const int line_words = f16 ? 8 : 4, tile_words = f16 ? 128 : vector_shared ? 72 : 64;
      uint32_t* const b_tiles = a_tiles + side * 4 * tile_words;
      auto rows_a = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
          reinterpret_cast<const PearlWords4*>(B.Ap));
      auto rows_b = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
          reinterpret_cast<const PearlWords4*>(B.Bp));
      uint32_t cells[tiles][8] = {};    // cumulative 32-bit cells of the warp's tiles
      uint32_t partial[TR][TC][8] = {}; // per-rank or cumulative accumulators, depending on the arithmetic path
      uint32_t transcript[regs] = {};
      int chunk = 0, until_fold = stages_per_rank;
      // Prefetch the 16-byte slices for the next stage before computing the current stage,
      // overlapping global loads with Tensor Core work without a second shared buffer.
      PearlWords4 next_a[copies], next_b[copies];
      const auto fetch = [&](const int stage) {
        for (int c = 0; c < copies; ++c) {
          const int copy = local + c * group_size, line = copy / 4, slice = copy % 4;
          if (copy >= 4 * Block) break;
          const size_t at = static_cast<size_t>(stage) * 4 + static_cast<size_t>(slice);
          next_a[c] = rows_a[(row_base + line) * slices_per_row + at];
          next_b[c] = paired_fold ? rows_b[col_base * slices_per_row + stage * (4 * Block) + copy]
                                  : rows_b[(col_base + line) * slices_per_row + at];
        }
      };
      if (paired_fold) {
        // Seed the accumulators from aligned zero vectors once, before the panels reuse shared memory.
        // On SM 6.1 ptxas retains most of those register banks through the loop. A row pairs use registers
        // (0,1) or (2,3) mod 4, B column pairs (3,0) or (1,2). Put each cell in the remaining bank.
        if (local < 32) pearl_shared_store4(a_tiles + local * 4, PearlWords4{});
        sycl::group_barrier(it.get_group());
#pragma unroll
        for (int i = 0; i < TR; ++i)
#pragma unroll
          for (int j = 0; j < TC; ++j)
#pragma unroll
            for (int t = 0; t < 2; ++t) {
              const auto zero = pearl_shared_load4(a_tiles + ((i * TC + j) * 2 + t) * 4);
#pragma unroll
              for (int v = 0; v < 4; ++v) {
                const int row = v / 2, col = v % 2;
                partial[i][j][2 * t + row + 4 * col] = zero.w[(row ? 1 : 2) ^ col];
              }
            }
        sycl::group_barrier(it.get_group());
      }
      fetch(0);
      for (int stage = 0; stage < stages; ++stage) {
        const int shift = paired_fold ? (stage & 1) * 2 * side * 4 * tile_words : 0;
        for (int c = 0; c < copies; ++c) {
          const int copy = local + c * group_size, line = copy / 4, slice = copy % 4;
          if (copy >= 4 * Block) break;
          if (paired_fold) {
            using Pair = uint32_t __attribute__((ext_vector_type(2)));
#pragma unroll
            for (int w = 0; w < 4; w += 2) {
              const int dst = shift + (slice * 2 + w / 2) * plane_words + 2 * line;
              const Pair a{next_a[c].w[w], next_a[c].w[w + 1]};
              __builtin_memcpy_inline(__builtin_assume_aligned(a_tiles + dst, alignof(Pair)), &a, sizeof(a));
            }
            pearl_shared_store4(b_tiles + shift + (copy % 8) * plane_words + (copy / 8) * 4, next_b[c]);
            continue;
          }
          const int offset = (line / 16 * 4 + slice) * tile_words + line % 16 * line_words;
          if (vector_shared) {
            pearl_shared_store4(a_tiles + offset, next_a[c]);
            // B's words are stored rotated by one: LDS.128 fills 4-aligned register quads, so A word w and B word
            // w would always share a register bank (bank = register % 4) and every IDP.4A that misses the operand
            // reuse cache would pay a bank-conflict cycle. Rotated, they never collide (offline sm_61 SASS: 294 -> 141
            // conflict cycles per 512 IDP.4A).
            pearl_shared_store4(b_tiles + offset,
                                PearlWords4{{next_b[c].w[1], next_b[c].w[2], next_b[c].w[3], next_b[c].w[0]}});
            continue;
          }
          for (int w = 0; w < 4; ++w) {
            if (f16) {
              // The row offset is eight-word aligned. XOR the four depth pairs with the
              // slice in both operands so each WMMA tile retains the same dot products.
              const int pair = (offset + 2 * slice) ^ (2 * w);
              mom::nvidia::s8x4_to_f16x2(next_a[c].w[w], a_tiles[pair], a_tiles[pair + 1]);
              mom::nvidia::s8x4_to_f16x2(next_b[c].w[w], b_tiles[pair], b_tiles[pair + 1]);
            } else {
              a_tiles[offset + w] = next_a[c].w[w];
              b_tiles[offset + w] = next_b[c].w[w];
            }
          }
        }
        sycl::group_barrier(it.get_group());
        if (stage + 1 < stages) fetch(stage + 1);
        for (int depth = 0; depth < (paired_fold ? 8 : 4); ++depth) {
          if (paired_fold) {
            const int plane = depth * plane_words;
            const int a = plane + (warp_row + lane / 8) * 32;
            const int b = plane + warp_col * 32 + lane % 8 * 4;
            PearlWords4 a4[8], b4[4];
#pragma unroll
            for (int i = 0; i < 8; ++i) a4[i] = pearl_shared_load4(a_tiles + shift + a + i * 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) b4[j] = pearl_shared_load4(b_tiles + shift + b + j * 32);
#pragma unroll
            for (int i = 0; i < TR; ++i)
#pragma unroll
              for (int j = 0; j < TC; ++j)
#pragma unroll
                for (int e = 0; e < 8; ++e)
#pragma unroll
                  for (int w = 0; w < 2; ++w)
                    partial[i][j][e] =
                        mom::nvidia::dot4_s8<true>(a4[2 * i + (e % 4) / 2].w[2 * (e % 2) + w],
                                                   b4[j].w[2 * (e / 4) ^ (w == 0 ? 3 : 0)], partial[i][j][e]);
            continue;
          }
          const uint32_t* a_tile[TR];
          const uint32_t* b_tile[TC];
          for (int i = 0; i < TR; ++i) a_tile[i] = a_tiles + ((warp_row + i) * 4 + depth) * tile_words;
          for (int j = 0; j < TC; ++j) b_tile[j] = b_tiles + ((warp_col + j) * 4 + depth) * tile_words;
          if (s8 || f16) {
            const uint32_t* const(&a_ref)[TR] = a_tile;
            const uint32_t* const(&b_ref)[TC] = b_tile;
            mom::nvidia::wmma_grid<TR, TC>(s8, partial, a_ref, b_ref);
          } else if (vector_shared) {
            // Pascal reuses each lane's four A rows across the fragment columns and its two B columns across the
            // fragment rows. Each lane keeps eight cumulative cells for each A/B fragment pair in registers.
#pragma unroll
            for (int i = 0; i < TR; ++i) {
              PearlWords4 a4[4];
#pragma unroll
              for (int r = 0; r < 4; ++r) a4[r] = pearl_shared_load4(a_tile[i] + (4 * (lane / 8) + r) * 4);
#pragma unroll
              for (int j = 0; j < TC; ++j) {
                PearlWords4 b4[2];
#pragma unroll
                for (int c = 0; c < 2; ++c) b4[c] = pearl_shared_load4(b_tile[j] + (lane % 8 + 8 * c) * 4);
#pragma unroll
                for (int e = 0; e < 8; ++e)
#pragma unroll
                  for (int w = 0; w < 4; ++w)
                    partial[i][j][e] =
                        mom::nvidia::dot4_s8<true>(a4[e % 4].w[w], b4[e / 4].w[(w + 3) % 4], partial[i][j][e]);
              }
            }
          } else {
            // The GTX 1660 path keeps its column per lane.
            for (int i = 0; i < TR; ++i)
              for (int j = 0; j < TC; ++j)
                for (int e = 0; e < 8; ++e) {
                  const int row = DotOnly ? 8 * (lane / 16) + e : 4 * (lane / 8) + e % 4;
                  const int col = DotOnly ? lane % 16 : lane % 8 + 8 * (e / 4);
                  for (int w = 0; w < 4; ++w)
                    partial[i][j][e] =
                        mom::nvidia::dot4_s8<true>(a_tile[i][row * 4 + w], b_tile[j][col * 4 + w], partial[i][j][e]);
                }
          }
        }
        if (!paired_fold) sycl::group_barrier(it.get_group());
        // SM 6.1 counts down to the fold instead of a runtime modulo per stage.
        if (vector_shared ? --until_fold != 0 : (stage + 1) % stages_per_rank != 0) continue;
        until_fold = stages_per_rank;
        // Fold the cumulative tiles into transcript slot chunk % 16. The transcript XORs every
        // cell, so each path may assign its fragment cells to lanes in its own order.
        const int slot = chunk % 16;
        uint32_t folded[tiles];
#pragma unroll
        for (int t = 0; t < tiles; ++t) {
          folded[t] = 0;
          auto& scores = partial[t / TC][t % TC];
          if constexpr (CompactInt8) {
            // The job bounds K at 65536, so even a full signed-byte dot fits in s32.
#pragma unroll
            for (const uint32_t bits : scores) folded[t] ^= bits;
          } else {
            for (int e = 0; e < 8; ++e) {
              uint32_t& bits = scores[e];
              if (!s8 && !f16) {
                // Integer DP4A updates are already in the transcript's cumulative 32-bit domain.
                folded[t] ^= bits;
              } else {
                cells[t][e] += f16 ? static_cast<uint32_t>(static_cast<int32_t>(sycl::bit_cast<float>(bits))) : bits;
                bits = 0;
                folded[t] ^= cells[t][e];
              }
            }
          }
          // Keep the compiler from reassociating the lane-local XOR tree into a serial chain.
          if (paired_fold) asm("" : "+r"(folded[t]));
        }
        // Reduce all tiles together: each round halves the values a lane keeps, so tile t's XOR ends in lanes
        // t * lanes .. t * lanes + lanes - 1, which own its transcript words. Eight tiles take 9 exchanges instead
        // of 40. RTX 2060 SUPER, 128-square group, K8192: 15.82 -> 19.61 TH/s at 32768 square and 16.22 -> 20.06 at
        // 131072 square; V100 131072 square K4096 22.75 -> 23.17.
        int bit = 16;
#pragma unroll
        for (int count = tiles; count > 1; count /= 2, bit /= 2) {
          const bool upper = (lane & bit) != 0;
#pragma unroll
          for (int i = 0; i < count / 2; ++i) {
            if (paired_fold) {
              // Both values belong to this lane's half-tile. Combine locally until the XOR-1 exchange.
              folded[i] ^= folded[count / 2 + i];
              if (count > 2) asm("" : "+r"(folded[i]));
              continue;
            }
            uint32_t keep = upper ? folded[count / 2 + i] : folded[i];
            uint32_t send = upper ? folded[i] : folded[count / 2 + i];
            if (vector_shared) {
              // On SM 6.1 the selects became an indexed local load (STL/LDL); a mask blend, as in the direct
              // searches, keeps both values in registers. The other shared-panel targets keep the selects until measured.
              const uint32_t swap = (folded[i] ^ folded[count / 2 + i]) & (0u - static_cast<uint32_t>(upper));
              keep = folded[i] ^ swap;
              send = folded[count / 2 + i] ^ swap;
            }
            folded[i] = keep ^ sycl::permute_group_by_xor(sg, send, bit);
          }
        }
#pragma unroll
        for (; bit > 0; bit /= 2) folded[0] ^= sycl::permute_group_by_xor(sg, folded[0], bit);
        if (lane % lanes == slot % lanes)
          for (int r = 0; r < regs; ++r)
            if (r == slot / lanes) transcript[r] = rotl(transcript[r], 13) ^ folded[0];
        ++chunk;
      }
      // Each tile's leading lane gathers its 16 transcript words.
      const int leader = lane / lanes * lanes;
      uint32_t words[16];
      for (int r = 0; r < regs; ++r)
        for (int i = 0; i < lanes; ++i) words[r * lanes + i] = sycl::select_from_group(sg, transcript[r], leader + i);
      if (lane % lanes != 0 || lane / lanes >= tiles) return;
      const int t = lane / lanes;
      const uint32_t tile_row = static_cast<uint32_t>(row_base) + (warp_row + t / TC) * 16;
      const uint32_t tile_col = static_cast<uint32_t>(col_base) + (warp_col + t % TC) * 16;
      record_tile_sycl(B.result, tile_row, tile_col, words, B.cA, B.target, dbg, seed, vector_shared);
    });
  });
}

// Select the packed layout once for both the producer and the search.
// - pascal: SM 6.1 shared DP4A on 128-square groups, ordinary A' and B' in shared-store order.
// - turing: SM 7.5 int8 WMMA on whole 128 x 256 groups, A'/B' in producer-packed K32 packets. The GTX 1660 SUPER and
//   Ti keep their shared DP4A search.
// - volta: SM 7.0 FP16 MMA on multiples of 128. Up to rank 128, A'/B' are FP16 slabs and search_tensor_volta_half
//   multiplies them as loaded. Otherwise (rank 256, or no room for the doubled slabs) A'/B' are volta_k16_offset's
//   biased byte slabs for search_tensor_volta: rank chunks within 2^22 in magnitude (rank <= 256) for its exact FP32
//   accumulation, or up to rank 128 the stored bytes as FP16 subnormals with rank-chunk terms in an optional buffer
//   (pearlhash_volta_terms_words).
// pearlhash_tensor_search_supports has already required rank % 64 == 0 and K % rank == 0, so Turing's packets come in
// pairs and every rank chunk ends on a pair, and Volta's K16 steps divide every rank chunk.
// Not pascal: windows.h defines it as __stdcall.
enum class PearlTensorDirect { none, pascal_dp4a, turing, volta };
static PearlTensorDirect pearlhash_tensor_direct(const sycl::device& device, const int m, const int n, const int rank,
                                                 const bool dot_only) {
#if defined(__linux__)
  if (dot_only) return PearlTensorDirect::none;
  const int sm = mom::nvidia::compute_capability(device);
  if (sm == 61 && m % 128 == 0 && n % 128 == 0) return PearlTensorDirect::pascal_dp4a;
  if (sm == 75 && m % 128 == 0 && n % 256 == 0) return PearlTensorDirect::turing;
  if (sm == 70 && m % 128 == 0 && n % 128 == 0 && rank <= 256) return PearlTensorDirect::volta;
#else
  (void)device, (void)m, (void)n, (void)rank, (void)dot_only;
#endif
  return PearlTensorDirect::none;
}

// The largest rank whose chunks stay exact with subnormal operands (see search_tensor_volta), and the FP32 bits of the
// chunk start 2^-25.
constexpr int kVoltaSubnormalRank = 128;
constexpr uint32_t kVoltaSubnormalStart = 0x33000000u;
// Whether the subnormal search updates the owner lane's transcript word by selects rather than by a branch. With the
// offset warps the selects are slower on a Tesla V100: 3.8% at 131072 square and 4.4% at 131072 by 524288 at 300 W,
// 0.15% and 0.84% at a 150 W limit. Before the offset (V100 PCIe at 200 W) they lost 2.5% with staggered folds and
// gained 5.1% with all warps in step.
constexpr bool kVoltaSelectTranscript = false;

// Words of the subnormal Volta search's rank-chunk terms, M + N per chunk, or 0 where that search cannot run.
// alloc_buffers lends it the source-JIT search's optional transcript buffer, which Volta never uses.
static size_t pearlhash_volta_terms_words(const sycl::device& device, const int m, const int n, const int k,
                                          const int rank) {
  if (rank <= 0 || rank > kVoltaSubnormalRank || k % rank != 0 ||
      pearlhash_tensor_direct(device, m, n, rank, false) != PearlTensorDirect::volta)
    return 0;
  return (static_cast<size_t>(m) + static_cast<size_t>(n)) * static_cast<size_t>(k / rank);
}

// The largest rank search_tensor_volta_half keeps exact, and whether alloc_buffers doubles Ap/Bp into that search's FP16
// slabs.
constexpr int kVoltaHalfRank = 128;
static bool pearlhash_volta_half(const sycl::device& device, const int m, const int n, const int rank) {
  return rank <= kVoltaHalfRank && pearlhash_tensor_direct(device, m, n, rank, false) == PearlTensorDirect::volta;
}

// Register-direct SM 7.5 search: no shared memory and no barriers. The shared-panel kernel above copies, multiplies
// and folds in turn with one group per SM, so the Tensor Cores idled about two thirds of the time. Here eight warps in
// 2 x 4 cover a 128 x 256 group, each owning a contiguous 64 x 64 block of 4 x 4 tiles (128 accumulators per lane), and
// multiply the producer-packed K32 packets of nvidia_vector128_offset straight from registers. A lane's packet is four
// 16-byte words, word 4g + w in packet[g].w[w]. For K16 half h, tile row r takes A words {4r + 2h, 4r + 2h + 1} (rows
// 0-7, 8-15) and tile column c takes B words {4c + h, 4c + 2 + h} (columns 0-7, 8-15): the m8n8k16 fragments of the
// WMMA's four IMMA.8816. The next packet loads into a second register buffer while the current one multiplies.
// On SM 7.5 the square and paired folds use 219 and 226 registers without spills, both at one group per SM.
// RTX 2060 SUPER, K8192/rank128: 39.30 vs 19.60 TH/s at 32768 square and 42.91 vs 20.67 at 131072 square. At its
// 175 W limit the strip raster and the trimmed loop below then added 9.8% at 65536 square: 42.2 -> 46.3 TH/s at 1545
// -> 1552 MHz, 171 -> 164 W.
// The paired fold uses distance-eight openings on both axes. The fallback folds contiguous 16 x 16 squares.
// Host proof generation regenerates the selected openings without reading A'/B'.
template <bool Paired = false>
static void search_tensor_direct(sycl::queue& q, const Buffers& bb, const uint32_t seed, const int m, const int n,
                                 const int k, const int rank, const bool dbg) {
  constexpr int group_rows = 128, group_cols = 256, group_size = 256, TC = 4;
  constexpr int tiles = 16, lanes = 32 / tiles, regs = Paired ? 16 : 16 / lanes;
  if (m % group_rows != 0 || n % group_cols != 0 || rank % 64 != 0 || k % rank != 0)
    throw std::string("PearlHash register-direct search does not match the packed geometry");
  const Buffers B = bb;
  const uint32_t blocks_h = static_cast<uint32_t>(m / group_rows), blocks_w = static_cast<uint32_t>(n / group_cols);
  const int packets = k / 32, packets_per_rank = rank / 32;
  // Strip width as a shift: 4 column blocks, or fewer where N does not allow it.
  const uint32_t strip_shift = blocks_w % 4 == 0 ? 2 : blocks_w % 2 == 0 ? 1 : 0;
  q.submit([&](sycl::handler& h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(blocks_h) * blocks_w * group_size, group_size),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const auto sg = it.get_sub_group();
      const int local = static_cast<int>(it.get_local_linear_id());
      const int lane = local % 32, warp = local / 32, warp_row = warp / 4, warp_col = warp % 4;
      // Groups walk strips of 2^strip_shift column blocks row by row, so the ~34 resident groups of an RTX 2060
      // SUPER share about 9 A and 4 B slabs in L2 per packet step (66 KiB of DRAM reads) instead of 34 A and 1 B slab
      // (144 KiB) with rows fastest in one column block. The width divides blocks_w, so every block runs once.
      const uint32_t g = static_cast<uint32_t>(it.get_group(0));
      const uint32_t within = g % (blocks_h << strip_shift), block_row = within >> strip_shift;
      const uint32_t block_col = (g / (blocks_h << strip_shift) << strip_shift) + (within & ((1u << strip_shift) - 1u));
      // A 64-row (A) or 64-column (B) slab holds `packets` packets of 128 16-byte words each.
      const size_t a_base = ((static_cast<size_t>(block_row) * 2 + warp_row) * packets) * 128 + lane;
      const size_t b_base = ((static_cast<size_t>(block_col) * 4 + warp_col) * packets) * 128 + lane;
      auto words_a = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
          reinterpret_cast<const PearlWords4*>(B.Ap));
      auto words_b = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
          reinterpret_cast<const PearlWords4*>(B.Bp));
      uint32_t acc[4][4][8] = {}; // cumulative s32 cells of the warp's 16 tiles
      uint32_t transcript[regs] = {};
      int chunk = 0;
      // Out-of-line helpers would pass the register arrays through local memory.
      const auto load = [&](PearlWords4(&packet)[4], const auto words, const size_t base, const int p)
                            __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < 4; ++i) packet[i] = words[base + static_cast<size_t>(p) * 128 + i * 32];
      };
      const auto multiply = [&](const PearlWords4(&a)[4], const PearlWords4(&b)[4]) __attribute__((always_inline)) {
#pragma unroll
        for (int half = 0; half < 2; ++half)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const uint32_t fa[2] = {a[i].w[2 * half], a[i].w[2 * half + 1]};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const uint32_t fb[2] = {b[j].w[half], b[j].w[2 + half]};
              mom::nvidia::wmma_mma_s8(acc[i][j], fa, fb);
            }
          }
      };
      PearlWords4 a0[4], b0[4], a1[4], b1[4];
      load(a0, words_a, a_base, 0);
      load(b0, words_b, b_base, 0);
      // A rank chunk is a whole number of packet pairs, so counting pairs replaces a runtime modulo per pair.
      int pairs = 0;
      const int pairs_per_rank = packets_per_rank / 2;
      for (int p = 0; p < packets; p += 2) {
        load(a1, words_a, a_base, p + 1);
        load(b1, words_b, b_base, p + 1);
        multiply(a0, b0);
        // The last pair reloads its own second packet instead of reading past the slab.
        const int next = p + 2 < packets ? p + 2 : p + 1;
        load(a0, words_a, a_base, next);
        load(b0, words_b, b_base, next);
        multiply(a1, b1);
        if (++pairs != pairs_per_rank) continue;
        pairs = 0;
        const int slot = chunk % 16;
        if constexpr (Paired) {
          // Lane ^4 owns the adjacent row of the same distance-eight opening.
          // Rotation distributes over XOR, so combine the lanes once after all ranks.
          uint32_t x = 0;
#pragma unroll
          for (int t = 0; t < tiles; ++t)
#pragma unroll
            for (const uint32_t v : acc[t / TC][t % TC]) x ^= v;
#pragma unroll
          for (int r = 0; r < regs; ++r)
            if (slot == r) transcript[r] = rotl(transcript[r], 13) ^ x;
        } else {
          uint32_t folded[tiles];
#pragma unroll
          for (int t = 0; t < tiles; ++t) {
            folded[t] = 0;
#pragma unroll
            for (const uint32_t bits : acc[t / TC][t % TC]) folded[t] ^= bits;
          }
          // Keep and send by mask blend: `upper ? folded[x] : folded[y]` may become one load through a selected
          // address, which put folded[] in local memory in an earlier build.
          int bit = 16;
#pragma unroll
          for (int count = tiles; count > 1; count /= 2, bit /= 2) {
            const uint32_t upper = (lane & bit) != 0 ? ~0u : 0u;
#pragma unroll
            for (int i = 0; i < count / 2; ++i) {
              const uint32_t low = folded[i], high = folded[count / 2 + i], keep = low ^ ((low ^ high) & upper);
              folded[i] = keep ^ sycl::permute_group_by_xor(sg, keep ^ low ^ high, bit);
            }
          }
#pragma unroll
          for (; bit > 0; bit /= 2) folded[0] ^= sycl::permute_group_by_xor(sg, folded[0], bit);
          if (lane % lanes == slot % lanes)
#pragma unroll
            for (int r = 0; r < regs; ++r)
              if (r == slot / lanes) transcript[r] = rotl(transcript[r], 13) ^ folded[0];
        }
        ++chunk;
      }
      uint32_t words[16], tile_row, tile_col;
      if constexpr (Paired) {
#pragma unroll
        for (int r = 0; r < regs; ++r) words[r] = transcript[r] ^ sycl::permute_group_by_xor(sg, transcript[r], 4u);
        if (lane & 4) return;
        tile_row = block_row * group_rows + warp_row * 64 + 2 * (lane >> 3);
        tile_col = block_col * group_cols + warp_col * 64 + 2 * (lane & 3);
      } else {
        // Each tile's leading lane gathers its 16 transcript words.
        const int leader = lane / lanes * lanes;
        for (int r = 0; r < regs; ++r)
          for (int i = 0; i < lanes; ++i) words[r * lanes + i] = sycl::select_from_group(sg, transcript[r], leader + i);
        if (lane % lanes != 0) return;
        const int t = lane / lanes;
        tile_row = block_row * group_rows + (warp_row * 4 + t / TC) * 16;
        tile_col = block_col * group_cols + (warp_col * 4 + t % TC) * 16;
      }
      if (dbg) {
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            checksum(B.result->chk);
        checksum.fetch_add(tile_mix(tile_row, tile_col, words));
      }
      uint8_t jackpot[32];
      if (!tile_wins(words, B.cA, B.target, jackpot, /*unroll_rounds=*/true)) return;
      sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                       sycl::access::address_space::global_space>
          found(B.result->found);
      if (const int slot = found.fetch_add(1); slot < kPearlhashWinners) {
        Winner& winner = B.result->winners[slot];
        if (slot == 0) B.result->seed = seed;
        winner.row = tile_row;
        winner.col = tile_col;
        for (int i = 0; i < 32; ++i) winner.jackpot[i] = jackpot[i];
      }
    });
  });
}

// Register-direct SM 7.0 search: no shared memory and no barriers. The shared-panel kernel converts each stage into FP16
// panels, waits on two barriers and reloads every fragment from shared memory. Here eight warps of 4 x 2 tiles cover a
// 128-square group and every lane loads its fragments straight from volta_k16_offset's slabs, one 16-byte word per
// tile and operand, the next K16 step's words loading while the current ones multiply. The sm_70 m16n16k16 FP16
// fragment (read off the SASS of wmma.load) gives lane l, with octet o = l / 4 % 4 and q = l / 16 * 4 + l % 4, A row
// (o & 1) * 8 + q and B column (o >> 1) * 8 + q, each with all 16 depths in order, two per register, so one biased
// int8 word converts into a fragment's eight registers. The XOR fold makes the accumulator layout irrelevant as long as
// every cell stays in its 16 x 16 tile, so transcripts, checksums, winner origins and proofs are unchanged.
// Exactness: each rank chunk accumulates in FP32 from 1.5 * 2^23, so with |chunk| <= 2^22 every partial sum is an
// integer in [2^23, 2^24] (one unit per ulp) and its bits minus the start's bits are the exact chunk sum. That replaces
// the shared-panel kernel's quarter-rate F2I with one integer add per cell.
// sm_70 needs 228 registers (no spills): one 256-thread group per SM, as the shared-panel kernel. Tesla V100 SXM2 at
// 300 W, K4096/rank128 at 131072 square: 29.18 vs 26.77 TH/s; K8192 at 131072 by 524288: 30.48 vs 27.46. It holds the
// power limit at 1462 MHz (1530 for the shared-panel kernel), +14% per clock.
// Subnormal, for rank <= 128, drops the conversion's packed subtracts: each stored byte u = x + 128 enters as the exact
// FP16 subnormal u * 2^-24, and a chunk sums the products u_A * u_B * 2^-48 into P = S + 128 * rowsum(u_A) + 128 *
// colsum(u_B) - 2^14 * rank, S the signed chunk. It starts from 2^-25 = 2^23 * 2^-48, and 0 <= P <= 255^2 * 128 < 2^23
// keeps every partial sum in [2^-25, 2^-24), one unit of 2^-48 per ulp, each summand a multiple of that ulp, so the
// Tensor Cores' truncating alignment drops nothing and the bits minus the start's bits are P. At rank 256 P can reach
// 255^2 * 256 > 2^23 and leave that binade, so larger ranks keep the signed operands. Each cell then adds its row's and
// its column's term from volta_terms, which together remove the start and the byte sums and add 2^14 * rank. Each chunk
// restarts right before its first step, so ptxas feeds the start constant to the first HMMA set as its C operand, and
// the previous chunk folds behind that step. Half the warps start half a step late, so one warp of an SMSP converts,
// loads, adds or folds while the other multiplies (see the offset below). The tile hash runs its seven rounds
// unrolled, which fixes the message schedule at compile time: the epilogue executes 1340 instead of 5234 instructions
// per warp. sm_70 needs 252 registers, no spills. Tesla V100 SXM2 at a 150 W host limit, K4096/rank128 at 131072
// square: 28.21 TH/s at 1072 MHz, vs 27.59 with the looped hash, 27.43 with warps 4-7 folding half a chunk later
// instead of the offset and 26.47 with both of those (two legs: 26.36 at 1087 MHz, 26.58 at 1095 MHz); K8192 at
// 131072 by 524288: 28.87. On top of it the terms laid out by row lost 4.8%, operand prefetches two steps ahead
// gave the same rate at K4096 and 1.6% less at K8192, and the fold moved inside a step lost 0.7 to 1.6%.
template <bool Subnormal>
static void search_tensor_volta(sycl::queue& q, const Buffers& bb, const uint32_t seed, const int m, const int n,
                                const int k, const int rank, const bool dbg, const uint32_t* const terms) {
  constexpr int Block = 128, side = Block / 16, TR = 4, TC = 2;
  constexpr int tiles = TR * TC, warp_cols = side / TC, group_size = side * side / tiles * 32;
  constexpr int lanes = 32 / tiles, regs = 16 / lanes;
  constexpr uint32_t start = Subnormal ? kVoltaSubnormalStart : 0x4B400000u; // 2^-25 or 1.5f * 2^23
  // A warp's tile rows (columns) stay inside one 64-row slab, so tile i's word is the first tile's plus 16 i.
  static_assert(64 % (16 * TR) == 0 && 64 % (16 * TC) == 0 && side % TR == 0 && side % TC == 0);
  if (m % Block != 0 || n % Block != 0 || rank % 64 != 0 || rank > (Subnormal ? kVoltaSubnormalRank : 256) ||
      k % rank != 0)
    throw std::string("PearlHash Volta register-direct search does not match the slab geometry");
  const int steps = k / 16, chunks = k / rank, steps_per_chunk = rank / 16;
  const Buffers B = bb;
  const uint32_t blocks_h = static_cast<uint32_t>(m / Block), blocks_w = static_cast<uint32_t>(n / Block);
  uint32_t super = static_cast<uint32_t>(pearlhash_cuda_legacy_cache_block() / side);
  if (super < 2 || blocks_h % super != 0 || blocks_w % super != 0) super = 1;
  const uint32_t supers_w = blocks_w / super;
  const size_t term_rows = static_cast<size_t>(m) + static_cast<size_t>(n);
  q.submit([&](sycl::handler& h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(blocks_h) * blocks_w * group_size, group_size),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const auto sg = it.get_sub_group();
      const int local = static_cast<int>(it.get_local_linear_id());
      const int lane = local % 32, warp = local / 32;
      const uint32_t g = static_cast<uint32_t>(it.get_group(0)), area = super * super;
      const uint32_t block_row = g / area / supers_w * super + g % area / super;
      const uint32_t block_col = g / area % supers_w * super + g % area % super;
      const size_t row_base = static_cast<size_t>(block_row) * Block;
      const size_t col_base = static_cast<size_t>(block_col) * Block;
      const int warp_row = warp / warp_cols * TR, warp_col = warp % warp_cols * TC; // in tiles
      const int octet = lane / 4 % 4, quad = lane / 16 * 4 + lane % 4;
      const size_t a_row = row_base + static_cast<size_t>(warp_row) * 16 + (octet & 1) * 8 + quad;
      const size_t b_col = col_base + static_cast<size_t>(warp_col) * 16 + (octet >> 1) * 8 + quad;
      // 16-byte word of (row, K16 step s): (row / 64 * steps + s) * 64 + row % 64.
      const size_t a_word = a_row / 64 * static_cast<size_t>(steps) * 64 + a_row % 64;
      const size_t b_word = b_col / 64 * static_cast<size_t>(steps) * 64 + b_col % 64;
      // The sm_70 FP32 accumulator (read off the SASS of wmma.store: d0-d1 at +0, d4-d5 at +4 elements, d2-d3 at +32,
      // d6-d7 at +36) holds in lane l's register e the cell at row (o & 1) * 8 + (l & 1) + (l >> 4) * 4 + (e & 2) and
      // column (o >> 1) * 8 + (l & 2) + (e & 1) + (e & 4): two row and four column terms per tile, the first at a_term
      // and b_term (B's after A's M rows), tile i's 16 i further.
      [[maybe_unused]] size_t a_term, b_term;
      if constexpr (Subnormal) {
        a_term = row_base + static_cast<size_t>(warp_row) * 16 + (octet & 1) * 8 + (lane & 1) + (lane >> 4) * 4;
        b_term = static_cast<size_t>(m) + col_base + static_cast<size_t>(warp_col) * 16 + (octet >> 1) * 8 + (lane & 2);
      }
      auto words_a = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
          reinterpret_cast<const PearlWords4*>(B.Ap));
      auto words_b = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
          reinterpret_cast<const PearlWords4*>(B.Bp));
      uint32_t acc[TR][TC][8]; // FP32 bits of this rank chunk, offset by `start`
      // Out-of-line helpers would pass the register arrays through local memory.
      const auto reset = [&]() __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < TR; ++i)
#pragma unroll
          for (int j = 0; j < TC; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = start;
      };
      reset();
      uint32_t cells[tiles][8] = {}; // cumulative 32-bit cells of the warp's tiles
      uint32_t transcript[regs] = {};
      uint32_t row_term[TR][2] = {}, col_term[TC][4] = {};
      PearlWords4 raw_a[TR], raw_b[TC];
      const auto load = [&](const int s) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < TR; ++i) raw_a[i] = words_a[a_word + static_cast<size_t>(s) * 64 + i * 16];
#pragma unroll
        for (int j = 0; j < TC; ++j) raw_b[j] = words_b[b_word + static_cast<size_t>(s) * 64 + j * 16];
      };
      // The biased bytes cancel s8x4_to_f16x2's own bias XOR, which the compiler folds away.
      const auto convert = [&](uint32_t (&fragment)[8], const PearlWords4& word) __attribute__((always_inline)) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          if constexpr (Subnormal)
            mom::nvidia::u8x4_to_f16x2_subnormal(word.w[w], fragment[2 * w], fragment[2 * w + 1]);
          else mom::nvidia::s8x4_to_f16x2(word.w[w] ^ 0x80808080u, fragment[2 * w], fragment[2 * w + 1]);
        }
      };
      // Declared here, not inside step and fold, so the signed search compiles to exactly its earlier SASS.
      uint32_t fa[TR][8], fb[TC][8], folded[tiles];
      const auto step = [&](const int s) __attribute__((always_inline)) {
#pragma unroll
        for (int j = 0; j < TC; ++j) convert(fb[j], raw_b[j]);
#pragma unroll
        for (int i = 0; i < TR; ++i) convert(fa[i], raw_a[i]);
        // The last step reloads its own words instead of reading past the slab.
        load(s + 1 < steps ? s + 1 : s);
#pragma unroll
        for (int i = 0; i < TR; ++i)
#pragma unroll
          for (int j = 0; j < TC; ++j) mom::nvidia::wmma_mma_f16(acc[i][j], fa[i], fb[j]);
      };
      // A chunk's terms load before its steps, which hide their latency.
      const auto load_terms = [&](const int chunk) __attribute__((always_inline)) {
        if constexpr (Subnormal) {
          const uint32_t* const at = terms + static_cast<size_t>(chunk) * term_rows;
#pragma unroll
          for (int i = 0; i < TR; ++i)
#pragma unroll
            for (int r = 0; r < 2; ++r) row_term[i][r] = at[a_term + i * 16 + r * 2];
#pragma unroll
          for (int j = 0; j < TC; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) col_term[j][c] = at[b_term + j * 16 + (c & 1) + (c >> 1) * 4];
        }
      };
      const auto add_chunk = [&]() __attribute__((always_inline)) {
#pragma unroll
        for (int t = 0; t < tiles; ++t)
#pragma unroll
          for (int e = 0; e < 8; ++e)
            cells[t][e] +=
                acc[t / TC][t % TC][e] + row_term[t / TC][e >> 1 & 1] + col_term[t % TC][(e & 1) | (e >> 2) << 1];
      };
      // Fold the cumulative tiles into transcript slot chunk % 16, as the shared-panel kernel does. The signed search
      // first adds each tile's finished chunk and restarts it; the subnormal one did so before its next first step.
      const auto fold = [&](const int chunk) __attribute__((always_inline)) {
        const int slot = chunk % 16;
#pragma unroll
        for (int t = 0; t < tiles; ++t) {
          uint32_t (&cell)[8] = cells[t];
          if constexpr (!Subnormal)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              uint32_t& bits = acc[t / TC][t % TC][e];
              cell[e] += bits - start;
              bits = start;
            }
          // A balanced XOR tree lets ptxas use three-input LOP3s.
          folded[t] = (cell[0] ^ cell[1] ^ cell[2]) ^ (cell[3] ^ cell[4] ^ cell[5]) ^ (cell[6] ^ cell[7]);
        }
        // The shared-panel kernel's butterfly as a mask blend: a select between folded[] elements may become a load
        // through a selected address, which kept the array in local memory in the Turing direct kernel.
        int bit = 16;
#pragma unroll
        for (int count = tiles; count > 1; count /= 2, bit /= 2) {
          const uint32_t upper = (lane & bit) != 0 ? ~0u : 0u;
#pragma unroll
          for (int i = 0; i < count / 2; ++i) {
            const uint32_t low = folded[i], high = folded[count / 2 + i], keep = low ^ ((low ^ high) & upper);
            folded[i] = keep ^ sycl::permute_group_by_xor(sg, keep ^ low ^ high, bit);
          }
        }
#pragma unroll
        for (; bit > 0; bit /= 2) folded[0] ^= sycl::permute_group_by_xor(sg, folded[0], bit);
        if constexpr (Subnormal && kVoltaSelectTranscript) {
          // The owner lane's word by selects, so no lane-dependent branch or jump table remains.
          const bool owner = lane % lanes == slot % lanes;
          const int pick = slot / lanes;
          uint32_t word = transcript[0];
#pragma unroll
          for (int r = 1; r < regs; ++r) word = r == pick ? transcript[r] : word;
          word = rotl(word, 13) ^ folded[0];
#pragma unroll
          for (int r = 0; r < regs; ++r) transcript[r] = owner && r == pick ? word : transcript[r];
        } else if (lane % lanes == slot % lanes) {
#pragma unroll
          for (int r = 0; r < regs; ++r)
            if (r == slot / lanes) transcript[r] = rotl(transcript[r], 13) ^ folded[0];
        }
      };
      load(0);
      int s = 0;
      if constexpr (!Subnormal) {
        // Nested loops keep the rank-chunk test (a runtime modulo) out of the step loop.
        for (int chunk = 0; chunk < chunks; ++chunk) {
          for (int i = 0; i < steps_per_chunk; ++i) step(s++);
          fold(chunk);
        }
      } else {
        // The warps that share an SMSP start in step, so they would convert, load, add and fold at the same time and
        // then compete for the multiplier. Half the warps first multiply half of step 0's tiles into accumulators the
        // restart discards and stay half a step behind, so each does that work while the other multiplies. That gains
        // 4.2% (V100 SXM2 at 150 W) and 3.8% (at 300 W) over folding warps 4-7 half a chunk later than warps 0-3
        // instead; with both, the offset gained nothing (-0.3%), presumably because a fold takes most of a step and
        // puts the two warps back in step until the other one folds. Which warps share an SMSP is not verified, so
        // the offset goes to the warps with bit 0 xor bit 2 set: w and w + 4 start apart, and so do 2j and 2j + 1.
        if (((warp ^ warp >> 2) & 1) != 0) {
#pragma unroll
          for (int j = 0; j < TC; ++j) convert(fb[j], raw_b[j]);
#pragma unroll
          for (int i = 0; i < TR; ++i) convert(fa[i], raw_a[i]);
#pragma unroll
          for (int t = 0; t < tiles / 2; ++t) mom::nvidia::wmma_mma_f16(acc[t / TC][t % TC], fa[t / TC], fb[t % TC]);
          // Nothing reads those products, so the compiler would drop the multiplies: a prefetch inside the lane's
          // first A' word, at an offset every accumulator word decides, keeps them. It lowers to CCTL.E.PF1 on sm_70,
          // with no destination register and no dependency barrier.
          uint32_t mix = 0;
#pragma unroll
          for (int i = 0; i < TR; ++i)
#pragma unroll
            for (int j = 0; j < TC; ++j)
#pragma unroll
              for (int e = 0; e < 8; ++e) mix ^= acc[i][j][e];
          const auto kept = reinterpret_cast<uintptr_t>(
              reinterpret_cast<const uint32_t*>(reinterpret_cast<const PearlWords4*>(B.Ap) + a_word) + (mix & 3));
          __acpp_if_target_sscp(
              if (mom::nvidia::wmma_f16_target()) asm volatile("prefetch.global.L1 [%0];\n" : : "l"(kept));) reset();
        }
        load_terms(0);
        for (int i = 0; i < steps_per_chunk; ++i) step(s++);
        add_chunk();
        for (int chunk = 1; chunk < chunks; ++chunk) {
          load_terms(chunk);
          reset();
          step(s++);
          fold(chunk - 1);
          for (int i = 1; i < steps_per_chunk; ++i) step(s++);
          add_chunk();
        }
        fold(chunks - 1);
      }
      // Each tile's leading lane gathers its 16 transcript words.
      const int leader = lane / lanes * lanes;
      uint32_t words[16];
      for (int r = 0; r < regs; ++r)
        for (int i = 0; i < lanes; ++i) words[r * lanes + i] = sycl::select_from_group(sg, transcript[r], leader + i);
      if (lane % lanes != 0) return;
      const int t = lane / lanes;
      const uint32_t tile_row = static_cast<uint32_t>(row_base) + (warp_row + t / TC) * 16;
      const uint32_t tile_col = static_cast<uint32_t>(col_base) + (warp_col + t % TC) * 16;
      if (dbg) {
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            checksum(B.result->chk);
        checksum.fetch_add(tile_mix(tile_row, tile_col, words));
      }
      uint8_t jackpot[32];
      if (tile_wins(words, B.cA, B.target, jackpot, /*unroll_rounds=*/Subnormal)) {
        sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            found(B.result->found);
        if (const int winner_slot = found.fetch_add(1); winner_slot < kPearlhashWinners) {
          Winner& winner = B.result->winners[winner_slot];
          if (winner_slot == 0) B.result->seed = seed;
          winner.row = tile_row;
          winner.col = tile_col;
          for (int i = 0; i < 32; ++i) winner.jackpot[i] = jackpot[i];
        }
      }
    });
  });
}

// SM 7.0 with FP16 slabs, rank <= 128. Each warp owns a 64-square block of 4 x 4 tiles. A 256 x 128 group shares
// each B panel across four warp rows. Use 128 x 128 when M needs the shorter group. Both fit eight warps per SM.
// Two buffers of K8 words alternate, one loading while the other multiplies. Issue each K4 set across all 16 tiles.
// Volta HMMA preserves FP16 subnormals. Scaling each signed byte by 2^-24 and the FP32 bias by 2^-48 changes
// only the exponent of each biased sum. In unscaled units let R = 2^21. Start at 5R and accept S in [-R,R).
// A rank adds at most 128 * 128^2 = R in magnitude, so up to the first failure all partial sums stay in [3R,7R)
// and are exact FP32 integers. Bit 22 of the FP32 encoding is clear on [4R,6R) and set on both sides within
// [3R,7R). The sticky ORs detect any out-of-range boundary, even below 4R where FP32 spacing halves.
// The low 22 bits of an accepted value are (S mod 2^22) xor R. The bias cancels across each tile's 256 cells.
// On a range failure or PTX < 6.4, the warp recomputes its tiles by integer dot products before checking winners.
// MOM_PEARLHASH_VOLTA_REPLAY=1 forces that path. runtime/adaptivecpp-jit.patch selects PTX 6.4 on SM 7.0.
// Tesla V100 SXM2, 300 W, rank 128 against the original K8 layout with unscaled inputs and 128-square groups.
// 47.09 vs 45.48 TH/s at 131072 square K4096 and 48.94 vs 47.24 at 131072 by 524288 K8192.
static void search_tensor_volta_half(sycl::queue& q, const Buffers& bb, const uint32_t seed, const int m, const int n,
                                     const int k, const int rank, const bool dbg) {
  constexpr int Block = 128, side = Block / 16, T = 4, tiles = T * T, warp_cols = side / T;
  constexpr int lanes = 32 / tiles, regs = 16 / lanes;
  const int rows = m % (2 * Block) == 0 ? 2 * Block : Block;
  const int group_size = rows / 16 * side / tiles * 32;
  constexpr uint32_t start = 0x33200000u; // 5 * 2^21 scaled by 2^-48
  static_assert(16 * T == 64 && side % T == 0);
  if (m % Block != 0 || n % Block != 0 || rank % 64 != 0 || rank > kVoltaHalfRank || k % rank != 0)
    throw std::string("PearlHash Volta FP16 search does not match the slab geometry");
  static const bool force_replay = [] {
    const char* const value = std::getenv("MOM_PEARLHASH_VOLTA_REPLAY");
    return value && std::strcmp(value, "1") == 0;
  }();
  const bool replay_all = force_replay;
  const int steps = k / 16, chunks = k / rank, steps_per_chunk = rank / 16;
  const Buffers B = bb;
  const uint32_t blocks_h = static_cast<uint32_t>(m / rows), blocks_w = static_cast<uint32_t>(n / Block);
  uint32_t super = static_cast<uint32_t>(pearlhash_cuda_legacy_cache_block(64) / side);
  if (super < 2 || blocks_h % super != 0 || blocks_w % super != 0) super = 1;
  const uint32_t supers_w = blocks_w / super;
  q.submit([&](sycl::handler& h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(blocks_h) * blocks_w * group_size, group_size),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const auto sg = it.get_sub_group();
      const int local = static_cast<int>(it.get_local_linear_id());
      const int lane = local % 32, warp = local / 32;
      const uint32_t g = static_cast<uint32_t>(it.get_group(0)), area = super * super;
      const uint32_t block_row = g / area / supers_w * super + g % area / super;
      const uint32_t block_col = g / area % supers_w * super + g % area % super;
      const size_t row_base = static_cast<size_t>(block_row) * rows;
      const size_t col_base = static_cast<size_t>(block_col) * Block;
      const int warp_row = warp / warp_cols * T, warp_col = warp % warp_cols * T; // in tiles
      // Each mma.m8n8k4 octet multiplies its own 8 x 8 block, so the octets may own whole tiles: octet o's fragment
      // (i, j) covers rows 16 (o >> 1) + 32 (i >> 1) + 8 (i & 1) and columns 32 (o & 1) + 8 j of the warp's block,
      // which makes tile ((o >> 1) + 2 (i >> 1), 2 (o & 1) + (j >> 1)) four fragments of one octet.
      const int octet = lane / 4 % 4, quad = lane / 16 * 4 + lane % 4;
      const size_t a_row = row_base + static_cast<size_t>(warp_row) * 16 + (octet >> 1) * 16 + quad;
      const size_t b_col = col_base + static_cast<size_t>(warp_col) * 16 + (octet & 1) * 32 + quad;
      // 16-byte word of (row, K8 panel p) in volta_k8_offset's slabs: (row / 64 * (K / 8) + p) * 64 + row % 64. A
      // warp's 64 rows (columns) are one slab, so fragment i's word is the first one's plus 32 (i >> 1) + 8 (i & 1)
      // (B: plus 8 j), and the pointers advance 128 words per K16 step.
      auto words_a = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
          reinterpret_cast<const PearlWords4*>(B.Ap) + a_row / 64 * static_cast<size_t>(steps) * 128 + a_row % 64);
      auto words_b = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
          reinterpret_cast<const PearlWords4*>(B.Bp) + b_col / 64 * static_cast<size_t>(steps) * 128 + b_col % 64);
      // Extract the octet and fragment bits of each coordinate separately. Using t / T and t % T instead
      // changes register allocation in the SM 7.0 multiply loop.
      const auto tile_at = [](const int t, int& row, int& col) {
        row = (t >> 2 & 1) + 2 * (t >> 3 & 1);
        col = 2 * (t >> 1 & 1) + (t & 1);
      };
      uint32_t acc[T][T][8]; // FP32 bits of the cumulative cells, offset by `start`
#pragma unroll
      for (int i = 0; i < T; ++i)
#pragma unroll
        for (int j = 0; j < T; ++j)
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[i][j][e] = start;
      uint32_t transcript[regs] = {};
      // One OR per octet-owned tile breaks the dependency chain. Combine them once after the final rank.
      uint32_t guards[2][2] = {};
      PearlWords4 a0[T], b0[T], a1[T], b1[T];
      // The current K16 step's first word. (Advancing the multi_ptrs instead lowered the loads to generic LD.)
      // Keep slab bases wide. The last lookahead starts at most 8*K = 524288 words into a slab.
      uint32_t step_word = 0;
      const auto load = [&](PearlWords4(&a)[T], PearlWords4(&b)[T], const size_t at) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < T; ++i) a[i] = words_a[step_word + at + (i >> 1) * 32 + (i & 1) * 8];
#pragma unroll
        for (int j = 0; j < T; ++j) b[j] = words_b[step_word + at + j * 8];
      };
      const auto multiply = [&](const PearlWords4(&a)[T], const PearlWords4(&b)[T]) __attribute__((always_inline)) {
#pragma unroll
        for (int q = 0; q < 2; ++q)
#pragma unroll
          for (int tile = 0; tile < tiles; ++tile) {
            // Ending on the diagonal releases one A and one B fragment together after each final use.
            constexpr int order[tiles] = {1, 2, 3, 7, 6, 4, 8, 11, 9, 13, 14, 12, 0, 5, 10, 15};
            const int i = order[tile] / T, j = order[tile] % T;
            mom::nvidia::mma_m8n8k4_f16(acc[i][j], a[i].w[2 * q], a[i].w[2 * q + 1], b[j].w[2 * q], b[j].w[2 * q + 1]);
          }
      };
      // Fold the cumulative tiles into transcript slot chunk % 16: each lane XORs its 32 cells of each of its octet's
      // four tiles (I, J), then the octet's lanes (bits 4, 1, 0) exchange them as search_tensor_volta's butterfly does.
      const auto fold = [&](const int chunk) __attribute__((always_inline)) {
        uint32_t folded[2][2];
#pragma unroll
        for (int I = 0; I < 2; ++I)
#pragma unroll
          for (int J = 0; J < 2; ++J) {
            uint32_t x = 0;
#pragma unroll
            for (int f = 0; f < 4; ++f) {
              const uint32_t (&cell)[8] = acc[2 * I + (f >> 1)][2 * J + (f & 1)];
              x ^= (cell[0] ^ cell[1] ^ cell[2]) ^ (cell[3] ^ cell[4] ^ cell[5]) ^ (cell[6] ^ cell[7]);
#pragma unroll
              for (int e = 0; e < 8; e += 2) guards[I][J] |= cell[e] | cell[e + 1];
            }
            folded[I][J] = x;
          }
        // Lane bits 4 and 1 select I and J. Bit 0 completes the XOR, leaving tile t in lanes 2t and 2t + 1
        // in row-major order: t = 8 I + 4 (octet >> 1) + 2 (octet & 1) + J.
        const uint32_t upper_i = (lane & 16) != 0 ? ~0u : 0u, upper_j = (lane & 2) != 0 ? ~0u : 0u;
        uint32_t half[2];
#pragma unroll
        for (int J = 0; J < 2; ++J) {
          const uint32_t low = folded[0][J], high = folded[1][J], keep = low ^ ((low ^ high) & upper_i);
          half[J] = keep ^ sycl::permute_group_by_xor(sg, keep ^ low ^ high, 16);
        }
        const uint32_t keep = half[0] ^ ((half[0] ^ half[1]) & upper_j);
        uint32_t x = keep ^ sycl::permute_group_by_xor(sg, keep ^ half[0] ^ half[1], 2);
        x ^= sycl::permute_group_by_xor(sg, x, 1);
        // Low 22 bits: the XOR of the cells mod 2^22 (each cell's 2^21 cancels), sign-extended.
        const uint32_t word = static_cast<uint32_t>(static_cast<int32_t>(x << 10) >> 10);
        const int slot = chunk % 16;
        if (lane % lanes == slot % lanes) {
#pragma unroll
          for (int r = 0; r < regs; ++r)
            if (r == slot / lanes) transcript[r] = rotl(transcript[r], 13) ^ word;
        }
      };
      load(a0, b0, 0);
      for (int chunk = 0; chunk < chunks; ++chunk) {
        for (int i = 0; i < steps_per_chunk; ++i) {
          load(a1, b1, 64);
          multiply(a0, b0);
          // The last reload reads the next slab or the padding from alloc_buffers and is discarded.
          // A conditional reload issued too late to overlap with the current step's multiplies.
          load(a0, b0, 128);
          multiply(a1, b1);
          step_word += 128;
        }
        fold(chunk);
      }
      const uint32_t guard = guards[0][0] | guards[0][1] | guards[1][0] | guards[1][1];
      const bool inexact = replay_all || !mom::nvidia::mma_f16_k4_target() || (guard & (1u << 22)) != 0;
      if (sycl::any_of_group(sg, inexact)) {
        // Exact integer replay: lane l takes cells 8 l to 8 l + 7 of each tile (row l / 2, columns l % 2 * 8 + e); any
        // placement inside the tile folds the same.
        const auto* const half_a = reinterpret_cast<const uint16_t*>(B.Ap);
        const auto* const half_b = reinterpret_cast<const uint16_t*>(B.Bp);
        const auto value = [](const uint16_t bits) {
          const int32_t magnitude = bits & 0x7fffu;
          return (bits & 0x8000u) != 0 ? -magnitude : magnitude;
        };
#pragma unroll
        for (int r = 0; r < regs; ++r) transcript[r] = 0;
        for (int t = 0; t < tiles; ++t) {
          int tr, tc;
          tile_at(t, tr, tc);
          const size_t row = row_base + static_cast<size_t>(warp_row + tr) * 16 + static_cast<size_t>(lane / 2);
          const size_t col = col_base + static_cast<size_t>(warp_col + tc) * 16 + static_cast<size_t>(lane % 2 * 8);
          uint32_t cell[8] = {};
          for (int chunk = 0; chunk < chunks; ++chunk) {
            // Unrolled so that many loads are in flight (a 256-square KAT replays in seconds).
#pragma unroll 8
            for (int d = chunk * rank; d < (chunk + 1) * rank; ++d) {
              const int32_t a = value(half_a[volta_k8_offset(row, static_cast<size_t>(d), k)]);
#pragma unroll
              for (int e = 0; e < 8; ++e)
                cell[e] +=
                    static_cast<uint32_t>(a * value(half_b[volta_k8_offset(col + e, static_cast<size_t>(d), k)]));
            }
            uint32_t word = (cell[0] ^ cell[1] ^ cell[2]) ^ (cell[3] ^ cell[4] ^ cell[5]) ^ (cell[6] ^ cell[7]);
#pragma unroll
            for (int bit = 16; bit > 0; bit /= 2) word ^= sycl::permute_group_by_xor(sg, word, bit);
            const int slot = chunk % 16;
            if (lane == t * lanes + slot % lanes) {
#pragma unroll
              for (int r = 0; r < regs; ++r)
                if (r == slot / lanes) transcript[r] = rotl(transcript[r], 13) ^ word;
            }
          }
        }
      }
      // Each tile's leading lane gathers its 16 transcript words.
      const int leader = lane / lanes * lanes;
      uint32_t words[16];
      for (int r = 0; r < regs; ++r)
        for (int i = 0; i < lanes; ++i) words[r * lanes + i] = sycl::select_from_group(sg, transcript[r], leader + i);
      if (lane % lanes != 0) return;
      int tr, tc;
      tile_at(lane / lanes, tr, tc);
      const uint32_t tile_row = static_cast<uint32_t>(row_base) + (warp_row + tr) * 16;
      const uint32_t tile_col = static_cast<uint32_t>(col_base) + (warp_col + tc) * 16;
      if (dbg) {
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            checksum(B.result->chk);
        checksum.fetch_add(tile_mix(tile_row, tile_col, words));
      }
      uint8_t jackpot[32];
      if (!tile_wins(words, B.cA, B.target, jackpot, /*unroll_rounds=*/true)) return;
      sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                       sycl::access::address_space::global_space>
          found(B.result->found);
      if (const int slot = found.fetch_add(1); slot < kPearlhashWinners) {
        Winner& winner = B.result->winners[slot];
        if (slot == 0) B.result->seed = seed;
        winner.row = tile_row;
        winner.col = tile_col;
        for (int i = 0; i < 32; ++i) winner.jackpot[i] = jackpot[i];
      }
    });
  });
}

// The subnormal search's rank-chunk terms, read from the slabs it multiplies: chunk c holds M + N words, A' row r's
// 2^14 * rank - kVoltaSubnormalStart - 128 * (its byte sum over the chunk), then B' column j's -128 * (its byte sum).
static void volta_terms(sycl::queue& q, const Buffers& B, const int m, const int n, const int k, const int rank) {
  const size_t rows = static_cast<size_t>(m) + static_cast<size_t>(n), words = rows * static_cast<size_t>(k / rank);
  const uint32_t offset = (1u << 14) * static_cast<uint32_t>(rank) - kVoltaSubnormalStart;
  uint32_t* const out = B.transcript;
  const uint8_t* const ap = reinterpret_cast<const uint8_t*>(B.Ap);
  const uint8_t* const bp = reinterpret_cast<const uint8_t*>(B.Bp);
  q.parallel_for(sycl::range<1>(words), [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
    const size_t index = id[0], chunk = index / rows, r = index % rows;
    const bool is_a = r < static_cast<size_t>(m);
    const size_t row = is_a ? r : r - static_cast<size_t>(m);
    uint32_t total = 0;
    for (int depth = 0; depth < rank; depth += 16) {
      const uint8_t* const at =
          (is_a ? ap : bp) + volta_k16_offset(row, chunk * static_cast<size_t>(rank) + static_cast<size_t>(depth), k);
      const PearlWords4 word = pearl_shared_load4(reinterpret_cast<const uint32_t*>(at));
#pragma unroll
      for (const uint32_t bytes : word.w) {
        const uint32_t pairs = (bytes & 0x00FF00FFu) + (bytes >> 8 & 0x00FF00FFu);
        total += (pairs & 0xFFFFu) + (pairs >> 16);
      }
    }
    out[index] = (is_a ? offset : 0u) - 128u * total;
  });
}

// `direct` is dispatch.inc's pearlhash_tensor_direct decision, made before it laid out A'/B'.
static void search_tensor(sycl::queue& q, const Buffers& bb, const uint32_t seed, const int m, const int n, const int k,
                          const int rank, const bool dbg, const bool dot_only, const PearlTensorDirect direct) {
  if (direct == PearlTensorDirect::turing && bb.proof_rows == kPairDist8Axis && bb.proof_cols == kPairDist8Axis &&
      k == 8192 && rank == 128)
    return search_tensor_direct<true>(q, bb, seed, m, n, k, rank, dbg);
  if (!pearlhash_tensor_search_supports(bb, m, n, k, rank))
    throw std::string("PearlHash tensor search does not match the proof geometry");
  if (direct == PearlTensorDirect::turing) return search_tensor_direct(q, bb, seed, m, n, k, rank, dbg);
  if (direct == PearlTensorDirect::volta) {
    if (bb.volta_half) return search_tensor_volta_half(q, bb, seed, m, n, k, rank, dbg);
    // alloc_buffers lent the subnormal search its terms buffer when the rank allows it and the buffer fit.
    if (rank <= kVoltaSubnormalRank && bb.transcript && bb.transcript_rows == 0) {
      volta_terms(q, bb, m, n, k, rank);
      return search_tensor_volta<true>(q, bb, seed, m, n, k, rank, dbg, bb.transcript);
    }
    return search_tensor_volta<false>(q, bb, seed, m, n, k, rank, dbg, nullptr);
  }
  if (dot_only) return search_tensor_shape<2, 2, true>(q, bb, seed, m, n, k, rank, dbg);
#if defined(__linux__)
  // Turing int8 WMMA (SM 7.5): a 128-square group of eight 4x2-tile warps halves the panel stores per multiply.
  // RTX 2060 SUPER, K8192/rank128 before the butterfly rank fold: 16.18 TH/s at 131072 square against 13.40 for a
  // 64-square 2x4 group and 12.83 for 2x2. RTX 2080 Ti at 32768 square: 38.17 vs 25.60 TH/s against 2x2, where a
  // 64-square 2x4 group lost 13.4%. 128-square groups of sixteen 2x2-tile warps lost 2.4% on the 2060 SUPER and of
  // four 4x4-tile warps ran 22 times slower. Groups of 128 x 256 take the register-direct search above.
  constexpr int wide = 2 * kPearlTensorBlock;
  const int sm = mom::nvidia::compute_capability(q.get_device());
  if (sm == 75 && m % wide == 0 && n % wide == 0)
    return search_tensor_shape<4, 2, false, true, wide>(q, bb, seed, m, n, k, rank, dbg);
  // Pascal DP4A (SM 6.1): four warps of 4x4 tiles cover a 128-square group, so each shared slice feeds four
  // tiles per warp instead of two. GTX 1080 Ti against the 64-square 2x2 group: 12.82 vs 11.06 TH/s at 131072
  // square K4096 and 11.52 vs 10.08 at 16384 square K8192 (rank 128); 128-square 4x2 and 2x4 groups gave
  // 10.70 and 10.40 at K8192.
  if (direct == PearlTensorDirect::pascal_dp4a)
    return search_tensor_shape<4, 4, false, false, wide>(q, bb, seed, m, n, k, rank, dbg);
  // Volta FP16 WMMA (SM 7.0) beyond the register-direct search's rank limit: a 128-square group of eight 2x4-tile warps. Tesla V100 SXM2 at 300 W: 27.37 vs 23.64
  // TH/s for the 64-square 2x2 group at 131072 by 524288 K8192, 26.95 vs 23.17 at 131072 square K4096; a 128-square
  // 2x2 group gained nothing.
  if (sm == 70 && m % wide == 0 && n % wide == 0)
    return search_tensor_shape<2, 4, false, false, wide>(q, bb, seed, m, n, k, rank, dbg);
#endif
  search_tensor_shape<2, 2>(q, bb, seed, m, n, k, rank, dbg);
}
#endif
