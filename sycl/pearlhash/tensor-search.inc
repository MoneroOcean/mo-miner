#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
// ---- NVIDIA below SM 8.0 (AdaptiveCpp CUDA worker) ----

// These GPUs have 2.75-6 MiB of L2: visiting 16x16-tile blocks keeps both matrix panels resident. Diagnostic:
// MOM_PEARLHASH_CU_BLK sets the block size in tiles; 0 or a malformed value disables it.
static int pearlhash_cuda_legacy_cache_block() {
  unsigned long configured = 0;
  if (mom_parse_env_ulong("MOM_PEARLHASH_CU_BLK", configured) &&
      configured <= static_cast<unsigned long>(std::numeric_limits<int>::max()))
    return static_cast<int>(configured);
#if defined(__linux__)
  if (!std::getenv("MOM_PEARLHASH_CU_BLK")) return 16;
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
  constexpr int shared_words = CompactInt8 ? panel_words : 2 * panel_words;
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
      const bool vector_shared = !DotOnly && !CompactInt8 && mom::nvidia::ptx_target_sm(60) == 61;
      // Round up by whole words so the vector copies retain the shared allocation as their base. Turing's compact
      // panels gain from the same provenance: RTX 2080 Ti, 128-square group at 32768 square, 38.96 vs 38.17 TH/s.
      uint32_t* const a_tiles = vector_shared || CompactInt8
          ? base + ((-reinterpret_cast<uintptr_t>(base) / sizeof(uint32_t)) & 7u)
          : reinterpret_cast<uint32_t*>((reinterpret_cast<uintptr_t>(base) + 31) & ~static_cast<uintptr_t>(31));
      // A compact panel only fits int8, so use DP4A if int8 WMMA is unavailable.
      const bool s8 = !DotOnly && mom::nvidia::wmma_s8_target();
      const bool f16 = !DotOnly && !s8 && !CompactInt8 && mom::nvidia::wmma_f16_target();
      const int tile_words = f16 ? 128 : 64, line_words = tile_words / 16;
      uint32_t* const b_tiles = a_tiles + side * 4 * tile_words;
      auto rows_a = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
          reinterpret_cast<const PearlWords4*>(B.Ap));
      auto rows_b = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
          reinterpret_cast<const PearlWords4*>(B.Bp));
      uint32_t cells[tiles][8] = {};    // cumulative 32-bit cells of the warp's tiles
      uint32_t partial[TR][TC][8] = {}; // per-rank or cumulative accumulators, depending on the arithmetic path
      uint32_t transcript[regs] = {};
      int chunk = 0;
      // Prefetch the 16-byte slices for the next stage before computing the current stage,
      // overlapping global loads with Tensor Core work without a second shared buffer.
      PearlWords4 next_a[copies], next_b[copies];
      const auto fetch = [&](const int stage) {
        for (int c = 0; c < copies; ++c) {
          const int copy = local + c * group_size, line = copy / 4, slice = copy % 4;
          if (copy >= 4 * Block) break;
          const size_t at = static_cast<size_t>(stage) * 4 + static_cast<size_t>(slice);
          next_a[c] = rows_a[(row_base + line) * slices_per_row + at];
          next_b[c] = rows_b[(col_base + line) * slices_per_row + at];
        }
      };
      fetch(0);
      for (int stage = 0; stage < stages; ++stage) {
        for (int c = 0; c < copies; ++c) {
          const int copy = local + c * group_size, line = copy / 4, slice = copy % 4;
          if (copy >= 4 * Block) break;
          const int offset = (line / 16 * 4 + slice) * tile_words + line % 16 * line_words;
          if (vector_shared) {
            pearl_shared_store4(a_tiles + offset, next_a[c]);
            pearl_shared_store4(b_tiles + offset, next_b[c]);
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
        for (int depth = 0; depth < 4; ++depth) {
          const uint32_t* a_tile[TR];
          const uint32_t* b_tile[TC];
          for (int i = 0; i < TR; ++i) a_tile[i] = a_tiles + ((warp_row + i) * 4 + depth) * tile_words;
          for (int j = 0; j < TC; ++j) b_tile[j] = b_tiles + ((warp_col + j) * 4 + depth) * tile_words;
          if (s8 || f16) {
            const uint32_t* const(&a_ref)[TR] = a_tile;
            const uint32_t* const(&b_ref)[TC] = b_tile;
            mom::nvidia::wmma_grid<TR, TC>(s8, partial, a_ref, b_ref);
          } else if (vector_shared) {
            // Pascal reuses four A rows across two eight-column bands. Each lane loads its A rows once per tile row
            // and its two B columns once per tile, then keeps all 32 products of a tile in registers.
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
                    partial[i][j][e] = mom::nvidia::dot4_s8<true>(a4[e % 4].w[w], b4[e / 4].w[w], partial[i][j][e]);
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
        // Every warp has read this stage before the next one overwrites it.
        sycl::group_barrier(it.get_group());
        if ((stage + 1) % stages_per_rank != 0) continue;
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
            const uint32_t keep = upper ? folded[count / 2 + i] : folded[i];
            const uint32_t send = upper ? folded[i] : folded[count / 2 + i];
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
      if (dbg) {
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            checksum(B.result->chk);
        checksum.fetch_add(tile_mix(tile_row, tile_col, words));
      }
      uint8_t jackpot[32];
      if (tile_wins(words, B.cA, B.target, jackpot, vector_shared)) {
        sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            found(B.result->found);
        if (const int winner_slot = found.fetch_add(1); winner_slot < kPearlhashWinners) {
          Winner& winner = B.result->winners[winner_slot];
          B.result->seed = seed;
          winner.row = tile_row;
          winner.col = tile_col;
          for (int i = 0; i < 32; ++i) winner.jackpot[i] = jackpot[i];
        }
      }
    });
  });
}

// The register-direct searches below, chosen by dispatch.inc before it lays out A'/B' and passed on to search_tensor:
// - turing: SM 7.5 int8 WMMA on whole 128 x 256 groups, A'/B' in producer-packed K32 packets. The GTX 1660 SUPER and
//   Ti keep their shared DP4A search.
// - volta: SM 7.0 FP16 WMMA on whole 128-square groups, A'/B' in volta_k16_offset's biased slabs. Rank chunks must stay
//   within 2^22 in magnitude (rank <= 256) for its exact FP32 accumulation.
// pearlhash_tensor_search_supports has already required rank % 64 == 0 and K % rank == 0, so Turing's packets come in
// pairs and every rank chunk ends on a pair, and Volta's K16 steps divide every rank chunk.
enum class PearlTensorDirect { none, turing, volta };
static PearlTensorDirect pearlhash_tensor_direct(const sycl::device& device, const int m, const int n, const int rank,
                                                 const bool dot_only) {
#if defined(__linux__)
  if (dot_only) return PearlTensorDirect::none;
  const int sm = mom::nvidia::compute_capability(device);
  if (sm == 75 && m % 128 == 0 && n % 256 == 0) return PearlTensorDirect::turing;
  if (sm == 70 && m % 128 == 0 && n % 128 == 0 && rank <= 256) return PearlTensorDirect::volta;
#else
  (void)device, (void)m, (void)n, (void)rank, (void)dot_only;
#endif
  return PearlTensorDirect::none;
}

// Register-direct SM 7.5 search: no shared memory and no barriers. The shared-panel kernel above copies, multiplies
// and folds in turn with one group per SM, so the Tensor Cores idled about two thirds of the time. Here eight warps in
// 2 x 4 cover a 128 x 256 group, each owning a contiguous 64 x 64 block of 4 x 4 tiles (128 accumulators per lane), and
// multiply the producer-packed K32 packets of nvidia_vector128_offset straight from registers. A lane's packet is four
// 16-byte words, word 4g + w in packet[g].w[w]. For K16 half h, tile row r takes A words {4r + 2h, 4r + 2h + 1} (rows
// 0-7, 8-15) and tile column c takes B words {4c + h, 4c + 2 + h} (columns 0-7, 8-15): the m8n8k16 fragments of the
// WMMA's four IMMA.8816. The next packet loads into a second register buffer while the current one multiplies.
// sm_75 needs 218 registers (no spills): one 256-thread group per SM, which already keeps the Tensor Cores fed.
// RTX 2060 SUPER, K8192/rank128: 39.30 vs 19.60 TH/s at 32768 square and 42.91 vs 20.67 at 131072 square.
// Tiles stay contiguous 16 x 16 squares folded as in the shared-panel kernel, so transcripts, checksums, winner
// origins and proofs are unchanged; proofs regenerate their openings on the host and never read A'/B'.
static void search_tensor_direct(sycl::queue& q, const Buffers& bb, const uint32_t seed, const int m, const int n,
                                 const int k, const int rank, const bool dbg) {
  constexpr int group_rows = 128, group_cols = 256, group_size = 256, TC = 4;
  constexpr int tiles = 16, lanes = 32 / tiles, regs = 16 / lanes;
  if (m % group_rows != 0 || n % group_cols != 0 || rank % 64 != 0 || k % rank != 0)
    throw std::string("PearlHash register-direct search does not match the packed geometry");
  const Buffers B = bb;
  const uint32_t blocks_h = static_cast<uint32_t>(m / group_rows), blocks_w = static_cast<uint32_t>(n / group_cols);
  const int packets = k / 32, packets_per_rank = rank / 32;
  q.submit([&](sycl::handler& h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(blocks_h) * blocks_w * group_size, group_size),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const auto sg = it.get_sub_group();
      const int local = static_cast<int>(it.get_local_linear_id());
      const int lane = local % 32, warp = local / 32, warp_row = warp / 4, warp_col = warp % 4;
      // Rows run fastest within a column block, so concurrently resident groups share B packets in L2.
      const uint32_t g = static_cast<uint32_t>(it.get_group(0));
      const uint32_t block_row = g % blocks_h, block_col = g / blocks_h;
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
      const auto load = [&](PearlWords4 (&packet)[4], const auto words, const size_t base, const int p)
                            __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < 4; ++i) packet[i] = words[base + static_cast<size_t>(p) * 128 + i * 32];
      };
      const auto multiply = [&](const PearlWords4 (&a)[4], const PearlWords4 (&b)[4]) __attribute__((always_inline)) {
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
      for (int p = 0; p < packets; p += 2) {
        load(a1, words_a, a_base, p + 1);
        load(b1, words_b, b_base, p + 1);
        multiply(a0, b0);
        // The last pair reloads its own second packet instead of reading past the slab.
        const int next = p + 2 < packets ? p + 2 : p + 1;
        load(a0, words_a, a_base, next);
        load(b0, words_b, b_base, next);
        multiply(a1, b1);
        if ((p + 2) % packets_per_rank != 0) continue;
        // Fold the cumulative tiles into transcript slot chunk % 16 with the shared-panel kernel's exchanges.
        const int slot = chunk % 16;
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
        ++chunk;
      }
      // Each tile's leading lane gathers its 16 transcript words.
      const int leader = lane / lanes * lanes;
      uint32_t words[16];
      for (int r = 0; r < regs; ++r)
        for (int i = 0; i < lanes; ++i) words[r * lanes + i] = sycl::select_from_group(sg, transcript[r], leader + i);
      if (lane % lanes != 0) return;
      const int t = lane / lanes;
      const uint32_t tile_row = block_row * group_rows + (warp_row * 4 + t / TC) * 16;
      const uint32_t tile_col = block_col * group_cols + (warp_col * 4 + t % TC) * 16;
      if (dbg) {
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            checksum(B.result->chk);
        checksum.fetch_add(tile_mix(tile_row, tile_col, words));
      }
      uint8_t jackpot[32];
      if (tile_wins(words, B.cA, B.target, jackpot)) {
        sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            found(B.result->found);
        if (const int winner_slot = found.fetch_add(1); winner_slot < kPearlhashWinners) {
          Winner& winner = B.result->winners[winner_slot];
          B.result->seed = seed;
          winner.row = tile_row;
          winner.col = tile_col;
          for (int i = 0; i < 32; ++i) winner.jackpot[i] = jackpot[i];
        }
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
static void search_tensor_volta(sycl::queue& q, const Buffers& bb, const uint32_t seed, const int m, const int n,
                                const int k, const int rank, const bool dbg) {
  constexpr int Block = 128, side = Block / 16, TR = 4, TC = 2;
  constexpr int tiles = TR * TC, warp_cols = side / TC, group_size = side * side / tiles * 32;
  constexpr int lanes = 32 / tiles, regs = 16 / lanes;
  constexpr uint32_t start = 0x4B400000u; // 1.5f * 2^23
  // A warp's tile rows (columns) stay inside one 64-row slab, so tile i's word is the first tile's plus 16 i.
  static_assert(64 % (16 * TR) == 0 && 64 % (16 * TC) == 0 && side % TR == 0 && side % TC == 0);
  if (m % Block != 0 || n % Block != 0 || rank % 64 != 0 || rank > 256 || k % rank != 0)
    throw std::string("PearlHash Volta register-direct search does not match the slab geometry");
  const int steps = k / 16, chunks = k / rank, steps_per_chunk = rank / 16;
  const Buffers B = bb;
  const uint32_t blocks_h = static_cast<uint32_t>(m / Block), blocks_w = static_cast<uint32_t>(n / Block);
  uint32_t super = static_cast<uint32_t>(pearlhash_cuda_legacy_cache_block() / side);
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
      const size_t row_base = static_cast<size_t>(block_row) * Block;
      const size_t col_base = static_cast<size_t>(block_col) * Block;
      const int warp_row = warp / warp_cols * TR, warp_col = warp % warp_cols * TC; // in tiles
      const int octet = lane / 4 % 4, quad = lane / 16 * 4 + lane % 4;
      const size_t a_row = row_base + static_cast<size_t>(warp_row) * 16 + (octet & 1) * 8 + quad;
      const size_t b_col = col_base + static_cast<size_t>(warp_col) * 16 + (octet >> 1) * 8 + quad;
      // 16-byte word of (row, K16 step s): (row / 64 * steps + s) * 64 + row % 64.
      const size_t a_word = a_row / 64 * static_cast<size_t>(steps) * 64 + a_row % 64;
      const size_t b_word = b_col / 64 * static_cast<size_t>(steps) * 64 + b_col % 64;
      auto words_a = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
          reinterpret_cast<const PearlWords4*>(B.Ap));
      auto words_b = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
          reinterpret_cast<const PearlWords4*>(B.Bp));
      uint32_t acc[TR][TC][8]; // FP32 bits of this rank chunk, offset by `start`
#pragma unroll
      for (int i = 0; i < TR; ++i)
#pragma unroll
        for (int j = 0; j < TC; ++j)
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[i][j][e] = start;
      uint32_t cells[tiles][8] = {}; // cumulative 32-bit cells of the warp's tiles
      uint32_t transcript[regs] = {};
      PearlWords4 raw_a[TR], raw_b[TC];
      // Out-of-line helpers would pass the register arrays through local memory.
      const auto load = [&](const int s) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < TR; ++i) raw_a[i] = words_a[a_word + static_cast<size_t>(s) * 64 + i * 16];
#pragma unroll
        for (int j = 0; j < TC; ++j) raw_b[j] = words_b[b_word + static_cast<size_t>(s) * 64 + j * 16];
      };
      // The biased bytes cancel s8x4_to_f16x2's own bias XOR, which the compiler folds away.
      const auto convert = [&](uint32_t (&fragment)[8], const PearlWords4& word) __attribute__((always_inline)) {
#pragma unroll
        for (int w = 0; w < 4; ++w)
          mom::nvidia::s8x4_to_f16x2(word.w[w] ^ 0x80808080u, fragment[2 * w], fragment[2 * w + 1]);
      };
      load(0);
      // Nested loops keep the rank-chunk test (a runtime modulo) out of the step loop.
      for (int chunk = 0, s = 0; chunk < chunks; ++chunk) {
        for (int step = 0; step < steps_per_chunk; ++step, ++s) {
          uint32_t fa[TR][8], fb[TC][8];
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
        }
        // Fold the cumulative tiles into transcript slot chunk % 16, as the shared-panel kernel does.
        const int slot = chunk % 16;
        uint32_t folded[tiles];
#pragma unroll
        for (int t = 0; t < tiles; ++t) {
          uint32_t (&cell)[8] = cells[t];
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
        if (lane % lanes == slot % lanes)
#pragma unroll
          for (int r = 0; r < regs; ++r)
            if (r == slot / lanes) transcript[r] = rotl(transcript[r], 13) ^ folded[0];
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
      if (tile_wins(words, B.cA, B.target, jackpot)) {
        sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            found(B.result->found);
        if (const int winner_slot = found.fetch_add(1); winner_slot < kPearlhashWinners) {
          Winner& winner = B.result->winners[winner_slot];
          B.result->seed = seed;
          winner.row = tile_row;
          winner.col = tile_col;
          for (int i = 0; i < 32; ++i) winner.jackpot[i] = jackpot[i];
        }
      }
    });
  });
}

// `direct` is dispatch.inc's pearlhash_tensor_direct decision, made before it laid out A'/B'.
static void search_tensor(sycl::queue& q, const Buffers& bb, const uint32_t seed, const int m, const int n, const int k,
                          const int rank, const bool dbg, const bool dot_only, const PearlTensorDirect direct) {
  if (!pearlhash_tensor_search_supports(bb, m, n, k, rank))
    throw std::string("PearlHash tensor search does not match the proof geometry");
  if (direct == PearlTensorDirect::turing) return search_tensor_direct(q, bb, seed, m, n, k, rank, dbg);
  if (direct == PearlTensorDirect::volta) return search_tensor_volta(q, bb, seed, m, n, k, rank, dbg);
  if (dot_only)
    return search_tensor_shape<2, 2, true>(q, bb, seed, m, n, k, rank, dbg);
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
  if (sm == 61 && m % wide == 0 && n % wide == 0)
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
