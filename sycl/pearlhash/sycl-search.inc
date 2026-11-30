// Portable int8 GEMM search -- the matrix-hardware-free path that EVERY OpenCL device takes: AMD GPUs
// (no ESIMD, no usable joint_matrix), the SYCL CPU device (cpu1), and Intel OpenCL. Each
// work-group computes one 16x16 hash tile; its work-items split the tile's 256 cells into ER x EC
// micro-tiles (one work-item per micro-tile, ER*EC wrapping uint32 accumulators in registers). A'/B' are
// laid out by compute_ab(portable=true) -- A' row-major, B' column-major -- so each output cell reads a
// contiguous int8 run over k that the compiler packs (4 int8 at a time, loaded as one int32) into the
// 4-wide integer dot product: dp4a on Intel/AMD GPUs, plain scalar int MACs on the CPU -- bit-identical
// either way, since int8*int8->int32 is exact everywhere. Ordinary DP4A has no SLM staging or per-rank
// barrier: A'/B' reuse is left to the L2 cache, and each work-item folds its own cells into a private
// 16-word partial transcript during the k-loop, so the ONLY work-group synchronisation is a single
// XOR-reduction tree at the end (a plain barrier tree -- not a sub-group op, so no reqd_sub_group_size
// is needed and the kernel runs on AMD and the CPU where the sub-group size is not 16). The result
// (found/seed/row/col) and transcript are bit-identical to search_esimd / search_cuda for the same A'/B'
// (cross-checked via MOM_PEARLHASH_CHK), so this path finds the same tiles. Each complete rank-boundary
// part folds into one of the 16 transcript words; the verifier likewise excludes K % rank trailing cells.
// The optional Volta FP16 specialization stages canonical K16 slices for WMMA before this same fold.
// Compiled in every build that carries attempt() -- including the Windows/dpcpp Intel build where it
// shares the TU with search_esimd -- and EXCLUDED only from the separate spir64-only ESIMD TU
// (esimd.cpp, which sets MOM_PEARLHASH_ESIMD_TU and re-includes this file just for search_esimd).
#if !defined(MOM_PEARLHASH_ESIMD_TU)
// Portable OpenCL can hit driver watchdogs long before the ND-range size limit. Bound MACs
// as K grows; other backends retain their existing launcher limit. Shapes validate K upstream.
static size_t pearlhash_portable_launch_groups(int k, bool opencl) {
  if (k <= 0)
    throw std::string("Invalid PearlHash launch K");
  constexpr size_t max_groups = size_t{1} << 22;
  if (!opencl)
    return max_groups;
  const uint64_t groups = (uint64_t{1} << 32) / (uint64_t{256} * k);
  return static_cast<size_t>(std::max<uint64_t>(1, std::min<uint64_t>(max_groups, groups)));
}

// Intel's Windows CPU OpenCL JIT corrupts its host heap after the work-group search below (the
// failure is an access violation/STATUS_HEAP_CORRUPTION after the kernel has otherwise completed).
// The failure is sensitive to the DPC++ build: even standards-only single-task/range variants can
// corrupt the Windows CPU runtime while passing with another build of the same compiler. CPU
// allocations are shared USM, so finish the compact compatibility search on the host after the
// SYCL root/noise stages. CPU mining is not a performance target; deterministic correctness across
// OpenCL implementations is more useful than another fragile JIT shape. GPU devices never call
// this function and retain the measured parallel implementation unchanged.
static void search_cpu(sycl::queue& q, const Buffers& bb, uint32_t seed, int m, int n, int k,
                       int rank, bool dbg) {
  q.wait_and_throw();
  const ProofAxis& row_axis = bb.proof_rows;
  const ProofAxis& col_axis = bb.proof_cols;
  const int rows = static_cast<int>(row_axis.count()), cols = static_cast<int>(col_axis.count());
  if (rows * cols > 256)
    throw std::string("PearlHash host search opening exceeds 256 cells");
  const int nb = k / rank;
  for (uint32_t row_tile = 0; row_tile < row_axis.tiles(static_cast<uint32_t>(m)); ++row_tile) {
    const int row_base = static_cast<int>(row_axis.origin(row_tile));
    for (uint32_t col_tile = 0; col_tile < col_axis.tiles(static_cast<uint32_t>(n)); ++col_tile) {
      const int col_base = static_cast<int>(col_axis.origin(col_tile));
      uint32_t acc[256]{};
      uint32_t transcript[16]{};
      for (int boundary = 0; boundary < nb; ++boundary) {
        const int end = (boundary + 1) * rank;
        for (int depth = boundary * rank; depth < end; ++depth) {
          for (int i = 0; i < rows; ++i) {
            const size_t row = static_cast<size_t>(row_base) + row_axis.component(i);
            const int a = static_cast<int>(bb.Ap[row * k + depth]);
            for (int j = 0; j < cols; ++j) {
              const size_t col = static_cast<size_t>(col_base) + col_axis.component(j);
              const int b = static_cast<int>(bb.Bp[col * k + depth]);
              acc[i * cols + j] += static_cast<uint32_t>(a * b);
            }
          }
        }
        uint32_t part = 0;
        for (int i = 0; i < rows * cols; ++i)
          part ^= acc[i];
        const int slot = boundary % 16;
        transcript[slot] = rotl(transcript[slot], 13) ^ part;
      }
      if (dbg)
        bb.result->chk +=
            tile_mix(static_cast<uint32_t>(row_base), static_cast<uint32_t>(col_base), transcript);
      uint8_t jackpot[32];
      if (tile_wins(transcript, bb.cA, bb.target, jackpot)) {
        if (const int slot = bb.result->found++; slot < kPearlhashWinners) {
          Winner& winner = bb.result->winners[slot];
          bb.result->seed = seed;
          winner.row = static_cast<uint32_t>(row_base);
          winner.col = static_cast<uint32_t>(col_base);
          for (int i = 0; i < 32; ++i)
            winner.jackpot[i] = jackpot[i];
        }
      }
    }
  }
}

// Keep one argument order when HIP and CUDA share a translation unit: proof geometry must not
// occupy the optional instruction flags. Unsupported instruction bodies remain compiler-gated.
template <int ER, int EC, bool Native = false, int Rows = 16, int Cols = 16>
// Submit the selected portable/native SYCL tile specialization without changing proof semantics.
static void search_t(sycl::queue& q, const Buffers& bb, uint32_t seed, int m, int n, int k,
                     int rank, bool dbg) {
  constexpr int WG = (Rows * Cols) / (ER * EC); // work-items per tile
  [[maybe_unused]] constexpr int BW =
      Cols / EC; // micro-tile blocks per row (unused on the empty nvptx pass)
  static_assert(Rows * Cols <= 256 && Rows % ER == 0 && Cols % EC == 0,
                "pearlhash portable: micro-tiles must divide the proof of at most 256 cells");
  static_assert((WG & (WG - 1)) == 0, "pearlhash portable: work-group size must be a power of two");
  auto B = bb;
  // Logical tiles map through the opening axes.
  if (B.proof_rows.count() != Rows || B.proof_cols.count() != Cols)
    throw std::string("PearlHash portable search does not match the proof geometry");
  const uint32_t tilesH = B.proof_rows.tiles(static_cast<uint32_t>(m)),
                 tilesW = B.proof_cols.tiles(static_cast<uint32_t>(n));
  const int k4 = k / 4, nb = k / rank;
  const size_t ntiles = static_cast<size_t>(tilesH) * tilesW;
  // The production A'/B' matrices are 512 MiB each. Plain row-major tile order re-streams all of B'
  // for each A' band; on HIP, visit square tile blocks instead so both slices remain in L2/Infinity
  // Cache. This is only a group-id remap: arithmetic and allocations are unchanged.
  int cache_block = 0;
#if defined(MOM_SYCL_HAS_HIP)
  const bool is_hip = mom_is_hip(q.get_device());
  if (is_hip) {
    cache_block = 64;
    if (std::getenv("MOM_PEARLHASH_AMD_DP4A_CACHE_BLOCK")) {
      unsigned long configured = 0;
      if (mom_parse_env_ulong("MOM_PEARLHASH_AMD_DP4A_CACHE_BLOCK", configured) &&
          configured <= static_cast<unsigned long>(std::numeric_limits<int>::max()))
        cache_block = static_cast<int>(configured);
      else
        cache_block = 0;
    }
  }
#endif
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  // Pascal's DP4A search reuses the matrix panels in L2 with 16x16 tile blocks, as the SM 7.x
  // tensor search does (tensor-search.inc).
  if constexpr (Native)
    cache_block = pearlhash_cuda_legacy_cache_block();
#endif
  const bool blocked = cache_block > 1 &&
                       static_cast<uint64_t>(cache_block) * cache_block <=
                         std::numeric_limits<uint32_t>::max() &&
                       tilesH % static_cast<uint32_t>(cache_block) == 0 &&
                       tilesW % static_cast<uint32_t>(cache_block) == 0;
  const uint32_t blocksW = blocked ? tilesW / static_cast<uint32_t>(cache_block) : 0;
  // A full 131072-square 2x2 search contains exactly 2^32 work-items. AdaptiveCpp's HIP launcher
  // cannot represent that as one ND-range (hipErrorInvalidValue), even though the group count is
  // legal. Submit bounded contiguous pieces on the in-order queue and add their group base in the
  // kernel. This also keeps custom larger shapes away from the same 32-bit launcher edge.
  const bool bounded_opencl = mom_is_opencl(q.get_device());
  const size_t max_groups_per_launch = pearlhash_portable_launch_groups(k, bounded_opencl);
  for (size_t group_base = 0; group_base < ntiles; group_base += max_groups_per_launch) {
    const size_t group_count = std::min(max_groups_per_launch, ntiles - group_base);
    auto launch = q.submit([&](sycl::handler& h) {
      sycl::local_accessor<uint32_t, 1> red(WG * 16, h);
      // Explicit capture list (not [=]): keeps the kernel-lambda layout identical across the host, spir64
      // and nvptx passes (the nvptx body is #ifdef'd out below), so the dual-compiler combined build's
      // "Unexpected kernel lambda size" static assert stays satisfied.
      h.parallel_for(
          sycl::nd_range<1>(group_count * WG, WG),
          [B, seed, red, tilesW, k4, rank, nb, dbg, cache_block, blocked, blocksW,
           group_base](sycl::nd_item<1> it) MOM_SYCL_KERNEL_ARGS_RESTRICT {
        const uint32_t g = static_cast<uint32_t>(group_base + it.get_group(0));
        uint32_t R, C;
        if (blocked) {
          const uint32_t block_size = static_cast<uint32_t>(cache_block);
          const uint32_t area = block_size * block_size, block = g / area, inner = g % area;
          R = (block / blocksW) * block_size + inner / block_size;
          C = (block % blocksW) * block_size + inner % block_size;
        } else {
          R = g / tilesW;
          C = g % tilesW;
        }
        const int lid = (int)it.get_local_linear_id();
        const int r0 = (lid / BW) * ER, c0 = (lid % BW) * EC; // this work-item's micro-tile origin
        const uint32_t rowBase = B.proof_rows.origin(R), colBase = B.proof_cols.origin(C);
        // A'/B' read as int32 words (4 packed int8) straight from global -- the L2 absorbs the per-tile
        // reuse (each 128KB tile slice stays resident), which is why no SLM staging is needed.
        auto A32 = sycl::address_space_cast<sycl::access::address_space::global_space,
                                            sycl::access::decorated::no>(
            reinterpret_cast<const int32_t*>(B.Ap));
        auto B32 = sycl::address_space_cast<sycl::access::address_space::global_space,
                                            sycl::access::decorated::no>(
            reinterpret_cast<const int32_t*>(B.Bp));
        // This work-item's opened rows and columns are fixed for the whole K loop. Word offsets fit
        // uint32: valid_pearlhash_shape bounds m*k and n*k below 2^31.
        uint32_t a_offset[ER], b_offset[EC];
        for (int i = 0; i < ER; i++)
          a_offset[i] = (rowBase + B.proof_rows.component(static_cast<uint32_t>(r0 + i))) *
                        static_cast<uint32_t>(k4);
        for (int j = 0; j < EC; j++)
          b_offset[j] = (colBase + B.proof_cols.component(static_cast<uint32_t>(c0 + j))) *
                        static_cast<uint32_t>(k4);
        uint32_t acc[ER][EC];
        for (int i = 0; i < ER; i++)
          for (int j = 0; j < EC; j++)
            acc[i][j] = 0;
        uint32_t pX[16];
        for (int w = 0; w < 16; w++)
          pX[w] = 0; // this work-item's partial 16-word transcript
        for (int rc = 0; rc < nb; rc++) {
          const int c4lo = rc * (rank / 4), c4hi = c4lo + (rank / 4);
          for (int c4 = c4lo; c4 < c4hi; c4++) {
            {
              int32_t bw[EC];
              for (int j = 0; j < EC; j++)
                bw[j] = B32[static_cast<size_t>(b_offset[j]) + static_cast<size_t>(c4)];
              for (int i = 0; i < ER; i++) {
                const int32_t aw = A32[static_cast<size_t>(a_offset[i]) + static_cast<size_t>(c4)];
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
                if constexpr (Native) {
                  for (int j = 0; j < EC; j++)
                    acc[i][j] = mom::nvidia::dot4_s8<true>(static_cast<uint32_t>(aw),
                                                         static_cast<uint32_t>(bw[j]), acc[i][j]);
                } else
#endif
                {
                  const int a0 = (int8_t)aw, a1 = (int8_t)(aw >> 8), a2 = (int8_t)(aw >> 16),
                            a3 = (int8_t)(aw >> 24);
                  for (int j = 0; j < EC; j++) { // dp4a: 4 int8 MACs (one ALU op on Intel/AMD GPUs)
                    const int32_t b = bw[j];
                    const int product =
                        a0 * static_cast<int8_t>(b) + a1 * static_cast<int8_t>(b >> 8) +
                        a2 * static_cast<int8_t>(b >> 16) + a3 * static_cast<int8_t>(b >> 24);
                    acc[i][j] += static_cast<uint32_t>(product);
                  }
                }
              }
            }
          }
          uint32_t lx = 0;
          for (int i = 0; i < ER; i++)
            for (int j = 0; j < EC; j++)
              lx ^= (uint32_t)acc[i][j];
          const int slot = rc % 16;
          pX[slot] = rotl(pX[slot], 13) ^ lx; // cumulative tile XOR folded by transcript slot
        }
        // Single batched work-group reduction: XOR every work-item's 16-word partial transcript together.
        auto grp = it.get_group();
        for (int w = 0; w < 16; w++)
          red[lid * 16 + w] = pX[w];
        sycl::group_barrier(grp);
        for (int half = WG >> 1; half > 0; half >>= 1) {
          if (lid < half)
            for (int w = 0; w < 16; w++)
              red[lid * 16 + w] ^= red[(lid + half) * 16 + w];
          sycl::group_barrier(grp);
        }
        if (lid == 0) {
          // The per-work-item folds are linear over XOR, so their reduction is the exact shared
          // rotl-fold of each cumulative tile part used by search_esimd and CUDA-SYCL.
          uint32_t t16[16];
          for (int w = 0; w < 16; w++)
            t16[w] = red[w];
          if (dbg) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                c(B.result->chk);
            c.fetch_add(tile_mix((uint32_t)rowBase, (uint32_t)colBase, t16));
          }
          uint8_t jackpot[32];
          if (tile_wins(t16, B.cA, B.target, jackpot)) {
            sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                a(B.result->found);
            if (const int slot = a.fetch_add(1); slot < kPearlhashWinners) {
              Winner& winner = B.result->winners[slot];
              B.result->seed = seed;
              winner.row = (uint32_t)rowBase;
              winner.col = (uint32_t)colBase;
              for (int i = 0; i < 32; ++i)
                winner.jackpot[i] = jackpot[i];
            }
          }
        }
      });
    });
    // Force completion between portable pieces rather than coalescing them into one long batch.
    if (bounded_opencl)
      launch.wait_and_throw();
  }
}

// Run the portable search at the measured B580 OpenCL 4x4 micro-tile. Retuning changes the typed
// constants above rather than adding a preprocessor variant. SLM staging and software-pipelined prefetch were both measured slower on
// the B580 (the L2 already absorbs the A'/B' reuse; IGC schedules the loads better than a manual pipeline).
static void search(sycl::queue& q, const Buffers& bb, uint32_t seed, int m, int n, int k, int rank,
                   bool dbg) {
  // Openings map through bb's axes; only their counts select a work-group tiling. The CUDA pair
  // pattern shares the 16x16 tiling below.
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  if (bb.proof_rows == kCompactRows && bb.proof_cols == kCompactCols)
    return search_t<3, 1, false, 24, 8>(q, bb, seed, m, n, k, rank, dbg);
#endif
#if defined(MOM_SYCL_HAS_HIP)
  // HIP keeps its measured-best 2x2 dp4a path (RX 9060 XT: 750 vs 496 GH/s for 2x2 versus the
  // Intel-tuned 4x4). Non-HIP devices retain their own 4x4 default.
  const bool is_hip = mom_is_hip(q.get_device());
  if (is_hip) {
    // Source-JIT fallback and native correctness checks must retain the job's proof geometry.
    if (bb.proof_rows == kAmdLaneRows && bb.proof_cols == kAmdLaneCols)
      return search_t<13, 1, false, 52, 4>(q, bb, seed, m, n, k, rank, dbg);
    // Keep several fully typed dp4a micro-tiles in the architecture-neutral image. This is a host
    // dispatch, so each hot kernel contains no runtime tile branch. MOM_PEARLHASH_AMD_DP4A_TILE is a
    // tuning/validation override; 2x2 remains the measured default until the final AMD SSCP sweep.
    const char* const tile = std::getenv("MOM_PEARLHASH_AMD_DP4A_TILE");
    if (tile && !std::strcmp(tile, "1x1"))
      return search_t<1, 1>(q, bb, seed, m, n, k, rank, dbg);
    if (tile && !std::strcmp(tile, "2x4"))
      return search_t<2, 4>(q, bb, seed, m, n, k, rank, dbg);
    if (tile && !std::strcmp(tile, "4x2"))
      return search_t<4, 2>(q, bb, seed, m, n, k, rank, dbg);
    if (tile && !std::strcmp(tile, "4x4"))
      return search_t<4, 4>(q, bb, seed, m, n, k, rank, dbg);
    if (tile && !std::strcmp(tile, "8x2"))
      return search_t<8, 2>(q, bb, seed, m, n, k, rank, dbg);
    return search_t<2, 2>(q, bb, seed, m, n, k, rank, dbg);
  }
#endif
  search_t<pearlhash_portable_er, pearlhash_portable_ec>(q, bb, seed, m, n, k, rank, dbg);
}
#endif // !MOM_PEARLHASH_ESIMD_TU
