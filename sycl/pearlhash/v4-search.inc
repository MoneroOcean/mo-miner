// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
//
// PearlHash certificate V4 (FP8) lottery search for SM 12.0. D = A'B'^T runs on the block-scaled E4M3 MMA
// (mma.sync kind::mxf8f6f4 m16n8k32 with unit ue8m0 scales), chained in ascending k: each 32-product step is one B200
// accumulation group with the running sum as its carry, which matches b200_dot bit for bit (never split k). Then
// every 16x16 tile is folded into its 16-word message and hashed into its jackpot. The noisy quantizer of both
// operands uses the same MMA for its rank-32 noise. Needs v4.h, v4-search.h and blake3.inc only: its translation unit
// is built for sm_120a alone, so it must not pull in other kernels.

namespace pearlhash_v4 {

#if defined(__SYCL_DEVICE_ONLY__) && !(defined(__NVPTX__) && defined(__CUDA_ARCH_FEAT_SM120_ALL))
// Any other device target would compile the kernels below to empty bodies that search_built() still reports.
#error "pearlhash/v4-search.cpp must be device-compiled for sm_120a only"
#endif
#if defined(__NVPTX__) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define MOM_PEARLHASH_V4_SM120 1

inline uint32_t shared_address(const void* p) {
  uint32_t s;
  asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(s) : "l"(p));
  return s;
}

inline void ldmatrix4(uint32_t r[4], const uint32_t shared) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(shared)
               : "memory");
}

// One m16n8k32 step: d += a . b over 32 depths. Lane (g, t) = (lane / 4, lane % 4) holds A rows g and g + 8 at
// depths 4t..4t+3 and 16+4t..16+4t+3, B column g at the same depths, and D cells (g, 2t), (g, 2t+1), (g+8, 2t),
// (g+8, 2t+1).
inline void mma_e4m3(float d[4], const uint32_t a[4], const uint32_t b0, const uint32_t b1) {
  const uint32_t unit_scales = 0x7f7f7f7fu; // ue8m0 1.0 for every block
  const uint16_t selector = 0;
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%10}, {%11,%12};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(unit_scales), "h"(selector),
        "h"(selector));
}

// mbarrier and 1D bulk-copy primitives of the persistent search.
inline void bar_init(const uint32_t bar, const uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
inline void bar_expect(const uint32_t bar, const uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
inline void bar_arrive(const uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
inline void bar_wait(const uint32_t bar, const uint32_t parity) {
  asm volatile("{\n .reg .pred done;\n wait_%=:\n"
               " mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
               " @!done bra wait_%=;\n}\n" ::"r"(bar),
               "r"(parity)
               : "memory");
}
inline void bar_wait_sleep(const uint32_t bar, const uint32_t parity) {
  asm volatile("{\n .reg .pred done;\n wait_%=:\n"
               " mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, 100000;\n"
               " @!done bra wait_%=;\n}\n" ::"r"(bar),
               "r"(parity)
               : "memory");
}
inline void bulk_copy(const uint32_t dst, const uint8_t* src, const uint32_t bytes, const uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
}
__attribute__((always_inline)) inline void v4_record_winner(SearchResult* const result, const uint32_t block_m,
                                                            const uint32_t block_n, const uint32_t ticket,
                                                            const uint32_t* const state, const uint32_t* const words) {
#pragma unroll
  for (int w = 7; w >= 0; --w) {
    if (state[w] > words[8 + w]) return;
    if (state[w] < words[8 + w]) break;
  }
  sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                   sycl::access::address_space::global_space>
      count(result->count);
  const uint32_t slot = count.fetch_add(1u);
  if (slot >= kMaxWinners) return;
  const uint32_t owner = ticket / 24, lt = ticket % 24;
  result->tiles[slot][0] = block_m * 16 + (owner >> 1) * 4 + lt / 6;
  result->tiles[slot][1] = block_n * 12 + (owner & 1) * 6 + lt % 6;
#pragma unroll
  for (int w = 0; w < 8; ++w) store32_le_dev(result->jackpots[slot] + 4 * w, state[w]);
}
__attribute__((always_inline)) inline void v4_hash_cached16(SearchResult* const result, const uint32_t block_m,
                                                            const uint32_t block_n, const uint32_t ticket,
                                                            const uint32_t address, const uint32_t* const words) {
  uint32_t m[16];
#pragma unroll
  for (int i = 0; i < 16; ++i)
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(m[i]) : "r"(address + 4 * i));
  uint32_t v[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = words[i];
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i + 8] = B3_IV[i];
  v[12] = v[13] = 0;
  v[14] = 64;
  v[15] = pearlhash_b3::B3_KEYED | pearlhash_b3::B3_CHUNK_START | pearlhash_b3::B3_CHUNK_END | pearlhash_b3::B3_ROOT;
#pragma unroll
  for (int r = 0; r < 7; ++r) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const auto* sc = B3_MSG[r] + 8 * h + 2 * i;
        b3_g(v, i, 4 + ((i + h) & 3), 8 + ((i + 2 * h) & 3), 12 + ((i + 3 * h) & 3), m[sc[0]], m[sc[1]]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] ^= v[8 + i];
  v4_record_winner(result, block_m, block_n, ticket, v, words);
}
#endif

struct V4QuantizeKernel;

// Quantized rows [0, rows) of operand `side` (rows a multiple of 16, k of 256): k E4M3 codes per row from its values,
// the noise E[row] . F[j] and the job's row constants, as quantized_rows in v4-host.inc. The noise is one m16n8k32
// MMA per 16 x 8 cells with a zero carry: one B200 accumulation group, b200_dot bit for bit except that the model's
// closing re-sum turns -0 into +0. A work-group of 4 warps covers 16 rows x 256 columns, 8 cells of k per MMA.
// Codes go into the search's packed panels of `panel_rows` rows (v4.h): kPanelRowsA for A, kPanelRowsB for B.
inline sycl::event quantize_rows(sycl::queue& q, const uint8_t* const magnitudes, const uint32_t k,
                                 const uint32_t seed, const uint32_t side, const uint32_t rows, const RowParams row,
                                 const uint8_t* const e, const uint8_t* const f, uint8_t* const out,
                                 uint32_t* const bad, const uint32_t pattern, const uint32_t panel_rows) {
  const size_t groups = size_t(rows / 16) * (k / 256);
  return q.parallel_for<V4QuantizeKernel>(
      sycl::nd_range<1>(groups * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        (void)magnitudes, (void)k, (void)seed, (void)side, (void)row, (void)e, (void)f, (void)out, (void)bad,
            (void)pattern, (void)panel_rows;
#if defined(MOM_PEARLHASH_V4_SM120)
        const uint32_t lane = uint32_t(it.get_local_id(0) & 31), g = lane >> 2, t = lane & 3;
        const uint32_t group = uint32_t(it.get_group(0)), col_blocks = k / 256;
        const uint32_t r0 = (group / col_blocks) * 16,
                       c0 = (group % col_blocks) * 256 + uint32_t(it.get_local_id(0) >> 5) * 64;
        const auto word = [](const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); };
        const uint8_t* const e0 = e + size_t(r0 + g) * kRank + 4 * t;
        const uint32_t a[4] = {word(e0), word(e0 + 8 * kRank), word(e0 + 16), word(e0 + 8 * kRank + 16)};
        const uint32_t keys[2] = {row_hash(seed, side, r0 + g), row_hash(seed, side, r0 + g + 8)};
        const auto sg = it.get_sub_group();
        bool ok = true;
#pragma unroll
        for (uint32_t tile = 0; tile < 8; tile++) {
          const uint32_t c = c0 + 8 * tile;
          const uint8_t* const f0 = f + size_t(c + g) * kRank + 4 * t;
          float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          mma_e4m3(d, a, word(f0), word(f0 + 16));
          float mixed[4];
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const float noise = f2u(d[i]) == 0x80000000u ? 0.0f : d[i];
            ok &= mixed_value(row, operand_value(magnitudes, k, keys[i >> 1], c + 2 * t + (i & 1), pattern, side),
                              kUnitScale, noise, mixed[i]);
          }
          // The coin of cells 4u .. 4u + 3 is cell 4u's mixed value: lane t & ~1's first cell of the same row.
          const float coin[2] = {sycl::select_from_group(sg, mixed[0], lane & ~1u),
                                 sycl::select_from_group(sg, mixed[2], lane & ~1u)};
#pragma unroll
          for (int r = 0; r < 2; r++) {
            uint8_t code[2];
            ok &= quantize_entry(row, mixed[2 * r], coin[r], code[0]);
            ok &= quantize_entry(row, mixed[2 * r + 1], coin[r], code[1]);
            const uint32_t at_row = r0 + g + 8 * r, at_col = c + 2 * t; // an even column: one 16-byte chunk
            *reinterpret_cast<uint16_t*>(out + panel_offset(at_row, at_col, k, panel_rows)) =
                uint16_t(code[0] | (code[1] << 8));
          }
        }
        if (!ok) *bad = 1;
#endif
      });
}

struct V4PanelSearchKernel;
struct V4PanelSearchTurnsKernel;

// ptxas honours setmaxnreg only with a known register count at entry: .reqntid 384 (Linux reqd_work_group_size) or
// .maxntid 384 (Windows max_work_group_size) together with .minnctapersm 1 (min_work_groups_per_cu). Without the
// latter, ptxas drops both setmaxnreg with info C7508 ("unable to determine register count at entry") and the math
// warps spill at 168 registers. The body must also stay inlined into the entry (a called body keeps 168 registers and
// spills). Check the SASS for USETMAXREG after compiler updates.
#if defined(_WIN32) && defined(__clang_major__) && __clang_major__ < 23
// DPC++ v7.1.1 (Clang 22.1) on Windows ignores [[intel::min_work_groups_per_cu(1)]] unless
// [[intel::max_work_group_size(1, 1, 384)]] is present on the same operator() (and ptxas rejects combining .maxntid
// with .reqntid). Clang 23 (Linux and Windows standalone release cross-compile) dropped intel::max_work_group_size
// and satisfies min_work_groups_per_cu from sycl::reqd_work_group_size(384) directly.
template <typename Fn> struct V4LaunchBounds {
  Fn fn;
  [[intel::max_work_group_size(1, 1, 384), intel::min_work_groups_per_cu(1), sycl::reqd_sub_group_size(32)]]
  __attribute__((always_inline)) void operator()(sycl::nd_item<1> it) const {
    fn(it);
  }
};
#endif

// Shared memory of the persistent search: the 3-stage ring, 8 per-warp ticket tables (stride 17 words: conflict-free
// reads), full/empty mbarriers (plus ready/free in the relay kernel), then the jackpot key and bound as 16 words.
// 99,200 bytes (the per-block limit is 99 KiB).
constexpr uint32_t kABytes = kPanelRowsA * kPanelSlice, kBBytes = kPanelRowsB * kPanelSlice;
constexpr uint32_t kStage = kABytes + kBBytes, kRing = 3, kTableStride = 17, kTableWords = 24 * kTableStride;
constexpr uint32_t kBarOffset = kRing * kStage + 8 * kTableWords * 4;
constexpr uint32_t kWordsOffset = kBarOffset + (2 * kRing + 2) * 8;
constexpr uint32_t kPanelLocalBytes = kWordsOffset + 16 * 4;

// Fast persistent search for even-turn depths (k % 384 == 0, e.g. k = 6144 = 32 turns):
// - Warp 8 (lane 0) streams 64-byte slices via cp.async.bulk into the 3-stage ring, sleeping on empty(s).
// - Warp 9 sleeps on full(s) and publishes readiness to four disjoint 2-warp math cohorts via barrier.cta.arrive,
//   removing per-warp mbarrier retry loops and post-QMMA NOP stalls from all 8 math warps while decoupling pairs.
// - Warps 10-11 sleep on ready and hash the previous block's 192 folded tickets with register-cached BLAKE3 (16
//   shared loads/hash) in parallel with the next block's MMAs (setmaxnreg 232/40, STACK:0).
// - Math warps carry stage 0's first operand bundle across the turn backedge, release empty(stage) right after the
//   last ldmatrix of each slice, and interleave all 8 rows of fold_word with even/odd half-split work.
inline sycl::event panel_search_turns(sycl::queue& q, const uint8_t* const a, const uint8_t* const b, const uint32_t m,
                                      const uint32_t n, const uint32_t k, const uint8_t* const jackpot_key,
                                      const uint8_t* const bound, SearchResult* const result, const uint32_t ctas) {
  const uint32_t blocks_m = m / kPanelRowsA, blocks = blocks_m * (n / kPanelRowsB);
  const uint32_t slices = k / kPanelSlice, turns = slices / kRing;
  const uint32_t step_m = ctas % blocks_m, step_n = ctas / blocks_m;
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint8_t, 1> local(sycl::range<1>(kPanelLocalBytes), h);
#if defined(_WIN32) && defined(__clang_major__) && __clang_major__ < 23
    h.parallel_for<V4PanelSearchTurnsKernel>(
        sycl::nd_range<1>(size_t(ctas) * 384, 384),
        V4LaunchBounds{[=](sycl::nd_item<1> it) __attribute__((always_inline)) {
#else
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc++23-lambda-attributes"
    h.parallel_for<V4PanelSearchTurnsKernel>(
        sycl::nd_range<1>(size_t(ctas) * 384, 384),
        [=] [[intel::min_work_groups_per_cu(1)]] (sycl::nd_item<1> it) __attribute__((always_inline))
            [[sycl::reqd_sub_group_size(32), sycl::reqd_work_group_size(384)]] {
#endif
          (void)local[0], (void)a, (void)b, (void)jackpot_key, (void)bound, (void)result, (void)blocks_m, (void)blocks,
              (void)slices, (void)turns, (void)ctas, (void)step_m, (void)step_n;
#if defined(MOM_PEARLHASH_V4_SM120)
          constexpr uint32_t groups = 4, participants = 32 + 256 / groups, helper_threads = 64;
          const uint32_t tid = uint32_t(it.get_local_id(0)), warp = tid >> 5, lane = tid & 31;
          const uint32_t cta = uint32_t(it.get_group(0));
          const uint32_t mine = cta < blocks ? (blocks - cta + ctas - 1) / ctas : 0;
          if (mine == 0) return;
          auto* const lds = local.get_multi_ptr<sycl::access::decorated::no>().get();
          const uint32_t base = shared_address(lds), bars = base + kBarOffset;
          uint32_t* const words = reinterpret_cast<uint32_t*>(lds + kWordsOffset);
          uint32_t* const tables = reinterpret_cast<uint32_t*>(lds + kRing * kStage);
          const auto full = [=](const uint32_t s) { return bars + 8 * s; };
          const auto empty = [=](const uint32_t s) { return bars + 8 * (kRing + s); };
          const uint32_t ready = bars + 8 * (2 * kRing), free_bar = ready + 8;
          if (tid < 16) words[tid] = load32_le_dev(tid < 8 ? jackpot_key + 4 * tid : bound + 4 * (tid - 8));
          if (tid == 0) {
#pragma unroll
            for (uint32_t s = 0; s < kRing; s++) {
              bar_init(full(s), 1);
              bar_init(empty(s), 256);
            }
            bar_init(ready, 256);
            bar_init(free_bar, helper_threads);
            asm volatile("fence.mbarrier_init.release.cluster;\n fence.proxy.async.shared::cta;\n" ::: "memory");
          }
          sycl::group_barrier(it.get_group());

          if (warp >= 8) {
            asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
            if (warp == 8) {
              if (lane != 0) return;
              const uint32_t panel_a_bytes = slices * kABytes;
              const uint32_t panel_b_bytes = slices * kBBytes;
              uint32_t bm = cta % blocks_m, bn = cta / blocks_m;
              for (uint32_t blk = 0; blk < mine; ++blk) {
                const uint8_t* const pa = a + size_t(bm) * panel_a_bytes;
                const uint8_t* const pb = b + size_t(bn) * panel_b_bytes;
#pragma unroll 1
                for (uint32_t turn = 0; turn < turns; ++turn) {
#pragma unroll
                  for (uint32_t s = 0; s < kRing; ++s) {
                    if (blk || turn) bar_wait_sleep(empty(s), (turn ^ 1) & 1);
                    const uint32_t at = base + s * kStage, slice = turn * kRing + s;
                    bar_expect(full(s), kStage);
                    bulk_copy(at, pa + slice * kABytes, kABytes, full(s));
                    bulk_copy(at + kABytes, pb + slice * kBBytes, kBBytes, full(s));
                  }
                }
                bm += step_m;
                bn += step_n;
                if (bm >= blocks_m) bm -= blocks_m, ++bn;
              }
              return;
            }
            if (warp == 9) {
              for (uint32_t turn = 0; turn < mine * turns; ++turn) {
#pragma unroll
                for (uint32_t s = 0; s < kRing; ++s) {
                  if (lane == 0) bar_wait_sleep(full(s), turn & 1);
                  asm volatile("bar.warp.sync 0xffffffff;\n" ::: "memory");
#pragma unroll
                  for (uint32_t cohort = 0; cohort < groups; ++cohort)
                    asm volatile("barrier.cta.arrive %0, %1;\n" ::"r"(s + 1 + cohort * kRing), "n"(participants)
                                 : "memory");
                }
              }
              return;
            }
            uint32_t bm = cta % blocks_m, bn = cta / blocks_m;
            for (uint32_t blk = 0; blk < mine; ++blk) {
              if (lane == 0) bar_wait_sleep(ready, blk & 1);
              asm volatile("bar.warp.sync 0xffffffff;\n" ::: "memory");
#pragma unroll 1
              for (uint32_t pass = 0; pass < 3; ++pass) {
                uint32_t id;
                asm volatile("mov.u32 %0, %%tid.x;\n" : "=r"(id));
                const uint32_t idx = (id - 320) + pass * helper_threads;
                const uint32_t addr = base + kRing * kStage + idx * kTableStride * 4;
                v4_hash_cached16(result, bm, bn, idx, addr, words);
              }
              bar_arrive(free_bar);
              bm += step_m;
              bn += step_n;
              if (bm >= blocks_m) bm -= blocks_m, ++bn;
            }
            return;
          }

          asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
          const uint32_t warp_row = (warp >> 1) * 64, warp_col = (warp & 1) * kPanelSpan;
          const uint32_t mat = lane >> 3, mat_row = lane & 7, g = lane >> 2, t = lane & 3;
          uint32_t a_at[2], b_at[2];
#pragma unroll
          for (uint32_t step = 0; step < 2; step++) {
            a_at[step] = base + panel_swizzle(warp_row + mat_row + 8 * (mat & 1), 2 * step + (mat >> 1));
            b_at[step] = base + kABytes + panel_swizzle(warp_col + mat_row + 8 * (mat >> 1), 2 * step + (mat & 1));
          }
          uint32_t* const table = tables + warp * kTableWords;
          const uint32_t my_cohort = warp >> 1;
          const auto acquire = [&](const uint32_t stage) __attribute__((always_inline)) {
            const uint32_t id = stage + 1 + kRing * my_cohort;
            asm volatile("barrier.cta.sync %0, %1;\n" ::"r"(id), "n"(participants) : "memory");
          };
          for (uint32_t blk = 0; blk < mine; ++blk) {
            float d[4][12][4] = {};
            uint32_t fa[4][4], fb[6][4];
            const auto preload = [&](const uint32_t stage, const uint32_t step) __attribute__((always_inline)) {
              const uint32_t at = stage * kStage;
#pragma unroll
              for (uint32_t i = 0; i < 4; ++i) ldmatrix4(fa[i], at + a_at[step] + 1024 * i);
              ldmatrix4(fb[0], at + b_at[step]);
            };
            const auto do_turn = [&](const bool last) __attribute__((always_inline)) {
#pragma unroll
              for (uint32_t stage = 0; stage < kRing; ++stage) {
                if (stage) acquire(stage);
                const uint32_t at = stage * kStage;
#pragma unroll
                for (uint32_t step = 0; step < 2; step++) {
                  if (stage || step) preload(stage, step);
#pragma unroll
                  for (uint32_t j = 0; j < 6; ++j) {
                    if (j) ldmatrix4(fb[j], at + b_at[step] + 1024 * j);
                    if (step == 1 && j == 5) bar_arrive(empty(stage));
#pragma unroll
                    for (uint32_t i = 0; i < 4; ++i) {
                      mma_e4m3(d[i][2 * j], fa[i], fb[j][0], fb[j][1]);
                      mma_e4m3(d[i][2 * j + 1], fa[i], fb[j][2], fb[j][3]);
                    }
                  }
                }
              }
              if (!last) {
                acquire(0);
                preload(0, 0);
              }
            };
            acquire(0);
            preload(0, 0);
            do_turn(false);
#pragma unroll 1
            for (uint32_t n_turn = 1; n_turn < turns - 1; ++n_turn) do_turn(false);
            if (blk) bar_wait_sleep(free_bar, (blk - 1) & 1);
            do_turn(true);
            const auto sg = it.get_sub_group();
            uint32_t whole[8] = {}, part[8] = {};
#pragma unroll
            for (uint32_t j = 0; j < 8; ++j) {
#pragma unroll
              for (uint32_t r = 0; r < 8; ++r) {
                const uint32_t i = r >> 1, half = r & 1;
                whole[r] = fold_word(whole[r], d[i][j][2 * half]);
              }
#pragma unroll
              for (uint32_t r = 0; r < 8; ++r) {
                const uint32_t i = r >> 1, half = r & 1;
                whole[r] = fold_word(whole[r], d[i][j][2 * half + 1]);
              }
            }
#pragma unroll
            for (uint32_t r = 0; r < 8; ++r) {
              const uint32_t i = r >> 1, half = r & 1;
              table[(i * 6 + t) * kTableStride + (g + 8 * half)] = whole[r];
            }
            if (!(t & 1)) {
#pragma unroll
              for (uint32_t j = 8; j < 12; ++j) {
#pragma unroll
                for (uint32_t r = 0; r < 8; ++r) {
                  const uint32_t i = r >> 1, half = r & 1;
                  part[r] = fold_word(part[r], d[i][j][2 * half]);
                }
#pragma unroll
                for (uint32_t r = 0; r < 8; ++r) {
                  const uint32_t i = r >> 1, half = r & 1;
                  part[r] = fold_word(part[r], d[i][j][2 * half + 1]);
                }
              }
            }
            uint32_t rest[8];
#pragma unroll
            for (uint32_t r = 0; r < 8; ++r) rest[r] = sycl::permute_group_by_xor(sg, part[r], 1u);
            if (t & 1) {
#pragma unroll
              for (uint32_t j = 8; j < 12; ++j) {
#pragma unroll
                for (uint32_t r = 0; r < 8; ++r) {
                  const uint32_t i = r >> 1, half = r & 1;
                  rest[r] = fold_word(rest[r], d[i][j][2 * half]);
                }
#pragma unroll
                for (uint32_t r = 0; r < 8; ++r) {
                  const uint32_t i = r >> 1, half = r & 1;
                  rest[r] = fold_word(rest[r], d[i][j][2 * half + 1]);
                }
              }
#pragma unroll
              for (uint32_t r = 0; r < 8; ++r) {
                const uint32_t i = r >> 1, half = r & 1;
                table[(i * 6 + 4 + (t >> 1)) * kTableStride + (g + 8 * half)] = rest[r];
              }
            }
            bar_arrive(ready);
          }
#endif
#if defined(_WIN32) && defined(__clang_major__) && __clang_major__ < 23
        }});
#else
        });
#pragma clang diagnostic pop
#endif
  });
}

// The persistent search over packed panels (v4.h): one work-group per SM (`ctas`) walks blocks of 256 A rows x 192 B
// rows, A-fastest, so each B panel comes from DRAM once while A (24 MiB at m = 4096) stays in L2. Two math warpgroups,
// 8 warps of 64 x 96 (4 x 12 m16n8k32 tiles, 192 accumulators). A third warpgroup hands its registers to them
// (setmaxnreg: 4 x 24 + 8 x 240 per lane fits the 168 x 12 the launch gets) and one of its lanes streams each 64-byte
// k slice (A 16 KiB + B 12 KiB, two 1D bulk copies) into a 3-stage ring guarded by full / empty mbarriers: item i goes
// in as soon as all 8 math warps have released item i - 3. A slice takes ~1,400 cycles to land, so a refill driven by
// one math warp's own progress left every slice with a stalled warp. Each math warp then folds its 24 tickets: lane
// (g, t) holds ticket t whole and half of ticket 4 + t / 2 (the panel permutation), so the split tickets' sequential
// folds are handed from even to odd lanes with one shuffle. Lanes 0..23 hash one ticket
// each. Needs m % 256 == 0, n % 192 == 0, k % 64 == 0.
inline sycl::event panel_search(sycl::queue& q, const uint8_t* const a, const uint8_t* const b, const uint32_t m,
                                const uint32_t n, const uint32_t k, const uint8_t* const jackpot_key,
                                const uint8_t* const bound, SearchResult* const result, const uint32_t ctas) {
  const uint32_t slices = k / kPanelSlice;
  if (slices >= 2 * kRing && slices % (2 * kRing) == 0)
    return panel_search_turns(q, a, b, m, n, k, jackpot_key, bound, result, ctas);
  const uint32_t blocks_m = m / kPanelRowsA, blocks = blocks_m * (n / kPanelRowsB);
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint8_t, 1> local(sycl::range<1>(kPanelLocalBytes), h);
#if defined(_WIN32) && defined(__clang_major__) && __clang_major__ < 23
    h.parallel_for<V4PanelSearchKernel>(
        sycl::nd_range<1>(size_t(ctas) * 384, 384),
        V4LaunchBounds{[=](sycl::nd_item<1> it) __attribute__((always_inline)) {
#else
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc++23-lambda-attributes"
    h.parallel_for<V4PanelSearchKernel>(
        sycl::nd_range<1>(size_t(ctas) * 384, 384),
        [=] [[intel::min_work_groups_per_cu(1)]] (sycl::nd_item<1> it) __attribute__((always_inline))
            [[sycl::reqd_sub_group_size(32), sycl::reqd_work_group_size(384)]] {
#endif
          (void)local[0], (void)a, (void)b, (void)k, (void)jackpot_key, (void)bound, (void)result, (void)blocks_m,
              (void)blocks, (void)ctas;
#if defined(MOM_PEARLHASH_V4_SM120)
          const uint32_t tid = uint32_t(it.get_local_id(0)), lane = tid & 31, warp = tid >> 5;
          const uint32_t cta = uint32_t(it.get_group(0));
          uint8_t* const lds = &local[0];
          const uint32_t base = shared_address(lds), bars = base + kBarOffset;
          const auto full = [=](const uint32_t s) { return bars + 8 * s; };
          const auto empty = [=](const uint32_t s) { return bars + 8 * (kRing + s); };
          const uint32_t slices = k / kPanelSlice;
          const uint32_t mine = cta < blocks ? (blocks - cta + ctas - 1) / ctas : 0, items = mine * slices;
          uint32_t* const words = reinterpret_cast<uint32_t*>(lds + kWordsOffset); // key 0..7, bound 8..15
          if (tid == 0) {
            for (uint32_t s = 0; s < kRing; s++) bar_init(full(s), 1), bar_init(empty(s), 8);
            asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
          }
          if (tid < 16) words[tid] = load32_le_dev(tid < 8 ? jackpot_key + 4 * tid : bound + 4 * (tid - 8));
          it.barrier(sycl::access::fence_space::local_space);
          // Item i is (this work-group's block i / slices, slice i % slices) in stage i % 3. The loader's cursor steps
          // the panel pointers by one slice (no divisions per slice).
          const uint8_t *next_a = nullptr, *next_b = nullptr;
          uint32_t next_slice = 0, next_block = cta, next_stage = 0;
          const auto panels = [&] {
            next_a = a + size_t(next_block % blocks_m) * slices * kABytes;
            next_b = b + size_t(next_block / blocks_m) * slices * kBBytes;
          };
          const auto issue = [&] {
            const uint32_t dst = base + next_stage * kStage, bar = full(next_stage);
            bar_expect(bar, kStage);
            bulk_copy(dst, next_a, kABytes, bar);
            bulk_copy(dst + kABytes, next_b, kBBytes, bar);
            next_a += kABytes, next_b += kBBytes;
            next_stage = next_stage + 1 == kRing ? 0 : next_stage + 1;
            if (++next_slice == slices) next_slice = 0, next_block += ctas, panels();
          };
          if (warp >= 8) {
            asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n"); // the loader needs < 24
            if (tid == 256) {
              panels();
              for (uint32_t i = 0; i < items; i++) {
                if (i >= kRing) bar_wait(empty(next_stage), (i / kRing - 1) & 1);
                issue();
              }
            }
            return;
          }
          // 240 rather than 232: the spare registers let ptxas load each B fragment two or three MMA groups ahead in
          // both k steps (at 232 the first step's B loads fed their MMAs at once). +1.2 % per clock with the running
          // stage below; either alone gave +0.4 % / 0.
          asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n");

          const uint32_t warp_row = (warp >> 1) * 64, warp_col = (warp & 1) * kPanelSpan;
          const uint32_t mat = lane >> 3, mat_row = lane & 7, g = lane >> 2, t = lane & 3;
          // The swizzle term (row / 2) % 4 is the same for every m16 / n16 group of a lane (row offsets of 16, warp
          // offsets of 64 and 96), so one address per k step serves all groups, 1 KiB apart.
          uint32_t a_at[2], b_at[2];
#pragma unroll
          for (uint32_t step = 0; step < 2; step++) {
            a_at[step] = panel_swizzle(warp_row + mat_row + 8 * (mat & 1), 2 * step + (mat >> 1));
            b_at[step] = kABytes + panel_swizzle(warp_col + mat_row + 8 * (mat >> 1), 2 * step + (mat & 1));
          }
          uint32_t* const table = reinterpret_cast<uint32_t*>(lds + kRing * kStage) + warp * kTableWords;
          // A k step per slice half: wait for the stage, 4 A + 6 B ldmatrix.x4 per step, 48 MMAs, then release it.
          const auto slice = [&](float (&d)[4][12][4], const uint32_t stage, const uint32_t phase)
                                 __attribute__((always_inline)) {
            const uint32_t at = base + stage * kStage;
            bar_wait(full(stage), phase);
#pragma unroll
            for (uint32_t step = 0; step < 2; step++) {
              uint32_t fa[4][4], fb[2][4];
#pragma unroll
              for (uint32_t i = 0; i < 4; i++) ldmatrix4(fa[i], at + a_at[step] + 1024 * i);
              ldmatrix4(fb[0], at + b_at[step]);
#pragma unroll
              for (uint32_t j = 0; j < 6; j++) {
                if (j + 1 < 6) ldmatrix4(fb[(j + 1) & 1], at + b_at[step] + 1024 * (j + 1));
#pragma unroll
                for (uint32_t i = 0; i < 4; i++) {
                  mma_e4m3(d[i][2 * j], fa[i], fb[j & 1][0], fb[j & 1][1]);
                  mma_e4m3(d[i][2 * j + 1], fa[i], fb[j & 1][2], fb[j & 1][3]);
                }
              }
            }
            if (lane == 0) bar_arrive(empty(stage)); // the release orders this warp's ldmatrix reads first
          };
          // A block of a whole number of ring turns (96 slices at k 6144) always starts at stage 0: one turn per
          // iteration with constant stage offsets and one phase flip. Other depths step a running stage and phase.
          const bool turns = slices % kRing == 0;
          uint32_t ring = 0, parity = 0;
          for (uint32_t blk = 0; blk < mine; blk++) {
            const uint32_t block = cta + ctas * blk;
            float d[4][12][4] = {};
            // slices >= 16 (k % 1024 == 0): do-while loops let the compiler clear the accumulators only once.
            if (turns) {
              uint32_t turn = 0;
              do {
                slice(d, 0, parity), slice(d, 1, parity), slice(d, 2, parity);
                parity ^= 1;
              } while (++turn < slices / kRing);
            } else {
              uint32_t done = 0;
              do {
                slice(d, ring, parity);
                if (ring == kRing - 1) ring = 0, parity ^= 1;
                else ring++;
              } while (++done < slices);
            }
            // Ticket c of m16 tile i covers logical columns 16c .. 16c + 15 of this warp's 96. Lane t holds ticket t
            // whole (j 0..7) and half of ticket 4 + t / 2 (j 8..11): even t the first half, odd t the second,
            // continuing the partner's word. Every lane runs the same 16 folds (no per-parity variants).
            const uint32_t block_row = (block % blocks_m) * kPanelRowsA;
            const uint32_t block_col = (block / blocks_m) * kPanelRowsB;
#pragma unroll
            for (uint32_t i = 0; i < 4; i++)
#pragma unroll
              for (uint32_t half = 0; half < 2; half++) {
                const auto fold = [&](uint32_t w, const uint32_t j0, const uint32_t j1) {
#pragma unroll
                  for (uint32_t j = j0; j < j1; j++)
                    w = fold_word(fold_word(w, d[i][j][2 * half]), d[i][j][2 * half + 1]);
                  return w;
                };
                const uint32_t whole = fold(0, 0, 8), part = fold(0, 8, 12);
                const uint32_t handed = sycl::permute_group_by_xor(it.get_sub_group(), part, 1u);
                const uint32_t rest = fold(handed, 8, 12), row = g + 8 * half;
                table[(i * 6 + t) * kTableStride + row] = whole;
                if (t & 1) table[(i * 6 + 4 + (t >> 1)) * kTableStride + row] = rest;
              }
            sycl::group_barrier(it.get_sub_group());
            if (lane < 24) {
              uint32_t key[8], message[16], state[16];
#pragma unroll
              for (int w = 0; w < 8; w++) key[w] = words[w];
#pragma unroll
              for (int w = 0; w < 16; w++) message[w] = table[lane * kTableStride + w];
              b3_compress_words(key, message, 0, 64,
                                pearlhash_b3::B3_KEYED | pearlhash_b3::B3_CHUNK_START | pearlhash_b3::B3_CHUNK_END |
                                    pearlhash_b3::B3_ROOT,
                                state);
              // U256 little-endian compare: the top limb decides all but a 2^-32 fraction of tickets.
              int order = state[7] < words[15] ? -1 : state[7] > words[15] ? 1 : 0;
              if (order == 0)
                for (int w = 6; w >= 0; w--) {
                  const uint32_t limit = words[8 + w];
                  if (order == 0) order = state[w] < limit ? -1 : state[w] > limit ? 1 : 0;
                }
              if (order <= 0) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>
                    count(result->count);
                const uint32_t slot = count.fetch_add(1u);
                if (slot < kMaxWinners) {
                  result->tiles[slot][0] = (block_row + warp_row) / 16 + lane / 6;
                  result->tiles[slot][1] = (block_col + warp_col) / 16 + lane % 6;
                  for (int w = 0; w < 8; w++)
                    for (int byte = 0; byte < 4; byte++)
                      result->jackpots[slot][4 * w + byte] = uint8_t(state[w] >> (8 * byte));
                }
              }
            }
            sycl::group_barrier(it.get_sub_group()); // the table is read before the next block's fold
          }
#endif
#if defined(_WIN32) && defined(__clang_major__) && __clang_major__ < 23
        }});
#else
        });
#pragma clang diagnostic pop
#endif
  });
}

} // namespace pearlhash_v4
