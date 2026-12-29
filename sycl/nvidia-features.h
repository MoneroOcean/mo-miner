// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#pragma once

#include <cstdint>
#include <limits>
#include <string_view>

namespace mom::nvidia {

// Zero means unknown: never infer an optional instruction from a failed device query.
constexpr int compute_capability(const int major, const int minor) {
  return major > 0 && minor >= 0 && minor <= 9 && major <= (std::numeric_limits<int>::max() - minor) / 10
             ? major * 10 + minor
             : 0;
}

constexpr bool is_gtx_1660_ti_or_super(const std::string_view name) {
  return name == "NVIDIA GeForce GTX 1660 SUPER" || name == "GeForce GTX 1660 SUPER" ||
         name == "NVIDIA GeForce GTX 1660 Ti" || name == "GeForce GTX 1660 Ti";
}

constexpr bool has_dp4a(const int sm) { return sm >= 61; }

// Direct PTX MMA floors, not WMMA APIs or the newer int8/async instruction family.
constexpr bool has_f16_mma_8x8x4(const int sm) { return sm >= 70; }

constexpr bool has_int8_mma(const int sm) { return sm >= 75; }

// Pearl/Octopus need both m16n8k32 int8 MMA and cp.async, not merely any Tensor Core.
constexpr bool has_int8_async_matrix(const int sm) { return sm >= 80; }

// Octopus's polynomial GEMM runs on DP4A on the architectures where that beat the cooperative route in a same-board
// A/B, and exactly on Tensor Cores from SM 7.0 (FP16 on Volta, int8 on Turing) in the AdaptiveCpp CUDA worker.
// compiler-policy.js routes the same architectures to sycl-native.
constexpr bool octopus_dp4a_gemm(const int sm) { return sm == 61; }
constexpr bool octopus_acpp_native_gemm(const int sm) { return has_f16_mma_8x8x4(sm) || octopus_dp4a_gemm(sm); }

// Octopus's coalesced finish walk (DPC++ worker): +19% on SM 8.6 (two RTX 3060 hosts), likely by removing the default
// walk's 64-byte local frame; -18.6% on SM 12.0 (no frame) and -7.9% on SM 7.0 (AdaptiveCpp worker). SM 8.0 and 8.9
// (DPC++) were not measured.
constexpr bool octopus_coalesced_walk(const int sm) { return sm == 86; }

// Octopus's wide walk (AdaptiveCpp CUDA worker, FinishWalk::Pair): 16-lane teams that load whole pages, four hashes
// per team in flight, evict-first (`.cs`) page loads. Tesla V100 at its stock 300 W: 49.97 -> 67.26 MH/s (+34.6%)
// against the earlier pair walk (four-lane teams, two hashes each), which gained 8.0% on the default walk. The earlier
// pair walk lost 10.3% on SM 6.1 on top of the coalesced walk; the wide walk was measured on SM 7.0 only.
constexpr bool octopus_pair_walk(const int sm) { return sm == 70; }

// FishHash's cooperative search in 64-thread groups, with the batch scaled by them (Linux CUDA workers):
// Tesla V100 (SM 7.0, AdaptiveCpp CUDA) 60.86 -> 61.62 MH/s (+1.24%) against 256 threads (256 against the default
// reads +0.00%); RTX 3060 12 GB (SM 8.6, DPC++ CUDA, 165 W enforced / 170 W default, same 3,262,208 batch and
// 1905-1912 MHz) 26.96 -> 27.62 MH/s (+2.42%, drift -0.02%) against 512 threads.
constexpr bool fishhash_workgroup_64(const int sm) { return sm == 70 || sm == 86; }

// Verthash's register-seek search (Linux AdaptiveCpp CUDA worker): seek words in registers, walk without work-group
// memory. GTX 1080 Ti (SM 6.1) 400.2 -> 483.7 KH/s (+20.88%), RTX 2060 SUPER (SM 7.5) 499.6 -> 580.5 (+16.21%), Tesla
// V100 SXM2 (SM 7.0, 300 W) 1.02 -> 1.33 MH/s (+30.4%) and V100S PCIe (250 W) 940.6 KH/s -> 1.27 MH/s (+35.0%). SM 8.0
// and newer run the DPC++ worker.
constexpr bool verthash_register_seek(const int sm) { return sm == 61 || sm == 75 || sm == 70; }

// The NVIDIA architectures whose Verthash line layout was measured faster; the numbers sit at line_layout_measured
// in sycl/verthash/verthash.cpp.
constexpr bool verthash_line_layout(const int sm) { return sm == 61 || sm == 70 || sm == 86 || sm == 120; }

// XelisHashV3 scratchpads per SM, where measured; 0 keeps the automatic batch (sycl/intensity.inc). A job change loses
// the batch in flight, so the choice maximises bench x (1 - stale), with stale ~ batch seconds / 30 at XEL's 15-s
// blocks, a floor on the job rate (pool pushes between blocks only raise it). Bench KH/s and seconds per batch:
// - SM 12.0, RTX 5060 Ti (36 SMs): 12032 6.51, 3008 6.56, 2304 (64/SM) 6.62, 1792 6.58, 1504 6.50; 2304 is 0.35 s, and
//   its random read-modify-write traffic runs at the DRAM's best rate for this mix (474 M iterations/s against 467).
// - SM 7.0, Tesla V100 (80 SMs): 14336 8.68 (1.65 s, 5.5%), 7680 8.87 (0.87 s), 5120 (64/SM) 8.86 (0.58 s, 1.9%).
// - SM 7.5, RTX 2060 SUPER (34 SMs): 5888 3.47, 4352 (128/SM) 4.08 (1.07 s, 3.6%) against 2176 3.96 (0.55 s, 1.8%).
// Automatic: SM 8.6 (RTX 3060, DPC++) 8960 5.67 against 5.45 at 64/SM, within 0.4% after stale work; SM 6.1 (GTX 1080
// Ti) 8448, where 1792 read 3.57 -> 3.59 on one card and 3.86 -> 2.61 on another.
constexpr unsigned xelishashv3_nonces_per_sm(const int sm) {
  return sm == 75 ? 128u : sm == 70 || sm == 120 ? 64u : 0u;
}

// XelisHashV3's parallel scratch fill (eight lanes per nonce, stage 1) and final tree (64 lanes, stage 4). Linux, stock
// power, same session, ABBA then BAAB, KH/s: RTX 2060 SUPER (SM 7.5, AdaptiveCpp CUDA worker) 4.22 -> 4.28 (+1.42% in
// both halves; the fill alone +0.71%), RTX 3060 (SM 8.6, DPC++) 5.36 -> 5.47 (+2.05%; the fill alone +1.68%, the
// tree alone +0.37%). SM 7.0 and 12.0 took both earlier; SM 6.1 was not measured.
constexpr bool xelishashv3_parallel_scratch(const int sm) { return (sm >= 70 && sm <= 75) || sm == 86 || sm == 120; }

// XelisHashV3's stage-3 walk on the AdaptiveCpp CUDA worker with operation_merged (the DPC++ NVPTX form: one shared
// reciprocal division in place of the FP64 table paths) and the next A-row word loaded before t is consumed. Tesla
// V100 SXM2 at its stock 300 W, same session, ABBA then BAAB: 8.86 -> 8.99 KH/s (+1.47% in both halves; the merged
// operation alone +0.79%). RTX 2060 SUPER (SM 7.5): +0.47% and +0.71%, below the 1% floor. GTX 1080 Ti (SM 6.1, 250 W,
// two sessions on one card, the merged walk confirmed in the JIT's PTX): 3.50 KH/s in every leg of both arms.
constexpr bool xelishashv3_merged_walk(const int sm) { return sm == 70; }

// NexaPoW's nonce curve kernel with the split addition (add_affine<true> in sycl/nexapow/sycl-pipeline.inc, Linux
// AdaptiveCpp CUDA worker). Measured at stock power, ABBA then BAAB, MH/s: GTX 1080 Ti (SM 6.1, 250 W, large table)
// 15.69 -> 16.55 (+5.4%) and 15.81 -> 16.97 (+7.3%), and +5.6%/+6.1% on a second card held at 1088 MHz; RTX 2060
// SUPER (SM 7.5, 175 W, small table) 44.40 -> 44.69 (+0.6%, +0.7%). Splitting the public-key kernel's additions as
// well read below the nonce kernel alone on SM 7.5. The nonce kernel drops from 111 to 96 registers at SM 6.1, 7.0 and
// 7.5 (ptxas, no spills). SM 7.0 was not measured; SM 8.0 and newer run the DPC++ worker.
constexpr bool nexapow_split_nonce_addition(const int sm) { return sm == 61 || sm == 70 || sm == 75; }

// NexaPoW's public-key curve kernel in its deferred-y form (add_affine_deferred() in sycl/nexapow/sycl-pipeline.inc;
// mom::amd::prefers_nexapow_deferred_y on HIP). Measured at stock power, ADDA then DAAD, MH/s: GTX 1080 Ti (SM 6.1,
// 250 W, AdaptiveCpp CUDA worker) 16.31 -> 16.72 (+2.5%) and 16.29 -> 16.70 (+2.5%) at the same 1847-1860 MHz and
// lower power; RTX 3060 (SM 8.6, DPC++, 170 W) 49.93 -> 50.67 (+1.49%) and 49.84 -> 50.68 (+1.69%), control drift
// 0.42% and 0.04%, both arms near 164 W (an earlier card read +1.5%/+1.7% with a 1.2% control drift); RTX 4060 Ti 8 GB
// (SM 8.9, DPC++, 160 W, 2^21 nonces) 71.17 -> 72.44 (+1.78%) and 71.06 -> 72.43 (+1.93%), control drift 0.27% and
// 0.02%, both arms near 159 W. Below the 1% bar elsewhere: RTX 2060 SUPER (SM 7.5, 175 W) +0.9%/+0.9%; RTX 5060 Ti
// (SM 12.0, DPC++) -0.5%/-0.7%. SM 7.0 was not measured.
constexpr bool prefers_nexapow_deferred_y(const int sm) { return sm == 61 || sm == 70 || sm == 86 || sm == 89; }

// NexaPoW's signed-digit GLV table (kGlvTable in sycl/nexapow/sycl-pipeline.inc, 8.28 GiB: ten gathers and additions
// per multiplication instead of the large table's eleven, on cards with at least 11 GiB of memory). Measured at 165 W
// enforced (170 W default), ABBA then BAAB, MH/s: RTX 3060 12 GB (SM 8.6, DPC++) 49.46 -> 50.35 (+1.78%, drift
// -0.72%) and 49.36 -> 50.37 (+2.05%, drift +0.13%). Tesla V100-SXM2-16GB (SM 7.0, AdaptiveCpp): 88.46 -> 91.13
// (+3.0%). GTX 1080 Ti 11 GB (SM 6.1, AdaptiveCpp): 15.88 -> 12.40 (-21.9%, excluded). RTX 5060 Ti 16 GB (SM 12.0,
// DPC++, 150 W, against the large table, two ABCCBA sessions): 86.24 -> 85.07 (-1.36%) and 86.45 -> 85.04 (-1.62%);
// with deferred y 82.84 (-4.17%).
constexpr bool prefers_nexapow_glv(const int sm) { return sm == 70 || sm == 86; }

// NexaPoW's deferred-y nonce curve kernel with a peeled last addition (add_affine_deferred_x() in
// sycl/nexapow/sycl-pipeline.inc, DPC++ CUDA worker, non-GLV layouts): four multiplications and two squarings for the
// x-only last row, leaving the loop body always computing y. Measured at the stock 160 W (64-65 C), ABBA then BAAB,
// MH/s: RTX 4060 Ti 8 GB (SM 8.9, DPC++, mixed table) 72.43 -> 74.11 (+2.33%, drift -0.23%) and 72.38 -> 74.08
// (+2.36%, drift +0.04%). RTX 5060 Ti 16 GB (SM 12.0, 150 W, large table, ABCCBA): 86.27 -> 85.89 (-0.44%), and with
// the deferred-y public key 85.42 (-0.99%).
constexpr bool prefers_nexapow_peeled_nonce(const int sm) { return sm == 89; }

// WalaHash's DP4A product from a shared-memory copy of the 4 KiB job matrix, four words per warp-uniform load
// (AdaptiveCpp CUDA worker). SM 6.1 serves plain global loads from L2 only: the 1024 matrix loads per nonce bound the
// kernel there. Production A/B on a GTX 1080 Ti at its stock 250 W: 351.5 -> 707.3 MH/s (+101%), now power-bound.
// SM 7.0 stays INT32-bound but spends less energy per hash at its power cap, so it clocks higher: Tesla V100 at its
// stock 300 W 1.04 -> 1.08 GH/s (+3.2%, 1445 -> 1515 MHz). SM 7.5 gained within noise (RTX 2060 SUPER at a 125 W
// limit: +0.3% and +0.6%, 1530 -> 1590 MHz), so it keeps the global-load product. The shared-matrix route also keeps
// the mixed hash in registers over fully unrolled rows (walahash search.inc); on the global-load product that form lost
// about 10% (RTX 2060 SUPER, 558 -> 501 MH/s), so it stays a property of this route.
constexpr bool walahash_shared_matrix(const int sm) { return sm == 61 || sm == 70; }

// KawPoW's overlapped search (state.inc kawpow_form, AdaptiveCpp CUDA worker) loads each round's DAG entry evict-first
// on SM 7.0 and on SM 8.0 and newer. Tesla V100 at 300 W, both arms power-bound at about 297 W: KawPoW 45.32 -> 48.73
// MH/s (+7.5%), FiroPoW +10.2%, EvrProgPoW +10.2%, KawPoW +1.3% at a 150 W limit. On RTX 2060 SUPER
// (SM 7.5, 175 W) it gained only +0.53% in the clean BAAB half (17.89 -> 17.99 MH/s, drift -0.31%) while raising
// power +11.8 W (135.2 -> 147.0 W, -7.5% MH/s/W), so SM 7.5 keeps ordinary loads. SM 6.1 was not measured.
constexpr bool kawpow_stream_dag(const int sm) { return sm == 70 || sm >= 80; }

// The architectures that take KawPoW's overlapped search (state.inc kawpow_form), and those of them that keep
// its seed and digest words cold in thread-local memory. On SM 7.x the cold words bring the unrolled form to 72
// registers. On SM 6.1 that frame cost more than the residency it buys: GTX 1080 Ti at its stock 250 W, KawPoW
// 21.67 -> 20.29 MH/s (-6.4%) with them; without them (94-95 registers, 20 warps/SM against the stock form's 16) it
// gains, same card and session in both halves: KawPoW 21.67 -> 22.16 MH/s (+2.4%, +2.2%), EvrProgPoW 21.58 -> 22.16
// (+2.7%, +2.6%), FiroPoW 21.43 -> 22.08 (+3.0%, +3.1%).
constexpr bool kawpow_overlap_form(const int sm) { return sm == 61 || sm >= 70; }
constexpr bool kawpow_overlap_cold_words(const int sm) { return sm >= 70; }

// The overlapped search guards each round's DAG load ahead of its cache reads below SM 8.0, where too few warps are
// resident to hide the load's latency. With streaming loads and 256-wide groups on RTX 5060 Ti, leaving placement
// to ptxas improved KawPoW from 25.869 to 25.930 MH/s. Guards were neutral on RTX 3060 and RTX 4060 Ti.
constexpr bool kawpow_guarded_dag(const int sm) { return sm < 80; }

// MeowPoW's 16/6/9 program uses 256-wide work-groups even on GPUs that otherwise default to 128.
// Tesla V100 at its stock 300 W, both arms at about 297 W, two halves of ABBA then BAAB: 52.22 -> 52.74 MH/s (+1.00%,
// +1.01%, drift 0.01%). KawPoW at 256 on the same card and session: -0.08%. ProgPoW intensity is sized for 256 at every
// work-group, so the batch and its stale work are unchanged. SM 6.1 and 7.5 were not measured.
// Linux RTX 3060 (SM 8.6, 170 W) at 256 and the default batch ran 20.602 MH/s on stock and 19.797 on form 13.
constexpr bool meowpow_workgroup_256(const int sm) { return sm == 70 || sm == 86; }

// Etchash's team search (Linux AdaptiveCpp CUDA worker): lanes per team and hashes per walk, or {0, 0} for the stock
// search. SM 6.1: eight lanes, two hashes, +22.6% (GTX 1080 Ti, 250 W), which then reads its DAG at the card's memory
// probe rate; four lanes, one hash lost 11% there. SM 7.0: four lanes, one hash, +5.57% at 300 W and +6.26% at a
// 150 W limit (Tesla V100, two hosts), where eight lanes, two hashes gave +4.69% and +5.29%. SM 7.5 already reaches
// its memory limit with the stock search, and SM 8.0 and newer run the DPC++ worker.
struct EtchashTeams {
  int lanes, hashes;
};
constexpr EtchashTeams etchash_team_search(const int sm) {
  if (sm == 61) return {8, 2};
  if (sm == 70) return {4, 1};
  return {0, 0};
}

// Pearl's shared panels also feed packed integer dots on the qualified Linux Pascal path.
constexpr bool pearlhash_shared_panels(const int sm) {
#if defined(__linux__)
  if (sm == 61) return true;
#endif
  return has_f16_mma_8x8x4(sm);
}

struct HoohashTuning {
  unsigned runs;           // runs of sixteen linear steps per nonlinear evaluation
  unsigned run_form;       // PhasedRunForm in sycl/hoohash/phased.inc
  const char* jit_options; // DPC++ program options for the search kernel, null for none
};

// HooHash's phased filter by measured architecture; an unknown or unmeasured one takes the last line. A second run
// pays where a nonlinear evaluation costs more than about twenty linear steps. The register cap is there because the
// kernel only computes, so its rate follows the 128-thread groups an SM keeps resident, and the driver sizes the
// kernel's registers by its cold code as well: 62 on SM 12.0 (8 groups), and 72 (7 groups, -5%) for the same loops in
// a build with other cold code.
constexpr HoohashTuning hoohash_tuning(const int sm) {
  // RTX 5060 Ti: two runs +6.6% (four: -18%). 40 registers admit 12 groups, the SM's thread limit, and the loops still
  // take no spill: 26.93 -> 28.26 MH/s (48: 27.76; 36: 27.46). A kernel that outgrows 40 falls to the rate of 48. With
  // the Q22 sums two preloaded runs (form 2) beat two looped ones, 31.99 -> 35.51 MH/s (+11.0%; one 27.14, three
  // 31.86).
  if (sm == 120) return {2, 2, "--maxrregcount=40"};
  // One run is faster on the Tesla V100 (11%), the GTX 1080 Ti (6%), the RTX 4060 Ti (2-5%) and the RTX 3060 (2%), as
  // on the Arc B580 (5%). An option would not reach SM 8.x: such a card loads the kernel the build precompiled for
  // SM 8.0 (78 registers, 6 groups), which the driver's JIT never sees.
  return {1, 0, nullptr};
}

// BeamHash III on older cards (beam_nvidia_shape, sycl/beamhash3/compact-solver.inc): the fine-bucket rounds, and on
// the AdaptiveCpp worker the seed with the vector flush and unrolled leaf words that DPC++ always compiles for NVPTX.
// The fine rounds read each bucket once where the split rounds' row reloads miss an L2 of 2.25-6 MiB. SM 8.9 and 12.0
// keep their whole-bucket rounds: their 32 MiB L2 holds those reloads (RTX 5060 Ti, 61 ms per solve against 52). SM 7.0
// loses too (Tesla V100, AdaptiveCpp: 23.02 -> 20.64 Sol/s with the vector seed). The fine layout needs the vector seed
// (RTX 2060 SUPER, ms per profiled solve: stock seed 19 + rounds 118; fine, stock seed 25 + 111; fine, vector seed
// 14 + 94). SM 7.0 on the AdaptiveCpp worker and SM 8.6 on the DPC++ worker take the directory rounds instead (DIR_*
// in sycl/beamhash3/layout.inc), from the fine seed; SM 6.1 and 7.5 measured no gain from them (GTX 1080 Ti +0.9 %,
// RTX 2060 SUPER -7 %). One line per architecture and worker measured to gain. On the DPC++ worker the seed already
// flushes as vectors on NVPTX.
// With thin_level0 the seed of the fine or directory rounds stores only leaf indices and round 1 hashes each leaf again
// (submit_thin_seed in sycl/beamhash3/compact-solver.inc): GTX 1080 Ti 17.57 -> 20.04, GTX 1070 13.60 -> 14.61,
// Tesla V100 36.99 -> 41.64 Sol/s. Keeping level 1 thin as well (round 2 rebuilding both leaves of each row) lost on SM
// 6.1: GTX 1070 14.61 -> 13.26 Sol/s, round 2 taking 37 -> 67 ms.
struct Beamhash3Shape {
  bool fine_rounds = false, vector_seed = false, dir_rounds = false, thin_level0 = false;
};
constexpr Beamhash3Shape beamhash3_shape(const int sm, const bool adaptivecpp) {
  if (adaptivecpp && sm == 61) return {true, true, false, true}; // GTX 1080 Ti, 250 W: 12.83 -> 16.56 Sol/s
  if (adaptivecpp && sm == 75) return {true, true}; // RTX 2060 SUPER, 125 W: 16.52 -> 19.61 Sol/s
  // Tesla V100, 300 W: 26.90 -> 31.23 -> 34.38 -> 36.98 -> 41.64 Sol/s
  if (adaptivecpp && sm == 70) return {false, false, true, true};
  if (!adaptivecpp && sm == 86) return {false, false, true}; // RTX 3060, 170 W: 16.23 -> 19.32 -> 21.95 Sol/s
  return {};
}
// The fine rounds permute each row's shared quarters by slot on SM 7.5 (sycl/beamhash3/compact-solver.inc): beside the
// whole-bucket final, RTX 2060 SUPER +0.4/+2.0 % and RTX 2080 +2.9/+2.4 %; GTX 1080 Ti -1.3 %. The kernel asks the
// device JIT, so other targets compile the plain layout.
constexpr bool beamhash3_permuted_quarters(const int sm) { return sm == 75; }

// cn/gpu scratchpad expansion: lanes per CUDA work-group, one 512-byte stripe each. A full warp halves the issue of
// sixteen lanes (RTX 5060 Ti, 150 W: 3.63 -> 3.73 KH/s). SM 7.0 keeps sixteen (Tesla V100, 300 W, AdaptiveCpp worker:
// 3.80 KH/s, 3.64 with 32 and the same SASS), likely for its 6 MB L2: each stripe keeps one or two partly written lines
// there across its three Keccak permutations, 4.6-9 MB with sixteen lanes at 72 registers, twice that with 32.
constexpr unsigned cn_gpu_expand_lanes(const int sm) { return sm == 70 ? 16 : 32; }

// cn/gpu AES: one bank-replicated 32 KiB T-table per 64-row work-group instead of four 256-entry tables, so the 16
// table reads of a round never conflict (cn-gpu recurrence.inc AesBankedTable). RTX 5060 Ti (SM 12.0), 150 W: 3.86 ->
// 4.08 KH/s (the AES kernel was 19 % of the GPU time). Tesla V100 SXM2 (SM 7.0), 300 W: 3.955 -> 3.84 and 3.94 -> 3.835
// KH/s (-2.9 %, -2.7 %), so only measured gains enable it. RTX 3060 (SM 8.6, DPC++, 170 W, both arms at the default
// 3584 hashes): 2.195 -> 1.99 and 2.19 -> 1.995 KH/s (-9.3 %, -8.9 %). RTX 4060 Ti 8 GB (SM 8.9, DPC++, 160 W, both
// arms at 2880 hashes): 3.60 -> 3.665 and 3.595 -> 3.665 KH/s (+1.81 %, +1.95 %).
constexpr bool cn_gpu_banked_aes(const int sm) { return sm == 89 || sm == 120; }

// cn/gpu AES on the AdaptiveCpp CUDA worker: bank-replicated 32 KiB T-table with the expanded 10-round key schedule
// cached in registers and 40 rows (10 warps) per group, matching the default 40 hashes/SM. Tesla V100 SXM2 (SM 7.0,
// 300 W): 4.090 -> 4.4175 (+8.01 %, drift 0.00 %) and 4.0875 -> 4.4075 KH/s (+7.83 %, drift -0.12 %). RTX 2060 SUPER
// (SM 7.5): 1.4575 -> 1.7175 KH/s (+17.84 %, drift -0.34 %, 175 W, 87 C; h1 +14.38 %, drift -6.94 %) and
// 1.5825 -> 1.835 (+15.96 %, drift -2.80 %) / 1.5675 -> 1.8475 KH/s (+17.86 %, drift -0.95 %, 140 W, 67 C).
constexpr bool cn_gpu_cached_aes_keys(const int sm) { return sm == 70 || sm == 75; }

} // namespace mom::nvidia

#if (defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)) && !defined(MOM_TEST_NVIDIA_MATRIX_MOCK)
#include <sycl/sycl.hpp>
#if !defined(__SYCL_DEVICE_ONLY__) && (!defined(MOM_SYCL_ADAPTIVECPP) || defined(MOM_SYCL_ADAPTIVECPP_CUDA))
#include "cuda-api.h"
#endif

namespace mom::nvidia {

#if !defined(__SYCL_DEVICE_ONLY__) && (!defined(MOM_SYCL_ADAPTIVECPP) || defined(MOM_SYCL_ADAPTIVECPP_CUDA))
// The selected SYCL device's native handle once the driver is initialized; false leaves the caller's property unknown.
// Query the selected SYCL device, not ordinal zero or a launcher-supplied capability hint.
inline bool native_device(const sycl::device& device, CUdevice& native) {
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  constexpr auto backend = sycl::backend::cuda;
#else
  constexpr auto backend = sycl::backend::ext_oneapi_cuda;
#endif
  if (device.get_backend() != backend) return false;
  CudaDriverApi& driver = CudaDriverApi::instance();
  if (!driver.init || !driver.device_attribute || driver.init(0) != CUDA_SUCCESS) return false;
  native = sycl::get_native<backend>(device);
  return true;
}
#endif

// Query the selected native device; unavailable interop returns unknown rather than enabling code.
inline int compute_capability(const sycl::device& device) noexcept {
#if !defined(__SYCL_DEVICE_ONLY__) && (!defined(MOM_SYCL_ADAPTIVECPP) || defined(MOM_SYCL_ADAPTIVECPP_CUDA))
  try {
    CUdevice native;
    if (!native_device(device, native)) return 0;
    CudaDriverApi& driver = CudaDriverApi::instance();
    int major = 0, minor = 0;
    if (driver.device_attribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, native) != CUDA_SUCCESS ||
        driver.device_attribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, native) != CUDA_SUCCESS)
      return 0;
    return compute_capability(major, minor);
  } catch (...) { return 0; }
#else
  (void)device;
  return 0;
#endif
}

// Free memory of the selected device in bytes, 0 if unknown. The device's primary context, which both runtimes use, is
// pushed and popped, so the thread's current context is left as the runtime set it. The runtimes' own queries are no
// substitute: AdaptiveCpp's reads the calling thread's current device, and records a failure as an error that its
// default handler turns into process termination at the next wait.
inline uint64_t free_memory(const sycl::device& device) noexcept {
#if !defined(__SYCL_DEVICE_ONLY__) && (!defined(MOM_SYCL_ADAPTIVECPP) || defined(MOM_SYCL_ADAPTIVECPP_CUDA))
  try {
    CudaDriverApi& driver = CudaDriverApi::instance();
    CUdevice native;
    CUcontext context = nullptr;
    if (!driver.memory_info_available() || !native_device(device, native) ||
        driver.retain_primary(&context, native) != CUDA_SUCCESS)
      return 0;
    size_t free = 0, total = 0;
    bool known = false;
    if (driver.push_current(context) == CUDA_SUCCESS) {
      known = driver.memory_info(&free, &total) == CUDA_SUCCESS && free <= total;
      CUcontext popped = nullptr;
      (void)driver.pop_current(&popped);
    }
    (void)driver.release_primary(native);
    return known ? free : 0;
  } catch (...) { return 0; }
#else
  (void)device;
  return 0;
#endif
}

} // namespace mom::nvidia
#endif
