// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#pragma once

#include <string_view>

namespace mom::amd {

constexpr std::string_view base_architecture(std::string_view architecture) {
  return architecture.substr(0, architecture.find(':'));
}

// These int8 WMMA kernels require RDNA4's wave32 operand layout, not just any matrix hardware.
// HIP may append feature flags; never infer support for an unknown or future gfx target.
constexpr bool has_gfx12_int8_wmma(std::string_view architecture) {
  architecture = base_architecture(architecture);
  return architecture == "gfx1200" || architecture == "gfx1201";
}

// PearlHash's 208-row native shapes (pearlhash_amd_native_profile_for) pay on RDNA4 and on Navi 32: the RX 7800 XT
// gained 4.1 % and 16 % with 524,160 rows on two nodes. Navi 31 (RX 7900 XT) lost 4.3 % with 262,080 rows and 9 % with
// 524,160, and other gfx11 targets are unmeasured, so they keep the ordinary shape.
constexpr bool prefers_pearlhash_native_shape(std::string_view architecture) {
  return has_gfx12_int8_wmma(architecture) || base_architecture(architecture) == "gfx1101";
}

// The RX 7900 XT has 84 CUs. HIP can report either CUs or pairs of CUs (WGPs).
constexpr bool pearlhash_packed_k16(std::string_view architecture, int units, int k, int rank) {
  return base_architecture(architecture) == "gfx1100" && (units == 42 || units == 84) && k == 2048 && rank == 128;
}

// How many A tiles PearlHash's unit-per-group gfx11 kernel loads ahead of its WMMAs (PEARLHASH_GFX11_PREFETCH); 0
// waits out each load. Measured on rented cards, prefetch 0 against 1 / 2 / 3: Navi 32 (RX 7800 XT, 524,160 rows)
// +10.6 / +16.8 / +17.4 %; Navi 31 (RX 7900 XT) +8.6 % at 1. The packed K16 layout uses 3 separately.
constexpr int pearlhash_gfx11_prefetch(std::string_view architecture) {
  architecture = base_architecture(architecture);
  return architecture == "gfx1101" ? 3 : architecture == "gfx1100" ? 1 : 0;
}

// RDNA3 and RDNA3.5 int8 WMMA (v_wmma_i32_16x16x16_iu8 with the gfx11 operand layout).
constexpr bool has_gfx11_int8_wmma(std::string_view architecture) {
  architecture = base_architecture(architecture);
  for (const std::string_view name :
       {"gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153"})
    if (architecture == name) return true;
  return false;
}

// Autolykos2's fused search (index hash and row gather in one kernel) pays on RDNA3 and RDNA4, where the separate index
// kernel left the table idle for 4 % (RX 9060 XT) and 8 % (RX 7900 XT) of the batch. RDNA2 and GCN are unmeasured and
// keep the split search.
constexpr bool prefers_autolykos2_fused_search(std::string_view architecture) {
  return has_gfx11_int8_wmma(architecture) || has_gfx12_int8_wmma(architecture);
}

// v_dot8_u32_u4, eight unsigned 4-bit products per instruction (LLVM's dot7-insts), for an architecture as
// AdaptiveCpp's JIT reflects it: the gfx number read as hexadecimal (gfx1030 -> 0x1030, gfx90a -> 0x90a). Listed from
// ROCm 7.1.1 clang, which compiles __builtin_amdgcn_udot8 for exactly these targets among gfx900-gfx1201: Vega 20,
// CDNA 1-4, Navi 12/14 (RDNA1), RDNA2, RDNA3, RDNA3.5 and RDNA4. Earlier GCN, Vega 10/12, Navi 10 and Navi 13 lack it.
constexpr bool has_dot8_u4(const unsigned architecture) {
  for (const unsigned target : {0x906u, 0x908u, 0x90au, 0x940u, 0x941u, 0x942u, 0x950u, 0x1011u, 0x1012u, 0x1100u,
                                0x1101u, 0x1102u, 0x1103u, 0x1150u, 0x1151u, 0x1152u, 0x1153u, 0x1200u, 0x1201u})
    if (architecture == target) return true;
  return architecture >= 0x1030u && architecture <= 0x1036u;
}

// C30's 8-byte edge records on AMD's tiled arenas, against the 6-byte ones (sycl/c30/c30.cpp, kHipTile), by the
// card's peak memory bandwidth from HIP's memoryBusWidth and memoryClockRate. ROCm reports GDDR6 at a sixteenth of its
// per-pin data rate (W6800: 1000 MHz for 16 Gb/s), hence the factor 16: W6800 512 GB/s, RX 9060 XT 322 GB/s. A 6-byte
// record needs a second store request: on the W6800 the seed's appends run 7.7 against 11.8 G/s (35 % slower, at
// exactly 6 and 8 DRAM bytes per record and 97-99 % L2 hits), on the RX 9060 XT 15.9 against 16.2. With a round time
// of max(bytes / bandwidth, 1 / append rate) and 33.3 more bytes per surviving 8-byte record, the 8-byte layout wins
// above about 33.3 B times the 6-byte append rate, about 433 GB/s at 13 G appends/s. Measured: W6800 2.57 -> 3.33
// graphs/s with 8-byte records; RX 9060 XT 3.32 with them against 3.62 with 6-byte ones. Unvalidated beyond these two:
// the RX 7800 XT (624 GB/s) is predicted to gain more than 2 % with 8-byte records. HBM parts, which ROCm reports at
// their real clock, compute low here and keep the 6-byte layout (unmeasured).
constexpr double kC30WideEdgeCrossoverGBps = 433.0;

// Peak GDDR6 bandwidth in GB/s from HIP's bus width and reported memory clock; 0 when either is unknown.
constexpr double gddr6_peak_gbps(const int memory_bus_bits, const int memory_clock_khz) {
  return memory_bus_bits > 0 && memory_clock_khz > 0 ? memory_bus_bits / 8.0 * memory_clock_khz * 16.0 / 1e6 : 0.0;
}

// Whether C30 takes 8-byte edge records (above).
constexpr bool prefers_c30_wide_edges(const int memory_bus_bits, const int memory_clock_khz) {
  return gddr6_peak_gbps(memory_bus_bits, memory_clock_khz) >= kC30WideEdgeCrossoverGBps;
}

// gfx11 targets whose SIMDs hold 1,536 VGPR entries per lane (Navi 31/32 and Strix Halo) rather than 1,024: kernels
// sized for that file (a few hundred VGPRs at several waves per SIMD) would spill elsewhere.
constexpr bool has_gfx11_large_vgpr_file(std::string_view architecture) {
  architecture = base_architecture(architecture);
  return architecture == "gfx1100" || architecture == "gfx1101" || architecture == "gfx1151";
}

// cn/gpu's HIP recurrence (sycl/cn-gpu/hip-recurrence.inc), compiled without LLVM's post-RA scheduler: RX 9060 XT 3.40
// against 3.26 KH/s for the SYCL recurrence. Offline ISA of its round loop (ROCm 7.1.1, post-RA on -> off): on gfx12 and
// the gfx11 parts with the large VGPR file the switch keeps the same 407 / 403 issued instructions and 221 VOPD pairs
// and only trims the s_delay_alu stalls (66 -> 58, no VALU_DEP_1 left), so the 9060 XT's gain should carry over. The
// other gfx11 targets trade 74 more VOPD pairs for 59 more stalls, and RDNA2 only reorders the same 621 instructions:
// they keep SYCL until measured.
constexpr bool prefers_cn_gpu_hip_recurrence(std::string_view architecture) {
  return has_gfx12_int8_wmma(architecture) || has_gfx11_large_vgpr_file(architecture);
}

// Packed int8 dot products without matrix cores, per target as LLVM's AMDGPU feature tables define them: dot1-insts
// v_dot4_i32_i8 on Vega 20, RDNA1 Navi 12/14 and RDNA2 (1), dot8-insts v_dot4_i32_iu8 on RDNA3 and RDNA4 (2), none on
// earlier GCN and Navi 10 (0). Any other target is unlisted (-1): its callers probe by compiling. An entry naming a
// feature the target lacks cannot run wrong code: HIPRTC rejects the builtin and the caller keeps its portable route.
constexpr int int8_dot4_kind(std::string_view architecture) {
  architecture = base_architecture(architecture);
  for (const std::string_view name :
       {"gfx906", "gfx1011", "gfx1012", "gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036"})
    if (architecture == name) return 1;
  if (has_gfx11_int8_wmma(architecture) || has_gfx12_int8_wmma(architecture)) return 2;
  for (const std::string_view name :
       {"gfx700", "gfx701", "gfx702", "gfx703", "gfx704", "gfx705", "gfx801", "gfx802", "gfx803", "gfx805", "gfx810",
        "gfx900", "gfx902", "gfx904", "gfx909", "gfx90c", "gfx1010"})
    if (architecture == name) return 0;
  return -1;
}

// ZHash's first collision round caches its bucket inputs in four partitions instead of eight on Navi 21, 31 and 32,
// where the larger partitions still fit the 64 KiB of LDS and halve the round's scans: RX 7800 XT +3.6 %, RX 7900 XT
// +3.1 %, W6800 +2.3 % and +2.4 % (ABBA, BAAB). RDNA4 is flat (RX 9060 XT -0.1 %) and keeps eight; other targets are
// unmeasured.
constexpr bool prefers_zhash_round1_quarters(std::string_view architecture) {
  architecture = base_architecture(architecture);
  return architecture == "gfx1030" || architecture == "gfx1100" || architecture == "gfx1101";
}

// ZHash rounds 2-4 bucket on 13 bits (4472 slots, rounds 3 and 4 in two cached partitions instead of four) on the
// measured Navi 21, 31, 32 and 48, same-session: RX 7900 XT +6.2 %, RX 7800 XT +1.8 % (both with round1_quarters), RX
// 9070 XT +4.4 % and +5.5 % on two nodes, W6800 (128 MiB Infinity Cache) +1.5 % and +1.9 % (ABBA, BAAB). The 32 MiB
// Infinity Cache class (has_32mib_infinity_cache) stalls on memory there: the RX 9060 XT ran 9.1 % slower at its 145 W
// cap while clocking 4 % higher (2940 against 2815 MHz), so Navi 33 keeps the 12-bit later rounds, as do the RDNA3
// APUs, the smaller-cache RDNA2 dies and every other target (unmeasured).
constexpr bool prefers_zhash_13bit_later_rounds(std::string_view architecture) {
  architecture = base_architecture(architecture);
  return architecture == "gfx1030" || architecture == "gfx1100" || architecture == "gfx1101" ||
         architecture == "gfx1201";
}

// ZHash rounds one and two store parent-bin records (16 and 12 bytes instead of 20 and 16; ParentBinZHashArenaLayout
// in sycl/zhash/session-layout.h) on RDNA (gfx10, gfx11 and gfx12 targets). Measured ABBA then BAAB: W6800 (213 W)
// 81.55 -> 86.30 and 81.15 -> 86.24 Sol/s (+5.8% and +6.3%, overall 81.35 -> 86.27); RX 9060 XT (145 W) 84.33 ->
// 90.91 and 84.34 -> 91.08 Sol/s (+7.8% and +8.0%, overall 84.34 -> 91.00). GCN keeps the slot records (unmeasured).
constexpr bool prefers_zhash_parent_bin_records(std::string_view architecture) {
  architecture = base_architecture(architecture);
  return architecture.size() == 7 && (architecture.substr(0, 5) == "gfx10" || architecture.substr(0, 5) == "gfx11" ||
                                      architecture.substr(0, 5) == "gfx12");
}

// HooHash's phased filter (sycl/hoohash/phased.inc): runs of sixteen linear steps per nonlinear evaluation, and the run
// form (PhasedRunForm; 2 loads a run's sixteen coefficients before its first step instead of waiting out one load per
// step). Navi 21 with the Q54 sums, W6800 release, ABBA then BAAB: preloaded 19.52 -> 21.90 MH/s (+12.2 %, 62 -> 84
// VGPRs, occupancy 16 -> 10); the unrolled run with its loads in the steps (form 1) 21.24 MH/s. RDNA4 with the Q22
// sums, RX 9060 XT (145 W), ABBA: one looped run 13.60 MH/s; preloaded 15.43 at one run, 16.82 at two (+23.6 %),
// 15.65 at three. Other targets keep one looped run.
struct HoohashShape {
  unsigned runs, form;
};
constexpr HoohashShape hoohash_shape(std::string_view architecture) {
  architecture = base_architecture(architecture);
  if (architecture == "gfx1030") return {1, 2};
  if (architecture.size() == 7 && architecture.substr(0, 5) == "gfx12") return {2, 2};
  return {1, 0};
}

// NexaPoW interleaves the next slice's hash work-groups with the curve work-groups of the current one, in eight
// slices, on Navi 48, whose curve waves wait on large-table gathers with VALU slots left idle: RX 9070 XT 72.40 ->
// 77.09 MH/s (+6.5 %) same-session, +6.6 % on a second node. RDNA3 runs the curves VALU-bound and loses (RX 7800 XT
// -1.8 %, RX 7900 XT -2.7 %), and Navi 44 on its cache table loses 25.5 % (RX 9060 XT), so every other target keeps
// the staged kernels.
constexpr bool prefers_nexapow_hash_curve_overlap(std::string_view architecture) {
  return base_architecture(architecture) == "gfx1201";
}

// NexaPoW's curve kernels carry y as t - b * zzz across table rows (add_affine_deferred() in
// sycl/nexapow/sycl-pipeline.inc), one field multiplication fewer per addition. Measured ABBA then BAAB on Navi 44 (RX
// 9060 XT, cache table, 145 W): 37.79 -> 39.41 MH/s (+4.3 %) and 37.79 -> 39.45 MH/s (+4.4 %), public and nonce curves
// 79.6 / 75.8 -> 74.9 / 71.1 ms per 2^23; on Navi 21 (W6800, 213 W): 55.89 -> 57.29 MH/s (+2.5 %) in both halves; and
// on Navi 32 (RX 7800 XT): 62.74 -> 65.30 MH/s (+4.1 % in both halves), or 68.50 MH/s (+9.2 %) combined with glv.
// Other targets are unmeasured.
constexpr bool prefers_nexapow_deferred_y(std::string_view architecture) {
  architecture = base_architecture(architecture);
  return architecture == "gfx1030" || architecture == "gfx1101" || architecture == "gfx1200";
}

// BeamHash III's compact rounds 1-3 run paired (submit_compact_round<R, true>, sycl/beamhash3/state.inc) at work-group
// 512 instead of one logical sub-group per round-1 bin range: seven strided key scans fewer per solve, followed by
// whole-bucket packed round 4 (WG 1024) and compact-link final round (26 KiB LDS). Measured on Navi 21 (W6800, 213 W):
// paired rounds 90 s ABBA/BAAB 29.54/29.52 -> 29.84/29.85 and 29.86/29.86 -> 29.52/29.51 Sol/s (+1.1 % and +1.2 %);
// compact rounds 4-5 (MOM_BEAMHASH3_COMPACT_R45) 90 s ABBA/BAAB 29.95 -> 30.98 and 29.94 -> 30.97 Sol/s (+3.44 % both
// halves), 180 s ABBA 30.45/30.42 -> 31.46/31.46 Sol/s (+3.37 %, 99 % of peer). Other targets are unmeasured.
constexpr bool prefers_beamhash3_paired_rounds(std::string_view architecture) {
  return base_architecture(architecture) == "gfx1030";
}

// WalaHash's fused HIP kernel folds Keccak's theta into v_xor3_b32 (sha3_words<true>, walahash_xor3): fewer vector
// instructions per round. Measured on Navi 21 (W6800, 213 W), 90 s arms, ABBA then BAAB with MOM_WALAHASH_AMD_FOLD:
// 1.01 -> 1.03 GH/s in all eight legs (+2.0 %). Other targets are unmeasured.
constexpr bool prefers_walahash_theta_fold(std::string_view architecture) {
  return base_architecture(architecture) == "gfx1030";
}

// Octopus's persistent packed-dot walk evaluates five Toom-3 planes (as the gfx11 walk does) instead of six: its A planes
// are written to global memory by make_a, in native_make_b<true> order, without the WMMA walk's LDS rewrite. Measured on
// Navi 21 (W6800, 213 W), 90 s arms, ABBA then BAAB with MOM_OCTOPUS_DOT4_TOOM: 34.43 / 34.45 -> 35.32 / 36.13 and
// 34.43 / 34.38 -> 36.13 / 36.01 MH/s (+3.7 % and +4.6 %). Other targets are unmeasured.
constexpr bool prefers_octopus_dot4_toom(std::string_view architecture) {
  return base_architecture(architecture) == "gfx1030";
}

// Octopus's persistent packed-dot walk splits its workgroup into eight producer waves (five-plane GEMM, both Keccaks,
// next batch's coefficients) and eight walker waves (four hashes per 16-lane team in lockstep) that hand 256-nonce turns
// over through LDS (OCTOPUS_SPLIT, sycl/octopus/amd-walk.hip.inc), so the GEMM accumulators and the page walk never share
// registers. It needs 512-thread groups, 64 KiB of LDS and wave32 (checked in sycl/octopus/amd-wmma.inc). Measured on
// Navi 21 (W6800, 213 W, Linux), 90 s arms, ABBA then BAAB with MOM_OCTOPUS_SPLIT: 35.27 / 35.27 -> 42.40 / 42.39 and
// 35.40 / 35.25 -> 42.49 / 42.40 MH/s (+20 % in all eight legs); the hits of a 983,040-nonce launch equal the single-role walk's and
// the known-answer vector passes. Other targets and Windows are unmeasured; MOM_OCTOPUS_SPLIT=0 or 1 overrides.
constexpr bool prefers_octopus_split(std::string_view architecture) {
  return base_architecture(architecture) == "gfx1030";
}

// WalaHash's fused HIP kernel keeps Keccak on ordinary 32-bit halves with a plain chi (v_bfi_b32) and multiplies the
// hash words straight against a nibble-packed matrix (v_dot8_u32_u4, scalar matrix operand; sycl/walahash/search.inc):
// no bit-interleave conversions, no vector preparation, eight-word matrix loads (67 against 88 VGPRs, occupancy 12
// against 10). Measured on Navi 21 (W6800, 213 W), 90 s arms, ABBA then BAAB against the theta-fold form: 1.03 -> 1.07
// GH/s (+3.9 %) in all eight legs; fusing chi/iota with the next theta and round 22 into round 23 (220 against 228
// VALU/round, 98 VGPRs, 0 scratch) then measured 1.05 -> 1.14 GH/s (+8.6 %) in all eight legs (103 % of peer). Other
// targets are unmeasured; MOM_WALAHASH_AMD_PACKED=0 or 1 overrides.
constexpr bool prefers_walahash_amd_packed(std::string_view architecture) {
  return base_architecture(architecture) == "gfx1030";
}

// NexaPoW's glv table (sycl/nexapow/sycl-pipeline.inc, nexapow_glv_class) where the large table would be the default:
// measured on Navi 21 (W6800, 213 W) 57.43 -> 60.93 MH/s (+6.1 %) and on Navi 32 (RX 7800 XT) 62.74 -> 65.90 MH/s
// (+5.0 % / +5.1 % across halves), 68.50 MH/s (+9.2 % overall) with deferred y. Other targets keep their table until
// measured.
constexpr bool prefers_nexapow_glv(std::string_view architecture) {
  architecture = base_architecture(architecture);
  return architecture == "gfx1030" || architecture == "gfx1101";
}

// Targets whose every part has exactly 32 MiB of Infinity Cache (Navi 33, Navi 44). Navi 31, 32 and 48 parts carry
// 48 to 96 MiB.
constexpr bool has_32mib_infinity_cache(std::string_view architecture) {
  architecture = base_architecture(architecture);
  return architecture == "gfx1102" || architecture == "gfx1200";
}

// Equihash 192,7 starts each header on its 13-bit buckets (4/4/4/4/2/2 partitions, half the key rescans of the 12-bit
// plan) on the measured Navi 21, 31, 32 and 48: same-session over the 12-bit start, RX 7900 XT +13.2 %, RX 9070 XT
// +10.5 %, RX 7800 XT +3 to +12 %, W6800 (128 MiB Infinity Cache) +8.1 % in ABBA and BAAB. The 32 MiB Infinity Cache
// class (has_32mib_infinity_cache) stalls on memory there: the RX 9060 XT ran 15.8 % slower at its 145 W cap while
// clocking 8 % higher (3140 against 2900 MHz), so Navi 33 (same cache and 128-bit bus, unmeasured) keeps the 12-bit
// start. So do the RDNA3 APUs (no Infinity Cache at all, the same memory-stall risk, unmeasured), the smaller-cache
// RDNA2 dies and every other target.
constexpr bool prefers_equihash192_7_13bit_start(std::string_view architecture) {
  architecture = base_architecture(architecture);
  return architecture == "gfx1030" || architecture == "gfx1100" || architecture == "gfx1101" ||
         architecture == "gfx1201";
}

// Equihash 192,7 rounds 2-4 store parent-bin records (20/16/12 bytes, plus 24-byte parent-bin round 1 on 12-bit HIP)
// and HIP rounds 5-6 store left-parent records (12/8 bytes when runtime round6_ alignment permits; CompactArena and
// LeftParentArena in sycl/equihash192-7/layout.h) on RDNA (gfx10, gfx11 and gfx12 targets), with LDS input caching on
// round 0 and two-partition cached rounds 2-3 admitted by runtime local_mem_size. GCN keeps the slot records
// (unmeasured).
constexpr bool prefers_equihash192_7_parent_bin_records(std::string_view architecture) {
  architecture = base_architecture(architecture);
  return architecture.size() == 7 && (architecture.substr(0, 5) == "gfx10" || architecture.substr(0, 5) == "gfx11" ||
                                      architecture.substr(0, 5) == "gfx12");
}

} // namespace mom::amd
