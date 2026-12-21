// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
//
// BeamHash III (Beam) GPU solver -- Wagner bucket-collision (Equihash-family, k=5).
//
// NOT stock Equihash: reuses the zelhash.cpp Wagner infra (bucket-sort, slot-shrink, Cantor tree
// recovery, 25-bit CompressArray pack), but the row generation and the per-round mixing are different:
//   gen      : 2^25 leaves; each leaf's 448 work bits = 7 u64 = SipHash-2-4(key=IndividualWork(4 u64),
//              msg=(index<<3)+i) for i=0..6.  IndividualWork = BLAKE2b(prework||nonce||extranonce,
//              personal "Beam-PoW"+le32(448)+le32(5)).
//   applyMix : a non-linear mix BEFORE every round -- serialize (workBits | indexTree-pad) to 512 bits,
//              fold the 8 u64 words with rotl by (29*(i+1))&63 and modular add, rotl<<24, write into the
//              low 64 work bits.  Couples the index tree back into the work bits each round (the ASIC
//              resistance mechanism). NO Equihash analog.
//   round    : collide low 24 work bits XOR=0 (rounds 1-4); round 5 collides low 48 bits. After collision
//              merge = (a.workBits ^ b.workBits) >> 24, masked to remLen.
//   recover  : walk the per-level tree -> 32 leaf indices -> CompressArray(25) -> 100-byte minimal, then
//              the 104-byte solution (low 100 bytes minimal + top 4 bytes extranonce).
//
// Bit-exactly mirrors the BeamHash III reference algorithm. The is_test path validates gen+mix on-device.
//
// Mining runs the complete BeamHash III solve path. The default is_test path keeps the cheap gen+mix
// oracle validation; set MOM_BEAMHASH3_SOLVE for the full-solve vector.
//
// Performance/portability notes:
// - Sol/s varies with the nonce window. Repeating a fresh process repeats its initial work;
//   compare matched steady windows, not just the first report. At 150 W on RTX 5060 Ti,
//   historical/current solvers both measured about 32.3 Sol/s steady; an old first report was 36.9.
// - Memory-limited devices use the compact two-arena solver. B580 uses an explicit SIMD16 ESIMD
//   seed, 768-lane ordinary collision workgroups, and paired first/fourth-round partitions (Battlemage:
//   its own sizes, tiled levels and every round paired, see bmg_layout below); larger
//   devices may select the full layout, so cross-GPU rates are not automatically comparable.
// - The ESIMD seed cuts the measured B580 seed from about 33 to 15 ms and raises the reproducible
//   Linux median from 20.63 to 22.80 Sol/s. Other devices retain the portable seed.
// - Requesting SIMD16 for the compact collision rounds raised matched B580 steady solve-loop work
//   from 86 to 97 iterations per roughly ten seconds. HIP, NVPTX, and portable OpenCL retain their
//   native subgroup width through the capability-gated attribute macro.
// - Pairing two logical partitions while retaining the original collision keys in distinct SLM bins
//   raised matched B580 solve-loop throughput from 12.28 to 12.60 attempts/s and the reproducible
//   five-sample Linux median to 24.72 Sol/s.
// - Pairing middle rounds, concentrating early output buckets, direct source-index chains, and
//   four-way round-1 merging did not improve on 12.60 attempts/s: reduced input scans were offset
//   by slower collision traversal or less balanced workgroups. (Bucket-major: with tiled levels paired
//   middle rounds are faster on Battlemage.)
// - In matched SIMD16 middle-round tests, 768-lane groups beat 128/256/512/1024; Battlemage later timed
//   640 lanes faster still (see the per-round sizes below). Halving local index widths and narrowing the
//   two barriers to local memory were throughput-neutral; theoretical SLM occupancy alone does not
//   explain the gap.
// - B580 round anatomy (round 2 at 640 lanes, 16.6 ms): the bucket scan and selection alone take 6.7 ms,
//   the round without its output reservations and 64-byte row appends 11.7 ms; synthetic partner rows
//   instead of reloads are no faster. A flat pair list made the joins cheaper but the denser appends
//   slower (19.3 ms); batched key loads, merged partitions and 2 x 32-byte row stores measured no gain.
// - Four collision rounds still consume about 66 ms. Even a zero-cost seed would miss the 80% best-
//   peer target, so the remaining Intel gap requires collision redesign; no controlled same-B580
//   reference currently proves an attainable hardware limit.

#include <sycl/sycl.hpp>

#if defined(PEARLHASH_ESIMD) && !defined(MOM_SYCL_ADAPTIVECPP)
// The build defines PEARLHASH_ESIMD only for its oneAPI ESIMD-capable worker.
#define MOM_BEAMHASH3_ESIMD
#include <sycl/ext/intel/esimd.hpp>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <type_traits>
#include <vector>
#include "../blake2b.h"
#include "../equihash-core.h"
#include "../equihash-pow.h"
#include "../lib-internal.h"
#include "../nvidia-features.h"
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
#include "../hiprtc-api.h"
#endif
#include "../nvidia-matrix.h"
#include "../../native/consts.h"

namespace mom_beamhash3 {

#include "device.inc"
#include "layout.inc"
#include "compact-solver.inc"
#include "generic-solver.inc"
#include "state.inc"
#include "generation.inc"
#include "proof.inc"

} // namespace mom_beamhash3

using namespace mom_beamhash3;

#if !defined(MOM_SYCL_ADAPTIVECPP) && !defined(MOM_SYCL_PORTABLE_OPENCL)
// Profiling distinguishes device-wide capacity from this compiled collision kernel's limit.
// Never query/build a kernel bundle on the ordinary mining path.
template <class KernelName>
static void beamhash3_log_kernel_limit(const sycl::context& context, const sycl::device& device, const bool paired,
                                       const unsigned selected_workgroup) {
  try {
    const auto platform_name = device.get_platform().get_info<sycl::info::platform::name>();
    const size_t device_max = device.get_info<sycl::info::device::max_work_group_size>();
    const size_t local_mem = device.get_info<sycl::info::device::local_mem_size>();
    const size_t dim0_max = device.get_info<sycl::info::device::max_work_item_sizes<1>>()[0];
    std::fprintf(stderr,
                 "beamhash3 compact round1 kernel-limit platform=%.120s paired=%u "
                 "selected_wg=%u device_max=%zu dim0_max=%zu local_mem=%zu",
                 platform_name.c_str(), paired ? 1u : 0u, selected_workgroup, device_max, dim0_max, local_mem);
    try {
      auto bundle = sycl::get_kernel_bundle<KernelName, sycl::bundle_state::executable>(
          context, std::vector<sycl::device>{device});
      auto kernel = bundle.template get_kernel<KernelName>();
      const size_t kernel_max = kernel.template get_info<sycl::info::kernel_device_specific::work_group_size>(device);
      std::fprintf(stderr, " kernel_max=%zu\n", kernel_max);
    } catch (const std::exception& error) {
      std::fprintf(stderr, " kernel_max=unavailable reason=%.160s\n", error.what());
    } catch (...) { std::fprintf(stderr, " kernel_max=unavailable\n"); }
  } catch (...) {
    // The query is profiling-only; report failure without changing solver behavior.
    std::fprintf(stderr, "beamhash3 compact round1 kernel-limit query=unavailable\n");
  }
  std::fflush(stderr);
}
#endif

// BeamHash III entrypoint. ABI matches zelhash (c29-like out-of-band solution count).
//   input  : prework(32) || nonce(8) || extranonce(4) = 44-byte blob.
//   is_test (default): generation validation -- dumps the first BEAMHASH3_TEST_ROWS raw 448-bit leaf rows
//            (7 LE u64 words each) into solution_out for the JS-oracle diff. MOM_BEAMHASH3_SOLVE switches
//            it to the full Wagner solve and dumps the found 104-byte solution(s).
//   mining (!is_test): the full Wagner solve; writes [count:u8][count*104-byte solution] to solution_out.
int beamhash3(const unsigned, const uint32_t, const uint8_t* const input, const unsigned input_size,
              uint8_t* const solution_out, uint64_t* const /*pnonce*/, const uint8_t* const target,
              const unsigned intensity, const bool is_test, const bool is_benchmark, const std::string& dev_str) {
  mom_equihash::pow::require_entry("beamhash3", input, input_size, BLOB_BYTES, solution_out, target, intensity, is_test,
                                   is_benchmark);
  State& state = persistentDeviceState<State>(dev_str);
  std::lock_guard<std::mutex> lock(state.mutex);
  state.ensure_io();

  // Host: IndividualWork (the SipHash key) = BLAKE2b(prework||nonce||extranonce, Beam-PoW personal).
  uint64_t prePow[4];
  individual_work(input, prePow);
  static const bool prof = mom_env_flag("MOM_BEAMHASH3_PROF").value_or(false);
  // MOM_BEAMHASH3_PIPELINE=0 is a diagnostic opt-out of the CUDA two-solve pipeline (State::PipeSlot).
  static const bool pipeline_enabled = mom_env_flag("MOM_BEAMHASH3_PIPELINE").value_or(true);
  const bool pipelined = pipeline_enabled && !is_test && !prof && mom_is_cuda(state.device) &&
                         beam_compact_enabled(state.device) && state.ensure_pipe();
  if (!pipelined) {
    // The shared key must not be written while a queued solve may still run.
    state.drain_pipe();
    std::memcpy(state.prePow, prePow, 4 * sizeof(uint64_t));
  }

  // Test mode dumps generated rows unless MOM_BEAMHASH3_SOLVE requests the full Wagner solve.
  const bool solve_in_test = is_test && mom_env_flag("MOM_BEAMHASH3_SOLVE").value_or(false);

  if (is_test && !solve_in_test) {
    // Dump the first BEAMHASH3_TEST_ROWS raw 448-bit leaf rows.
    const size_t rows_bytes = (size_t)BEAMHASH3_TEST_ROWS * ROW_BYTES;
    std::memset(state.rows, 0, rows_bytes);
    sycl_wait_and_throw(submit_gen_test(state.queue, state.prePow, state.rows), state.device);
    mom_equihash::pow::emit_test_rows(solution_out, state.rows, rows_bytes);
    return 1;
  }

  // ---- Full Wagner solve. ---- Per-solve reports are test/profiling diagnostics, not ordinary mining output.
  const bool log = is_test || prof;
  const unsigned wg = beamhash3_workgroup(state.device);
  if (!wg) throw std::string("BeamHash3 requires more local memory than this device provides");
  state.ensure_arenas(log);
  std::memset(solution_out, 0, SMALL_BLOB_SOL_LEN);
  const uint64_t t_start = mom_now_ms();
  sycl::queue& q = state.queue;
  const bool cuda_layout = mom_is_cuda(state.device);
  const bool level_zero_layout = sycl_is_level_zero_gpu(state.device);
  // The fused non-CUDA solve has no host-sized handoff between rounds. Its queue is in-order, so in
  // the hot path submit the whole chain and poll only its tail instead of synchronizing the host after
  // every memset/collide. CUDA normally reads each output count to size the next coalesced scatter;
  // the Windows CUDA path over-dispatches by the 3.125%-padded allocation bound and lets that scatter
  // consume the preceding kernel's device-written count, removing the same host completion points.
  // This closes a large Windows driver-wait gap; Linux keeps its count-sized scatter because the
  // production AdaptiveCpp path gains less than 1%. Profiling stays synchronous.
  const bool async_fused = !cuda_layout && !prof;
#if defined(_WIN32)
  constexpr bool cuda_async_default = true;
#else
  constexpr bool cuda_async_default = false;
#endif
  // Diagnostic override of the per-OS default above.
  static const bool cuda_async_enabled = mom_env_flag("MOM_BEAMHASH3_CUDA_ASYNC").value_or(cuda_async_default);
  const bool async_cuda = cuda_layout && !prof && cuda_async_enabled, async_pipeline = async_fused || async_cuda;
  sycl::event fused_tail;
  // Where the host reads the candidates: the shared counter and a device copy, or a pipeline slot's pinned memory.
  const uint32_t* cand_count_src = state.cand_count;
  const BeamCandidate* cand_host = nullptr;
#if !defined(MOM_SYCL_PORTABLE_OPENCL)
  const bool compact_layout = beam_compact_enabled(state.device);
  if (compact_layout) {
    // Packed Beam rows alternate directly between two arenas through level 3. Level 4 reuses arena
    // zero as 16-byte work+parent records while arena one retains the level-3 recovery trees; this
    // removes the last round's otherwise-dead 48-byte tree traffic. The in-order queue makes every
    // clear/round dependency explicit without a host synchronization point.
    // Level Zero devices use measured per-round workgroup sizes: 768 for ordinary collision rounds, 640 for
    // paired round 1, and 1024 for paired round 4 when each fits the device. Battlemage's follow below.
    // Linux Alchemist runs rounds 1 and 4 unpaired: the paired partitions cost the Arc A770 15 % (27.06 against
    // 31.98 Sol/s). MOM_BEAMHASH3_PAIRED=0 or 1 overrides where the paired work-group fits.
    const bool compact_pair_partitions =
        sycl_is_level_zero_gpu(state.device) &&
        sycl_workgroup_fits(state.device, 768, COMPACT_PAIRED_COLLISION_LOCAL_BYTES) &&
        mom_env_flag("MOM_BEAMHASH3_PAIRED").value_or(!mom_is_linux_alchemist(state.device));
    const unsigned compact_round_wg =
        sycl_is_level_zero_gpu(state.device) &&
                sycl_workgroup_fits(state.device, 768,
                                    compact_pair_partitions ? COMPACT_PAIRED_COLLISION_LOCAL_BYTES
                                                            : COMPACT_COLLISION_LOCAL_BYTES)
            ? 768
            : wg;
    // Battlemage times its rounds best at 640 lanes for rounds 2-3 (16.6 / 17.5 against 17.1 / 18.0 ms at 768),
    // 768 for paired round 4 (10.7 against 10.9 ms at 1024) and 512 for the thin final round, where two groups share
    // each Xe core (2.75 against 4.08 ms at 768), run with 32-lane sub-groups (see submit_compact_final_thin).
    // Alchemist keeps the sizes above. MOM_BEAMHASH3_BMG=0 is a diagnostic opt-out of these sizes, the sub-group width
    // and the 64-bit seed, not of the layout below.
    static const bool battlemage_tuning = mom_env_flag("MOM_BEAMHASH3_BMG").value_or(true);
    const bool battlemage = battlemage_tuning && mom_is_bmg_g21(state.device);
    const auto battlemage_wg = [&](const unsigned preferred, const unsigned fallback, const size_t local) {
      return battlemage && sycl_workgroup_fits(state.device, preferred, local) ? preferred : fallback;
    };
    // Under Windows rounds 2-3 run faster at 768 lanes (Arc B580 Windows, twelve-window means 26.41 -> 26.83 Sol/s).
#if defined(_WIN32)
    constexpr unsigned battlemage_middle_wg = 768;
#else
    constexpr unsigned battlemage_middle_wg = 640;
#endif
    const unsigned compact_middle_wg =
        battlemage_wg(battlemage_middle_wg, compact_round_wg, COMPACT_COLLISION_LOCAL_BYTES);
    const unsigned compact_final_wg = battlemage_wg(512, compact_round_wg, COMPACT_COLLISION_LOCAL_BYTES);
    const unsigned compact_pair_round_wg =
        compact_pair_partitions && sycl_workgroup_fits(state.device, 1024, COMPACT_PAIRED_COLLISION_LOCAL_BYTES)
            ? battlemage_wg(768, 1024, COMPACT_PAIRED_COLLISION_LOCAL_BYTES)
            : compact_round_wg;
    const unsigned compact_pair_round1_wg =
        compact_pair_partitions && sycl_workgroup_fits(state.device, 640, COMPACT_PAIRED_COLLISION_LOCAL_BYTES)
            ? 640
            : compact_round_wg;
    // Battlemage's layout (BEAM_BMG_TILE_ROWS in compact-solver.inc): levels 1-4 in tiles and all four rounds paired.
    // With tiled levels rounds 2 and 3 take 14.5 / 15.3 ms paired at round 1's lanes against 15.1 / 15.7 unpaired at
    // the middle sizes above, which then apply only without the layout (Arc B580 Linux, profiled solve 72.7 -> 66.3
    // ms, twelve-window means 27.47 -> 29.88 Sol/s). MOM_BEAMHASH3_TILED=0 is a diagnostic opt-out, and
    // MOM_BEAMHASH3_PAIRED=0 switches the layout off with the pairs.
    static const bool tiled_enabled = mom_env_flag("MOM_BEAMHASH3_TILED").value_or(true);
    const bool bmg_layout = tiled_enabled && compact_pair_partitions && mom_is_bmg(state.device);
    const bool hip_paired_rounds = state.hip_paired_rounds; // set when the arenas were built (state.inc)
    static unsigned compact_profile_call = 0;
    // Mining profiles the second solve to exclude first-dispatch JIT. A full-solve test runs only
    // once: its requested stage diagnostics must include that first solve, including JIT time.
    const bool compact_profile = prof && compact_profile_call++ == (is_test ? 0u : 1u);
    uint64_t compact_stage_start = compact_profile ? mom_now_ms() : 0;
    auto compact_stage_done = [&](const char* name, sycl::event event) {
      if (!compact_profile) return;
      sycl_wait_and_throw(event, state.device);
      const uint64_t now = mom_now_ms();
      std::fprintf(stderr, "beamhash3 compact %s: %llu ms\n", name, (unsigned long long)(now - compact_stage_start));
      std::fflush(stderr);
      compact_stage_start = now;
    };
#if defined(MOM_BEAMHASH3_ESIMD)
    // MOM_BEAMHASH3_ESIMD=0 is a diagnostic opt-out of the ESIMD compact seed kernel.
    const bool use_esimd_seed =
        sycl_is_level_zero_gpu(state.device) && mom_env_flag("MOM_BEAMHASH3_ESIMD").value_or(true);
#endif
    // Queue one compact solve: counter clears, seed, rounds 1-4 and the final round, which publishes candidates
    // through `cand` / `cand_count`.
    auto submit_solve = [&](const uint64_t* key, BeamCandidate* cand, uint32_t* cand_count) {
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
      if (state.nvidia_shape.fine_rounds) {
        // Older NVIDIA cards (beam_nvidia_shape): the stages and arena hand-over below, in the fine-bucket layout.
        // GTX 1080 Ti, 250 W, AdaptiveCpp: 12.83 -> 16.56 Sol/s with the vector seed, which alone is worth about 1 %.
        const size_t counters = (size_t)FINE_NBUCKETS * sizeof(uint32_t);
        const auto round = [&](const auto tag, const char* const name) {
          constexpr unsigned R = decltype(tag)::value;
          const unsigned in = (R - 1u) & 1u, out = in ^ 1u;
          // Round 4 fills the stock level-4 buckets, with their counter spacing.
          q.memset(state.compact_ns[out], 0,
                   R == 4 ? (size_t)compact_nbuckets(4) * COMPACT_COUNT_STRIDE * sizeof(uint32_t) : counters);
          compact_stage_done(name, submit_fine_round<R>(q, state.compact[in], state.compact_ns[in], state.compact[out],
                                                        state.compact_ns[out]));
        };
        q.memset(state.compact_ns[0], 0, counters);
        if (state.nvidia_shape.thin_level0) { // level 0 as a directory in arena 0 (submit_thin_seed)
          compact_stage_done("seed", submit_thin_seed(q, key, reinterpret_cast<uint32_t*>(state.compact[0].get()),
                                                      state.compact_ns[0], wg));
          q.memset(state.compact_ns[1], 0, counters);
          compact_stage_done("round 1", submit_fine_round<1, true>(q, state.compact[0], state.compact_ns[0],
                                                                   state.compact[1], state.compact_ns[1], key));
        } else {
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
          compact_stage_done(
              "seed", state.nvidia_shape.vector_seed
                          ? submit_compact_seed<true, true, true>(q, key, state.compact[0], state.compact_ns[0], wg)
                          : submit_compact_seed<false, true>(q, key, state.compact[0], state.compact_ns[0], wg));
#else
          compact_stage_done("seed",
                             submit_compact_seed<false, true>(q, key, state.compact[0], state.compact_ns[0], wg));
#endif
          round(std::integral_constant<unsigned, 1>{}, "round 1");
        }
        round(std::integral_constant<unsigned, 2>{}, "round 2");
        round(std::integral_constant<unsigned, 3>{}, "round 3");
        round(std::integral_constant<unsigned, 4>{}, "round 4");
        const sycl::event tail = submit_compact_final_bucket<false, true>(
            q, reinterpret_cast<const BeamLevel4Row*>(state.compact[0].get()), state.compact_ns[0], state.compact[1],
            cand, cand_count, State::CAND_CAP);
        compact_stage_done("round 5", tail);
        return tail;
      }
#endif
      q.memset(state.compact_ns[0], 0,
               state.nvidia_shape.dir_rounds ? (size_t)FINE_NBUCKETS * sizeof(uint32_t)
                                             : (size_t)compact_nbuckets(0) * COMPACT_COUNT_STRIDE * sizeof(uint32_t));
#if defined(MOM_BEAMHASH3_ESIMD)
      auto compact_event = !use_esimd_seed ? submit_compact_seed(q, key, state.compact[0], state.compact_ns[0], wg)
                           : battlemage    ? submit_compact_seed_esimd64(q, key, state.compact[0], state.compact_ns[0])
                                           : submit_compact_seed_esimd(q, key, state.compact[0], state.compact_ns[0]);
#else
      // AMD HIP flushes the seed rows as 16-byte vectors too: RX 9060 XT seed 15 -> 9 ms (+5 % solves); W6800, with
      // other HIP knobs, 12 -> 7 ms. Diagnostic: MOM_BEAMHASH3_HIP_SEEDVEC=0 restores the word-wise flush.
      static const bool hip_seedvec = mom_env_flag("MOM_BEAMHASH3_HIP_SEEDVEC").value_or(true);
      auto compact_event =
          hip_seedvec && mom_is_hip(state.device)
              ? submit_compact_seed<true>(q, key, state.compact[0], state.compact_ns[0], wg)
#if defined(MOM_BEAMHASH3_DIR_ROUNDS)
          : state.nvidia_shape.thin_level0 // the thin level 0 that submit_dir_round1<true> joins
              ? submit_thin_seed(q, key, reinterpret_cast<uint32_t*>(state.compact[0].get()), state.compact_ns[0], wg)
#endif
#if defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_ADAPTIVECPP)
          : state.nvidia_shape.dir_rounds // the fine level 0 that submit_dir_round1 joins; NVPTX flushes as vectors
              ? submit_compact_seed<false, true>(q, key, state.compact[0], state.compact_ns[0], wg)
#endif
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
          : state.nvidia_shape.dir_rounds // the fine level 0 that submit_dir_round1 joins
              ? submit_compact_seed<true, true, true>(q, key, state.compact[0], state.compact_ns[0], wg)
          : state.nvidia_shape.vector_seed
              ? submit_compact_seed<true, false, true>(q, key, state.compact[0], state.compact_ns[0], wg)
#endif
              : submit_compact_seed(q, key, state.compact[0], state.compact_ns[0], wg);
#endif
      compact_stage_done("seed", compact_event);
#if !defined(MOM_SYCL_ADAPTIVECPP) && !defined(MOM_SYCL_PORTABLE_OPENCL)
      if (compact_profile && sycl_is_level_zero_gpu(state.device)) {
        if (bmg_layout)
          beamhash3_log_kernel_limit<BeamCompactBmgRoundKernel<1>>(state.queue.get_context(), state.device, true,
                                                                   compact_pair_round1_wg);
        else if (compact_pair_partitions)
          beamhash3_log_kernel_limit<BeamCompactRoundKernel<1, true>>(state.queue.get_context(), state.device, true,
                                                                      compact_pair_round1_wg);
        else
          beamhash3_log_kernel_limit<BeamCompactRoundKernel<1, false>>(state.queue.get_context(), state.device, false,
                                                                       compact_round_wg);
      }
#endif
#if defined(MOM_BEAMHASH3_DIR_ROUNDS)
      if (state.dir_aux) { // Beamhash3Shape::dir_rounds (SM 7.0, 8.6): rounds 1-4 in producer order with directories
        uint32_t* const aux = state.dir_aux;
        constexpr uint32_t cap = (uint32_t)COMPACT_MAX_ROWS;
        const size_t counters = (size_t)compact_nbuckets(1) * COMPACT_COUNT_STRIDE * sizeof(uint32_t);
        q.memset(aux, 0, DIR_AUX_LIST * sizeof(uint32_t));
        q.memset(state.compact_ns[1], 0, counters);
        compact_stage_done("round 1",
                           state.nvidia_shape.thin_level0
                               ? submit_dir_round1<true>(q, state.compact[0], state.compact_ns[0], state.compact[1],
                                                         state.dir[1], state.compact_ns[1], aux, cap, key)
                               : submit_dir_round1(q, state.compact[0], state.compact_ns[0], state.compact[1],
                                                   state.dir[1], state.compact_ns[1], aux, cap));
        // Level L lives in arena, directory and counters L & 1: round R reads (R - 1) & 1 and writes the others. Round 4
        // writes the thin level 4 into compact[0] (no directory), keeping level 3 in compact[1] for the final round.
        const auto round = [&](const auto tag, const char* const name, const char* const replay_name) {
          constexpr unsigned R = decltype(tag)::value;
          const unsigned in = (R - 1u) & 1u, out = in ^ 1u;
          q.memset(state.compact_ns[out], 0, counters);
          compact_stage_done(name,
                             submit_dir_round<R>(q, state.compact[in], state.dir[in], state.compact_ns[in],
                                                 state.compact[out], state.dir[out], state.compact_ns[out], aux, cap));
          compact_stage_done(replay_name,
                             submit_dir_replay<R>(q, state.compact[in], state.dir[in], state.compact_ns[in],
                                                  state.compact[out], state.dir[out], state.compact_ns[out], aux, cap));
        };
        round(std::integral_constant<unsigned, 2>{}, "round 2", "round 2 replay");
        round(std::integral_constant<unsigned, 3>{}, "round 3", "round 3 replay");
        round(std::integral_constant<unsigned, 4>{}, "round 4", "round 4 replay");
        compact_event =
            submit_compact_final_bucket<true>(q, reinterpret_cast<const BeamLevel4Row*>(state.compact[0].get()),
                                              state.compact_ns[0], state.compact[1], cand, cand_count, State::CAND_CAP);
        compact_stage_done("round 5", compact_event);
        if (compact_profile) {
          // The profiled solve also reports the rows per level, the replayed groups per round and the rows dropped.
          uint32_t head[DIR_AUX_LIST];
          q.memcpy(head, aux, sizeof(head)).wait();
          std::fprintf(stderr, "beamhash3 dir rows=%u/%u/%u replays=%u/%u/%u dropped=%u\n", head[0], head[1], head[2],
                       head[3], head[4], head[5], head[6]);
          std::fflush(stderr);
        }
        return compact_event;
      }
#endif
      // <round, paired, not grouped, Battlemage's layout>
      const auto compact_round = [&](const auto tag, const char* const name, const bool pair_default,
                                     const unsigned bmg_wg, const unsigned pair_default_wg, const unsigned plain_wg) {
        constexpr unsigned R = decltype(tag)::value;
        // The paired round kernel for rounds 1-4 at work-group 512 where hip_paired_rounds (above) holds.
        const bool pair = pair_default || hip_paired_rounds;
        const unsigned pair_wg = hip_paired_rounds ? 512u : pair_default_wg;
        // Not IN/OUT: windows.h defines both as empty macros.
        constexpr unsigned in_slot = (R - 1u) & 1u, out_slot = in_slot ^ 1u;
        q.memset(state.compact_ns[out_slot], 0, (size_t)compact_nbuckets(R) * COMPACT_COUNT_STRIDE * sizeof(uint32_t));
        const sycl::event ev =
            bmg_layout
                ? submit_compact_round<R, true, false, true>(q, state.compact[in_slot], state.compact_ns[in_slot],
                                                             state.compact[out_slot], state.compact_ns[out_slot], cand,
                                                             cand_count, State::CAND_CAP, bmg_wg)
            : pair
                ? submit_compact_round<R, true>(q, state.compact[in_slot], state.compact_ns[in_slot],
                                                state.compact[out_slot], state.compact_ns[out_slot], cand, cand_count,
                                                State::CAND_CAP, pair_wg)
                : submit_compact_round<R>(q, state.compact[in_slot], state.compact_ns[in_slot], state.compact[out_slot],
                                          state.compact_ns[out_slot], cand, cand_count, State::CAND_CAP, plain_wg);
        compact_stage_done(name, ev);
      };
      compact_round(std::integral_constant<unsigned, 1>{}, "round 1", compact_pair_partitions, compact_pair_round1_wg,
                    compact_pair_round1_wg, compact_round_wg);
      compact_round(std::integral_constant<unsigned, 2>{}, "round 2", false, compact_pair_round1_wg, compact_middle_wg,
                    compact_middle_wg);
      compact_round(std::integral_constant<unsigned, 3>{}, "round 3", false, compact_pair_round1_wg, compact_middle_wg,
                    compact_middle_wg);
#if defined(MOM_SYCL_HAS_HIP)
      static const bool compact_r45 = mom_env_flag("MOM_BEAMHASH3_COMPACT_R45").value_or(true);
      if (hip_paired_rounds && compact_r45 && sycl_workgroup_fits(state.device, 1024)) {
        q.memset(state.compact_ns[0], 0, (size_t)compact_nbuckets(4) * COMPACT_COUNT_STRIDE * sizeof(uint32_t));
        const sycl::event r4_ev = submit_compact_round4_bucket(
            q, state.compact[1], state.compact_ns[1], reinterpret_cast<uint64_t*>(state.compact[0].get()),
            state.compact_ns[0]);
        compact_stage_done("round 4", r4_ev);
        const auto* const level4 = reinterpret_cast<const BeamLevel4Row*>(state.compact[0].get());
        const sycl::event compact_tail = submit_compact_final_bucket<false, false, true>(
            q, level4, state.compact_ns[0], state.compact[1], cand, cand_count, State::CAND_CAP);
        compact_stage_done("round 5", compact_tail);
        return compact_tail;
      }
#endif
      compact_round(std::integral_constant<unsigned, 4>{}, "round 4", compact_pair_partitions, compact_pair_round_wg,
                    compact_pair_round_wg, compact_round_wg);
      const auto* const level4 = reinterpret_cast<const BeamLevel4Row*>(state.compact[0].get());
      auto compact_tail =
          bmg_layout ? submit_compact_final_thin<true>(q, level4, state.compact_ns[0], state.compact[1], cand,
                                                       cand_count, State::CAND_CAP, compact_final_wg, battlemage)
                     : submit_compact_final_thin(q, level4, state.compact_ns[0], state.compact[1], cand, cand_count,
                                                 State::CAND_CAP, compact_final_wg, battlemage);
      compact_stage_done("round 5", compact_tail);
      return compact_tail;
    };
    if (!pipelined) {
      *state.cand_count = 0;
      const sycl::event compact_tail = submit_solve(state.prePow, state.cand, state.cand_count);
      sycl_wait_and_throw(compact_tail, state.device);
      if (log) {
        std::fprintf(stderr, "beamhash3 compact solve candidates=%u (%llu ms)\n",
                     std::min<uint32_t>(*state.cand_count, State::CAND_CAP),
                     (unsigned long long)(mom_now_ms() - t_start));
        std::fflush(stderr);
      }
    } else {
      struct PipeSession {
        State& state;
        decltype(submit_solve)& submit;
        struct Report {
          bool needs_rerun = false;
          const uint32_t* count = nullptr;
          const BeamCandidate* cand = nullptr;
        };
        int queued_slot(const uint8_t* header) const { return state.pipe.find(header); }
        bool slot_busy(const int index) const { return state.pipe.busy(index); }
        void queue_solve(const int index, const uint8_t* header) const {
          State::PipeSlot& slot = state.pipe.slots[index];
          std::memcpy(slot.header, header, BLOB_BYTES);
          individual_work(header, slot.key_host);
          state.queue.memcpy(slot.key.get(), slot.key_host, sizeof(slot.key_host));
          state.queue.memset(slot.count.get(), 0, sizeof(uint32_t));
          submit(slot.key, slot.cand, slot.count);
          slot.done = state.queue.memcpy(slot.count_host.get(), slot.count.get(), sizeof(uint32_t));
          slot.busy = true;
        }
        void drop_solve(const int index) const { state.pipe.drop(index, state.device); }
        Report take_solve(const int index) const {
          drop_solve(index);
          return {false, state.pipe.slots[index].count_host.get(), state.pipe.slots[index].cand.get()};
        }
      };
      PipeSession session{state, submit_solve};
      const uint64_t nonce = decltype(state.queued_pipe)::read_u64(input + PREWORK_BYTES);
      const auto report =
          state.queued_pipe.run(session, input, nonce, [&](const uint8_t*) { return PipeSession::Report{}; });
      cand_count_src = report.count;
      cand_host = report.cand;
    }
  } else
#endif
  {
    // gpu-tuning.js scatter_workgroup.
    const unsigned scatter_wg = beam_env_workgroup(
        state.device, "MOM_BEAMHASH3_SCATTER_WG",
        sycl_default_workgroup(state.device, {16, 32, 64, 128}, 128, 0, GENERIC_SCATTER_LOCAL_BYTES_PER_ITEM), 1024,
        GENERIC_SCATTER_LOCAL_BYTES_PER_ITEM);

    for (unsigned i = 0; i <= NUM_ROUNDS; ++i) state.mixed_count[i] = 0;
    *state.cand_count = 0;
    // GEN FUSION: there is no separate gen kernel / level-0 arena. Round-1 scatter regenerates each leaf
    // in-kernel (slot == leaf index), so round 1's "input count" is simply all 2^25 leaves.
    state.mixed_count[0] = (uint32_t)NUM_ENTRIES;

    // Level 0 is never materialized: round-1 scatter regenerates each leaf at slot==index. Thereafter,
    // collision R immediately applies mix R+1 and advances into the opposite parity bucket arena. This
    // preserves the linear oslot as the tree-log source ID while eliminating levels 1..4's linear arena.
    const uint64_t t_gen0 = prof ? mom_now_ms() : 0;
    auto gen_clear = q.memset(state.bucket_ns[0], 0, (size_t)NBUCKETS * sizeof(uint32_t));
    if (!async_pipeline) sycl_wait_and_throw(gen_clear, state.device);
    auto gen_scatter = submit_mix_scatter<1>(q, nullptr, (uint32_t)NUM_ENTRIES, state.bucket[0], state.bucket_ns[0],
                                             scatter_wg, state.prePow);
    if (!async_pipeline) sycl_wait_and_throw(gen_scatter, state.device);
    if (prof) {
      std::fprintf(stderr, "beamhash3 gen/mix/scatter r1: %llu ms\n", (unsigned long long)(mom_now_ms() - t_gen0));
      std::fflush(stderr);
    }

    const auto log_round = [&](const unsigned r, const uint32_t in, const uint32_t out) {
      std::fprintf(stderr, "beamhash3 round %u: in=%u out=%u%s\n", r, in, out,
                   state.mixed_count[r] > MIXED_CAP ? " (OVERFLOW)" : "");
    };
    // Rounds 1..4 collide and advance directly into the other bucket arena. Round 5 writes only the
    // compact final merged word. Each output counter remains a linear source-ID namespace for tree logs.
    auto do_round = [&](auto Rconst) {
      constexpr unsigned R = decltype(Rconst)::value;
      constexpr unsigned L = R - 1;
      constexpr unsigned CUR = L & 1u;
      constexpr unsigned NEXT = R & 1u;
      uint32_t in_count = 0;
      if (!async_pipeline) in_count = std::min<uint32_t>(state.mixed_count[L], (uint32_t)MIXED_CAP);
      if constexpr (R < NUM_ROUNDS)
        if (!cuda_layout) {
          auto clear = q.memset(state.bucket_ns[NEXT], 0, (size_t)NBUCKETS * sizeof(uint32_t));
          if (!async_fused) sycl_wait_and_throw(clear, state.device);
        }
      const uint64_t t_co = prof ? mom_now_ms() : 0;
      uint64_t t_collide_done = 0;
      if (cuda_layout) {
        // NVIDIA keeps a linear/coalesced handoff: the direct fused random wide writes regress by
        // 8--33% there. One reusable max-stride bucket and one reusable linear arena still fit in
        // 6.76 GiB, while preserving the packed source-ID representation and fused leaf generation.
        auto collide = submit_collide<R, false, false>(q, state.bucket[0], state.bucket_ns[0], state.linear_mixed,
                                                       state.mixed_count + R, state.tree[R], nullptr, nullptr, wg);
        if (async_cuda) fused_tail = collide;
        else sycl_wait_and_throw(collide, state.device);
        t_collide_done = prof ? mom_now_ms() : 0;
        if constexpr (R < NUM_ROUNDS) {
          auto clear = q.memset(state.bucket_ns[0], 0, (size_t)NBUCKETS * sizeof(uint32_t));
          if (async_cuda) fused_tail = clear;
          else sycl_wait_and_throw(clear, state.device);
          const uint32_t out_count =
              async_cuda ? (uint32_t)MIXED_CAP : std::min<uint32_t>(state.mixed_count[R], (uint32_t)MIXED_CAP);
          auto scatter =
              async_cuda
                  ? submit_mix_scatter<R + 1, true>(q, state.linear_mixed, out_count, state.bucket[0],
                                                    state.bucket_ns[0], scatter_wg, state.prePow, state.mixed_count + R)
                  : submit_mix_scatter<R + 1, false>(q, state.linear_mixed, out_count, state.bucket[0],
                                                     state.bucket_ns[0], scatter_wg, state.prePow, nullptr);
          if (async_cuda) fused_tail = scatter;
          else sycl_wait_and_throw(scatter, state.device);
        }
      } else {
        const auto submit_l0 = [&](auto l0_tag) {
          return submit_collide<R, true, decltype(l0_tag)::value>(
              q, state.bucket[CUR], state.bucket_ns[CUR], state.final_mixed, state.mixed_count + R, state.tree[R],
              R < NUM_ROUNDS ? state.bucket[NEXT] : nullptr, R < NUM_ROUNDS ? state.bucket_ns[NEXT] : nullptr, wg);
        };
        auto collide = level_zero_layout ? submit_l0(std::true_type{}) : submit_l0(std::false_type{});
        if (async_fused) fused_tail = collide;
        else sycl_wait_and_throw(collide, state.device);
      }
      if (!async_pipeline && (prof || log)) {
        const uint32_t out = std::min<uint32_t>(state.mixed_count[R], (uint32_t)MIXED_CAP);
        if (prof) {
          const uint64_t t_end = mom_now_ms();
          // Peak input-bucket demand (bucket_ns keeps counting past NSLOTS) -> NSLOTS sizing headroom.
          uint32_t maxns = 0;
          {
            std::vector<uint32_t> ns(NBUCKETS);
            MomSyclHostTransferGuard bucket_count_transfer(q, "beamhash3 bucket count readback");
            sycl_wait_and_throw(
                q.memcpy(ns.data(), state.bucket_ns[cuda_layout ? 0 : CUR], (size_t)NBUCKETS * sizeof(uint32_t)),
                state.device);
            for (uint32_t v : ns)
              if (v > maxns) maxns = v;
          }
          if (cuda_layout) {
            std::fprintf(stderr,
                         "beamhash3 round %u: in=%u out=%u  collide=%llu ms scatter=%llu ms  "
                         "maxbucket=%u/%u%s\n",
                         R, in_count, out, (unsigned long long)(t_collide_done - t_co),
                         (unsigned long long)(t_end - t_collide_done), maxns, (unsigned)NSLOTS,
                         state.mixed_count[R] > MIXED_CAP ? " (OVERFLOW)" : "");
          } else {
            std::fprintf(stderr, "beamhash3 round %u: in=%u out=%u  collide/advance=%llu ms  maxbucket=%u/%u%s\n", R,
                         in_count, out, (unsigned long long)(t_end - t_co), maxns, (unsigned)NSLOTS,
                         state.mixed_count[R] > MIXED_CAP ? " (OVERFLOW)" : "");
          }
        } else {
          log_round(R, in_count, out);
        }
        std::fflush(stderr);
      }
    };
    do_round(std::integral_constant<unsigned, 1>{});
    do_round(std::integral_constant<unsigned, 2>{});
    do_round(std::integral_constant<unsigned, 3>{});
    do_round(std::integral_constant<unsigned, 4>{});
    do_round(std::integral_constant<unsigned, 5>{});
    // mixed_count[5] is shared USM; complete the queued chain before the host sizes the final launch.
    if (async_pipeline) sycl_wait_and_throw(fused_tail, state.device);
    if (async_pipeline && log) {
      for (unsigned R = 1; R <= NUM_ROUNDS; ++R)
        log_round(R, std::min<uint32_t>(state.mixed_count[R - 1], (uint32_t)MIXED_CAP),
                  std::min<uint32_t>(state.mixed_count[R], (uint32_t)MIXED_CAP));
      std::fflush(stderr);
    }

    // Final: level-5 survivors with merged 24-bit == 0 -> walk tree -> 32 distinct leaf indices.
    // (Leaf index == level-0 slot; recovery needs only the tree[] logs.)
    BeamLevels lv;
    for (unsigned L = 0; L <= NUM_ROUNDS; ++L) lv.tree[L] = state.tree[L];
    const uint32_t fin_count = std::min<uint32_t>(state.mixed_count[NUM_ROUNDS], (uint32_t)MIXED_CAP);
    sycl_wait_and_throw(submit_final(q, cuda_layout ? state.linear_mixed : state.final_mixed, fin_count, lv, state.cand,
                                     state.cand_count, State::CAND_CAP),
                        state.device);
  }

  const uint32_t cand_count = std::min<uint32_t>(*cand_count_src, State::CAND_CAP);
  if (log) {
    std::fprintf(stderr, "beamhash3 candidates=%u (%llu ms)\n", cand_count,
                 (unsigned long long)(mom_now_ms() - t_start));
    std::fflush(stderr);
  }

  // ---- Host recovery: each candidate's 32 leaf indices -> CompressArray(25) -> 100 bytes; append the
  // 4-byte extranonce (the blob's last 4 bytes) to form the 104-byte solution. De-dup distinct. ----
  int n_solutions = 0;
  size_t distinct_count = 0;
  if (cand_count) {
    std::vector<BeamCandidate> cand_h(cand_count);
    if (cand_host) std::memcpy(cand_h.data(), cand_host, cand_count * sizeof(BeamCandidate));
    else sycl_wait_and_throw(q.memcpy(cand_h.data(), state.cand, cand_count * sizeof(BeamCandidate)), state.device);

    const uint8_t* extranonce = input + PREWORK_BYTES + NONCE_BYTES; // 4 bytes

    std::vector<std::array<uint8_t, 104>> seen;
    for (uint32_t ci = 0; ci < cand_count; ++ci) {
      const uint32_t* leaves = cand_h[ci].leaves;
      // Defensive: the device already filtered repeated leaves.
      if (!mom_equihash::pow::leaves_distinct(leaves, NUM_LEAVES)) continue;
      std::array<uint8_t, 104> sol{};
      compress_indices(leaves, sol.data());
      std::memcpy(sol.data() + 100, extranonce, 4);
      seen.push_back(sol);
    }
    std::sort(seen.begin(), seen.end());
    seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
    distinct_count = seen.size();

    // Mining submits only distinct proofs whose SHA-256 meets the packed Beam network difficulty.
    // The is_test SOLVE path keeps every distinct solution so the offline checker can assert the known
    // proof is present regardless of difficulty; benchmarks report the distinct count as Sol/s.
    // The packed int32 difficulty is carried in the low 4 bytes of the 32-byte big-endian target.
    const uint32_t packed = target ? (((uint32_t)target[28] << 24) | ((uint32_t)target[29] << 16) |
                                      ((uint32_t)target[30] << 8) | (uint32_t)target[31])
                                   : 0;
    // MOM_BEAMHASH3_FORCE_SUBMIT: bypass the difficulty filter and emit the single best (lowest-hash)
    // distinct solution. A debug aid to exercise the live JSON-RPC `solution` submit ABI end-to-end on
    // a hard network difficulty (the pool will low-diff-reject it, which still proves the wire path).
    static const bool force_submit = mom_env_flag("MOM_BEAMHASH3_FORCE_SUBMIT").value_or(false);
    const uint8_t* forced = nullptr;
    if (force_submit && !is_test && !is_benchmark && !seen.empty()) {
      size_t best = 0;
      uint8_t best_h[32];
      mom_equihash::pow::sha256(seen[0].data(), 104, best_h);
      for (size_t i = 1; i < seen.size(); ++i) {
        uint8_t h[32];
        mom_equihash::pow::sha256(seen[i].data(), 104, h);
        if (std::memcmp(h, best_h, 32) < 0) {
          std::memcpy(best_h, h, 32);
          best = i;
        }
      }
      forced = seen[best].data();
    }
    n_solutions = static_cast<int>(mom_equihash::pow::pack_solutions(
        seen, 104, SMALL_BLOB_SOL_LEN, forced != nullptr, solution_out, [&](const auto& proof) -> const uint8_t* {
      if (forced) return proof.data() == forced ? forced : nullptr;
      if (is_test || is_benchmark || packed == 0) return proof.data();
      uint8_t digest[32];
      mom_equihash::pow::sha256(proof.data(), proof.size(), digest);
      return beam_target_reached(digest, packed) ? proof.data() : nullptr;
    }));
    if (log) {
      std::fprintf(stderr, "beamhash3 emitted solutions=%d (of %zu distinct):\n", n_solutions, distinct_count);
      mom_equihash::pow::log_solutions(solution_out, 104);
    }
  }

  if (log) {
    std::fprintf(stderr, "beamhash3 solve done (%llu ms, %d solutions, %zu distinct)\n",
                 (unsigned long long)(mom_now_ms() - t_start), n_solutions, distinct_count);
    std::fflush(stderr);
  }

  // Bench and mining report distinct proofs (Sol/s); mining submits the solution_out[0] payload.
  if (is_test) return n_solutions > 0 ? 1 : 0;
  return (int)distinct_count;
}
