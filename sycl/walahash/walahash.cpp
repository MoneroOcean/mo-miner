// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream> WagLayla WalaHash: BLAKE3 -> SHA3-256 ->
// HeavyHash matrix -> BLAKE3.
//
// Production paths use Intel ESIMD/XMX, NVIDIA NVPTX DP4A with fixed-hash fusion at workgroup 128, on gfx12 and gfx11
// AMD one runtime-compiled HIP kernel for the whole hash with the matrix mix on WMMA (hip-hash.inc; if it is
// unavailable, a split32 fixed-hash prehash, the HIP WMMA mix of amd-wmma.inc and a finalize at workgroup 256), and on
// other HIP GPUs the fused kernel with split32 fixed hashes at workgroup 128. Replicated A/B measurements on an RTX
// 5060 Ti are 888.61 MH/s for fixed-fused DP4A versus 625.08 generic fused and 221--229 staged; an RX 9060 XT reaches
// 769.41 MH/s on Linux and 744.02 MH/s on Windows with the single HIP kernel, against about 670 / 658 with the staged
// prehash, WMMA mix and finalize (the mix was DRAM-bound on two 32-byte per-nonce buffers) and 497.35 partial64, and
// run as gfx1100 (no WMMA) 435.6 MH/s fixed-fused versus 340.6 for the byte-wise generic kernel.
// The fixed-size BLAKE3 specialization captures the nonce-invariant first-block chaining value;
// split32 Keccak's lane-complement form reduces dependency-heavy chi operations on gfx12. Xe2 instead reaches 628.30
// MH/s with standard chi and sycl::rotate, versus 539.92 for lane-complement chi and 547.17 when the standard form uses
// the shared rotate wrapper. Explicit NVPTX DP4A and gfx12 WMMA match their compiler/hardware matrix instructions.
// Devices without a retained native path use the exact portable SYCL implementation.

#include <sycl/sycl.hpp>

#if defined(MOM_SYCL_HAS_HIP)
#include <hip/hip_runtime_api.h>
#include "../hiprtc-api.h"
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "../lib-internal.h"
#include "../pow-hits.h"
#include "../pow-target.h"
#include "../nvidia-features.h"
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
#include "../nvidia-dot.h"
#endif
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
#include <hipSYCL/sycl/jit.hpp>
#include "../amd-features.h"
#endif
#include "../../native/job-boundary.h"
#if defined(WALAHASH_ESIMD)
#include "../intel-dpas.h"
#elif !defined(MOM_SYCL_ADAPTIVECPP)
#include <sycl/ext/oneapi/dot_product.hpp>
#endif

namespace mom_walahash {

#include "device.inc"

#include "state.inc"

// Release device state before the compiler runtime unloads without escaping exceptions.
void walahash_cleanup_states() noexcept { clearPersistentDeviceStates<State>("walahash"); }

#include "search.inc"

} // namespace mom_walahash

using namespace mom_walahash;
// Validate the fixed header, serialize device buffers, and search one nonce batch on the selected backend.
int walahash(unsigned, uint32_t, const uint8_t* input, unsigned input_size, uint8_t* output, uint8_t*, uint64_t* pnonce,
             const uint8_t* target, const uint8_t*, unsigned intensity, bool is_test, bool, const std::string& dev) {
  if (!input || !output || !pnonce || !target || input_size != 80 || !intensity)
    throw std::string("walahash requires input, output, nonce, target, an 80-byte header, and nonzero intensity");
  if (!mom::job_boundary::padded_u32_range_fits(intensity, 256)) throw std::string("WalaHash intensity is too large");
  State& state = persistentDeviceState<State>(dev);
  std::lock_guard<std::mutex> lock(state.mutex);
  MomSyclHostTransferGuard host_transfers(state.queue, "walahash host transfers");
  state.queue.memcpy(state.input, input, 72);
#if defined(WALAHASH_ESIMD) || defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA) || \
    defined(MOM_SYCL_HAS_HIP)
  b3_first_block_cv(state.prehash_cv, input);
#endif
  state.queue.memcpy(state.target, target, 32);
  // compiler-policy.js sets MOM_WALAHASH_SYCL_NATIVE per backend route; standalone runs default on.
  bool native = mom_env_flag("MOM_WALAHASH_SYCL_NATIVE").value_or(true);
#ifdef MOM_SYCL_HAS_CUDA
  // Native=true selects DP4A even in the non-fixed-hash kernel. Gate both dispatches together.
  if (mom_is_cuda(state.device) && !mom::nvidia::has_dp4a(state.cuda_sm)) native = false;
#endif
#ifdef WALAHASH_ESIMD
  const bool intel_fast = native && supportsEsimd(state.device);
  if (intel_fast) state.ensure(intensity);
#endif
  unsigned fused_work_group = sycl_default_workgroup(state.device, {32, 64, 128, 256}, 256);
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  // Fixed hashes need only integer math; AdaptiveCpp independently gates DP4A at JIT target reflection.
  // Validation knob: fail instead of silently using the generic kernel.
  const bool cuda_require = mom_env_flag("MOM_WALAHASH_CUDA_REQUIRE").value_or(false);
  const bool cuda_device = state.device.is_gpu() && mom_is_cuda(state.device);
  const bool cuda_fast = native && cuda_device && sycl_workgroup_fits(state.device, 128);
  if (cuda_require && !cuda_fast) throw std::string("WalaHash CUDA fixed-hash path required but unavailable");
#endif
#ifdef MOM_SYCL_HAS_HIP
  // gfx12 and gfx11 hash each nonce in one HIP kernel; if that kernel is unavailable they keep the staged WMMA mix.
  // Diagnostic: MOM_WALAHASH_AMD_HASH=0 keeps the staged mix, for a comparison of the two routes in one binary.
  const bool amd_hash =
      native && mom_env_flag("MOM_WALAHASH_AMD_HASH").value_or(true) && state.amd_hash.ensure(state.queue);
  const bool amd_fast =
      !amd_hash && native && sycl_workgroup_fits(state.device, 256) && state.amd_wmma.ensure(state.queue);
  // Validation knob: fail instead of silently using the generic kernel.
  if (mom_env_flag("MOM_WALAHASH_AMD_WMMA_REQUIRE").value_or(false) && !amd_hash && !amd_fast)
    throw std::string("WalaHash AMD WMMA required but unavailable");
  if (amd_fast) state.ensure(intensity);
#endif
#ifdef MOM_SYCL_HAS_HIP
  // The fused kernel's packed form (search.inc, AmdPacked) takes its own matrix layout; the other routes read the bytes.
  const bool amd_packed = native && !amd_hash && !amd_fast && mom_is_hip(state.device) && state.walahash_amd_packed();
#endif
  if (!state.matrix_ready || std::memcmp(state.matrix_seed, input, 32)) {
    state.matrix_ready = false;
    uint8_t matrix[4096];
    // Keep this branch-local source alive if a runtime accepts the copy and then throws before
    // returning its event; the outer guard is destroyed after this array during unwinding.
    MomSyclHostTransferGuard matrix_transfers(state.queue, "walahash matrix upload");
    make_matrix(input, matrix);
#ifdef MOM_SYCL_HAS_HIP
    if (amd_packed) {
      uint32_t packed[512];
      MomSyclHostTransferGuard packed_transfers(state.queue, "walahash packed matrix upload");
      walahash_pack_matrix(matrix, packed);
      sycl_wait_and_throw(state.queue.memcpy(state.matrix, packed, sizeof(packed)), state.device);
    } else
#endif
#ifdef WALAHASH_ESIMD
    if (intel_fast) {
      uint8_t tiled[4096];
      // The tiled source has the same accepted-copy/throw boundary on the ESIMD path.
      MomSyclHostTransferGuard tiled_transfers(state.queue, "walahash tiled matrix upload");
      for (unsigned r = 0; r < 64; ++r)
        for (unsigned k = 0; k < 64; ++k)
          tiled[((r >> 3) * 2 + (k >> 5)) * 256 + (r & 7) * 32 + (k & 31)] = matrix[r * 64 + k];
      sycl_wait_and_throw(state.queue.memcpy(state.matrix, tiled, sizeof(tiled)), state.device);
    } else
#endif
      sycl_wait_and_throw(state.queue.memcpy(state.matrix, matrix, sizeof(matrix)), state.device);
    std::memcpy(state.matrix_seed, input, 32);
    state.matrix_ready = true;
  }
  state.queue.memset(state.result, 0, sizeof(PowHits<>));
  sycl::event search_event;
  bool dispatched = false;
#ifdef WALAHASH_ESIMD
  if (intel_fast) {
    const unsigned width = mom::intel_matrix::dpas_width(state.device);
    prehash(state, *pnonce, intensity);
    if (width == 8) multiply_esimd<8>(state, intensity);
    else multiply_esimd<16>(state, intensity);
    search_event = finalize(state, *pnonce, intensity, is_test);
    dispatched = true;
  }
#endif
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  if (!dispatched && cuda_fast) {
#if defined(MOM_SYCL_HAS_CUDA)
    // Tensor-core product on SM 8.0+ (see search); diagnostic MOM_WALAHASH_MMA=0 keeps the DP4A product.
    static const bool mma = mom_env_flag("MOM_WALAHASH_MMA").value_or(true);
    if (mma && state.cuda_sm >= 80) {
#if defined(__linux__)
      if (state.cuda_sm == 120) search_event = search<true, true, true, true>(state, *pnonce, intensity, is_test, 128);
      else
#endif
        search_event = search<true, true, false, true>(state, *pnonce, intensity, is_test, 128);
    } else
#endif
#if defined(__linux__) && defined(MOM_SYCL_HAS_CUDA)
      // SM 12.0 executes the split 32-bit Keccak lanes faster on this fixed header.
      if (state.cuda_sm == 120) search_event = search<true, true, true>(state, *pnonce, intensity, is_test, 128);
      else
#endif
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
      if (mom::nvidia::walahash_shared_matrix(state.cuda_sm))
        search_event = search<true, true, false, false, true>(state, *pnonce, intensity, is_test, 128);
      else
#endif
        search_event = search<true, true>(state, *pnonce, intensity, is_test, 128);
    dispatched = true;
  }
#endif
#ifdef MOM_SYCL_HAS_HIP
  if (!dispatched && amd_hash) {
    // The kernel hashes complete 32-nonce waves; hits past the requested count are dropped below.
    search_event = walahash_amd_search(state.queue, state.amd_hash, reinterpret_cast<int8_t*>(state.matrix.get()),
                                       state.prehash_cv, input, state.target, state.result, *pnonce,
                                       mom_round_up_size(intensity, 32), is_test);
    dispatched = true;
  }
  if (!dispatched && amd_fast) {
    // WMMA consumes complete 64-sample tiles. Finalize only the real item count, but prehash and
    // mix this batch's padded tiles; capacity can exceed it after a larger earlier batch.
    const unsigned matrix_count = mom_round_up_size(intensity, 64);
    prehash_amd(state, *pnonce, matrix_count);
    walahash_amd_mix(state.queue, state.amd_wmma, reinterpret_cast<int8_t*>(state.matrix.get()), state.hashes,
                     state.mixed, matrix_count);
    search_event = finalize_amd(state, *pnonce, intensity, is_test);
    dispatched = true;
  }
#endif
  if (!dispatched && native) {
#ifdef MOM_SYCL_HAS_HIP
    // Without gfx12 WMMA, HIP keeps the fixed-size BLAKE3 and split32 Keccak forms in the fused kernel, at workgroup
    // 128 like CUDA (RX 9060 XT run as gfx1100: 431.3 at 256, 435.6 at 128; the 64-bit Keccak form 368).
    if (amd_packed)
      search_event = search<true, true, true, false, false, true>(
          state, *pnonce, intensity, is_test, sycl_workgroup_fits(state.device, 128) ? 128 : fused_work_group);
    else if (mom_is_hip(state.device))
      search_event = search<true, true, true>(state, *pnonce, intensity, is_test,
                                              sycl_workgroup_fits(state.device, 128) ? 128 : fused_work_group,
                                              state.walahash_amd_fold());
    else
#endif
      search_event = search<true, false>(state, *pnonce, intensity, is_test, fused_work_group);
    dispatched = true;
  }
  if (!dispatched) search_event = search<false, false>(state, *pnonce, intensity, is_test, fused_work_group);
  // Some runtimes busy-spin while submitting a host copy behind live kernels. Complete the GPU
  // search with the shared low-CPU wait before enqueuing the already-ready result copy.
  sycl_wait_and_throw(search_event, state.device);
  PowHits<> hits;
  MomSyclHostTransferGuard result_transfer(state.queue, "walahash result readback");
  sycl_wait_and_throw(state.queue.memcpy(&hits, state.result, sizeof(hits)), state.device);
#ifdef MOM_SYCL_HAS_HIP
  if (amd_hash) {
    uint32_t kept = 0;
    for (uint32_t i = 0; i < std::min<uint32_t>(hits.count, GPU_MAX_HITS); ++i)
      if (hits.nonce[i] - *pnonce < intensity) {
        hits.nonce[kept] = hits.nonce[i];
        std::memcpy(hits.hash[kept++], hits.hash[i], sizeof(hits.hash[i]));
      }
    hits.count = kept;
  }
#endif
  return mom_take_pow_hits(hits, output, pnonce);
}
