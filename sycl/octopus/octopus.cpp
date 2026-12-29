// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
// Portable SYCL implementation of Conflux's Octopus proof of work.
//
// The input is the 32-byte Keccak-256 problem hash followed by an 8-byte LE nonce,
// matching the etchash-style GPU ABI.  The consensus details intentionally mirror
// tests/reference/octopus-conflux.cpp. Portable tests use the light cache; explicit native-vector
// coverage requires the full DAG and rejects native fallback only on capability-positive devices.
//
// Performance/portability notes:
// - Matrix execution depends on the device. Intel uses XMX/ESIMD, NVIDIA uses inline tensor operations
//   or SM 6.1 DP4A, and AMD uses gfx11/gfx12 WMMA or packed dots. Unsupported devices retain portable SYCL.
// - Match the DAG finish to the GPU. The Volta wide walk uses 16 lanes instead of the usual four.
// - AMD runs one persistent kernel (amd-walk.hip.inc) on gfx12, on gfx11 with the 1,536-entry register file (Navi
//   31/32, Strix Halo) and on wave32 GPUs with packed int8 dot products: the waves that walk the DAG for one batch run
//   the next batch's polynomial products in the walk's page-load latency. Separate make_a, GEMM and finish kernels
//   overlapped poorly; RX 9060 XT 32.84 -> 36.31 MH/s, the walk alone 38.43 (98% of the same-board page-read rate);
//   RX 7900 XT 61.73 -> 63.26. The three-kernel pipeline (six products fused into one normalized matrix, WMMA or
//   packed int8 dot GEMM) remains the fallback and the route of the other gfx11 parts.
// - On gfx1030 the split kernel passes five-plane products through LDS from producer waves to walkers.
// - Linux Battlemage can run a persistent search. The staged Intel path uses XMX for the field products
//   and ESIMD for Keccak and the DAG mix. Width-8 devices use smaller tiles to limit register pressure.

#include "../lib-internal.h"
#if defined(OCTOPUS_ESIMD)
#include "../intel-dpas.h"
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define MOM_OCTOPUS_INTEL_LARGE_GRF 1
#endif
#endif
#if defined(MOM_SYCL_HAS_HIP)
#include "../hiprtc-api.h"
#endif

#include <atomic>

#include "../nvidia-features.h"
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
#include "../nvidia-dot.h"
#include "../nvidia-matrix.h"
#endif
#include "../pow-hits.h"
#include "../pow-intensity.h"
#include "../pow-target.h"
#include "validation.h"
#include "../etchash/ethash.h"

namespace mom_octopus {

#include "device.inc"
// The host restarts the hashrate window on a new epoch by this length.
static_assert(EPOCH_LENGTH == mom::job_boundary::OCTOPUS_EPOCH_LENGTH);

#include "search.inc"

#include "state.inc"

// Release device state before the compiler runtime unloads without escaping exceptions.
void octopus_cleanup_states() noexcept { clearPersistentDeviceStates<State>("octopus"); }

} // namespace mom_octopus

using namespace mom_octopus;

// Validate work, serialize per-device resources, and dispatch one batch; only a found share updates outputs.
int octopus(unsigned generation, uint32_t height, const uint8_t* input, unsigned input_size, uint8_t* output, uint8_t*,
            uint64_t* nonce, const uint8_t* target, const uint8_t* next_nonce_le, unsigned intensity, bool is_test,
            bool is_benchmark, const std::string& dev_str) {
  if (!input || !output || !nonce || input_size < HASH_LEN + sizeof(uint64_t) || !intensity)
    throw std::string("octopus requires input, output, nonce, a 32-byte problem hash with an "
                      "8-byte nonce, and nonzero intensity");
  if (!is_test && !target) throw std::string("octopus requires a target outside test mode");
  const uint64_t start_nonce = load64_le_dev(input + HASH_LEN);
  if (static_cast<uint64_t>(intensity) - 1 > std::numeric_limits<uint64_t>::max() - start_nonce)
    throw std::string("octopus nonce range exceeds uint64 max");
  uint64_t next_start_nonce = 0;
  bool has_next_nonce = false;
  if (!is_test && next_nonce_le) {
    next_start_nonce = load64_le_dev(next_nonce_le);
    has_next_nonce = static_cast<uint64_t>(intensity) - 1 <= std::numeric_limits<uint64_t>::max() - next_start_nonce;
  }
  const uint32_t next_epoch = height / EPOCH_LENGTH;
  // MOM_OCTOPUS_SCALAR keeps the original one-nonce kernel available as a correctness oracle.
  const bool scalar = mom_env_flag("MOM_OCTOPUS_SCALAR").value_or(false);
  State& state = persistentDeviceState<State>(dev_str);
  std::lock_guard<std::mutex> lock(state.mutex);
#ifdef MOM_OCTOPUS_HAS_SYCL_NATIVE
  // Drain any carried head slice before touching epoch, DAG, points, header, or target buffers.
  if (!state.sycl_native.matches_carry(generation, next_epoch, input, target, start_nonce, intensity, is_test,
                                       is_benchmark, scalar))
    state.sycl_native.drain(state.device);
#else
  (void)generation;
  (void)next_start_nonce;
  (void)has_next_nonce;
#endif
  state.ensure_epoch(next_epoch, !is_benchmark, is_test);
  const bool header_changed = state.ensure_points(input);
  const bool target_changed =
      target && (!state.target_ready || std::memcmp(state.target_copy.data(), target, HASH_LEN));
#ifdef MOM_OCTOPUS_HAS_SYCL_NATIVE
  sycl::event input_copy_event;
  bool has_input_copy_event = false;
#endif
  try {
    MomSyclHostTransferGuard host_transfers(state.queue, "octopus host transfers");
    if (state.shared_io) {
      if (header_changed) std::memcpy(state.header, input, HASH_LEN);
      if (target_changed) std::memcpy(state.target, target, HASH_LEN);
    } else {
      if (header_changed) {
#ifdef MOM_OCTOPUS_HAS_SYCL_NATIVE
        input_copy_event = state.queue.memcpy(state.header, input, HASH_LEN);
        has_input_copy_event = true;
#else
        state.queue.memcpy(state.header, input, HASH_LEN);
#endif
      }
      if (target_changed) {
#ifdef MOM_OCTOPUS_HAS_SYCL_NATIVE
        input_copy_event = state.queue.memcpy(state.target, target, HASH_LEN);
        has_input_copy_event = true;
#else
        state.queue.memcpy(state.target, target, HASH_LEN);
#endif
      }
    }
    if (target_changed) {
      std::memcpy(state.target_copy.data(), target, HASH_LEN);
      state.target_ready = true;
    }
#ifdef MOM_OCTOPUS_HAS_SYCL_NATIVE
    // Cross-call carry leaves next-batch kernels active across the return boundary. Never touch
    // managed USM (state.result) on the host while carried kernels run: Windows CUDA enforces
    // concurrentManagedAccess == 0 and raises STATUS_IN_PAGE_ERROR (0xC0000006).
    Result host_result{};
    if (!state.sycl_native.has_carry()) std::memset(state.result, 0, sizeof(*state.result));
#else
    std::memset(state.result, 0, sizeof(*state.result));
#endif
    const FastModData cache_mod = make_fast_mod_data(state.cache_nodes);
    const FastModData page_mod = make_fast_mod_data(dataset_size(state.epoch) / 256);
#if !defined(MOM_SYCL_PORTABLE_OPENCL)
    const auto subgroup_sizes = state.device.get_info<sycl::info::device::sub_group_sizes>();
    // Older HIP GPUs can use wave64; their fallback must not launch a wave32-only kernel.
    const bool subgroup_32 = mom_is_cuda(state.device) ||
                             std::find(subgroup_sizes.begin(), subgroup_sizes.end(), 32u) != subgroup_sizes.end();
#endif
    bool searched = false;
    // Tests may require the native matrix route (MOM_OCTOPUS_TEST_NATIVE) or the full DAG
    // (MOM_OCTOPUS_TEST_FULL_DAG); test_path_failure() rejects a run that took another route.
    const bool prove_native = is_test && mom_env_flag("MOM_OCTOPUS_TEST_NATIVE").value_or(false);
    bool native_supported = false;
#ifdef MOM_OCTOPUS_HAS_SYCL_NATIVE
    // Qualify hardware before a failed native launch can invalidate queue/interop queries. JIT
    // availability is deliberately not part of this predicate: supported-device failures must fail.
    if (prove_native) native_supported = native_matrix_supported(state.queue);
    const bool sycl_native_device =
#ifdef OCTOPUS_ESIMD
        sycl_is_level_zero_gpu(state.device) && state.device.has(sycl::aspect::ext_intel_matrix);
#else
        mom_is_cuda(state.device) || mom_is_hip(state.device);
#endif
    // Native matrix search is opt-in; compiler-policy.js sets MOM_OCTOPUS_SYCL_NATIVE per route.
    if (mom_env_flag("MOM_OCTOPUS_SYCL_NATIVE").value_or(false) && state.full_dag && sycl_native_device && !scalar) {
      if (has_input_copy_event) sycl_wait_and_throw(input_copy_event, state.device);
      searched = state.sycl_native.search(state.queue, state.header, state.dag, page_mod, state.points,
                                          state.points_version, start_nonce, intensity, state.target, state.result,
                                          is_test, generation, next_epoch, input, target, has_next_nonce,
                                          next_start_nonce, is_benchmark, &host_result);
      if (!searched) std::memset(state.result, 0, sizeof(*state.result));
    } else if (state.sycl_native.has_carry()) {
      state.sycl_native.drain(state.device);
      std::memset(state.result, 0, sizeof(*state.result));
    }
#endif
    const auto validation_failure =
        mom_octopus::test_path_failure(is_test && mom_env_flag("MOM_OCTOPUS_TEST_FULL_DAG").value_or(false),
                                       state.full_dag, prove_native, native_supported, searched);
    if (validation_failure == mom_octopus::TestPathFailure::full_dag) throw state.full_dag_refusal();
    if (validation_failure == mom_octopus::TestPathFailure::native)
      throw std::string("Octopus SYCL-native full-DAG validation could not run");
    if (!searched && state.full_dag) {
      if (scalar) {
        sycl_wait_and_throw(search_scalar<true>(state.queue, state.header, state.cache, cache_mod, state.dag, page_mod,
                                                start_nonce, intensity, state.target, state.result, is_test),
                            state.device);
#if !defined(MOM_SYCL_PORTABLE_OPENCL)
      } else if (subgroup_32) {
        sycl_wait_and_throw(search_cooperative(state.queue, state.header, state.dag, page_mod, state.points,
                                               start_nonce, intensity, state.target, state.result, is_test),
                            state.device);
#endif
      } else {
        sycl_wait_and_throw(search_batched<true>(state.queue, state.header, state.cache, cache_mod, state.dag, page_mod,
                                                 state.points, start_nonce, intensity, state.target, state.result,
                                                 is_test),
                            state.device);
      }
    } else if (!searched) {
      if (scalar) {
        sycl_wait_and_throw(search_scalar<false>(state.queue, state.header, state.cache, cache_mod, nullptr, page_mod,
                                                 start_nonce, intensity, state.target, state.result, is_test),
                            state.device);
      } else {
        sycl_wait_and_throw(search_batched<false>(state.queue, state.header, state.cache, cache_mod, nullptr, page_mod,
                                                  state.points, start_nonce, intensity, state.target, state.result,
                                                  is_test),
                            state.device);
      }
    }
#ifdef MOM_OCTOPUS_HAS_SYCL_NATIVE
    return mom_take_pow_hits(searched ? host_result : *state.result, output, nonce);
#else
    return mom_take_pow_hits(*state.result, output, nonce);
#endif
  } catch (...) {
    // A failed upload must not make a same-header retry skip its header or target copy.
    state.points_ready = state.target_ready = false;
    throw;
  }
}

void octopus_drain(unsigned generation, const std::string& dev_str) {
#ifdef MOM_OCTOPUS_HAS_SYCL_NATIVE
  State& state = persistentDeviceState<State>(dev_str);
  std::lock_guard<std::mutex> lock(state.mutex);
  state.sycl_native.drain_generation(generation, state.device);
#else
  (void)generation;
  (void)dev_str;
#endif
}
