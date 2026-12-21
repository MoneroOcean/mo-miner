// Copyright GNU GPLv3 (c) 2023-2026 MoneroOcean <support@moneroocean.stream>
//
// PearlHash (PRL) NoisyGEMM proof-of-useful-work GPU search kernel (SYCL / Level-Zero). Per seed: counter-RNG A/B ->
// keyed-BLAKE3 commitment roots -> sparse low-rank noise -> noised int8 A'*B' XMX GEMM tiles -> per-16x16-tile
// XOR/rotl13 transcript -> keyed-BLAKE3 jackpot vs target. Current certificate V3 binds each raw Merkle root to its
// matrix dimension before the shared salted-noise chain and requires rank >= 128; older certificates are intentionally
// rejected. On a win the host builds the pool PlainProof (with raw Merkle openings) directly.
//
// A/B are never materialized (they are regenerated from the counter-RNG inside each consumer), the commitment Merkle
// tree is reduced in parallel, and the search uses a PEARLHASH_HR x PEARLHASH_NTILE register tile with
// software-pipelined B loads.

#include <sycl/sycl.hpp>
#include "../lib-internal.h"
#ifndef MOM_PEARLHASH_ESIMD_TU
// The standalone Intel ESIMD image has no CUDA host dispatch or toolkit include path.
#include "../nvidia-features.h"
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
#include "../nvidia-dot.h"
#include "../nvidia-matrix.h"
#endif
#endif
#include "../../native/job-boundary.h"
#include "../pow-intensity.h"
#include "esimd-route.h"
#if defined(MOM_SYCL_HAS_CUDA) && !defined(__SYCL_DEVICE_ONLY__) && !defined(MOM_PEARLHASH_ESIMD_TU)
#include "../cuda-api.h"
#if defined(MOM_EMBEDDED_NVRTC_HEADERS) && !defined(MOM_EMBEDDED_CUDA_IMAGES)
#include "../../native/jit-headers.h"
#include "nvrtc-headers.inc"
#endif
#endif
#if defined(MOM_SYCL_HAS_HIP)
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif
#include <hip/hip_runtime_api.h>
#include "../hiprtc-api.h"
#endif
#ifdef PEARLHASH_ESIMD
#include "../intel-dpas.h"
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>) && \
    __has_include(<sycl/ext/oneapi/experimental/enqueue_functions.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>
#define MOM_PEARLHASH_INTEL_LARGE_GRF 1
#endif
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if !defined(MOM_EMBEDDED_CUDA_IMAGES) || defined(MOM_SYCL_HAS_HIP)
#include <filesystem>
#endif
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#if defined(MOM_SYCL_HAS_HIP) || defined(MOM_SYCL_HAS_CUDA)
#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#endif
#if !defined(__SYCL_DEVICE_ONLY__) && (!defined(MOM_EMBEDDED_CUDA_IMAGES) || defined(MOM_SYCL_HAS_HIP))
#include "../jit-cache.h"
#endif

#include "claim.h"
#include "../blake3-device.inc"
#include "blake3.inc"
#include "seed.inc"

namespace mom_pearlhash {

#include "matrix.inc"

#include "tensor-search.inc"
#include "sycl-search.inc"

// NVIDIA pearlhash throughput lives entirely in the int8 Tensor Cores, reached here through the
// mma.sync path below. It is built with the intel/llvm DPC++ CUDA backend (nvptx64) -- the SAME
// DPC++ as the Intel build -- so every SYCL kernel stays unified across both GPU vendors, and the
// runtime kernel_compiler JIT that kawpow's per-period specialization relies on is available too.
#include "cuda-sycl-search.inc"

#include "esimd-search.inc"
#include "dpasw-search.inc"

#ifdef MOM_PEARLHASH_ESIMD_TU
} // namespace mom_pearlhash
#else
// Optional source-JIT kernels express native layouts through CuTe while SYCL owns preparation
// and device state. Missing tools or unsupported hardware retain the shared SYCL path; an error
// after native submission must propagate instead of retrying on a potentially faulted queue.
#include "host.inc"
#include "compact-policy.inc"

#include "cuda-jit.inc"

#include "hip-jit.inc"

#include "dispatch.inc"

// Whether discovery may default to the compact sm120a shape. Windows qualifies like Linux: its
// release embeds the compact image, and a build whose NVRTC is older than 13.3 declines here.
// Optional dependency/property failures must not hide an otherwise usable GPU.
bool compact_available(const sycl::device& device) noexcept {
#if defined(MOM_SYCL_HAS_CUDA) && !defined(__SYCL_DEVICE_ONLY__) && \
    (!defined(MOM_SYCL_ADAPTIVECPP) || defined(MOM_EMBEDDED_NVRTC_HEADERS) || defined(MOM_EMBEDDED_CUDA_IMAGES))
  try {
    return PearlHashCudaSearch::compact_available(device);
  } catch (...) { return false; }
#else
  (void)device;
  return false;
#endif
}
} // namespace mom_pearlhash

// The separate ESIMD translation unit exports kernels only; host state and entrypoints live here.
using namespace mom_pearlhash;

#include "state.inc"

#if defined(MOM_PEARLHASH_HAS_V4)
#include <cmath>
#include <condition_variable>
#include <deque>
#include "v4.h"
#include "v4-host.inc"
#include "v4-kernels.inc"
#include "v4-search.h"
#include "v4-dispatch.inc"
#endif

namespace {
// Route admission owns backend/capability/shape checks; SYCL vendor IDs are not consistently PCI
// IDs (AdaptiveCpp HIP reports 1022). Keep the older F16/F32 route on reference bytes:
// positive cumulative dots can exceed its exact-integer range, even while fitting signed int32.
static bool pearlhash_positive_inputs(const sycl::device& device, const bool native_int8_route, const int k) {
  constexpr uint64_t max_positive_operand = 127;
  const bool int32_dot_bound = k > 0 && static_cast<uint64_t>(k) * max_positive_operand * max_positive_operand <=
                                            static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  return device.is_gpu() && native_int8_route && int32_dot_bound;
}
} // namespace

namespace {
// MOM_PEARLHASH_CHK diagnostics. A benchmark job carries no target, so nothing wins and the checksum lines cannot show
// winners: MOM_PEARLHASH_CHK_TARGET (64 hexadecimal digits, big-endian) lends such a job a search target. A job that
// has a target keeps it.
static bool pearlhash_checksum_target(uint8_t target_le[32]) {
  static const std::optional<std::array<uint8_t, 32>> lent = []() -> std::optional<std::array<uint8_t, 32>> {
    const char* const text = std::getenv("MOM_PEARLHASH_CHK_TARGET");
    if (!text || std::strlen(text) != 64 || !mom_env_flag("MOM_PEARLHASH_CHK").value_or(false)) return std::nullopt;
    std::array<uint8_t, 32> bytes{};
    for (int i = 0; i < 64; ++i) {
      const char c = text[i];
      const int digit = c >= '0' && c <= '9'   ? c - '0'
                        : c >= 'a' && c <= 'f' ? c - 'a' + 10
                        : c >= 'A' && c <= 'F' ? c - 'A' + 10
                                               : -1;
      if (digit < 0) return std::nullopt;
      bytes[static_cast<size_t>(31 - i / 2)] |= static_cast<uint8_t>(digit << (i % 2 ? 0 : 4));
    }
    return bytes;
  }();
  if (!lent) return false;
  for (int i = 0; i < 32; ++i)
    if (target_le[i]) return false;
  std::memcpy(target_le, lent->data(), 32);
  return true;
}

// Build every kept winner's claim at once, so that pearlhash_claim() prints its proof digest even in a benchmark,
// whose claims the core never asks for.
static void pearlhash_checksum_claims(const int winners) {
  uint8_t jackpot[32];
  uint32_t adjustment_factor = 0;
  for (int i = 0; i < winners; ++i) (void)pearlhash_claim(static_cast<unsigned>(i), jackpot, &adjustment_factor);
}

inline std::array<uint8_t, 32> pearlhash_key_array(const uint8_t* const raw) {
  std::array<uint8_t, 32> key{};
  std::copy(raw, raw + 32, key.begin());
  return key;
}
} // namespace

// Release device owners in runtime-safe order, retaining only the documented Windows CPU ICD exception.
void pearlhash_cleanup_states() noexcept {
#if defined(_WIN32)
  // Intel's standalone Windows CPU OpenCL ICD can fault after a successful PearlHash result while
  // DPC++ destroys this algorithm's shared-USM allocation/queue graph. The state registry itself
  // is deliberately heap-owned and has no process-exit destructor, so retain only CPU states and
  // let process teardown reclaim them. Discrete GPU states still require ordered cleanup (notably
  // AdaptiveCpp/CUDA, which otherwise reports cudaErrorCudartUnloading) and are erased normally.
  clearPersistentDeviceStates<State>("pearlhash",
                                     [](const auto& entry) { return !entry.second->queue.get_device().is_cpu(); });
#else
  clearPersistentDeviceStates<State>("pearlhash");
#endif
#if defined(MOM_PEARLHASH_HAS_V4)
  clearPersistentDeviceStates<pearlhash_v4::DeviceState>("pearlhash v4");
#endif
}

// One seeded NoisyGEMM attempt per call (seed = *pseed). Returns 1 on a winning tile, writes the
// winning seed back to *pseed, and captures its immutable claim. intensity = M.
int pearlhash(const unsigned job_ref, const uint32_t, const uint8_t* const input, const unsigned input_size,
              uint8_t* const, uint64_t* const pseed, const uint8_t* const target, const unsigned intensity,
              const bool is_test, const bool, const std::string& dev_str, const std::string& backend,
              const unsigned requested_n, const unsigned requested_k, const unsigned requested_rank,
              const unsigned cert_version, const uint8_t* const base_target) {
  // Even a rejected next call must not leave the previous seed's claims available.
  g_pf.count = 0;
  g_pf.leaves_a.clear();
  g_pf.leaves_b.clear();
  if (!input || !pseed || input_size < 76) throw std::string("Bad PearlHash input length (need 76-byte header)");
  if (!is_test && !target) throw std::string("PearlHash target is required outside test mode");
  constexpr unsigned max_dimension = static_cast<unsigned>(std::numeric_limits<int>::max());
  if (intensity > max_dimension || requested_n > max_dimension || requested_k > max_dimension ||
      requested_rank > max_dimension)
    throw std::string("PearlHash dimensions exceed 32-bit kernel indexing");
  if (cert_version == 4) {
#if defined(MOM_PEARLHASH_HAS_V4)
    return pearlhash_v4::mine(input, input_size, pseed, target, base_target, intensity, requested_n, requested_k,
                              requested_rank, dev_str);
#else
    throw std::string("PearlHash V4 unsupported: this worker has no FP8 route");
#endif
  }
  const int k = static_cast<int>(requested_k);
  const int rank = static_cast<int>(requested_rank);
  if (cert_version != 3) throw std::string("Unsupported PearlHash certificate version");
  if (rank < 128) throw std::string("PearlHash certificate V3 requires rank >= 128");
  // M arrives as the worker's explicit primary tuning value; N can be selected independently. The native
  // HIP test square lets the native-vs-SYCL checksum comparison cover production tile mapping without
  // making CPU tests expensive. An M beyond int range fails the shape check below.
  const int m = static_cast<int>(mom::job_boundary::pearlhash_effective_m(is_test, backend == "native", intensity));
  const int n = is_test ? m : static_cast<int>(requested_n);
  if (!mom::job_boundary::valid_pearlhash_shape(static_cast<uint64_t>(m), static_cast<uint64_t>(n),
                                                static_cast<uint64_t>(k), static_cast<uint64_t>(rank)))
    throw std::string("Invalid PearlHash M/N/K/rank profile");
  (void)pearlhash_attempt_hashes(intensity, requested_n, requested_k, requested_rank);

  // Device state is acquired only after all input/profile validation. Once the state is valid, clear
  // the prior fixed-B snapshot before any route, allocation, producer, or proof operation can throw.
  State& st = persistentDeviceState<State>(dev_str);
  std::lock_guard<std::mutex> lock(st.mutex);
  const bool prior_fixed_b_valid = st.fixed_b_valid;
  const uint32_t prior_fixed_b_seed = st.fixed_b_seed;
  st.fixed_b_valid = false;

  const bool native_requested = backend == "auto" || backend == "native";
  std::string hip_reason, cuda_reason;
  const bool hip_device = native_requested && PearlHashHipSearch::supports(st.queue, &hip_reason);
  const bool cuda_device = native_requested && PearlHashCudaSearch::supports(st.queue, &cuda_reason);
  const bool hip_jit = hip_device && PearlHashHipSearch::supports_shape(m, n, k, rank);
  const bool cuda_jit = cuda_device && PearlHashCudaSearch::supports_shape(m, n, k, rank);
  if (hip_device && !hip_jit) hip_reason = "the selected PearlHash profile requires the shared SYCL path";
  if (cuda_device && !cuda_jit) cuda_reason = "the selected PearlHash profile requires the shared SYCL path";
  if (native_requested && !hip_jit && !cuda_jit && !st.native_notice) {
    st.native_notice = true;
    std::fprintf(stderr, "PearlHash native backend unavailable, using SYCL: %s\n",
                 (mom_is_cuda(st.queue.get_device()) ? cuda_reason : hip_reason).c_str());
  }
  st.ensure(m, n, k, rank, hip_jit, cuda_jit);
  sycl::queue& q = st.queue;
  Buffers& b = st.b;
  // Preflight only the already-admitted native route. This makes a failed JIT fall back with
  // reference bytes, while the mode remains a scalar in Buffers for every producer/consumer.
  bool native_int8_route = false, cuda_native_int8_route = false;
#if defined(MOM_SYCL_HAS_HIP)
  if (hip_jit) native_int8_route = st.hip.ensure(q, b, m, n, k, rank);
#endif
#if defined(MOM_SYCL_HAS_CUDA)
  if (!native_int8_route && cuda_jit) cuda_native_int8_route = st.cuda.ensure(q, b, m, n, k, rank);
#endif
  native_int8_route = native_int8_route || cuda_native_int8_route;
  // The pair kernel is the rank-128 native CUDA candidate. A JIT decline leaves this false before roots/noise/key
  // derivation, so the existing contiguous path remains the complete fallback with its original protocol bytes.
  const bool compact_mode = cuda_native_int8_route && st.cuda.compact;
  // A declined compiler must leave the portable key, target and proof geometry
  // intact. Never carry the compact pattern across an unavailable JIT route.
  const bool pair_dist8 = cuda_native_int8_route && rank == 128 && (k == 8192 || compact_mode);
  [[maybe_unused]] const bool tuned_sycl = native_requested || backend == "sycl-native";
#if defined(__linux__) && defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  const bool turing_pair =
      tuned_sycl && st.cuda_matrix && !cuda_jit && !hip_jit && k == 8192 && rank == 128 &&
      pearlhash_tensor_direct(q.get_device(), m, n, rank, st.cuda_dot_only) == PearlTensorDirect::turing;
#else
  constexpr bool turing_pair = false;
#endif
  const bool paired_axes = pair_dist8 || turing_pair;
  b.proof_rows = compact_mode  ? CompactProfile::row_axis
                 : paired_axes ? kPairDist8Axis
                 : hip_jit     ? kAmdLaneRows
                               : kSquareAxis;
  b.proof_cols = compact_mode  ? CompactProfile::col_axis
                 : paired_axes ? kPairDist8Axis
                 : hip_jit     ? kAmdLaneCols
                               : kSquareAxis;
  if (st.have_header && st.header_pair_dist8 != paired_axes) st.have_header = false;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  const bool tensor_search = st.cuda_matrix && tuned_sycl && mom_is_cuda(q.get_device()) &&
                             (turing_pair || pearlhash_tensor_search_supports(b, m, n, k, rank));
#else
  constexpr bool tensor_search = false;
#endif
#if defined(__linux__) && defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  constexpr int wide = 2 * kPearlTensorBlock;
  const bool tensor_fixed_b = !is_test && tensor_search && !hip_jit && !cuda_jit &&
                              (turing_pair || (st.cuda_sm == 61 && m % wide == 0 && n % wide == 0));
#else
  constexpr bool tensor_fixed_b = false;
#endif
  // Keep B's seed within one header. The shared routes start fresh for test attempts, whose oracle rewrites B'.
  // MOM_PEARLHASH_FIXED_B=0 keeps the shared routes' B seed and prepares its bytes again for comparison.
  const bool esimd_fixed_b = !is_test && pearlhash_esimd_fixed_b(q.get_device(), backend);
  const bool fixed_b_route = pair_dist8 || esimd_fixed_b || tensor_fixed_b;
  static const bool retain_shared_b = mom_env_flag("MOM_PEARLHASH_FIXED_B").value_or(true);
  bool reuse_fixed_b = false;
#if defined(MOM_SYCL_HAS_CUDA)
  const bool cuda_tensor_route = tuned_sycl && st.cuda_tensor && PearlHashCudaSearch::is_cuda(q.get_device()) &&
                                 cuda_sycl_search_supports_shape(m, n);
#else
  const bool cuda_tensor_route = false;
#endif
  const bool turing_positive = !is_test && turing_pair && m == 65536 && n == 65536;
  b.positive_inputs =
      pearlhash_positive_inputs(q.get_device(), native_int8_route || cuda_tensor_route || turing_positive, k);
  // Keep the compact seed contract out of AMD, legacy CUDA, and fallback jobs.
  b.seed_prefix_inputs = compact_mode && b.positive_inputs;
  // Wide Volta claims otherwise rebuild over five million parent hashes per winner on the CPU.
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  b.retain_levels = !is_test && tensor_search && st.cuda_sm == 70 && !fixed_b_route && m == 131072 && n == 524288 &&
                    k == 8192 && rank == 128;
#endif

  uint8_t tgtLE[32];
  const uint32_t attempt_seed = static_cast<uint32_t>(*pseed);
  PearlHashSearchBackend search_backend;
  std::chrono::steady_clock::time_point attempt_start;
  try {
    // The CUDA rank-128 U8 MMA is valid only for the exact positive producer contract.
    // Keep this inside the existing attempt try/catch so cleanup and fallback lifecycle remain
    // unchanged if a future route/capability refactor ever violates the invariant.
    if (pair_dist8 && !b.positive_inputs) throw std::string("PearlHash CUDA pair requires positive inputs in [0,127]");
    if (!st.have_header || std::memcmp(st.header, input, 76) != 0) { // (re)derive key on header change
      st.have_header = false;
      std::memcpy(st.header, input, 76);
      if (compact_mode) CompactProfile::derive_key(input, st.key);
      else derive_key(input, k, rank, st.key, b.proof_rows, b.proof_cols);
      st.header_pair_dist8 = paired_axes;
      q.memcpy(b.key, st.key, 32);
    }
    reuse_fixed_b = fixed_b_route && prior_fixed_b_valid && st.have_header && st.header_pair_dist8 == paired_axes &&
                    std::memcmp(st.header, input, 76) == 0;
    (void)job_ref;
    if (is_test) std::memset(tgtLE, 0xff, 32); // test: all tiles are admissible; scheduling selects the winner
    else if (!pearlhash_search_target_le(target, base_target, b.proof_rows.count(), b.proof_cols.count(), k, rank,
                                         tgtLE))
      throw std::string("Invalid PearlHash search target for the selected proof pattern");
    if (!is_test) (void)pearlhash_checksum_target(tgtLE);
    q.memcpy(b.target, tgtLE, 32);
    b.result->found = 0;
    b.result->chk = 0; // whole-search checksum (filled only when MOM_PEARLHASH_CHK is set; see tile_mix)
    // The producer needs the selected B seed before it submits roots/noise/packing.  A cache hit
    // keeps the first completed attempt's seed; a miss uses this attempt's seed and commits
    // it only after the full completion/validation path below succeeds.
    b.fixed_b_seed = reuse_fixed_b ? prior_fixed_b_seed : attempt_seed;

    sycl::event compact_roots_ready;
    if (compact_mode && reuse_fixed_b) {
      st.compact_roots.update(pearlhash_key_array(st.key), m, n, k, rank, attempt_seed);
      pearlhash_commitment_seed_a(st.compact_b.data(), st.compact_roots.root.data(), static_cast<uint32_t>(m),
                                  st.compact_a.data());
      // Sources are state-owned until both queues retire, including exceptional unwind.
      q.memcpy(b.CVA, st.compact_roots.first_leaf.data(), 32);
      compact_roots_ready = q.memcpy(b.cA, st.compact_a.data(), 32);
    }
    search_backend =
        attempt(q, b, attempt_seed, m, n, k, rank, backend, &st.hip, &st.cuda, hip_jit ? &st.prep_queue : nullptr,
                is_test, st.cuda_tensor, tensor_search, pair_dist8, reuse_fixed_b && (pair_dist8 || retain_shared_b),
                compact_mode && reuse_fixed_b ? &compact_roots_ready : nullptr, st.cuda_dot_only, tensor_fixed_b);
    // Start after submission: a first call can include synchronous device-image/JIT setup, and feeding
    // that one-off cost into the wait EMA makes later completed GPU attempts sleep needlessly.
    attempt_start = std::chrono::steady_clock::now();
    // Intel SYCL waits must drive queue progress before updating the attempt-time EMA;
    // sleeping first can feed the delay back into subsequent attempts. Keep other backends' pacing.
    const bool intel_sycl_gpu = search_backend == PearlHashSearchBackend::sycl && q.get_device().is_gpu() &&
                                q.get_device().get_info<sycl::info::device::vendor_id>() == 0x8086;
    if (st.wait_ema_us > 2000.0 && !intel_sycl_gpu) {
      const double elapsed_us = static_cast<double>(
          std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - attempt_start)
              .count());
      const double sleep_us = st.wait_ema_us * 0.90 - elapsed_us;
      if (sleep_us > 0.0) std::this_thread::sleep_for(std::chrono::microseconds(static_cast<long>(sleep_us)));
    }
    if (search_backend == PearlHashSearchBackend::hip_jit || search_backend == PearlHashSearchBackend::cuda_jit) {
      if (search_backend == PearlHashSearchBackend::hip_jit) st.hip.wait(st.wait_ema_us);
      else st.cuda.wait(st.wait_ema_us);
    } else {
#if defined(SYCL_EXT_ONEAPI_ENQUEUE_BARRIER)
      // OpenCL keeps its native wait/progress semantics; other Intel GPU queues poll completion
      // before sleeping, without reintroducing EMA pre-wait delays.
      if (intel_sycl_gpu && !mom_is_opencl(q.get_device()))
        sycl_wait_and_throw(q.ext_oneapi_submit_barrier(), q.get_device());
      else
#endif
        q.wait_and_throw();
    }
    st.have_header = true;
  } catch (...) {
    // Retire both producer queues before retrying with their shared buffers. Attempt each drain
    // independently so a main-queue fault cannot leave B preparation running after this unwind.
    sycl_cleanup_noexcept("pearlhash target upload", [&] { q.wait_and_throw(); });
    sycl_cleanup_noexcept("pearlhash preparation", [&] { st.prep_queue.wait_and_throw(); });
    throw;
  }
  const auto commit_fixed_b = [&] {
    if (fixed_b_route) {
      st.fixed_b_seed = reuse_fixed_b ? prior_fixed_b_seed : attempt_seed;
      st.fixed_b_valid = true;
    }
  };
  if (is_test && q.get_device().is_gpu()) {
    // Search backends share GPU preparation, so agreement between them cannot validate the
    // commitment roots or V3 noise seeds. Recompute these independently on the host in tests.
    const std::size_t chunks_a = (static_cast<std::size_t>(m) * k + 1023) / 1024;
    const std::size_t chunks_b = (static_cast<std::size_t>(n) * k + 1023) / 1024;
    std::vector<uint8_t> cvs_a(chunks_a * 32), cvs_b(chunks_b * 32);
    std::array<uint8_t, 32> expected_a{}, expected_b{}, observed_a{}, observed_b{};
    Buffers reference{};
    reference.key = st.key;
    reference.CVA = cvs_a.data();
    reference.CVB = cvs_b.data();
    reference.cA = expected_a.data();
    reference.cB = expected_b.data();
    reference.positive_inputs = b.positive_inputs;
    reference.seed_prefix_inputs = b.seed_prefix_inputs;
    const uint32_t* const reference_b_seed = reuse_fixed_b ? &prior_fixed_b_seed : nullptr;
    prepare_roots_cpu(reference, attempt_seed, m, n, k, reference_b_seed);
    try {
      q.memcpy(observed_a.data(), b.cA, observed_a.size());
      q.memcpy(observed_b.data(), b.cB, observed_b.size());
      q.wait_and_throw();
    } catch (...) {
      sycl_cleanup_noexcept("pearlhash commitment readback", [&] { q.wait_and_throw(); });
      throw;
    }
    if (observed_a != expected_a || observed_b != expected_b)
      throw std::string("PearlHash GPU/host commitment seed mismatch");
    const char* const search_name = search_backend == PearlHashSearchBackend::cuda_jit  ? "cuda-jit"
                                    : search_backend == PearlHashSearchBackend::hip_jit ? "hip-jit"
                                                                                        : "sycl";
    std::fprintf(stderr, "PEARLHASH_TEST search=%s cert_version=%u host_seeds_match=true\n", search_name, cert_version);
    // Automatic capability fallback may resolve to the reference, not a tuned search.
    if (backend == "sycl") std::fprintf(stderr, "PEARLHASH_TEST reference_search=true\n");
  }
  // search() retains the scalar MAC expression, independent of the optional NVIDIA packed-dot path.
  // Explicit "sycl" already uses this reference; tuned searches must compare against it.
  // Keep this outside vendor guards so Intel ESIMD receives the same correctness check.
  // Define after readbackEnd so extracted test slices (upload/readback/commit) remain self-contained.
  const auto run_readback = [&](const char* const scope, auto&& enqueue) {
    try {
      enqueue();
      q.wait_and_throw();
    } catch (...) {
      sycl_cleanup_noexcept(scope, [&] { q.wait_and_throw(); });
      throw;
    }
  };
  if (is_test && q.get_device().is_gpu() && backend != "sycl") {
    const Result accelerated = *b.result;
    const Winner& first = accelerated.winners[0];
    // Out-of-range origins become negative ints, which proof_lists rejects with the rest.
    std::vector<int> winner_rows, winner_cols;
    if (!accelerated.found || accelerated.seed != attempt_seed ||
        !proof_lists(b.proof_rows, b.proof_cols, static_cast<int>(first.row), static_cast<int>(first.col), m, n,
                     winner_rows, winner_cols))
      throw std::string("PearlHash accelerated winner is missing or out of bounds");
    b.result->found = 0;
    b.result->chk = 0;
    compute_ab(q, b, attempt_seed, m, n, k, rank, /*portable=*/true);
    // The all-winning test target makes the selected tile schedule-dependent. Check that
    // exact tile on the host before the portable search overwrites the accelerated result;
    // transcript checksums alone cannot detect a broken jackpot hash or byte ordering.
    std::vector<int8_t> winner_a(static_cast<size_t>(winner_rows.size()) * k),
        winner_b(static_cast<size_t>(winner_cols.size()) * k);
    std::array<uint8_t, 32> winner_key{};
    run_readback("pearlhash test winner readback", [&] {
      for (size_t i = 0; i < winner_rows.size(); ++i)
        q.memcpy(winner_a.data() + i * static_cast<size_t>(k), b.Ap + static_cast<size_t>(winner_rows[i]) * k,
                 static_cast<size_t>(k));
      for (size_t i = 0; i < winner_cols.size(); ++i)
        q.memcpy(winner_b.data() + i * static_cast<size_t>(k), b.Bp + static_cast<size_t>(winner_cols[i]) * k,
                 static_cast<size_t>(k));
      q.memcpy(winner_key.data(), b.cA, winner_key.size());
    });
    Result expected{};
    Buffers winner{};
    const int opened_rows = static_cast<int>(winner_rows.size()), opened_cols = static_cast<int>(winner_cols.size());
    winner.proof_rows = ProofAxis::make(1, static_cast<uint32_t>(opened_rows));
    winner.proof_cols = ProofAxis::make(1, static_cast<uint32_t>(opened_cols));
    // Gathered winner buffers form a contiguous proof rectangle for the scalar
    // host oracle; explicit row/column selection has already happened above.
    winner.Ap = winner_a.data();
    winner.Bp = winner_b.data();
    winner.cA = winner_key.data();
    winner.target = tgtLE;
    winner.result = &expected;
    search_cpu(q, winner, attempt_seed, opened_rows, opened_cols, k, rank, false);
    if (!expected.found || std::memcmp(expected.winners[0].jackpot, first.jackpot, 32) != 0)
      throw std::string("PearlHash accelerated/host jackpot mismatch");
    std::fprintf(stderr, "PEARLHASH_TEST jackpot_match=true\n");
    // The portable search maps each logical tile through the native route's opening axes,
    // so this is a full-work checksum, not merely a winner-tile oracle.
    search(q, b, attempt_seed, m, n, k, rank, /*dbg=*/true);
    q.wait_and_throw();
    if (b.result->chk != accelerated.chk) {
      std::ostringstream message;
      message << "PearlHash accelerated/SYCL checksum mismatch (accelerated=0x" << std::hex << accelerated.chk
              << ", SYCL=0x" << b.result->chk << ')';
      throw message.str();
    }
    std::fprintf(stderr, "PEARLHASH_TEST search_checksum_match=true\n");
    if (pair_dist8) {
      // The scalar checksum path above uses ordinary row/column B' and therefore overwrites the
      // native packed buffer. Restore that exact layout before committing the reusable B snapshot.
      compute_ab<false, true>(q, b, attempt_seed, m, n, k, rank, /*portable=*/true);
      q.wait_and_throw();
    }
  }
  {
    const double us = static_cast<double>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - attempt_start)
            .count());
    st.wait_ema_us = st.wait_ema_us == 0.0 ? us : st.wait_ema_us * 0.8 + us * 0.2;
  }
  // Cross-validation: the same A'/B' must give an identical chk on every search path.
  if (mom_env_flag("MOM_PEARLHASH_CHK").value_or(false)) {
    // cA keys every jackpot and cB seeds B's noise, so with the checksum of all transcripts they pin the attempt's
    // whole result: a run that keeps B must print what a run that prepares it again prints (MOM_PEARLHASH_FIXED_B).
    uint8_t commitments[64]{};
    char hex[129]{};
    run_readback("pearlhash checksum commitment readback", [&] {
      q.memcpy(commitments, b.cA, 32);
      q.memcpy(commitments + 32, b.cB, 32);
    });
    const auto hex_bytes = [](char* const out, const uint8_t* const in, const int count) {
      for (int i = 0; i < count; ++i) std::snprintf(out + 2 * i, 3, "%02x", in[i]);
    };
    hex_bytes(hex, commitments, 64);
    std::fprintf(stderr, "PEARLHASH_CHK dev=%s seed=%u b_seed=%u b_kept=%d chk=%08x found=%d cA=%.64s cB=%s\n",
                 dev_str.c_str(), attempt_seed, b.fixed_b_seed, b.fixed_b_reuse ? 1 : 0, b.result->chk, b.result->found,
                 hex, hex + 64);
    // The kept winners, in tile order: which of more than kPearlhashWinners winners are kept depends on the schedule.
    const int kept = std::min(b.result->found, kPearlhashWinners);
    std::array<int, kPearlhashWinners> order{};
    for (int i = 0; i < kept; ++i) order[static_cast<size_t>(i)] = i;
    std::sort(order.begin(), order.begin() + kept, [&](const int left, const int right) {
      const Winner &l = b.result->winners[left], &r = b.result->winners[right];
      return l.row != r.row ? l.row < r.row : l.col < r.col;
    });
    for (int i = 0; i < kept; ++i) {
      const Winner& winner = b.result->winners[order[static_cast<size_t>(i)]];
      hex_bytes(hex, winner.jackpot, 32);
      std::fprintf(stderr, "PEARLHASH_CHK_WINNER seed=%u row=%u col=%u jackpot=%.64s\n", attempt_seed, winner.row,
                   winner.col, hex);
    }
  }
  std::vector<std::vector<CV>> a, bt;
  if ((compact_mode && !reuse_fixed_b) || (b.retain_levels && b.result->found)) {
    // Capture complete GPU levels directly into their final host vectors. Only the bounded odd
    // suffix is rebuilt from the captured top level after the readback completes.
    const size_t a_leaves = checked_chunk_count(checked_elements(m, k, "compact A cache"), "compact A cache");
    const size_t b_leaves = checked_chunk_count(checked_elements(n, k, "compact B cache"), "compact B cache");
    const auto capture_levels = [&](uint8_t* device, const size_t leaves, const size_t prefix_cvs,
                                    std::vector<std::vector<CV>>& layers) {
      if (!leaves || leaves > (std::numeric_limits<size_t>::max() - 2) / 2 || prefix_cvs < leaves ||
          prefix_cvs > 2 * leaves + 2)
        throw std::string("Invalid compact PearlHash Merkle capture size");
      size_t count = leaves, offset = 0, cursor = leaves;
      while (true) {
        if (count > std::vector<CV>().max_size() || count > std::numeric_limits<size_t>::max() / sizeof(CV))
          throw std::string("Invalid compact PearlHash Merkle level size");
        // A 16-row aligned K8192 opening covers a full subtree of 128 leaves.
        if (!b.retain_levels || count <= leaves / 128) {
          layers.emplace_back(count);
          q.memcpy(layers.back().data(), device + offset * sizeof(CV), count * sizeof(CV));
        }
        if (count <= 2 || count % 2) break;
        const size_t parents = count / 2;
        offset = cursor;
        cursor += parents;
        count = parents;
      }
      if (cursor != prefix_cvs) throw std::string("Invalid compact PearlHash Merkle prefix");
    };
    CV a_root{}, b_root{};
    run_readback("compact root capture", [&] {
      capture_levels(b.CVA, a_leaves, b.compact_a_prefix_cvs, a);
      capture_levels(b.CVB, b_leaves, b.compact_b_prefix_cvs, bt);
      if (b.compact_a_root_offset < b.compact_a_prefix_cvs || b.compact_b_root_offset < b.compact_b_prefix_cvs ||
          b.compact_a_root_offset > 2 * a_leaves + 1 || b.compact_b_root_offset > 2 * b_leaves + 1)
        throw std::string("Invalid compact PearlHash Merkle root offset");
      q.memcpy(&a_root, b.CVA + b.compact_a_root_offset * sizeof(CV), sizeof(CV));
      q.memcpy(&b_root, b.CVB + b.compact_b_root_offset * sizeof(CV), sizeof(CV));
      if (compact_mode) q.memcpy(st.compact_b.data(), b.cB, 32);
    });
    if (compact_mode)
      st.compact_roots.capture(pearlhash_key_array(st.key), m, n, k, rank, attempt_seed, std::move(a), std::move(bt),
                               a_root, b_root);
  }
  if (!b.result->found) {
    commit_fixed_b();
    return 0;
  }
  if (is_test) {
    *pseed = b.result->seed;
    commit_fixed_b();
    return 1; // test: core only needs "ok", no proof
  }
  // Each captured tile is a separate share; winners beyond the kept slots are dropped.
  const int winners = std::min(b.result->found, kPearlhashWinners);
  // Serialize compact and retained trees while the state mutex protects the winning attempt.
  // Only immutable proof bytes survive unlock for retries on these paths.
  g_pf.seed = b.result->seed;
  g_pf.b_seed = reuse_fixed_b ? prior_fixed_b_seed : attempt_seed;
  for (int i = 0; i < winners; ++i) {
    PearlHashClaim& claim = g_pf.claims[i];
    claim.row = static_cast<int>(b.result->winners[i].row);
    claim.col = static_cast<int>(b.result->winners[i].col);
    std::memcpy(claim.jackpot, b.result->winners[i].jackpot, 32);
    claim.proof.clear();
  }
  g_pf.m = m;
  g_pf.n = n;
  g_pf.k = k;
  g_pf.rank = rank;
  g_pf.proof_rows = b.proof_rows;
  g_pf.proof_cols = b.proof_cols;
  g_pf.positive_inputs = b.positive_inputs;
  std::memcpy(g_pf.key, st.key, 32);
  if (compact_mode) {
    const auto proof_start = std::chrono::steady_clock::now();
    const auto key = pearlhash_key_array(st.key);
    for (int i = 0; i < winners; ++i) {
      PearlHashClaim& claim = g_pf.claims[i];
      claim.proof =
          st.compact_roots.proof(key, m, n, k, rank, attempt_seed, claim.row, claim.col, &claim.adjustment_factor);
      if (claim.proof.empty()) throw std::string("Invalid compact PearlHash winning proof");
    }
    if (mom_env_flag("MOM_PEARLHASH_STATS").value_or(false))
      std::fprintf(stderr, "PEARLHASH_SYCL_STATS proof=%.3fms\n",
                   std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - proof_start).count());
  } else if (b.retain_levels) {
    for (int i = 0; i < winners; ++i) {
      auto& claim = g_pf.claims[i];
      std::vector<int> rows, cols;
      if (!proof_lists(b.proof_rows, b.proof_cols, claim.row, claim.col, m, n, rows, cols))
        throw std::string("Invalid PearlHash proof coordinates");
      claim.proof = build_plain_proof_lists(g_pf.seed, m, n, k, rank, g_pf.key, rows, cols, &claim.adjustment_factor,
                                            nullptr, nullptr, b.positive_inputs, &g_pf.b_seed, &a, &bt, false, 7);
      if (claim.proof.empty()) throw std::string("Invalid PearlHash winning proof");
    }
  } else if (q.get_device().is_gpu()) {
    // Snapshot this winning seed before the next attempt can replace its device CVs. Reusing
    // those leaves avoids regenerating and hashing both full matrices on the host per share.
    g_pf.leaves_a.resize(checked_chunk_count(checked_elements(m, k, "proof A"), "proof A"));
    g_pf.leaves_b.resize(checked_chunk_count(checked_elements(n, k, "proof B"), "proof B"));
    try {
      q.memcpy(g_pf.leaves_a.data(), b.CVA, g_pf.leaves_a.size() * sizeof(CV));
      q.memcpy(g_pf.leaves_b.data(), b.CVB, g_pf.leaves_b.size() * sizeof(CV));
      q.wait_and_throw();
    } catch (...) {
      sycl_cleanup_noexcept("pearlhash proof leaf readback", [&] { q.wait_and_throw(); });
      throw;
    }
  }
  commit_fixed_b();
  *pseed = b.result->seed;
  g_pf.count = winners;
  if (mom_env_flag("MOM_PEARLHASH_CHK").value_or(false)) pearlhash_checksum_claims(winners);
  return winners;
}

// Builds and caches the PlainProof plus its matching trusted-share metadata for captured winner
// `index` of the last attempt. Repeated calls for the same winner return the same claim.
const char* pearlhash_claim(const unsigned index, uint8_t jackpot[32], uint32_t* adjustment_factor) {
  if (index >= static_cast<unsigned>(g_pf.count) || !jackpot || !adjustment_factor) return nullptr;
  PearlHashClaim& claim = g_pf.claims[index];
  if (claim.proof.empty()) {
    // Compact claims must already be immutable; never use unlocked trees
    // or silently regenerate a missing compact snapshot from newer state.
    if (g_pf.proof_rows == CompactProfile::row_axis) return nullptr;
    const auto proof_start = std::chrono::steady_clock::now();
    // The leaf snapshot stays until the next attempt so every winner of this one can use it.
    const std::vector<CV>* const leaves_a = g_pf.leaves_a.empty() ? nullptr : &g_pf.leaves_a;
    const std::vector<CV>* const leaves_b = g_pf.leaves_b.empty() ? nullptr : &g_pf.leaves_b;
    // b_seed identifies the raw B stream used for the saved Merkle leaves and the search.
    claim.proof = build_plain_proof(g_pf.seed, g_pf.m, g_pf.n, g_pf.k, g_pf.rank, g_pf.key, claim.row, claim.col,
                                    &claim.adjustment_factor, leaves_a, leaves_b, g_pf.proof_rows, g_pf.proof_cols,
                                    g_pf.positive_inputs, &g_pf.b_seed);
    if (claim.proof.empty()) return nullptr;
    if (mom_env_flag("MOM_PEARLHASH_STATS").value_or(false))
      std::fprintf(stderr, "PEARLHASH_SYCL_STATS proof=%.3fms\n",
                   std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - proof_start).count());
    if (mom_env_flag("MOM_PEARLHASH_CHK").value_or(false)) {
      // A digest of the whole PlainProof (FNV-1a), whose B openings come from the B seed and the kept leaves.
      uint64_t digest = 0xcbf29ce484222325ull;
      for (const char byte : claim.proof) digest = (digest ^ static_cast<uint8_t>(byte)) * 0x100000001b3ull;
      std::fprintf(stderr, "PEARLHASH_CHK_CLAIM seed=%u b_seed=%u row=%d col=%d proof_bytes=%zu proof_fnv=%016llx\n",
                   g_pf.seed, g_pf.b_seed, claim.row, claim.col, claim.proof.size(),
                   static_cast<unsigned long long>(digest));
    }
  }
  std::memcpy(jackpot, claim.jackpot, 32);
  *adjustment_factor = claim.adjustment_factor;
  return claim.proof.c_str();
}

// Rank-128-equivalent GEMM MACs per attempt. V3's target is normalized to rank 128,
// so this is also the stable accounting unit advertised to switching pools. Certificate V4 is
// the only rank-32 profile (V3 needs rank >= 128) and credits its plain m * n * k MACs.
uint64_t pearlhash_attempt_hashes(unsigned intensity, unsigned n, unsigned k, unsigned rank) {
  if (rank == 32) {
    if (!mom::job_boundary::valid_pearlhash_v4_shape(intensity, n, k, rank))
      throw std::string("Invalid PearlHash V4 work factor");
    return uint64_t(intensity) * n * k;
  }
  const uint64_t m = mom::job_boundary::pearlhash_effective_m(false, false, intensity);
  const uint64_t maximum = std::numeric_limits<uint64_t>::max();
  if (!mom::job_boundary::valid_pearlhash_shape(m, n, k, rank)) throw std::string("Invalid PearlHash work factor");
  if (n && m > maximum / n) throw std::string("PearlHash work count overflows");
  const uint64_t mn = m * n;
  const uint64_t effective_k = static_cast<uint64_t>(k / rank) * 128;
  if (effective_k && mn > maximum / effective_k) throw std::string("PearlHash work count overflows");
  return mn * effective_k;
}

#endif
