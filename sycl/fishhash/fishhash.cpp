// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
//
// Iron Fish FishHash and KarlsenHashV2 share a fixed DAG. FishHash starts from a 64-byte BLAKE3 seed
// and fetches three DAG rows per mix round. Each 64-bit lane updates with
// f0 * fnv_pair(mix, f1) + (mix ^ f2), where fnv_pair applies FNV-1 independently to each 32-bit half.
// The 32-byte digest is BLAKE3(seed || collapsed_mix). The 72 MiB light cache and 4.5 GiB DAG
// both derive from the same fixed seed. Ported bit-exact from github.com/iron-fish/
// fish-hash (cpp/FishHash.cpp + 3rdParty/{blake3,keccak}); validated offline (light_cache[0], blake3
// seed, final hash). Mining and benchmarking always use the full DAG; the lazy 72 MiB light-cache
// path is only for the default offline vector. Production benchmarks use Iron Fish's 180-byte,
// nonce-at-172 big-endian header (FIP-9 swaps the old randomness/graffiti positions). Older
// 76-byte synthetic benchmark rates are not comparable;
// the supported short offline vector is 40 bytes with a little-endian nonce at byte 32.

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "../lib-internal.h"
#include "../nvidia-features.h"
#include "../pow-hits.h"
#include "../pow-target.h"
#include "../../native/job-boundary.h"
#include "../../native/consts.h"

#if !defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_HAS_HIP) && !defined(__NVPTX__) && !defined(__AMDGCN__) && \
    !defined(MOM_SYCL_ADAPTIVECPP) && !defined(MOM_SYCL_PORTABLE_OPENCL) &&                                     \
    __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define MOM_FISHHASH_INTEL_LARGE_GRF 1
#endif

namespace mom_fishhash {

// Whether this worker can compile kernels for the 256-entry Intel register file.
#if defined(MOM_FISHHASH_INTEL_LARGE_GRF)
constexpr bool fishhash_large_grf = true;
#else
constexpr bool fishhash_large_grf = false;
#endif

#include "device.inc"
#include "search.inc"

#if defined(__linux__) && defined(PEARLHASH_ESIMD)
} // namespace mom_fishhash
#include <sycl/ext/intel/esimd.hpp>
namespace mom_fishhash_probe {
class FishDagRoundRate;
// FishHash-shaped random rounds per second (G/s) over a DAG-sized allocation: one EU thread per hash, three 128-byte
// items per round, the algorithm's 64-bit multiply-add fold. The placement probes buffers before the DAG is written,
// and an unwritten buffer reads zero, which would freeze a fold-driven walk on the same three items; so each item index
// also hashes the chain, round and item number, and the walk covers the allocation whatever it holds.
static double fish_dag_round_rate(sycl::queue& q, const uint64_t* const dag64, const uint64_t items) {
  namespace esimd = sycl::ext::intel::esimd;
  const uint32_t* const table = reinterpret_cast<const uint32_t*>(dag64);
  const uint32_t rows = static_cast<uint32_t>(items);
  constexpr size_t chains = size_t{1} << 21;
  constexpr int Rounds = 32;
  uint32_t* const sink = sycl::malloc_device<uint32_t>(1, q);
  if (!sink) return 0;
  const auto fish = [&] {
    return q.parallel_for<FishDagRoundRate>(sycl::range<1>(chains), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
      const uint32_t chain = static_cast<uint32_t>(id[0]) * 2654435761u + 1u;
      esimd::simd<uint32_t, 32> m(chain, 0x9e3779b9u);
      for (int r = 0; r < Rounds; ++r) {
        esimd::simd<uint32_t, 32> f[3];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          uint32_t word = static_cast<uint32_t>(m[k * 4]) ^ (chain + static_cast<uint32_t>(r * 3 + k) * 0x9e3779b9u);
          word ^= word >> 16;
          word *= 0x7feb352du;
          word ^= word >> 15;
          word *= 0x846ca68bu;
          word ^= word >> 16;
          const uint32_t page = static_cast<uint32_t>((static_cast<uint64_t>(word) * rows) >> 32);
          f[k] = esimd::block_load<uint32_t, 32>(table + static_cast<size_t>(page) * 32, esimd::properties{esimd::alignment<4>});
        }
        esimd::simd<uint32_t, 32> pair = (m * 0x01000193u) ^ f[1];
        const esimd::simd<uint64_t, 16> first = f[0].template bit_cast_view<uint64_t>();
        const esimd::simd<uint64_t, 16> pair64 = pair.template bit_cast_view<uint64_t>();
        esimd::simd<uint32_t, 32> rest = m ^ f[2];
        const esimd::simd<uint64_t, 16> rest64 = rest.template bit_cast_view<uint64_t>();
        esimd::simd<uint64_t, 16> next = first * pair64 + rest64;
        m = next.template bit_cast_view<uint32_t>();
      }
      const uint32_t all = static_cast<uint32_t>(m[0]) ^ static_cast<uint32_t>(m[31]);
      if (all == 0x12345678u) *sink = all;
    });
  };
  fish().wait();
  const auto begin = std::chrono::steady_clock::now();
  fish();
  fish().wait();
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() / 2;
  sycl::free(sink, q);
  return static_cast<double>(chains) * Rounds / seconds / 1e9;
}
} // namespace mom_fishhash_probe
namespace mom_fishhash {
#endif
#if !defined(MOM_SYCL_PORTABLE_OPENCL)
#include "cooperative-search.inc"
#endif
#include "dag.inc"

#include "state.inc"

} // namespace mom_fishhash

using namespace mom_fishhash;

// Both algorithms use the same fixed DAG and host transfer lifetime.
template <bool Karlsen>
static int searchFixedDag(const uint8_t* input, unsigned input_size, uint8_t* output, uint64_t* pnonce,
                          const uint8_t* target, unsigned intensity, bool is_test, bool is_benchmark,
                          const std::string& dev_str, unsigned generation = 0, const uint8_t* next_nonce_le = nullptr) {
  constexpr const char* algorithm = Karlsen ? "karlsenhashv2" : "fishhash";
  if (!input || !output || !pnonce || !target || !intensity)
    throw std::string(algorithm) + " requires input, output, nonce, target, and nonzero intensity";
  // The scalar kernel has the widest per-hash padding; this also covers the cooperative path.
  if (!mom::job_boundary::padded_u32_range_fits(intensity, 128))
    throw std::string(algorithm) + " intensity is too large";
  const std::size_t nonce_off = Karlsen ? 72 : mom::job_boundary::fishhash_nonce_offset(input_size);
  if constexpr (Karlsen) {
    if (!mom::job_boundary::valid_karlsenhashv2_layout(input_size, nonce_off))
      throw std::string("karlsenhashv2 requires an 80-byte header with nonce at offset 72");
  } else if (!mom::job_boundary::valid_fishhash_layout(input_size, nonce_off)) {
    throw std::string("fishhash requires a 40-byte header with nonce at offset 32 or a 180-byte header with "
                      "nonce at offset 172");
  }

  // Only the 180-byte Iron Fish FIP-9 header encodes the nonce in big-endian order.
  const bool bigEndian = !Karlsen && input_size == 180;
  uint64_t start_nonce = 0;
  if (bigEndian) {
    for (unsigned i = 0; i < 8; ++i) start_nonce = (start_nonce << 8) | input[nonce_off + i];
  } else {
    std::memcpy(&start_nonce, input + nonce_off, sizeof(start_nonce));
  }

#if !defined(MOM_SYCL_PORTABLE_OPENCL)
  // The cooperative kernels take the header as a cached BLAKE3 state and the nonce's block. Host
  // work only, done before any device copy borrows the caller's buffers.
  const FishSeedJob seed = fish_seed_job(input, input_size, static_cast<unsigned>(nonce_off),
                                         Karlsen     ? 2
                                         : bigEndian ? 11
                                                     : 8,
                                         target, bigEndian);
#endif

  State& state = persistentDeviceState<State>(dev_str);
  std::lock_guard<std::mutex> lock(state.mutex);
  // The in-order target is shared by both kernels. Invalidate before any fallible work, including
  // a FishHash overwrite. Only a completed search can publish a reusable copy.
  const bool reuse_target = std::exchange(state.target_valid, false) && Karlsen && input_size <= state.input_cap &&
                            std::memcmp(state.cached_target, target, HASH_LEN) == 0;
  int current = -1;
  if (state.queue_halves) {
    if (reuse_target && !is_test) current = state.match_half(input, generation, intensity, is_benchmark);
    if (current < 0) state.halves.drain(state.device);
  }
  const bool lightTest = state.prepareJob(input_size, is_test, is_benchmark);
  bool header_uploaded = false;
  // Device copies borrow the caller's job bytes until the queue finishes using them.
  MomSyclHostTransferGuard host_transfers(state.queue,
                                          Karlsen ? "karlsenhashv2 host transfers" : "fishhash host transfers");
  if (!Karlsen) mom_usm_upload(state.queue, state.input, input, input_size, state.shared_io);
  if (!reuse_target) mom_usm_upload(state.queue, state.target, target, HASH_LEN, state.shared_io);
  const auto search = [&]([[maybe_unused]] bool cooperative, unsigned count, bool test,
                          [[maybe_unused]] State::Slot* slot = nullptr) {
    if constexpr (Karlsen) {
#if !defined(MOM_SYCL_PORTABLE_OPENCL)
      if (cooperative) {
        const auto nonce =
            slot ? mom::job_boundary::load_nonce<uint64_t>(slot->header + nonce_off, false) : start_nonce;
        return submit_karlsenhashv2_search_coop(
            state.queue, seed, nonce, state.dag, count, state.target, slot ? slot->result.get() : state.result.get(),
            test, state.karlsen_workgroup, fishhash_large_grf && mom_is_bmg_g21(state.device));
      }
#endif
      // The cooperative seed is passed by value. Only a scalar call (including a probe) needs USM.
      if (!header_uploaded) {
        mom_usm_upload(state.queue, state.input, input, input_size, state.shared_io);
        header_uploaded = true;
      }
      if (lightTest)
        return submit_karlsenhashv2_search<false>(state.queue, state.input, input_size, start_nonce, state.cache,
                                                  nullptr, count, state.target, state.result, test);
      return submit_karlsenhashv2_search<true>(state.queue, state.input, input_size, start_nonce, nullptr, state.dag,
                                               count, state.target, state.result, test);
    } else {
#if !defined(MOM_SYCL_PORTABLE_OPENCL)
      if (cooperative) {
        auto kernel = submit_fishhash_search_coop<16>;
#if defined(__linux__) && defined(PEARLHASH_ESIMD)
        if (state.fish_team == 8) kernel = submit_fishhash_search_coop<8>;
#endif
        unsigned workgroup = state.fish_workgroup;
#if defined(__linux__) && defined(MOM_SYCL_ADAPTIVECPP_CUDA)
        // The 40-byte header peaks at the original CUDA geometry used by Karlsen.
        if (!bigEndian) workgroup = state.karlsen_workgroup;
#endif
        return kernel(state.queue, seed, start_nonce, state.dag, count, state.target, state.result, test, bigEndian,
                      workgroup);
      }
#endif
      if (lightTest)
        return submit_fishhash_search<false>(state.queue, state.input, input_size, start_nonce, state.cache, nullptr,
                                             count, state.target, state.result, test, nonce_off, bigEndian);
      return submit_fishhash_search<true>(state.queue, state.input, input_size, start_nonce, nullptr, state.dag, count,
                                          state.target, state.result, test, nonce_off, bigEndian);
    }
  };
  int& choice = Karlsen ? state.karlsenhashv2Cooperative : state.fishhashCooperative;
  const bool cooperative = !lightTest && selectCooperative(state, choice, algorithm, !Karlsen, search);
  FishResult* result = state.result;
  if constexpr (Karlsen) {
    if (state.queue_halves && cooperative && !is_test && (current >= 0 || next_nonce_le) && state.ensure_halves()) {
      const auto submit = [&](int index, const uint8_t* nonce) {
        auto& slot = state.halves.slots[index];
        std::memcpy(slot.header, input, nonce_off);
        std::memcpy(slot.header + nonce_off, nonce, sizeof(start_nonce));
        slot.generation = generation;
        slot.count = intensity;
        slot.benchmark = is_benchmark;
        slot.result->count = 0;
        slot.done = search(true, intensity, false, &slot);
        slot.busy = true;
      };
      if (current < 0) {
        current = 0;
        submit(current, input + nonce_off);
      }
      if (next_nonce_le) submit(current ^ 1, next_nonce_le);
      auto& slot = state.halves.slots[current];
      // The atomic count is claimed before the nonce and digest are stored.
      sycl_wait_and_throw(slot.done, state.device);
      slot.busy = false;
      result = slot.result;
    } else {
      if (current >= 0) state.halves.drain(state.device);
      state.result->count = 0;
      sycl_wait_and_throw(search(cooperative, intensity, is_test), state.device);
    }
    if (!reuse_target) std::memcpy(state.cached_target, target, HASH_LEN);
    state.target_valid = true;
  } else {
    std::memset(state.result, 0, sizeof(*state.result));
    sycl_wait_and_throw(search(cooperative, intensity, is_test), state.device);
  }

  // Diagnostic: log the mining hashrate per device.
  static const bool perf_log = mom_env_flag(Karlsen ? "MOM_KARLSEN_PERF" : "MOM_FISHHASH_PERF").value_or(false);
  if (perf_log && !is_test) {
    auto& window = Karlsen ? state.karlsenhashv2Rate : state.fishhashRate;
    window.record(intensity, [&](double hashesPerSecond, double) {
      std::fprintf(stderr, "[%s] %.2f MH/s (%s)\n", algorithm, hashesPerSecond / 1e6, dev_str.c_str());
    });
  }
  return mom_take_pow_hits(*result, output, pnonce);
}

int fishhash(const unsigned, const uint32_t, const uint8_t* const input, const unsigned input_size,
             uint8_t* const output, uint8_t* const /*mix_hash*/, uint64_t* const pnonce, const uint8_t* const target,
             const uint8_t* const /*seed_hash*/, const unsigned intensity, const bool is_test, const bool is_benchmark,
             const std::string& dev_str) {
  return searchFixedDag<false>(input, input_size, output, pnonce, target, intensity, is_test, is_benchmark, dev_str);
}

int karlsenhashv2(const unsigned generation, const uint32_t, const uint8_t* const input, const unsigned input_size,
                  uint8_t* const output, uint8_t* const /*mix_hash*/, uint64_t* const pnonce,
                  const uint8_t* const target, const uint8_t* const next_nonce_le, const unsigned intensity,
                  const bool is_test, const bool is_benchmark, const std::string& dev_str) {
  return searchFixedDag<true>(input, input_size, output, pnonce, target, intensity, is_test, is_benchmark, dev_str,
                              generation, next_nonce_le);
}

void karlsenhashv2_drain(unsigned generation, const std::string& dev_str) {
  State& state = persistentDeviceState<State>(dev_str);
  std::lock_guard<std::mutex> lock(state.mutex);
  // Another worker may already have replaced our prediction on the same device.
  for (int i = 0; i < 2; ++i) {
    if (!state.halves.busy(i) || state.halves.slots[i].generation != generation) continue;
    const bool valid = std::exchange(state.target_valid, false);
    state.halves.drop(i, state.device);
    state.target_valid = valid;
  }
}
