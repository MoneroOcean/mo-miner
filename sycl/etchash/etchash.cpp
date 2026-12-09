// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include "../lib-internal.h"
#if defined(__linux__) && defined(MOM_SYCL_ADAPTIVECPP_CUDA)
#include "../nvidia-matrix.h"
#endif
#include "../pow-hits.h"
#include "../pow-target.h"
#include "../../native/consts.h"
#include "../../xmrig/3rdparty/libethash/ethash.h"
#include "../../xmrig/3rdparty/libethash/data_sizes.h"

namespace mom_etchash {

#include "device.inc"

#include "../ethash-dag.inc"

#include "search.inc"

#if defined(__linux__) && defined(PEARLHASH_ESIMD)
} // namespace mom_etchash
#include <sycl/ext/intel/esimd.hpp>
namespace mom_etchash {
class EtchashDagProbe;
static inline uint32_t etchash_probe_mix(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
  return x;
}
// Dependent random 128-byte page reads per second (G/s) over a DAG-sized allocation, in the cheapest measured shape
// (one EU thread follows four chains with whole-page block loads and an FNV fold); its contents do not matter. The
// Etchash search reads its DAG at 100.1-100.5 % of this rate on the Arc A770, whatever allocation it got.
static double etchash_dag_read_rate(sycl::queue& q, const uint32_t* const table, const uint64_t words) {
  namespace esimd = sycl::ext::intel::esimd;
  constexpr int Words = 32, Chains = 4, Reads = 32;
  constexpr size_t chains = size_t{1} << 22;
  const uint32_t rows = static_cast<uint32_t>(words / Words);
  uint32_t* const sink = sycl::malloc_device<uint32_t>(1, q);
  if (!sink) return 0;
  const auto launch = [&] {
    return q.parallel_for<EtchashDagProbe>(sycl::range<1>(chains / Chains), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
      uint32_t s[Chains];
      esimd::simd<uint32_t, Words> m[Chains];
#pragma unroll
      for (int c = 0; c < Chains; ++c) {
        s[c] = (static_cast<uint32_t>(id[0]) * Chains + c) * 2654435761u + 1u;
        m[c] = esimd::simd<uint32_t, Words>(s[c]);
      }
      for (int r = 0; r < Reads; ++r) {
        esimd::simd<uint32_t, Words> v[Chains];
#pragma unroll
        for (int c = 0; c < Chains; ++c) {
          s[c] = etchash_probe_mix(s[c] + static_cast<uint32_t>(r)) ^ static_cast<uint32_t>(m[c][r & (Words - 1)]);
          const uint32_t page = static_cast<uint32_t>((static_cast<uint64_t>(s[c]) * rows) >> 32);
          v[c] = esimd::block_load<uint32_t, Words>(table + static_cast<size_t>(page) * Words,
                                                    esimd::properties{esimd::alignment<4>});
        }
#pragma unroll
        for (int c = 0; c < Chains; ++c) m[c] = (m[c] * 0x01000193u) ^ v[c];
      }
      uint32_t all = 0;
#pragma unroll
      for (int c = 0; c < Chains; ++c) all ^= static_cast<uint32_t>(m[c][0]) ^ static_cast<uint32_t>(m[c][Words - 1]);
      if (all == 0x12345678u) *sink = all;
    });
  };
  launch().wait();
  const auto begin = std::chrono::steady_clock::now();
  launch();
  launch().wait();
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() / 2;
  sycl::free(sink, q);
  return static_cast<double>(chains) * Reads / seconds / 1e9;
}
#endif

#include "state.inc"

} // namespace mom_etchash

using namespace mom_etchash;

constexpr uint64_t ETCHASH_PORTABLE_TEST_CACHE_BYTES = 16u * 1024u, ETCHASH_PORTABLE_TEST_DAG_BYTES = 80u * 1024u;

// Resolve epochs and search the matching DAG with the verified Keccak path.
int etchash(const unsigned, const uint32_t block_height, const uint8_t* const input, const unsigned input_size,
            uint8_t* const output, uint8_t* const mix_hash, uint64_t* const pnonce, const uint8_t* const target,
            const uint8_t* const seed_hash, const unsigned intensity, const bool is_test, const bool is_benchmark,
            const std::string& dev_str) {
  if (!input || !output || !mix_hash || !pnonce || !target || input_size < 40 || !intensity)
    throw std::string("Etchash requires input, output, mix hash, nonce, target, a header of at "
                      "least 40 bytes, and nonzero intensity");

  State& state = persistentDeviceState<State>(dev_str);
  std::lock_guard<std::mutex> state_lock(state.mutex);
  state.ensure_input(input_size);
  uint32_t epoch = 0, seed_epoch = 0;
  state.resolve_epochs(block_height, seed_hash, epoch, seed_epoch);
  const bool compact_test = mom_compact_correctness_test(is_test, is_benchmark, state.device);
  const uint64_t cache_bytes = compact_test ? ETCHASH_PORTABLE_TEST_CACHE_BYTES : cache_sizes[epoch];
  const uint64_t dag_bytes = compact_test ? ETCHASH_PORTABLE_TEST_DAG_BYTES : dag_sizes[epoch];
  state.ensure_epoch(epoch, seed_epoch, cache_bytes, dag_bytes, !is_benchmark);

  uint64_t start_nonce = 0;
  std::memcpy(&start_nonce, input + 32, sizeof(start_nonce));
  const uint32_t dag_pages = static_cast<uint32_t>(dag_bytes / ETHASH_MIX_BYTES);
  const FastModData dag_mod = make_fast_mod_data(dag_pages);
  MomSyclHostTransferGuard host_transfers(state.queue, "etchash host transfers");

  mom_usm_upload(state.queue, state.input, input, input_size, state.shared_io);
  mom_usm_upload(state.queue, state.target, target, HASH_LEN, state.shared_io);
  std::memset(state.result, 0, sizeof(EtchashResult));

  sycl::queue& q = state.queue;
  const uint8_t* const d_input = state.input;
  const uint8_t* const d_target = state.target;
  const uint32_t* const __restrict__ d_dag = state.dag;
  EtchashResult* const d_result = state.result;
  constexpr unsigned ETCHASH_LANES = ETHASH_MIX_WORDS;
  constexpr unsigned SEED_OFFSET = 0;
  constexpr unsigned PAGE_OFFSET = SEED_OFFSET + 16;
  constexpr unsigned MIX_OFFSET = PAGE_OFFSET + 2;
  constexpr unsigned CMIX_OFFSET = MIX_OFFSET + ETHASH_MIX_WORDS;
  constexpr unsigned SCRATCH_WORDS = CMIX_OFFSET + 8;

  if (state.device.is_gpu()) {
    // Pick the inlined (fast) or noinline (always-correct) pair-Keccak search kernel per device. The
    // gate is a cached one-time self-test (see State::use_inline_pair); DAG-gen above is always
    // noinline so the dataset is correct regardless.
    sycl_wait_and_throw(state.use_inline_pair()
                            ? submit_etchash_search_gpu<true>(q, d_input, start_nonce, d_dag, dag_mod, intensity,
                                                              d_target, d_result, is_test)
                            : submit_etchash_search_gpu<false>(q, d_input, start_nonce, d_dag, dag_mod, intensity,
                                                               d_target, d_result, is_test),
                        state.device);
  } else {
    sycl_wait_and_throw(q.submit([&](sycl::handler& h) {
      sycl::local_accessor<uint32_t, 1> scratch(sycl::range<1>(SCRATCH_WORDS), h);
      h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(intensity) * ETCHASH_LANES),
                                       sycl::range<1>(ETCHASH_LANES)),
                     [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
        const uint32_t gid = static_cast<uint32_t>(item.get_group(0));
        const uint32_t lane = static_cast<uint32_t>(item.get_local_id(0));

        const uint64_t nonce = start_nonce + gid;
        if (lane == 0) {
          uint32_t seed[16];
          keccak512Header(d_input, nonce, seed);
#pragma unroll
          for (unsigned w = 0; w < 16; ++w) scratch[SEED_OFFSET + w] = seed[w];
        }
        item.barrier(sycl::access::fence_space::local_space);

        const uint32_t seed0 = scratch[SEED_OFFSET];
        uint32_t mix_word = scratch[SEED_OFFSET + (lane & (ETHASH_NODE_WORDS - 1))];

        for (unsigned i = 0; i < ETHASH_ACCESSES; ++i) {
          if (lane == (i & (ETHASH_MIX_WORDS - 1))) {
            scratch[PAGE_OFFSET + (i & 1)] = fast_mod_dev(fnv_dev(seed0 ^ i, mix_word), dag_mod);
          }
          item.barrier(sycl::access::fence_space::local_space);
          const uint32_t page = scratch[PAGE_OFFSET + (i & 1)];
          const uint32_t base = page * ETHASH_MIX_WORDS;
          mix_word = fnv_dev(mix_word, d_dag[base + lane]);
        }

        scratch[MIX_OFFSET + lane] = mix_word;
        item.barrier(sycl::access::fence_space::local_space);

        if (lane < 8) {
          const uint32_t w = lane * 4;
          uint32_t reduction = scratch[MIX_OFFSET + w + 0];
          reduction = fnv_dev(reduction, scratch[MIX_OFFSET + w + 1]);
          reduction = fnv_dev(reduction, scratch[MIX_OFFSET + w + 2]);
          reduction = fnv_dev(reduction, scratch[MIX_OFFSET + w + 3]);
          scratch[CMIX_OFFSET + lane] = reduction;
        }
        item.barrier(sycl::access::fence_space::local_space);

        if (lane != 0) return;

        uint32_t seed[16], compressed_mix[8];
#pragma unroll
        for (unsigned w = 0; w < 16; ++w) seed[w] = scratch[SEED_OFFSET + w];
#pragma unroll
        for (unsigned w = 0; w < 8; ++w) compressed_mix[w] = scratch[CMIX_OFFSET + w];

        uint8_t final_hash[32];
        keccak256SeedMix(seed, compressed_mix, final_hash);
        if ((is_test && gid == 0) || mom_meets_target_be(final_hash, d_target)) {
          store_etchash_result(d_result, nonce, final_hash, compressed_mix);
        }
      });
    }),
                        state.device);
  }

  const int hits = mom_take_pow_hits<uint8_t>(*state.result, output, pnonce);
  for (int index = 0; index < hits; ++index)
    std::memcpy(mix_hash + index * HASH_LEN, state.result->mix_hash[index], HASH_LEN);
  return hits;
}
