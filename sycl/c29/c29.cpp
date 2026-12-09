// Copyright GNU GPLv3 (c) 2025-2026 MoneroOcean <support@moneroocean.stream>

// SYCL c29 miner based on Grin GPU Miner (https://github.com/swap-dev/SwapReferenceMiner)
// OpenCL mining code by Jiri Photon Vadura and John Tromp
//
// Performance/portability notes:
// - Intel seed/trim profiles are dominated by bucket scatter atomics and repeated graph trimming.
// - Intel uses 42 trim pairs and at most a 4 MiB handoff to the host cycle finder; portable builds retain 80 pairs
//   and a 1 MiB handoff. The host first leaf-peels the handoff to its 2-core in linear time (cycle.h), which the
//   trimmer's rounds, one leaf layer each, cannot do for deep trees. An Arc B580 runs at its power cap, so it stops
//   after 12 pairs (2.5 M edges, 32 MiB capacity): 1.1% faster than 20 pairs with the search running, and the peel
//   of those edges takes 115-130 ms of one host thread per graph on a loaded i7-11700K (graph period 147 ms; 60-67 ms
//   at 20 pairs, 13 ms at 42). Each graph's search runs on its own thread while the next graphs trim. When the host
//   does not keep up (a CPU miner on the same cores, a slow CPU), Battlemage trims 42 pairs until it has caught up:
//   with RandomX on the same cores about half the graphs go that way, and the host does about as much per graph as
//   at 20 pairs.
// - BZMiner 100.45 provides a controlled B580 reference: 2.62 g/s on Linux and 2.55 g/s on
//   Windows (final five warmed samples, offline benchmark). Its Intel path explicitly rejects
//   A770, whose comparison still uses the 7.40 g/s NVIDIA peer, not a proven hardware ceiling.
// - NVIDIA and AMD seeding is bound by the number of scattered global stores, each costing the same
//   for 4, 8 or 16 bytes, so a work group pairs the edges of a bucket and writes two per store;
//   NVIDIA does the same in the first trim round (seed.inc). Later rounds cannot: both edges of a
//   pair share their source and destination buckets, so adjacent lanes would contend for the same
//   pairing slot.
// - Intel gains nothing from pairing. There it pays to walk each SipHash block twice instead of
//   reading the block's 64 hashes back from thread-private memory.
// - A bucket's byte stride is 16 times an odd number. Strides with many factors of two put every
//   bucket's write position on the same cache sets, which costs AMD 6 ms in every trim round.
// - From the tenth trim pair on the rounds are nearly empty and their cost is clearing the degree
//   counters, so they count in tables an eighth of the size with a per-round hash (trim.inc).
// - Measured per graph: RTX 5060 Ti 160 -> 108 ms, RX 9060 XT 170 -> 133 ms, Arc B580 156 -> 149
//   ms.
// - Keep the complete portable SYCL path available; vendor-specific changes must be capability-gated.
#include <sycl/sycl.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "../lib-internal.h"
#include "../../native/consts.h"
#if defined(_WIN32) && defined(MOM_SYCL_HAS_HIP)
#include "../windows-gpu-memory.h"
#endif
#include "crypto/randomx/blake2/blake2.h"
#include "cycle.h"

#include "state.inc"

namespace {

int c29_portable_test(const uint8_t* input, unsigned input_size, uint8_t* output, const std::string& dev_str);

} // namespace

#include "search.inc"

// Poll this job's asynchronous cycle search, or seed a new graph when input is supplied.
// Completed proofs recover exact edge nonces before returning the pool-ordered hash.
int c29(const unsigned job_ref, const unsigned c29_proof_size, const uint8_t* const input, const unsigned input_size,
        uint8_t* const output, uint32_t* const output_edges, uint64_t* const pnonce, const std::string& dev_str) {
  try {
    if (!output || !output_edges || !pnonce || (input_size && !input))
      throw std::string("c29 requires output, edge, nonce, and nonempty-input pointers");
    if (c29_proof_size != 32 && c29_proof_size != 42) throw std::string("c29 requires proof size 32 or 42");

    // MOM_C29_TEST_EDGE selects the bounded edge-endpoint test. It starts no asynchronous search,
    // so its empty-input poll drains immediately.
    if (mom_env_flag("MOM_C29_TEST_EDGE").value_or(false))
      return input_size ? c29_portable_test(input, input_size, output, dev_str) : -1;

    C29State& state = persistentDeviceState<C29State>(dev_str);
    std::lock_guard<std::mutex> state_lock(state.mutex);
    sycl::queue& compute_queue = state.queue;
    const std::shared_ptr<C29ResultState> result_state = state.result_state;
    // Hand the queued graph to its cycle search: before a job change (so it still searches under its own job), and on
    // a poll without input (the loop drains when it has no more graphs to give).
    const auto finish_pending = [&] {
      if (!state.pending) return;
      std::optional<C29PendingGraph> graph(std::move(state.pending));
      state.pending.reset();
      finish_c29_graph(*graph, state.outputs[graph->slot], compute_queue, state.buffers, state.device, c29_proof_size,
                       result_state, state.search_futures);
    };
    if (!input_size || (state.pending && state.pending->job_ref != job_ref)) finish_pending();
    c29_activate_job(result_state, job_ref);

    // Pop only this job's solution; another device/job may still own the other queue entries.
    bool has_solution = false;
    std::vector<sycl::uint2> solution;
    uint64_t solution_seed[4]{}, solution_nonce = 0;

    {
      std::lock_guard<std::mutex> lock(result_state->mutex);
      for (auto it = result_state->solutions.begin(); it != result_state->solutions.end(); ++it) {
        if (it->job_ref == job_ref) {
          solution = std::move(it->edges);
          solution_seed[0] = it->seed[0];
          solution_seed[1] = it->seed[1];
          solution_seed[2] = it->seed[2];
          solution_seed[3] = it->seed[3];
          solution_nonce = it->nonce;
          result_state->solutions.erase(it);
          has_solution = true;
          break;
        }
      }
    }

    if (has_solution) {
      // The final trim buffer stores (V,U), and cycle reconstruction preserves that order. Packing
      // V into the high half recreates SipHash's U|(V<<32) edge before exact nonce recovery.
      std::vector<uint64_t> recovery_edges;
      recovery_edges.reserve(c29_proof_size);
      for (const auto& edge : solution) recovery_edges.push_back(static_cast<uint64_t>(edge.x()) << 32 | edge.y());

      const uint64_t k0 = solution_seed[0], k1 = solution_seed[1], k2 = solution_seed[2], k3 = solution_seed[3];

      sycl::buffer<uint64_t, 1> buffer_edges{recovery_edges.data(), sycl::range<1>{c29_proof_size}};
      sycl::buffer<uint32_t, 1> buffer_nonces{sycl::range<1>{c29_proof_size}};

      // Valid nonces and the unresolved marker are below INT_MAX, so signed/unsigned min agree.
      compute_queue.submit([&](sycl::handler& handler) {
        sycl::accessor acc_nonces{buffer_nonces, handler, sycl::write_only, sycl::no_init};
        handler.fill(acc_nonces, NUM_EDGES);
      });

      // FluffyRecovery kernel - find nonces that generate solution edges. Battlemage, which runs C29 at its power cap,
      // walks each block once and keeps only its hashes' low halves, the u ids, in 64 registers. A 2^18-bit filter of
      // the proof edges' low u bits in local memory flags the blocks that may hold a proof edge (about one in a
      // hundred by chance), and only those are walked again for the exact compare. Arc B580: 50.4 -> 29.3 ms per
      // recovery, +0.5% at 12 trim pairs.
      using RecoveryLocalAtomic = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                                   sycl::access::address_space::local_space>;
      const sycl::event recovery_event = compute_queue.submit([&](sycl::handler& handler) {
        sycl::accessor acc_edges{buffer_edges, handler, sycl::read_only};
        sycl::accessor acc_nonces{buffer_nonces, handler, sycl::read_write};
        sycl::local_accessor<uint32_t, 1> local_nonces{sycl::range<1>{c29_proof_size}, handler};
#ifdef MOM_C29_INTEL
        if (mom_is_bmg_g21(state.device)) {
          constexpr uint32_t filter_bits = 18, filter_mask = (1u << filter_bits) - 1u, filter_words = 1u << (filter_bits - 5);
          sycl::local_accessor<uint32_t, 1> filter{sycl::range<1>{filter_words}, handler};
          handler.parallel_for(sycl::nd_range<1>(sycl::range<1>(2048 * 256), sycl::range<1>(256)),
                               [=](sycl::nd_item<1> item) MOM_REQD_SG_16 MOM_SYCL_KERNEL_ARGS_RESTRICT {
            const uint32_t gid = item.get_global_id(0);
            const uint32_t lid = item.get_local_id(0);
            if (lid < c29_proof_size) local_nonces[lid] = NUM_EDGES;
            for (uint32_t word = lid; word < filter_words; word += 256u) filter[word] = 0;
            item.barrier(sycl::access::fence_space::local_space);
            if (lid < c29_proof_size) {
              const uint32_t bit = static_cast<uint32_t>(acc_edges[lid]) & filter_mask;
              RecoveryLocalAtomic(filter[bit >> 5]).fetch_or(1u << (bit & 31u));
            }
            item.barrier(sycl::access::fence_space::local_space);
            for (uint32_t block = 0; block < 1024; block += EDGE_BLOCK_SIZE) {
              const uint64_t base_nonce = gid * 1024 + block;
              DeviceSipHash walk{k0, k1, k2, k3};
              uint32_t low[EDGE_BLOCK_SIZE];
              uint64_t last = 0;
#pragma unroll
              for (uint32_t s = 0; s < EDGE_BLOCK_SIZE; s++) {
                last = walk.hash<2, 4>(base_nonce + s);
                low[s] = static_cast<uint32_t>(last);
              }
              uint64_t hits = 0;
#pragma unroll
              for (uint32_t s = 0; s < EDGE_BLOCK_SIZE; s++) {
                const uint32_t bit = (s == EDGE_BLOCK_MASK ? low[s] : low[s] ^ low[EDGE_BLOCK_MASK]) & filter_mask;
                hits |= static_cast<uint64_t>((filter[bit >> 5] >> (bit & 31u)) & 1u) << s;
              }
              if (!hits) continue;
              DeviceSipHash again{k0, k1, k2, k3};
              for (uint32_t s = 0; s < EDGE_BLOCK_SIZE; s++) {
                const uint64_t hash = again.hash<2, 4>(base_nonce + s);
                if (!((hits >> s) & 1u)) continue;
                const uint64_t lookup = s == EDGE_BLOCK_MASK ? last : hash ^ last;
                const uint64_t edge_a = (lookup & EDGE_MASK) | ((lookup >> 32) & EDGE_MASK) << 32;
                for (uint32_t idx = 0; idx < c29_proof_size; idx++)
                  if (acc_edges[idx] == edge_a) RecoveryLocalAtomic(local_nonces[idx]).fetch_min(base_nonce + s);
              }
            }
            item.barrier(sycl::access::fence_space::local_space);
            if (lid < c29_proof_size) c29_global_atomic(acc_nonces, lid).fetch_min(local_nonces[lid]);
          });
          return;
        }
#endif
        handler.parallel_for(sycl::nd_range<1>(sycl::range<1>(2048 * 256), sycl::range<1>(256)),
                             [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
          const uint32_t gid = item.get_global_id(0);
          const uint32_t lid = item.get_local_id(0);

          if (lid < c29_proof_size) local_nonces[lid] = NUM_EDGES;

          item.barrier(sycl::access::fence_space::local_space);

          for (uint32_t block = 0; block < 1024; block += EDGE_BLOCK_SIZE) {
            const uint64_t base_nonce = gid * 1024 + block;
            uint64_t sip_block[EDGE_BLOCK_SIZE];

            siphash_fill_block({k0, k1, k2, k3}, base_nonce, sip_block);
            const uint64_t last = sip_block[EDGE_BLOCK_MASK];

            // Check each generated edge against target edges
            for (int32_t s = EDGE_BLOCK_MASK; s >= 0; s--) {
              const uint64_t lookup = s == EDGE_BLOCK_MASK ? last : sip_block[s] ^ last;
              const uint64_t u = lookup & EDGE_MASK;
              const uint64_t v = (lookup >> 32) & EDGE_MASK;
              const uint64_t edge_a = u | (v << 32);

              // U and V share a numeric range but are distinct graph sides.
              for (uint32_t idx = 0; idx < c29_proof_size; idx++) {
                if (acc_edges[idx] == edge_a) RecoveryLocalAtomic(local_nonces[idx]).fetch_min(base_nonce + s);
              }
            }
          }

          item.barrier(sycl::access::fence_space::local_space);

          if (lid < c29_proof_size) c29_global_atomic(acc_nonces, lid).fetch_min(local_nonces[lid]);
        });
      });

      std::vector<uint32_t> nonces(c29_proof_size, NUM_EDGES);

      // Retire the expensive recovery kernel through the shared low-CPU wait rather than
      // blocking a host accessor inside the runtime; keep its buffers alive through any fault.
      sycl_wait_and_throw(recovery_event, state.device);
      {
        sycl::host_accessor acc{buffer_nonces, sycl::read_only};
        std::memcpy(nonces.data(), acc.get_pointer(), c29_proof_size * sizeof(uint32_t));
      }

      // Reject unresolved or out-of-range nonces before sorting and packing an incomplete proof.
      for (const uint32_t nonce : nonces) {
        if (!mom_c29::is_valid_nonce(nonce)) throw std::string("c29 proof recovery left an edge nonce unresolved");
      }

      // Cuckaroo29 requires the recovered edge nonces in ascending order.
      std::sort(nonces.begin(), nonces.end());

      // Pack the sorted nonces little-endian, EDGE_BITS bits each, into the proof bitstream.
      const uint32_t packed_len = (c29_proof_size * EDGE_BITS + 7) / 8;
      std::vector<uint8_t> packed(packed_len, 0);
      uint32_t bit_pos = 0;

      for (const uint32_t nonce : nonces) {
        for (uint32_t bit = 0; bit < EDGE_BITS; bit++, bit_pos++)
          if (nonce & (1u << bit)) packed[bit_pos / 8] |= (1u << (bit_pos % 8));
      }

      rx_blake2b(output, 32, packed.data(), packed_len);

      // Reverse the 32-byte hash in place to match the pool's expected byte order.
      for (int i = 0; i < 16; i++) std::swap(output[i], output[31 - i]);

      *pnonce = solution_nonce;
      std::memcpy(output_edges, nonces.data(), c29_proof_size * sizeof(uint32_t));

      return 1;              // one solution produced
    } else if (input_size) { // start a new asynchronous solution search
      union {
        uint8_t blake_output[32];
        uint64_t k[4];
      };
      rx_blake2b(blake_output, 32, input, input_size);
      // Queue this graph behind the previous one before reading the previous one's edges, so the device never waits
      // for the host between graphs (Arc B580: about 6 ms per 156 ms graph). That needs host slots (see trim.inc).
      // MOM_C29_PIPELINE=0 reads each graph before the next one is queued, for comparisons.
      static const bool pipeline_requested = mom_env_flag("MOM_C29_PIPELINE").value_or(true);
      const bool pipeline = pipeline_requested && state.outputs[0].count;
      const unsigned slot = state.next_slot;
      // The last graph's search has just started. Searches started before it that are still running mean the host
      // takes longer than the device per graph (a slow CPU, or a CPU miner on the same cores): Battlemage then trims
      // 20 pairs, or 42 with two behind, so the searches neither pile up nor grow, and returns to 12 once they caught
      // up. This backlog is the spare-core test: it adjusts to whatever else runs on the host, and an idle-time gate
      // would miss SMT contention (a CPU miner on every core leaves the siblings idle, yet a peel there slows both).
      // With RandomX on the same two cores (2 or 4 threads) about half the graphs went deeper and C29 stayed above
      // master's 20 pairs; at December 2026 pool prices the GPU gain of 12 pairs outweighs what the CPU miner loses.
      const size_t running = std::count_if(state.search_futures.begin(), state.search_futures.end(), [](auto& search) {
        return search.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
      });
      const size_t searches_behind = running > 1 ? running - 1 : 0;
      C29PendingGraph graph = submit_c29_graph(k[0], k[1], k[2], k[3], job_ref, *pnonce, c29_proof_size, compute_queue,
                                               state.buffers, state.outputs[slot], slot,
                                               state.publish_queue ? &*state.publish_queue : nullptr,
                                               c29_trim_rounds(state.device, searches_behind), result_state);
      state.next_slot ^= 1u;
      finish_pending();
      state.pending.emplace(std::move(graph));
      if (!pipeline) finish_pending();

      return 0; // no immediate results
    } else {    // poll: -1 once every worker has drained, otherwise 0 (still searching)
      std::lock_guard<std::mutex> lock(result_state->mutex);
      const auto it = result_state->running_searches.find(job_ref);
      return it == result_state->running_searches.end() || it->second == 0 ? -1 : 0;
    }
  } catch (const sycl::exception& e) {
    printf("Caught synchronous SYCL exception:\n%s\n", e.what());
    throw;
  }
}

namespace {

// MOM_C29_TEST_EDGE guard: derive the graph key from the header and return the endpoints of edges
// 0, 1, 62 and 63 of the first SipHash block, without trimming or cycle search.
int c29_portable_test(const uint8_t* const input, const unsigned input_size, uint8_t* const output,
                      const std::string& dev_str) {
  // CPU-compatible bounded guard; full C29 vectors retain end-to-end solver coverage on discrete GPUs.
  sycl::queue queue(get_dev(dev_str), sycl::property::queue::in_order{});
  const sycl::device device = queue.get_device();
  union {
    uint8_t blake_output[32];
    uint64_t k[4];
  };
  rx_blake2b(blake_output, 32, input, input_size);
  const DeviceSipHash seed{k[0], k[1], k[2], k[3]};

  const UsmPtr<sycl::uint2> owner = mom_usm_alloc<sycl::uint2>(queue, 4, true, "c29 edge test allocation failed");
  sycl::uint2* const endpoints = owner;
  const sycl::event event = queue.submit([&](sycl::handler& handler) {
    handler.parallel_for(sycl::range<1>{4}, [=](sycl::id<1> item) {
      const uint32_t edge = item[0] == 3 ? 63u : item[0] == 2 ? 62u : item[0];
      uint64_t hash_block[EDGE_BLOCK_SIZE];
      siphash_fill_block(seed, 0, hash_block);
      const uint64_t hash_last = hash_block[EDGE_BLOCK_MASK];
      const uint64_t hash_lookup = edge == EDGE_BLOCK_MASK ? hash_last : hash_block[edge] ^ hash_last;
      endpoints[item] = sycl::uint2{static_cast<uint32_t>(hash_lookup & EDGE_MASK),
                                    static_cast<uint32_t>((hash_lookup >> 32) & EDGE_MASK)};
    });
  });
  sycl_wait_and_throw(event, device);
  for (unsigned i = 0; i < 4; ++i) {
    const uint32_t pair[2] = {endpoints[i].x(), endpoints[i].y()};
    std::memcpy(output + i * sizeof(pair), pair, sizeof(pair));
  }
  return 1;
}

} // namespace
