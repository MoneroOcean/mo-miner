// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#include "../lib-internal.h"

#include <cmath>

#if !defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_HAS_HIP) && !defined(__NVPTX__) && !defined(__AMDGCN__) && \
    !defined(MOM_SYCL_ADAPTIVECPP) && !defined(MOM_SYCL_PORTABLE_OPENCL) &&                                     \
    __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define MOM_AUTOLYKOS2_INTEL_LARGE_GRF 1
#endif

#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif
#include "../hiprtc-api.h"
#endif

#include "../amd-features.h"
#include "../blake2b.h"
#include "../nvidia-features.h"
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
#include "../nvidia-matrix.h"
#endif
#include "../pow-hits.h"
#include "../pow-target.h"

#include "../../native/job-boundary.h"

namespace mom_autolykos2 {

#include "blake2b.inc"
#include "prehash.inc"

// A table limb load; non-temporal only in the AdaptiveCpp HIP-capable workers, the only ones that select it (its LLVM
// metadata reaches the AMDGPU JIT). Every other build reads normally. Fused search: RX 9060 XT (RDNA4) 37.42 -> 37.87
// MH/s, though a bare gather probe read 1 % slower non-temporally there; RX 7900 XT (RDNA3) 152.4 -> 162.9 MH/s.
template <bool Nontemporal> AUTOLYKOS_DEVICE_INLINE uint32_t autolykos_row_load(const uint32_t* const limb) {
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
  if constexpr (Nontemporal) return __builtin_nontemporal_load(limb);
#endif
  return *limb;
}
// Add to a device counter: the nonces a search over a truncated table evaluated.
AUTOLYKOS_DEVICE_INLINE void autolykos_count(uint32_t* const counter, const uint32_t n) {
  sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                   sycl::access::address_space::global_space>(*counter)
      .fetch_add(n);
}

#include "state.inc"

class AutolykosSearchKernel;
class AutolykosSearchLargeGrfKernel;
class AutolykosFusedSearchKernel;

// Release device state before the compiler runtime unloads without escaping exceptions.
void autolykos2_cleanup_states() noexcept { clearPersistentDeviceStates<State>("autolykos2"); }

// Free one-shot diagnostic USM after draining the in-order queue, whose kernels may still use it
// when an exception unwinds the dispatch.
struct QueueUsmFree {
  sycl::queue* queue;
  void operator()(void* const pointer) const noexcept {
    sycl_cleanup_noexcept("autolykos2 diagnostic free", [&] {
      queue->wait_and_throw();
      sycl::free(pointer, *queue);
    });
  }
};

} // namespace mom_autolykos2

using namespace mom_autolykos2;

// Validate the job and dispatch search against height-dependent table or recomputed rows. `hashes` receives the
// nonces evaluated: the batch, or the share of it whose rows a truncated table holds.
int autolykos2(const unsigned, const uint32_t height, const uint8_t* const input, const unsigned input_size,
               uint8_t* const output, uint64_t* const pnonce, const uint8_t* const target, const unsigned intensity,
               const bool is_test, const bool is_benchmark, const std::string& dev_str, uint64_t* const hashes) {
  if (!input || !output || !pnonce || !target || !hashes || input_size < 40 || !intensity)
    throw std::string("Autolykos2 requires input, output, nonce, target, hash count, a header of at least 40 "
                      "bytes, and nonzero intensity");
  *hashes = intensity;

  State& state = persistentDeviceState<State>(dev_str);
  std::lock_guard<std::mutex> state_lock(state.mutex);
  state.ensure_result();
  const uint32_t n_len = autolykos2_n(height);
  const uint64_t n_len_M = modM(n_len); // Lemire magic for the hot `idx % n_len` (see mod_u32)
  const uint64_t n_len_divM = divM64(n_len);
  const uint64_t headroom =
      autolykos_table_headroom(intensity, !state.fused && !state.nonce_fused, state.bhashes_cap, state.held_cap);
  state.ensure_table(height, n_len, is_test, !is_benchmark, headroom);

  AutolykosJobData job{};
  std::memcpy(job.message, input, HASH_LEN);
  std::memcpy(job.target, target, HASH_LEN);

  uint64_t start_nonce = 0;
  std::memcpy(&start_nonce, input + HASH_LEN, sizeof(start_nonce));
  const uint32_t effective_intensity = is_test ? 1 : intensity;
  if (effective_intensity > (std::numeric_limits<uint32_t>::max() - (state.workgroup - 1)) / 8U)
    throw std::string("Autolykos2 intensity is too large");
  if constexpr (mom_sycl_portable_opencl) {
    state.ensure_portable_results(effective_intensity);
    AutolykosPortableResult empty_portable_result{};
    sycl_wait_and_throw(state.portable_results.fill(state.queue, empty_portable_result), state.device);
  } else {
    std::memset(state.result, 0, sizeof(PowHits<>));
  }

  sycl::queue& q = state.queue;
  const uint32_t* const __restrict__ d_table = state.table;
  // A truncated table holds rows 0 .. rows - 1: the table searches evaluate only the nonces whose rows it holds.
  const uint32_t rows = state.table_rows;
  const bool truncated = d_table && rows < n_len;
  const uint32_t local_size = state.workgroup;
  // Diagnostic: log split-search stage timings (this also pins the CUDA pipeline choice).
  const bool profile = mom_env_flag("MOM_AUTOLYKOS2_PROFILE").value_or(false);

#if !defined(MOM_SYCL_PORTABLE_OPENCL)
  const size_t global_size = mom_round_up_size(std::max(effective_intensity, state.workgroup), state.workgroup);
  PowHits<>* const d_result = state.result;
  // Split search defaults on; MOM_AUTOLYKOS2_SPLIT is a diagnostic override that also pins the
  // CUDA pipeline choice instead of timing both.
  const std::optional<bool> split_override = mom_env_flag("MOM_AUTOLYKOS2_SPLIT");
  bool split_table = split_override.value_or(true);
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  const bool auto_pipeline = AutolykosPipelineSelection::eligible(
      mom_is_cuda(state.device), d_table != nullptr && !truncated, is_test, split_override.has_value(), profile);
  split_table = state.pipeline_selection.select(n_len, effective_intensity, local_size, auto_pipeline, split_table);
  const uint64_t pipeline_started = auto_pipeline && state.pipeline_selection.phase < 6 ? mom_now_us() : 0;
#endif
  if (d_table && !is_test && (split_table || truncated)) {
    const bool subgroup_coop = state.subgroup_coop, fused = state.fused, nonce_fused = state.nonce_fused;
    const uint32_t verify_count =
        subgroup_coop && !truncated && State::autolykos_subgroup_coop_verify() && !state.subgroup_coop_verified
            ? std::min<uint32_t>(effective_intensity, 256U)
            : 0U;
    uint32_t* const d_evaluated = truncated ? state.evaluated_counter() : nullptr;
    // The fused kernel keeps the index words in registers; only its optional verification pass stores them.
    if ((!fused && !nonce_fused) || verify_count) state.ensure_bhashes(effective_intensity, truncated);
    uint32_t* const d_bhashes = state.bhashes;
    // The index pass flags the nonces whose rows a truncated table holds; the fused searches check their own.
    uint8_t* const d_held = truncated && !fused && !nonce_fused ? state.held.get() : nullptr;

    // The message bytes as the little-endian words autolykos_index_words_dev hashes.
    uint64_t message_words[4];
    std::memcpy(message_words, job.message, sizeof(message_words));

    const uint64_t profile_t0 = profile ? mom_now_us() : 0;
    sycl::event index_event;
    if (!fused && !nonce_fused)
      index_event = q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(global_size), sycl::range<1>(local_size)),
                       [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
          const uint32_t gid = item.get_global_id(0);
          if (gid >= effective_intensity) return;

          uint32_t words[8];
          const bool first_held =
              autolykos_index_words_dev(message_words, start_nonce + gid, d_table, rows, n_len, n_len_divM, words);
          uint32_t* const out = d_bhashes + static_cast<uint64_t>(gid) * 8U;
#pragma unroll
          for (unsigned i = 0; i < 8; ++i) out[i] = words[i];
          if (d_held) d_held[gid] = first_held && autolykos_rows_held_dev(words, rows, n_len, n_len_M);
        });
      });

    if (profile && !fused && !nonce_fused) sycl_wait_and_throw(index_event, state.device);
    const uint64_t profile_t1 = profile ? mom_now_us() : 0;
    const std::unique_ptr<uint32_t, QueueUsmFree> verify_storage(
        verify_count ? sycl::malloc_device<uint32_t>(static_cast<size_t>(verify_count) * 16U, q) : nullptr,
        QueueUsmFree{&q});
    uint32_t* const verify_sums = verify_storage.get();
    if (verify_count && !verify_sums) throw std::string("Can't allocate Autolykos2 subgroup verification buffer");
    sycl::event search_event;
    if (fused) {
      // One kernel for the whole nonce. A team of eight lanes owns eight nonces: every lane hashes its own nonce's
      // index words and final digest, so no lane idles through a BLAKE2b, and in between the team gathers the 32
      // rows of one nonce at a time with one limb per lane. No index pass leaves the table idle. RTX 5060 Ti:
      // 107.4 -> 116.3 MH/s; at 33 row fetches per nonce that is 3.84 G fetches/s of the 3.93 G/s the card sustains.
      // RX 9060 XT (RDNA4): the index kernel took 2.24 of 55.6 ms per batch; fused, 37.72 -> 38.16 MH/s, 1.26 G
      // fetches/s, 99.3 % of the card's random 32-byte read rate. RX 7900 XT (RDNA3): 154.35 -> 159.19 MH/s. Gathering
      // two nonces per step (64 loads in flight per lane) was no faster.
      uint64_t target_lead = 0;
      for (unsigned i = 0; i < 8; ++i) target_lead = (target_lead << 8) | job.target[i];
      const auto fused_search = [=]<bool Nontemporal>(sycl::nd_item<1> item) {
        const uint32_t gid = item.get_global_id(0);
        const auto sg = item.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
        const uint32_t team_lane = lane & 7U, team_base = lane - team_lane;

        // Lanes past the batch end hash a real nonce too, so every team gathers valid rows; they report nothing. Over a
        // truncated table a nonce is a candidate only if the table holds all 33 of its rows.
        uint32_t words[8];
        bool candidate =
            autolykos_index_words_dev(message_words, start_nonce + gid, d_table, rows, n_len, n_len_divM, words);
        if (truncated) candidate = candidate && autolykos_rows_held_dev(words, rows, n_len, n_len_M);

        // Over a whole table team t gathers its own lanes' nonces, owner j in step j. Over a truncated one the teams
        // share the sub-group's candidates in lane order, so a sub-group takes ceil(candidates / teams) steps instead
        // of eight: a step costs about the same whether its loads run or not (RTX 5060 Ti, 98.5 % of the rows: the
        // eight-step loop evaluated 60.6 % of the nonces at 1.25 times the scan rate, 76 % of the full-table rate).
        const uint32_t teams = static_cast<uint32_t>(sg.get_local_linear_range()) / 8U, team = lane / 8U;
        uint64_t held = 0;
        uint32_t steps = 8, held_count = 0, slot = 0;
        if (truncated) {
          held = sycl::reduce_over_group(sg, candidate ? uint64_t{1} << lane : uint64_t{0}, sycl::bit_or<uint64_t>());
          held_count = static_cast<uint32_t>(__builtin_popcountll(held));
          slot = static_cast<uint32_t>(__builtin_popcountll(held & ((uint64_t{1} << lane) - 1U)));
          steps = (held_count + teams - 1U) / teams;
        }
        uint32_t sum[8] = {};
        for (uint32_t owner = 0; owner < steps; ++owner) {
          // A truncated table's last step leaves the teams past the last candidate without loads.
          const uint32_t team_slot = owner * teams + team;
          const bool take = !truncated || team_slot < held_count;
          const uint32_t source = !truncated ? team_base + owner : take ? autolykos_nth_lane(held, team_slot) : lane;
          uint32_t owner_words[8];
#pragma unroll
          for (unsigned i = 0; i < 8; ++i) owner_words[i] = mom_select_from_group(sg, words[i], source);
          uint64_t partial[4] = {};
#pragma unroll
          for (unsigned k = 0; k < K_LEN; ++k) {
            const unsigned wi = k >> 2;
            const uint32_t idx =
                autolykos_index_from_words_dev(owner_words[wi], owner_words[(wi + 1U) & 7U], k & 3U, n_len, n_len_M);
            if (take)
              partial[k & 3U] += autolykos_row_load<Nontemporal>(d_table + static_cast<uint64_t>(idx) * 8U + team_lane);
          }
          const uint64_t column = (partial[0] + partial[1]) + (partial[2] + partial[3]);

          // Carry from limb 7 toward limb 0, as in the cooperative kernel below.
          uint32_t carry = 0, output_limb = 0;
#pragma unroll
          for (unsigned step = 0; step < 8; ++step) {
            if (team_lane == 7U - step) {
              const uint64_t with_carry = column + carry;
              output_limb = static_cast<uint32_t>(with_carry);
              carry = static_cast<uint32_t>(with_carry >> 32);
            }
            carry = mom_select_from_group(sg, carry, team_base + 7U - step);
          }
          // The owner takes its sum from the team that gathered it.
          const bool owned = truncated ? candidate && slot / teams == owner : team_lane == owner;
          const uint32_t from = truncated ? slot % teams * 8U : team_base;
#pragma unroll
          for (unsigned i = 0; i < 8; ++i) {
            const uint32_t value = mom_select_from_group(sg, output_limb, from + i);
            if (owned) sum[i] = value;
          }
        }
        if (truncated) {
          const uint32_t evaluated = sycl::reduce_over_group(
              sg, candidate && gid < effective_intensity ? 1U : 0U, sycl::plus<uint32_t>());
          if (lane == 0 && evaluated) autolykos_count(d_evaluated, evaluated);
        }
        if (gid >= effective_intensity || !candidate) return;
        if (gid < verify_count) {
#pragma unroll
          for (unsigned i = 0; i < 8; ++i) {
            d_bhashes[static_cast<uint64_t>(gid) * 8U + i] = words[i];
            verify_sums[static_cast<uint64_t>(gid) * 8U + i] = sum[i];
          }
        }

        // The final block on message words: the sum's big-endian bytes read as little-endian words.
        uint64_t final_state[8], final_message[16];
#pragma unroll
        for (unsigned i = 0; i < 4; ++i)
          final_message[i] =
              static_cast<uint64_t>(autolykos_swap32_dev(sum[2 * i])) | (static_cast<uint64_t>(autolykos_swap32_dev(sum[2 * i + 1])) << 32);
#pragma unroll
        for (unsigned i = 4; i < 16; ++i) final_message[i] = 0;
        blake2b256_init_dev(final_state);
        blake2b_compress_dev(final_state, final_message, 32, true);
        if (gid < verify_count) {
          uint32_t* const digest = verify_sums + (static_cast<uint64_t>(verify_count) + gid) * 8U;
#pragma unroll
          for (unsigned i = 0; i < 4; ++i) {
            digest[2 * i] = static_cast<uint32_t>(final_state[i]);
            digest[2 * i + 1] = static_cast<uint32_t>(final_state[i] >> 32);
          }
        }
        // A digest whose first eight bytes exceed the target's cannot meet it; the exact byte-wise check and
        // its stack buffer run only for the rare survivor.
        if (bswap64_dev(final_state[0]) > target_lead) return;
        uint8_t final_hash[32];
#pragma unroll
        for (unsigned i = 0; i < 32; ++i)
          final_hash[i] = static_cast<uint8_t>(final_state[i >> 3] >> (8U * (i & 7U)));
        if (mom_meets_target_be(final_hash, job.target)) mom_store_pow_hit(d_result, start_nonce + gid, final_hash);
      };
      const bool nontemporal = state.nontemporal_rows;
      search_event = q.submit([&](sycl::handler& h) {
        const sycl::nd_range<1> range{sycl::range<1>(global_size), sycl::range<1>(local_size)};
        if (nontemporal)
          h.parallel_for(range, [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
            fused_search.template operator()<true>(item);
          });
        else
          h.parallel_for(range, [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
            fused_search.template operator()<false>(item);
          });
      });
    } else if (subgroup_coop) {
      const size_t coop_global = mom_round_up_size(static_cast<uint64_t>(effective_intensity) * 8U, local_size);
      search_event = q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(coop_global), sycl::range<1>(local_size)),
                       [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
          const uint32_t thread = item.get_global_id(0);
          const uint32_t gid = thread >> 3;
          const bool active = gid < effective_intensity && (!d_held || d_held[gid]);
          const auto sg = item.get_sub_group();
          const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
          const uint32_t team_lane = lane & 7U, team_base = lane - team_lane;

          // One lane owns one big-endian limb. The eight hash words are loaded coalesced once, then
          // native subgroup permutes broadcast the two words needed for each sliding 32-bit index.
          const uint32_t word = active ? d_bhashes[static_cast<uint64_t>(gid) * 8U + team_lane] : 0U;
          uint64_t partial[4] = {};
#pragma unroll
          for (unsigned k = 0; k < K_LEN; ++k) {
            const unsigned wi = k >> 2;
            const uint32_t word0 = mom_select_from_group(sg, word, team_base + wi);
            const uint32_t word1 = mom_select_from_group(sg, word, team_base + ((wi + 1U) & 7U));
            const uint32_t idx = autolykos_index_from_words_dev(word0, word1, k & 3U, n_len, n_len_M);
            if (active) { partial[k & 3U] += d_table[static_cast<uint64_t>(idx) * 8U + team_lane]; }
          }
          const uint64_t column = (partial[0] + partial[1]) + (partial[2] + partial[3]);

          // Propagate the carry from least-significant limb 7 toward limb 0. Broadcasting one
          // 64-bit column at each of eight steps keeps every group operation converged.
          uint32_t carry = 0, output_limb = 0;
#pragma unroll
          for (unsigned step = 0; step < 8; ++step) {
            const uint32_t owner = team_base + 7U - step;
            if (team_lane == 7U - step) {
              const uint64_t with_carry = column + carry;
              output_limb = static_cast<uint32_t>(with_carry);
              carry = static_cast<uint32_t>(with_carry >> 32);
            }
            // Every lane needs the carry for the next, more-significant owner. The column itself
            // is already resident on its owner, so broadcasting its low/high halves is redundant.
            carry = mom_select_from_group(sg, carry, owner);
          }

          uint32_t sum[8];
#pragma unroll
          for (unsigned i = 0; i < 8; ++i) {
            const uint32_t value = mom_select_from_group(sg, output_limb, team_base + i);
            if (team_lane == 0) sum[i] = value;
          }
          if (truncated) {
            const uint32_t evaluated =
                sycl::reduce_over_group(sg, active && team_lane == 0 ? 1U : 0U, sycl::plus<uint32_t>());
            if (lane == 0 && evaluated) autolykos_count(d_evaluated, evaluated);
          }
          if (!active || team_lane != 0) return;
          if (gid < verify_count) {
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) verify_sums[static_cast<uint64_t>(gid) * 8U + i] = sum[i];
          }

          uint8_t final_input[32];
#pragma unroll
          for (unsigned i = 0; i < 8; ++i) store32_be_dev(final_input + i * 4, sum[i]);
          uint8_t final_hash[32];
          blake2b256_oneblock_dev(final_input, sizeof(final_input), final_hash);
          if (mom_meets_target_be(final_hash, job.target)) mom_store_pow_hit(d_result, start_nonce + gid, final_hash);
        });
      });
    } else {
      search_event = q.submit([&](sycl::handler& h) {
        const sycl::nd_range<1> range{sycl::range<1>(global_size), sycl::range<1>(local_size)};
#if defined(MOM_AUTOLYKOS2_INTEL_LARGE_GRF)
        const auto search = [=]<bool Fused>(sycl::nd_item<1> item) {
          const uint32_t gid = item.get_global_id(0);
          if (gid >= effective_intensity) return;

          uint32_t words[9];
          if constexpr (Fused) {
            if (!autolykos_index_words_dev(message_words, start_nonce + gid, d_table, rows, n_len, n_len_divM, words))
              return;
            if (truncated && !autolykos_rows_held_dev(words, rows, n_len, n_len_M)) return;
          } else {
            const uint32_t* const hash_words = d_bhashes + static_cast<uint64_t>(gid) * 8U;
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) words[i] = hash_words[i];
          }
#else
        const auto search = [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
          const uint32_t gid = item.get_global_id(0);
          if (gid >= effective_intensity) return;

          const uint32_t* const hash_words = d_bhashes + static_cast<uint64_t>(gid) * 8U;
          uint32_t words[9];
#pragma unroll
          for (unsigned i = 0; i < 8; ++i) words[i] = hash_words[i];
#endif
          words[8] = words[0];
          if (d_held && !d_held[gid]) return;
          if (truncated) autolykos_count(d_evaluated, 1U);

          uint32_t sum[8] = {};
          // Unroll the K_LEN table-row reads so the independent random loads issue
          // in parallel (memory-level parallelism) and hide DRAM latency instead
          // of stalling one-at-a-time (the read loop is the autolykos2 bottleneck).
#pragma unroll
          for (unsigned k = 0; k < K_LEN; ++k) {
            const unsigned word_index = k >> 2;
            // Keep this decode inline: the shared helper costs the B580 3.6% (38.29 vs 39.73 MH/s) on this path.
            uint32_t idx;
            switch (k & 3U) {
            case 0: idx = words[word_index]; break;
            case 1: idx = (words[word_index] << 8) | (words[word_index + 1] >> 24); break;
            case 2: idx = (words[word_index] << 16) | (words[word_index + 1] >> 16); break;
            default: idx = (words[word_index] << 24) | (words[word_index + 1] >> 8); break;
            }
            idx = mod_u32(idx, n_len, n_len_M);
            add_limbs_dev(sum, d_table + static_cast<uint64_t>(idx) * (TABLE_ENTRY_BYTES / sizeof(uint32_t)));
          }

          uint8_t final_input[32];
#pragma unroll
          for (unsigned i = 0; i < 8; ++i) store32_be_dev(final_input + i * 4, sum[i]);

          uint8_t final_hash[32];
          blake2b256_oneblock_dev(final_input, sizeof(final_input), final_hash);
          if (mom_meets_target_be(final_hash, job.target)) mom_store_pow_hit(d_result, start_nonce + gid, final_hash);
        };
#if defined(MOM_AUTOLYKOS2_INTEL_LARGE_GRF)
        // BMG-G21: with the 256-entry register file the 32 unrolled row reads and their carry
        // chains stay in registers (Arc B580 39.26 -> 39.90 MH/s). The index kernel loses 0.7%
        // with it and keeps the default file; an Arc A770 run on the large file showed no gain.
        if (mom_is_bmg_g21(state.device) && !nonce_fused)
          return h.parallel_for<AutolykosSearchLargeGrfKernel>(
              range, sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
              [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT { search.template operator()<false>(item); });
        // The per-nonce search runs on 16-wide sub-groups. Left to choose, the driver's compiler took SIMD32 for the
        // release frontend's code once the truncated-table checks came in, and spilled 11,200 bytes: Arc B580 47.61
        // MH/s, against 53.59 for 0.9.9's SIMD16 kernel. At SIMD16 this one spills nothing.
        if (nonce_fused)
          return h.parallel_for<AutolykosFusedSearchKernel>(
              range, [=](sycl::nd_item<1> item) MOM_REQD_SG_16 MOM_SYCL_KERNEL_ARGS_RESTRICT {
                search.template operator()<true>(item);
              });
        h.parallel_for<AutolykosSearchKernel>(range, [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
          search.template operator()<false>(item);
        });
#else
        h.parallel_for<AutolykosSearchKernel>(range, search);
#endif
      });
    }
    sycl_wait_and_throw(search_event, state.device);
    if (verify_count) {
      const std::unique_ptr<uint32_t, QueueUsmFree> mismatch_storage(sycl::malloc_shared<uint32_t>(1, q),
                                                                     QueueUsmFree{&q});
      uint32_t* const mismatches = mismatch_storage.get();
      if (!mismatches) throw std::string("Can't allocate Autolykos2 subgroup verification counter");
      *mismatches = 0;
      const size_t verify_global = mom_round_up_size(verify_count, local_size);
      sycl_wait_and_throw(q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(verify_global), sycl::range<1>(local_size)),
                       [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
          const uint32_t gid = item.get_global_id(0);
          if (gid >= verify_count) return;
          // Recompute the index words with the byte-wise reference routine, so the check
          // also covers the index kernel's register-only form of that hash.
          uint8_t index_hash[32];
          autolykos_index_hash_dev(job.message, start_nonce + gid, d_table, height, n_len, n_len_divM, index_hash);
          const uint32_t* const hash_words = d_bhashes + static_cast<uint64_t>(gid) * 8U;
          uint32_t words[9];
          bool differs = false;
#pragma unroll
          for (unsigned i = 0; i < 8; ++i) {
            words[i] = load32_be_dev(index_hash + i * 4);
            differs |= words[i] != hash_words[i];
          }
          words[8] = words[0];
          uint32_t expected[8] = {};
          // Keep this overlapping-byte decode independent so debug mode also catches index
          // window mismatches, not just subgroup-sum errors.
#pragma unroll
          for (unsigned k = 0; k < K_LEN; ++k) {
            const unsigned wi = k >> 2;
            uint32_t idx;
            switch (k & 3U) {
            case 0: idx = words[wi]; break;
            case 1: idx = (words[wi] << 8) | (words[wi + 1] >> 24); break;
            case 2: idx = (words[wi] << 16) | (words[wi + 1] >> 16); break;
            default: idx = (words[wi] << 24) | (words[wi + 1] >> 8); break;
            }
            idx = mod_u32(idx, n_len, n_len_M);
            add_limbs_dev(expected, d_table + static_cast<uint64_t>(idx) * (TABLE_ENTRY_BYTES / sizeof(uint32_t)));
          }
#pragma unroll
          for (unsigned i = 0; i < 8; ++i) differs |= expected[i] != verify_sums[static_cast<uint64_t>(gid) * 8U + i];
          if (fused) {
            // The fused kernel hashes the sum on message words; compare its digest with the byte-wise routine.
            uint8_t final_input[32], final_hash[32];
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) store32_be_dev(final_input + i * 4, expected[i]);
            blake2b256_oneblock_dev(final_input, sizeof(final_input), final_hash);
            const uint32_t* const digest = verify_sums + (static_cast<uint64_t>(verify_count) + gid) * 8U;
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
              const uint8_t* const b = final_hash + i * 4;
              differs |= digest[i] != (static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
                                       (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24));
            }
          }
          if (differs) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(*mismatches)
                .fetch_add(1U);
          }
        });
      }),
                          state.device);
      const uint32_t mismatch_count = *mismatches;
      if (mismatch_count)
        throw std::string("Autolykos2 subgroup verification failed: ") + std::to_string(mismatch_count) + " of " +
            std::to_string(verify_count) + " index hashes, accumulator sums or final digests differ";
      state.subgroup_coop_verified = true;
      std::fprintf(stderr, "Autolykos2 subgroup sums verified for %u nonces\n", verify_count);
    }
    const uint64_t evaluated = truncated ? state.evaluated_count() : effective_intensity;
    if (profile) {
      const uint64_t profile_t2 = mom_now_us();
      std::fprintf(stderr,
                   "AUTOLYKOS2_PROFILE split%s intensity=%u local=%u index=%.3fms search=%.3fms "
                   "total=%.3fms rows=%u evaluated=%llu\n",
                   fused && state.nontemporal_rows ? "-fused-nontemporal"
                   : fused || nonce_fused           ? "-fused"
                   : subgroup_coop      ? "-subgroup-coop"
                                        : "",
                   effective_intensity, local_size, static_cast<double>(profile_t1 - profile_t0) / 1000.0,
                   static_cast<double>(profile_t2 - profile_t1) / 1000.0,
                   static_cast<double>(profile_t2 - profile_t0) / 1000.0, rows,
                   static_cast<unsigned long long>(evaluated));
    }

    if (truncated) *hashes = evaluated;
    const int found = mom_take_pow_hits(*state.result, output, pnonce);
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    if (pipeline_started) state.pipeline_selection.observe(static_cast<double>(mom_now_us() - pipeline_started));
#endif
    return found;
  }
#endif

  const uint64_t profile_t0 = profile ? mom_now_us() : 0;
  sycl::event search_event;
#if defined(MOM_SYCL_PORTABLE_OPENCL)
  search_event = q.submit([&](sycl::handler& h) {
    auto results = state.portable_results.device_view<sycl::access_mode::write>(h);
    h.parallel_for(sycl::range<1>{effective_intensity}, [=](sycl::id<1> item) {
      const uint32_t gid = item[0];
      const uint64_t nonce = start_nonce + gid;
      uint8_t index_hash[32];
      // The portable kernel derives every row, so the table lookup folds away at compile time.
      autolykos_index_hash_dev(job.message, nonce, nullptr, height, n_len, n_len_divM, index_hash);

      uint32_t sum[8] = {};
#pragma unroll
      for (unsigned k = 0; k < K_LEN; ++k) {
        const uint32_t idx = mod_u32((static_cast<uint32_t>(index_hash[(k + 0) & 31U]) << 24) |
                                         (static_cast<uint32_t>(index_hash[(k + 1) & 31U]) << 16) |
                                         (static_cast<uint32_t>(index_hash[(k + 2) & 31U]) << 8) |
                                         static_cast<uint32_t>(index_hash[(k + 3) & 31U]),
                                     n_len, n_len_M);
        uint8_t digest[32];
        autolykos_prehash_digest_dev(idx, height, digest);
        uint32_t decoded[8];
        digest_to_limbs_dev(digest, decoded);
        add_limbs_dev(sum, decoded);
      }

      uint8_t final_input[32];
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) store32_be_dev(final_input + i * 4, sum[i]);
      uint8_t final_hash[32];
      blake2b256_oneblock_dev(final_input, sizeof(final_input), final_hash);

      AutolykosPortableResult candidate{};
      if (is_test || mom_meets_target_be(final_hash, job.target)) {
        candidate.found = 1;
        candidate.nonce = nonce;
#pragma unroll
        for (unsigned i = 0; i < HASH_LEN; ++i) candidate.output[i] = final_hash[i];
      }
      results[gid] = candidate;
    });
  });
#else
  // The same nonces in consecutive launches on the in-order queue; with a table one launch is short anyway. Without one
  // the first launch of each batch is timed and plans the rest (blake2b.inc).
  size_t launch_items = d_table ? global_size
                                : autolykos_recompute_launch_items(global_size, state.compute_units, local_size,
                                                                   state.recompute_items, state.recompute_us);
  double max_launch_ms = 0;
  size_t launches = 0;
  for (size_t first = 0, items = 0; first < global_size; first += items, ++launches) {
    items = std::min(launch_items, global_size - first);
    const uint32_t base = static_cast<uint32_t>(first);
    const bool timed = profile || (!d_table && first == 0);
    const uint64_t launch_t0 = timed ? mom_now_us() : 0;
    search_event = q.submit([&](sycl::handler& h) {
      sycl::local_accessor<uint32_t, 1> shared_index(sycl::range<1>(64), h);
      sycl::local_accessor<uint32_t, 1> shared_data(sycl::range<1>(512), h);
      h.parallel_for(sycl::nd_range<1>(sycl::range<1>(items), sycl::range<1>(local_size)),
                     [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
        const uint32_t gid = base + static_cast<uint32_t>(item.get_global_id(0));
        const uint32_t local_id = item.get_local_id(0);
        const bool active = gid < effective_intensity;

        const uint64_t nonce = start_nonce + gid;
        uint32_t indices[K_LEN];
#pragma unroll
        for (unsigned i = 0; i < K_LEN; ++i) indices[i] = 0;

        if (active) {
          uint8_t index_hash[32];
          autolykos_index_hash_dev(job.message, nonce, d_table, height, n_len, n_len_divM, index_hash);

#pragma unroll
          for (unsigned k = 0; k < K_LEN; ++k) {
            indices[k] = mod_u32(((static_cast<uint32_t>(index_hash[(k + 0) & 31U]) << 24) |
                                  (static_cast<uint32_t>(index_hash[(k + 1) & 31U]) << 16) |
                                  (static_cast<uint32_t>(index_hash[(k + 2) & 31U]) << 8) |
                                  static_cast<uint32_t>(index_hash[(k + 3) & 31U])),
                                 n_len, n_len_M);
          }
        }

        uint32_t sum[8] = {};

        if (d_table && local_size == 64) {
          const uint32_t thread_id = local_id & 7U;
          const uint32_t hash_id = local_id >> 3;
          for (unsigned k = 0; k < K_LEN; ++k) {
            shared_index[local_id] = indices[k];
            item.barrier(sycl::access::fence_space::local_space);

#pragma unroll
            for (unsigned group = 0; group < 8; ++group) {
              const uint32_t source_lane = hash_id + group * 8U;
              const uint32_t* const table_item =
                  d_table + static_cast<uint64_t>(shared_index[source_lane]) * (TABLE_ENTRY_BYTES / sizeof(uint32_t));
              shared_data[(group * 64U) + (hash_id * 8U) + thread_id] = table_item[thread_id];
            }
            item.barrier(sycl::access::fence_space::local_space);

            uint64_t carry = 0;
            for (int i = 7; i >= 0; --i) {
              const uint64_t v = static_cast<uint64_t>(sum[i]) + shared_data[local_id * 8U + i] + carry;
              sum[i] = static_cast<uint32_t>(v);
              carry = v >> 32;
            }
            item.barrier(sycl::access::fence_space::local_space);
          }
        } else {
          if (!active) return;
          for (unsigned k = 0; k < K_LEN; ++k) {
            uint32_t limbs[8];
            table_item_limbs_dev(d_table, indices[k], height, limbs);
            add_limbs_dev(sum, limbs);
          }
        }

        if (!active) return;

        uint8_t final_input[32];
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) store32_be_dev(final_input + i * 4, sum[i]);

        uint8_t final_hash[32];
        blake2b256_oneblock_dev(final_input, sizeof(final_input), final_hash);
        if (is_test || mom_meets_target_be(final_hash, job.target)) { mom_store_pow_hit(d_result, nonce, final_hash); }
      });
    });
    if (timed) {
      sycl_wait_and_throw(search_event, state.device);
      const uint64_t launch_us = mom_now_us() - launch_t0;
      max_launch_ms = std::max(max_launch_ms, static_cast<double>(launch_us) / 1000.0);
      if (!d_table && first == 0) {
        state.recompute_items = items;
        state.recompute_us = launch_us;
        launch_items = autolykos_recompute_launch_items(global_size, state.compute_units, local_size, items, launch_us);
      }
    }
  }
#endif
  sycl_wait_and_throw(search_event, state.device);
  if (profile) {
    const uint64_t profile_t1 = mom_now_us();
#if defined(MOM_SYCL_PORTABLE_OPENCL)
    const size_t launches = 1;
    const double max_launch_ms = static_cast<double>(profile_t1 - profile_t0) / 1000.0;
#endif
    std::fprintf(stderr,
                 "AUTOLYKOS2_PROFILE single intensity=%u local=%u total=%.3fms launches=%zu max_launch=%.3fms "
                 "table=%u\n",
                 effective_intensity, local_size, static_cast<double>(profile_t1 - profile_t0) / 1000.0, launches,
                 max_launch_ms, d_table ? 1U : 0U);
  }

#if defined(MOM_SYCL_PORTABLE_OPENCL)
  std::vector<AutolykosPortableResult> portable_results(effective_intensity);
  state.portable_results.read(portable_results.data(), portable_results.size());
  int hits = 0;
  for (const AutolykosPortableResult& candidate : portable_results) {
    if (!candidate.found) continue;
    pnonce[hits] = candidate.nonce;
    std::memcpy(output + hits * HASH_LEN, candidate.output, HASH_LEN);
    if (++hits == static_cast<int>(GPU_MAX_HITS)) break;
  }
  return hits;
#else
  const int found = mom_take_pow_hits(*state.result, output, pnonce);
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  if (pipeline_started) state.pipeline_selection.observe(static_cast<double>(mom_now_us() - pipeline_started));
#endif
  return found;
#endif
}
