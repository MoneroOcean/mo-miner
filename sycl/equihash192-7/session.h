#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "../lib-internal.h"
#include "../nvidia-features.h"
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif
#include "../amd-features.h"
#include "../hiprtc-api.h"
#endif
#include "layout.h"

namespace mom_equihash192_7::direct {

#if defined(MOM_SYCL_HAS_HIP)
constexpr unsigned default_round0_partitions = 8;
#else
constexpr unsigned default_round0_partitions = 2;
#endif

#if !defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_ADAPTIVECPP_CUDA) && !defined(MOM_SYCL_PORTABLE_OPENCL) && \
    (defined(MOM_SYCL_HAS_HIP) || defined(MOM_EQUIHASH192_7_TILED_ARENA))
#define MOM_EQUIHASH192_7_HAS_COMPACT
#endif

struct Solution {
  std::array<std::uint32_t, Spec::proof_indices> indices{};
  std::array<std::uint8_t, Spec::solution_length> encoded{};
};

class BucketArenaOverflow : public std::overflow_error {
public:
  explicit BucketArenaOverflow(const std::string& detail = {})
      : std::overflow_error("Equihash(192,7) bucket arena overflow" + detail) {}
};

template <typename Arena = ProductionArena, unsigned Round0WorkGroup = 1024, unsigned Round1WorkGroup = 1024,
          unsigned Round2WorkGroup = 1024, unsigned Round3WorkGroup = 1024, unsigned Round4WorkGroup = 1024,
          unsigned Round5WorkGroup = 1024, unsigned RootWorkGroup = 1024,
          unsigned Round0Partitions = default_round0_partitions>
class Session {
public:
  using Layout = typename Arena::Layout;
  using Round0 = LaunchLayout<Round0WorkGroup, typename Arena::Level0Layout>;
  using Round1 = LaunchLayout<Round1WorkGroup, typename Arena::Round1Layout>;
  using Round2 = LaunchLayout<Round2WorkGroup, typename Arena::Round2Layout>;
  using Round3 = LaunchLayout<Round3WorkGroup, typename Arena::Round3Layout>;
  using Round4 = LaunchLayout<Round4WorkGroup, typename Arena::Round4Layout>;
  using Round5 = LaunchLayout<Round5WorkGroup, typename Arena::Round5Layout>;
  using Root = LaunchLayout<RootWorkGroup, typename Arena::Round6Layout>;
  // Root counts vary with the header. Keep enough result space for valid high-count jobs instead
  // of failing an otherwise healthy device when a header narrowly exceeds the former 4096 limit.
  static constexpr std::uint32_t root_capacity = 8192;
  // Round-three records under one root candidate (submit_recover_leaves' split_refs).
  static constexpr unsigned split_refs_per_candidate = Spec::proof_indices >> 3;
  // Compact parent-bin recovery filters up to compact_raw_roots (1024) raw roots by root_parents_distinct and packs
  // the surviving distinct candidates (typically 2-6) into compact_packed_capacity (64) slots for parent-bin
  // resolution. 248*64 + 6*1024 = 22,016 words (88,064 B).
  static constexpr std::uint32_t compact_raw_roots = 1024, compact_packed_capacity = 64;
  static constexpr std::size_t compact_ref_words =
      static_cast<std::size_t>(compact_packed_capacity) * (8 + 16 + 32 + 64 + 128) +
      static_cast<std::size_t>(compact_raw_roots) * (2 + 4);
  static constexpr std::size_t compact_refs_bytes = compact_ref_words * sizeof(std::uint32_t);
  static_assert(compact_ref_words == 22016 && compact_refs_bytes == 88064);

  // Create an ordered queue and allocate persistent storage after checking the device limits.
  // MOM_EQUIHASH192_7_PROFILE enables queue profiling and per-stage timing reports.
  explicit Session(const sycl::device& device)
      : queue_(device, mom_in_order_properties(mom_env_flag("MOM_EQUIHASH192_7_PROFILE").value_or(false))),
        level_zero_(sycl_is_level_zero_gpu(device)), tiled_(tiled_hybrid_fits(device)) {
#ifdef MOM_SYCL_HAS_HIP
    cache_partition_inputs_ = device.get_info<sycl::info::device::local_mem_size>() >= required_cache_local_bytes;
#endif
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
    try {
      std::string architecture;
      if (mom_is_hip(device) && mom::hip_queue_architecture(queue_, architecture, nullptr)) {
        wide_start_ = mom::amd::prefers_equihash192_7_13bit_start(architecture);
        compact_target_ = mom::amd::prefers_equihash192_7_parent_bin_records(architecture);
      }
    } catch (...) {
      // Optional performance information must not make an otherwise usable device fail.
    }
    unsigned long log_level = 0;
    debug_log_ = mom_parse_env_ulong("log_level", log_level) && log_level >= 3;
#endif
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    cuda_ranges_ = cuda_ranges_sm(mom::nvidia::compute_capability(device));
    cuda_wide_ranges_ = cuda_wide_ranges_sm(mom::nvidia::compute_capability(device));
#elif defined(MOM_SYCL_HAS_CUDA) // the device query exists only in CUDA workers (nvidia-features.h)
    // DPC++ measures no CUDA layout. SM 8.9 starts on the 13-bit one (RTX 4060 Ti +9.0% same-session over 12-bit).
    if (mom_is_cuda(device) && mom::nvidia::compute_capability(device) == 89) cuda_arena_ = 1;
    head_only_round3_ = mom_is_cuda(device);
#endif
#ifdef MOM_EQUIHASH192_7_TILED_ARENA
    if (tiled_) {
      try {
        allocate();
        init_compact();
        return;
      } catch (const std::string&) {
        // TiledHybridArena's arenas did not fit beside the card's other users: free them for the bucket-major ones.
        level0_ = {}, round1_ = {}, round2_ = {}, round3_heads_ = {}, round3_tails_ = {};
        round4_ = {}, round5_ = {}, round6_ = {};
        tiled_ = false;
        arena_slots_ = Layout::slot_count;
      }
    }
#endif
    allocate();
    init_compact();
  }

  // Drain live submissions before the UsmPtr members free their storage.
  ~Session() {
    sycl_cleanup_noexcept("equihash192_7 session wait", [&] { queue_.wait_and_throw(); });
  }

  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  // Choose a locally supported cached-input variant and return independently verified canonical proofs.
  std::vector<Solution> run(const std::uint8_t (&header)[Spec::header_length]) {
    const auto run_slots = [&] {
#ifdef MOM_SYCL_HAS_HIP
      if (cache_partition_inputs_) return run_with_cache<true>(header);
#endif
      return run_with_cache<false>(header);
    };
#ifdef MOM_EQUIHASH192_7_HAS_COMPACT
#ifdef MOM_SYCL_HAS_HIP
    if (compact_ && !(overflowed_queued_ && std::memcmp(header, overflowed_header_, Spec::header_length) == 0)) {
#else
    if (compact_) {
#endif
      try {
        std::vector<Solution> solutions = [&] {
#ifdef MOM_SYCL_HAS_HIP
          if (compact_left_parent_) {
            if (cache_partition_inputs_)
              return wide_start_ ? run_layout<CompactWideLeftArena, true>(header)
                                 : run_layout<CompactProdLeftArena, true>(header);
            return wide_start_ ? run_layout<CompactWideLeftArena, false>(header)
                               : run_layout<CompactProdLeftArena, false>(header);
          }
          if (cache_partition_inputs_)
            return wide_start_ ? run_layout<CompactArena<RetryArena>, true>(header)
                               : run_layout<CompactArena<Arena>, true>(header);
          return wide_start_ ? run_layout<CompactArena<RetryArena>, false>(header)
                             : run_layout<CompactArena<Arena>, false>(header);
#elif defined(MOM_EQUIHASH192_7_TILED_ARENA)
          if (tiled_) return run_layout<CompactArena<TiledHybridArena>, false>(header);
          return run_layout<CompactArena<HybridArena>, false>(header);
#endif
        }();
        if (mom_env_flag("MOM_EQUIHASH192_7_COMPACT_COMPARE").value_or(false)) {
          const auto reference = run_slots();
          const bool same =
              solutions.size() == reference.size() &&
              std::equal(solutions.begin(), solutions.end(), reference.begin(),
                         [](const Solution& a, const Solution& b) { return a.encoded == b.encoded; });
          std::fprintf(stderr, "Equihash192_7 compact compare: compact %zu slot %zu%s\n", solutions.size(),
                       reference.size(), same ? "" : " DIFFER");
          if (!same) throw std::runtime_error("Equihash(192,7) compact and slot proofs differ");
        }
        return solutions;
      } catch (const BucketArenaOverflow&) {
        // Any compact overflow, parent-bin miss, or root-capacity breach falls back to the slot solver.
      }
    }
#endif
    return run_slots();
  }

private:
  template <bool CacheInput>
  // Retry the same header after bounded arena overflow; explicit diagnostic layout overrides stay strict.
  std::vector<Solution> run_with_cache(const std::uint8_t (&header)[Spec::header_length]) {
    if (mom_env_flag("MOM_EQUIHASH192_7_HYBRID_ARENA").value_or(false))
      return run_layout<HybridArena, CacheInput>(header);
    if (mom_env_flag("MOM_EQUIHASH192_7_RETRY_ARENA").value_or(false))
      return run_layout<RetryArena, CacheInput>(header);
#ifdef MOM_SYCL_HAS_HIP
    if (wide_start_ && !(overflowed_queued_ && std::memcmp(header, overflowed_header_, Spec::header_length) == 0)) {
      try {
        auto solutions = run_layout<RetryArena, CacheInput>(header);
        count_wide_start(false);
        return solutions;
      } catch (const BucketArenaOverflow&) {
        count_wide_start(true);
        return run_layout<Arena, CacheInput>(header);
      }
    }
    overflowed_queued_ = false; // a queued 13-bit solve of this header overflowed: straight to the 12-bit layout
#endif
    if constexpr (std::is_same_v<Arena, ProductionArena>) {
      // Profiling and explicit geometry diagnostics retain their single-layout contract.
      if (mom_is_cuda(queue_.get_device()) && !mom_env_flag("MOM_EQUIHASH192_7_PROFILE").value_or(false)) {
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
        if (cuda_arena_ < 0) return select_cuda_arena<CacheInput>(header);
#endif
        if (cuda_arena_ == 1) {
          try {
            return run_layout<RetryArena, CacheInput>(header);
          } catch (const BucketArenaOverflow&) { return run_layout<Arena, CacheInput>(header); }
        }
      }
    }
    if (level_zero_) {
      try {
#ifdef MOM_EQUIHASH192_7_TILED_ARENA
        if (tiled_) return run_layout<TiledHybridArena, CacheInput>(header);
#endif
        return run_layout<HybridArena, CacheInput>(header);
      } catch (const BucketArenaOverflow&) {
        try {
          return run_layout<RetryArena, CacheInput>(header);
        } catch (const BucketArenaOverflow&) {
          if constexpr (std::is_same_v<Arena, RetryArena>) throw;
          return run_layout<Arena, CacheInput>(header);
        }
      }
    }
    try {
      return run_layout<Arena, CacheInput>(header);
    } catch (const BucketArenaOverflow&) {
      if constexpr (std::is_same_v<Arena, RetryArena>) throw;
      return run_layout<RetryArena, CacheInput>(header);
    }
  }

#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  // SM 6.1, 7.0 and 8.6 join every bucket over disjoint ranges of its local bins, with read-only non-coherent loads
  // in the pair loops (ZHash's SM 6.1 plan): the flat rounds reload partners that their L1 does not keep (SM 6.1
  // caches ordinary global loads in L2 only). Same-session against the flat rounds: GTX 1080 Ti +71%, V100 +29%,
  // RTX 3060 +5% (+3.4% over the DPC++ worker); SM 7.5 gains on cuda_wide_ranges_sm's counts only. Ranges select
  // exactly the pairs of the flat rounds; a range past its selected slots counts as an arena overflow.
  static constexpr bool cuda_ranges_sm(const int sm) { return sm == 61 || sm == 70 || sm == 75 || sm == 86; }

  // The 12-bit layout on the 13-bit layout's range counts (cuda_range_partitions' Wide): half the bin scans while a
  // range's partner rows still fit the 3-4 MB L2. Same-session over master's choice: RTX 2060 SUPER +2.8% over the
  // flat rounds (12.60 -> 12.95 I/s; 8/8/8/8/4/4/4 ranges lost 4.9%), RTX 3060 +1.9% over its 13-bit buckets
  // (12.43 -> 12.67 I/s; the session now keeps 12-bit).
  static constexpr bool cuda_wide_ranges_sm(const int sm) { return sm == 75 || sm == 86; }

  // Different CUDA devices favor different bucket widths. Warm both existing layouts, then
  // time A/B/B/A on one header without JIT bias or extra allocations. Compare every canonical
  // proof before keeping a choice; only bucket overflow permits the other layout as a fallback.
  template <bool CacheInput>
  std::vector<Solution> select_cuda_arena(const std::uint8_t (&header)[Spec::header_length]) {
    std::vector<Solution> reference;
    double seconds[2]{};
    unsigned active = 0;
    try {
      constexpr unsigned order[]{0, 1, 0, 1, 1, 0};
      for (unsigned step = 0; step < 6; ++step) {
        active = order[step];
        const auto begin = std::chrono::steady_clock::now();
        auto solutions = active ? run_layout<RetryArena, CacheInput>(header) : run_layout<Arena, CacheInput>(header);
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        if (step == 0) reference = solutions;
        else if (!std::equal(reference.begin(), reference.end(), solutions.begin(), solutions.end(),
                             [](const auto& a, const auto& b) { return a.encoded == b.encoded; }))
          throw std::runtime_error("Equihash(192,7) CUDA arena proof mismatch");
        if (step >= 2) seconds[active] += elapsed;
      }
    } catch (const BucketArenaOverflow&) {
      auto solutions = active ? run_layout<Arena, CacheInput>(header) : run_layout<RetryArena, CacheInput>(header);
      cuda_arena_ = 1 - active;
      return solutions;
    }
    // Retain the old layout across small timing differences; this is a per-device session choice.
    cuda_arena_ = seconds[1] * 1.02 < seconds[0] ? 1 : 0;
    std::fprintf(stderr, "equihash192_7: selected %u-bit buckets (12-bit %.2f, 13-bit %.2f I/s)\n", 12u + cuda_arena_,
                 2.0 / seconds[0], 2.0 / seconds[1]);
    return reference;
  }
#endif

  template <typename ActiveArena, bool CacheInput>
  // Run all collision stages in compatible retained storage, then recover, verify, and deduplicate roots.
  std::vector<Solution> run_layout(const std::uint8_t (&header)[Spec::header_length]) {
    constexpr unsigned forced_rank = is_hybrid_arena<ActiveArena>                 ? 1u
                                     : ActiveArena::Layout::bucket_bits == 13     ? 2u
                                                                                  : 3u;
    if (forced_overflow() >= forced_rank) throw BucketArenaOverflow(" (test)");
    const auto started = std::chrono::steady_clock::now();
    const bool profile = mom_env_flag("MOM_EQUIHASH192_7_PROFILE").value_or(false) && profile_reports_ < 8;
    if (profile) { ++profile_reports_; }
    static_assert(ActiveArena::Layout::slot_count == Layout::slot_count ||
                  ActiveArena::Layout::slot_count == tiled_slot_count);
    // Only a session that allocated TiledHybridArena's slots may run it.
    if (ActiveArena::Layout::slot_count > arena_slots_)
      throw std::logic_error("Equihash(192,7) layout exceeds the session's arenas");
    std::array<std::uint64_t, 10> input{};
    std::uint32_t status[4]{};
    MomSyclHostTransferGuard input_transfer(queue_, "equihash192_7 input upload");
    std::array<sycl::event, 9> stages;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    if constexpr (std::is_same_v<ActiveArena, ProductionArena> || std::is_same_v<ActiveArena, RetryArena>) {
      if (cuda_wide_ranges_) submit_solve<ActiveArena, CacheInput, true, true>(header, input.data(), stages);
      else if (cuda_ranges_) submit_solve<ActiveArena, CacheInput, true>(header, input.data(), stages);
      else submit_solve<ActiveArena, CacheInput>(header, input.data(), stages);
    } else
#endif
      submit_solve<ActiveArena, CacheInput>(header, input.data(), stages);
    // A D2H submission behind live kernels can itself busy-spin. Complete recovery first so the
    // low-CPU result-copy wait starts after submission has become nonblocking.
    sycl_wait_and_throw(stages.back(), queue_.get_device());
    return finish_layout<ActiveArena>(header, status, stages, started, profile);
  }

  // cuda_ranges_sm's ranges per bucket of round `Round` (6: the root round): 2^15 per level through round 3 and 2^14
  // behind it, the shape of the partitioned backends. Wide gives the 12-bit layout the 13-bit layout's counts.
  template <typename ActiveArena, bool Wide = false>
  static constexpr unsigned cuda_range_partitions(const unsigned round) {
    const unsigned bits = Wide && ActiveArena::Layout::bucket_bits == 12 ? 13 : ActiveArena::Layout::bucket_bits;
    return 1u << ((round < 4 ? 15 : 14) - bits);
  }

  // HIP partitions per bucket of round `round` (0-5): 8/8/8/8/4/4 (round 0: Round0Partitions); the 13-bit layout takes
  // cuda_range_partitions' 4/4/4/4/2/2, half the key rescans, which its cached inputs still fit (60,500 of 64 KiB).
  // Compact 13-bit rounds 2 and 3 halve their partition count to 2 when runtime local_mem_size admits them.
  template <typename ActiveArena> static constexpr unsigned hip_partitions(const unsigned round) {
    if (ActiveArena::Layout::bucket_bits == 13) return cuda_range_partitions<ActiveArena>(round);
    return round == 0 ? Round0Partitions : round < 4 ? 8u : 4u;
  }

  // Upload `header`'s input (staged in `input`, host memory that outlives the copy) and queue every solver stage.
  // CudaRanges runs every round on cuda_range_partitions (Wide: cuda_wide_ranges_sm's counts) with non-coherent
  // partner loads (cuda_ranges_sm).
  template <typename ActiveArena, bool CacheInput, bool CudaRanges = false, bool Wide = false>
  void submit_solve(const std::uint8_t (&header)[Spec::header_length], std::uint64_t* input,
                    std::array<sycl::event, 9>& stages) {
    using ActiveRound0 = LaunchLayout<Round0WorkGroup, typename ActiveArena::Level0Layout>;
    using ActiveRound1 = LaunchLayout<Round1WorkGroup, typename ActiveArena::Round1Layout>;
    using ActiveRound2 = LaunchLayout<Round2WorkGroup, typename ActiveArena::Round2Layout>;
    using ActiveRound3 = LaunchLayout<Round3WorkGroup, typename ActiveArena::Round3Layout>;
    using ActiveRound4 = LaunchLayout<Round4WorkGroup, typename ActiveArena::Round4Layout>;
    using ActiveRound5 = LaunchLayout<Round5WorkGroup, typename ActiveArena::Round5Layout>;
    constexpr unsigned active_root_work_group = is_hybrid_arena<ActiveArena> ? 512 : RootWorkGroup;
    using ActiveRound6 = LaunchLayout<active_root_work_group, typename ActiveArena::Round6Layout>;
    auto* level0 = reinterpret_cast<typename ActiveArena::Level0Record*>(level0_.get());
    auto* round1 = reinterpret_cast<typename ActiveArena::Round1Record*>(round1_.get());
    auto* round2 = reinterpret_cast<typename ActiveArena::Round2Record*>(round2_.get());
#ifdef MOM_SYCL_HAS_HIP
    auto* round3 = reinterpret_cast<typename ActiveArena::Round3Record*>(round3_.get());
#endif
    auto* round4 = reinterpret_cast<typename ActiveArena::Round4Record*>(round4_.get());
    auto* round5 = reinterpret_cast<typename ActiveArena::Round5Record*>(round5_.get());
    auto* round6 = reinterpret_cast<typename ActiveArena::Round6Record*>(round6_.get());
    mom_equihash::hash_header_midstate<Spec>(header, input);
    input[8] = mom_equihash::load64_le(header + 128);
    input[9] = mom_equihash::load32_le(header + 136);
    queue_.memcpy(input_, input, 10 * sizeof(std::uint64_t));
    clear();
    stages[0] = mom_equihash::submit_generation_bucketed_full<Spec, ActiveRound0>(queue_, input_, input_ + 8, level0,
                                                                                  counts_[0], overflow_);
    constexpr unsigned round0_partitions = CudaRanges ? cuda_range_partitions<ActiveArena, Wide>(0)
                                           : is_hybrid_arena<ActiveArena> ? 2
#ifdef MOM_SYCL_HAS_HIP
                                                                          : hip_partitions<ActiveArena>(0);
#else
                                                                          : Round0Partitions;
#endif
#ifdef MOM_SYCL_HAS_HIP
    if constexpr (compact<ActiveArena> && CacheInput)
      stages[1] = mom_equihash::submit_bucket_round_bucketed_full<
          Spec, ActiveRound0, ActiveRound1, typename ActiveArena::Round1Record, round0_partitions, false, true>(
          queue_, level0, counts_[0], round1, counts_[1], overflow_);
    else
#endif
      stages[1] = mom_equihash::submit_bucket_round_bucketed_full<
          Spec, ActiveRound0, ActiveRound1, typename ActiveArena::Round1Record, round0_partitions, CudaRanges>(
          queue_, level0, counts_[0], round1, counts_[1], overflow_);
    const auto round = [&](const auto active_bits, const auto partitions, auto in_layout, auto out_layout,
                           auto out_record_tag, const auto* in_records, const std::uint32_t* in_counts,
                           auto out_records, std::uint32_t* out_counts) {
      constexpr unsigned Bits = decltype(active_bits)::value, Parts = decltype(partitions)::value;
      using L1 = decltype(in_layout);
      using L2 = decltype(out_layout);
      using R1 = std::remove_const_t<std::remove_reference_t<decltype(in_records[0])>>;
      using R2 = std::remove_pointer_t<decltype(out_record_tag)>;
#ifdef MOM_SYCL_HAS_HIP
      return mom_equihash::submit_collision_round_bucketed_partitioned<Spec, Bits, L1, L2, R1, R2, Parts, CacheInput>(
          queue_, in_records, in_counts, out_records, out_counts, overflow_);
#else
      // Bits (the input's fields) 7, 6, 4 and 3 are rounds 1, 2, 4 and 5.
      if constexpr (CudaRanges)
        return mom_equihash::submit_collision_round_bucketed_partitioned<
            Spec, Bits, L1, L2, R1, R2, cuda_range_partitions<ActiveArena, Wide>(Bits >= 6 ? 1 : 4), false, false,
            true>(queue_, in_records, in_counts, out_records, out_counts, overflow_);
      if (level_zero_)
        return mom_equihash::submit_collision_round_bucketed_partitioned<Spec, Bits, L1, L2, R1, R2, Parts>(
            queue_, in_records, in_counts, out_records, out_counts, overflow_);
      return mom_equihash::submit_collision_round_bucketed<Spec, Bits, L1, L2, R1, R2>(
          queue_, in_records, in_counts, out_records, out_counts, overflow_);
#endif
    };
    constexpr unsigned round1_parts =
#ifdef MOM_SYCL_HAS_HIP
        hip_partitions<ActiveArena>(1);
#else
        1u << (15 - ActiveRound1::bucket_bits);
#endif
    constexpr unsigned round2_parts =
#ifdef MOM_SYCL_HAS_HIP
        hip_partitions<ActiveArena>(2);
#else
        is_hybrid_arena<ActiveArena> ? 2u : 4u;
#endif
    constexpr unsigned late_parts =
#ifdef MOM_SYCL_HAS_HIP
        hip_partitions<ActiveArena>(4);
#else
        2u;
#endif
    stages[2] = round(std::integral_constant<unsigned, 7>{}, std::integral_constant<unsigned, round1_parts>{},
                      ActiveRound1{}, ActiveRound2{}, round2, round1, counts_[1], round2, counts_[2]);
#ifdef MOM_SYCL_HAS_HIP
    if constexpr (compact<ActiveArena> && ActiveArena::Layout::bucket_bits == 13 && CacheInput) {
      if (compact_l2_two_part_) {
        using CappedL2 = mom_equihash::CappedSelection<ActiveRound2, compact_l2_two_part_cap>;
        stages[3] = mom_equihash::submit_collision_round_bucketed_partitioned<
            Spec, 6, CappedL2, ActiveRound3, typename ActiveArena::Round2Record, typename ActiveArena::Round3Record,
            2u, true>(queue_, round2, counts_[2], round3, counts_[3], overflow_);
      } else {
        stages[3] = round(std::integral_constant<unsigned, 6>{}, std::integral_constant<unsigned, round2_parts>{},
                          ActiveRound2{}, ActiveRound3{}, round3, round2, counts_[2], round3, counts_[3]);
      }
      if (compact_l3_two_part_) {
        stages[4] = mom_equihash::submit_collision_round_bucketed_partitioned<
            Spec, 5, ActiveRound3, ActiveRound4, typename ActiveArena::Round3Record, typename ActiveArena::Round4Record,
            2u, true>(queue_, round3, counts_[3], round4, counts_[4], overflow_);
      } else {
        stages[4] = round(std::integral_constant<unsigned, 5>{},
                          std::integral_constant<unsigned, hip_partitions<ActiveArena>(3)>{}, ActiveRound3{},
                          ActiveRound4{}, round4, round3, counts_[3], round4, counts_[4]);
      }
    } else {
      stages[3] = round(std::integral_constant<unsigned, 6>{}, std::integral_constant<unsigned, round2_parts>{},
                        ActiveRound2{}, ActiveRound3{}, round3, round2, counts_[2], round3, counts_[3]);
      stages[4] = round(std::integral_constant<unsigned, 5>{},
                        std::integral_constant<unsigned, hip_partitions<ActiveArena>(3)>{}, ActiveRound3{},
                        ActiveRound4{}, round4, round3, counts_[3], round4, counts_[4]);
    }
#else
    // head_only_round3_ is set on DPC++ CUDA devices only, which never take compact, Level Zero or ranged rounds.
    const bool head_only = !compact<ActiveArena> && !CudaRanges && head_only_round3_;
    if constexpr (compact<ActiveArena>) {
      stages[3] = round(std::integral_constant<unsigned, 6>{}, std::integral_constant<unsigned, 2>{}, ActiveRound2{},
                        ActiveRound3{}, static_cast<typename ActiveArena::Round3Record*>(nullptr), round2, counts_[2],
                        mom_equihash::SplitRecordHeadOutput{round3_heads_.get()}, counts_[3]);
      stages[4] = mom_equihash::submit_split_collision_round_bucketed_partitioned<
          Spec, ActiveRound3, ActiveRound4, typename ActiveArena::Round3Record, typename ActiveArena::Round4Record, 4>(
          queue_, round3_heads_.get(), nullptr, counts_[3], round4, counts_[4], overflow_);
    } else {
      const mom_equihash::SplitRecordOutput round3{round3_heads_, round3_tails_};
      if (head_only)
        stages[3] = mom_equihash::submit_collision_round_bucketed<Spec, 6, ActiveRound2, ActiveRound3,
                                                                  typename ActiveArena::Round2Record,
                                                                  typename ActiveArena::Round3Record>(
            queue_, round2, counts_[2], mom_equihash::SplitRecordHeadOutput{round3_heads_}, counts_[3], overflow_);
      else
        stages[3] =
            round(std::integral_constant<unsigned, 6>{}, std::integral_constant<unsigned, round2_parts>{},
                  ActiveRound2{}, ActiveRound3{}, (typename ActiveArena::Round3Record*)nullptr, round2, counts_[2],
                  round3, counts_[3]);
      if constexpr (CudaRanges)
        stages[4] = mom_equihash::submit_split_collision_round_bucketed_partitioned<
            Spec, ActiveRound3, ActiveRound4, typename ActiveArena::Round3Record, typename ActiveArena::Round4Record,
            cuda_range_partitions<ActiveArena, Wide>(3), false, false, true>(queue_, round3_heads_, round3_tails_,
                                                                             counts_[3], round4, counts_[4], overflow_);
      else if (head_only)
        stages[4] = mom_equihash::submit_split_collision_round_bucketed<Spec, ActiveRound3, ActiveRound4,
                                                                        typename ActiveArena::Round3Record,
                                                                        typename ActiveArena::Round4Record, false>(
            queue_, round3_heads_, round3_tails_, counts_[3], round4, counts_[4], overflow_);
      else
        stages[4] =
            level_zero_
                ? mom_equihash::submit_split_collision_round_bucketed_partitioned<
                      Spec, ActiveRound3, ActiveRound4, typename ActiveArena::Round3Record,
                      typename ActiveArena::Round4Record, 4>(queue_, round3_heads_, round3_tails_, counts_[3], round4,
                                                             counts_[4], overflow_)
                : mom_equihash::submit_split_collision_round_bucketed<Spec, ActiveRound3, ActiveRound4,
                                                                      typename ActiveArena::Round3Record,
                                                                      typename ActiveArena::Round4Record>(
                      queue_, round3_heads_, round3_tails_, counts_[3], round4, counts_[4], overflow_);
    }
#endif
    stages[5] = round(std::integral_constant<unsigned, 4>{}, std::integral_constant<unsigned, late_parts>{},
                      ActiveRound4{}, ActiveRound5{}, round5, round4, counts_[4], round5, counts_[5]);
    stages[6] = round(std::integral_constant<unsigned, 3>{}, std::integral_constant<unsigned, late_parts>{},
                      ActiveRound5{}, ActiveRound6{}, round6, round5, counts_[5], round6, counts_[6]);
    // A CudaRanges bin range past its selected slots counts as an arena overflow: the header re-runs on the other
    // layout.
    if constexpr (CudaRanges)
      stages[7] = mom_equihash::submit_zero_root_round_bucketed_partitioned<
          Spec, ActiveRound6, typename ActiveArena::Round6Record, cuda_range_partitions<ActiveArena, Wide>(6), false,
          true>(queue_, round6, counts_[6], roots_, root_count_, root_capacity, overflow_);
    else
      stages[7] = mom_equihash::submit_zero_root_round_bucketed<Spec, ActiveRound6>(queue_, round6, counts_[6], roots_,
                                                                                    root_count_, root_capacity);
    if constexpr (compact<ActiveArena>) {
      stages[8] = submit_compact_recovery<ActiveArena>();
    } else {
      // The left-parent rounds (QueuedArena) resolve their candidates' right parents first, the last round's and then
      // the four of the round before it, for the first resolved_roots candidates: a solve with more re-runs
      // synchronously.
      std::uint32_t candidates = root_capacity;
      if constexpr (resolves_right_parents<ActiveArena>) {
        using Round5Layout = typename ActiveArena::Round5Layout;
        using Round6Layout = typename ActiveArena::Round6Layout;
        candidates = resolved_roots;
        const auto* const roots = roots_.get();
        const std::uint32_t* const resolved = resolved_.get();
        const auto half = [=](const unsigned candidate, const unsigned index) {
          return index ? mom_equihash::load_collision_right<Spec, 1>(roots[candidate])
                       : mom_equihash::load_collision_left<Spec, 1>(roots[candidate]);
        };
        mom_equihash::submit_resolve_right_parents<Spec, Round6Layout, typename ActiveArena::Round5Record,
                                                   typename ActiveArena::Round6Record, Round5Layout, 2, 64>(
            queue_, round5, counts_[5], round6, half, root_count_, resolved_.get(), 0, candidates);
        mom_equihash::submit_resolve_right_parents<Spec, Round5Layout, typename ActiveArena::Round4Record,
                                                   typename ActiveArena::Round5Record,
                                                   typename ActiveArena::Round4Layout, 4, 64>(
            queue_, round4, counts_[4], round5,
            // A half's two round-5 records: its stored left parent, then its resolved right one (both ~0u when that
            // was not found, which also covers a half outside the arena). This level reads the first 2 * resolved_roots
            // words of resolved_ and writes the disjoint range behind them.
            [=](const unsigned candidate, const unsigned index) {
          const std::uint32_t right = resolved[2 * candidate + index / 2];
          if (index % 2 != 0 || right == ~0u) return right;
          const auto& record = round6[mom_equihash::reference_position<Round6Layout>(half(candidate, index / 2))];
          return mom_equihash::load_left_parent_bucket(record) * Round5Layout::bucket_slot_capacity +
                 mom_equihash::load_left_parent_slot(record);
        }, root_count_, resolved_.get() + 2 * resolved_roots, 0, candidates);
      }
#ifndef MOM_SYCL_HAS_HIP
      if (head_only) {
        // The candidates' round-three references, then those records' tails, then the recovery that reads them.
        submit_recover_leaves<ActiveArena>(queue_, level0, round1, round2, round3_heads_, round3_tails_, round4, round5,
                                           round6, roots_, root_count_, candidates, leaves_, valid_, resolved_.get(),
                                           packed_count_, queued_roots, split_refs_.get());
        mom_equihash::submit_resolve_split_tails<Spec, typename ActiveArena::Round3Layout,
                                                 typename ActiveArena::Round3Record,
                                                 typename ActiveArena::Round2Layout>(
            queue_, round2, counts_[2], round3_heads_, round3_tails_, split_refs_.get(), root_count_, candidates,
            split_refs_per_candidate);
      }
#endif
      stages[8] = submit_recover_leaves<ActiveArena>(
#ifdef MOM_SYCL_HAS_HIP
          queue_, level0, round1, round2, round3, round4, round5, round6,
#else
          queue_, level0, round1, round2, round3_heads_, round3_tails_, round4, round5, round6,
#endif
          roots_, root_count_, candidates, leaves_, valid_, resolved_.get(), packed_count_, queued_roots);
    }
  }

  // Submit packed compact parent-bin recovery on the in-order queue: filter up to compact_raw_roots by
  // root_parents_distinct and resolve only the surviving packed candidates (<= compact_packed_capacity).
  template <typename ActiveArena> sycl::event submit_compact_recovery() {
    static_assert(compact<ActiveArena>);
    using L0 = typename ActiveArena::Level0Layout;
    using L1 = typename ActiveArena::Round1Layout;
    using L2 = typename ActiveArena::Round2Layout;
    using L3 = typename ActiveArena::Round3Layout;
    using L4 = typename ActiveArena::Round4Layout;
    using L5 = typename ActiveArena::Round5Layout;
    using L6 = typename ActiveArena::Round6Layout;
    auto* level0 = reinterpret_cast<const typename ActiveArena::Level0Record*>(level0_.get());
    auto* round1 = reinterpret_cast<const typename ActiveArena::Round1Record*>(round1_.get());
    auto* round2 = reinterpret_cast<const typename ActiveArena::Round2Record*>(round2_.get());
#ifdef MOM_SYCL_HAS_HIP
    auto* round3 = reinterpret_cast<const typename ActiveArena::Round3Record*>(round3_.get());
#else
    const mom_equihash::SplitRecordInput<typename ActiveArena::Round3Record> round3{round3_heads_.get(), nullptr};
#endif
    auto* round4 = reinterpret_cast<const typename ActiveArena::Round4Record*>(round4_.get());
    auto* round5 = reinterpret_cast<const typename ActiveArena::Round5Record*>(round5_.get());
    auto* round6 = reinterpret_cast<const typename ActiveArena::Round6Record*>(round6_.get());
    constexpr std::size_t P = compact_packed_capacity;
    std::uint32_t* const r4 = compact_refs_.get();
    std::uint32_t* const r3 = r4 + 8 * P;
    std::uint32_t* const r2 = r4 + 24 * P;
    std::uint32_t* const r1 = r4 + 56 * P;
    std::uint32_t* const r0 = r4 + 120 * P;
    std::uint32_t* const res6 = r4 + 248 * P;
    std::uint32_t* const res5 = res6 + 2 * static_cast<std::size_t>(compact_raw_roots);
    if constexpr (resolves_right_parents<ActiveArena>) {
      const auto* const roots = roots_.get();
      const auto half = [=](const unsigned candidate, const unsigned index) {
        return index ? mom_equihash::load_collision_right<Spec, 1>(roots[candidate])
                     : mom_equihash::load_collision_left<Spec, 1>(roots[candidate]);
      };
      mom_equihash::submit_resolve_right_parents<Spec, L6, typename ActiveArena::Round5Record,
                                                 typename ActiveArena::Round6Record, L5, 2, 64, 1>(
          queue_, round5, counts_[5], round6, half, root_count_, res6, 0, compact_raw_roots);
      mom_equihash::submit_resolve_right_parents<Spec, L5, typename ActiveArena::Round4Record,
                                                 typename ActiveArena::Round5Record, L4, 4, 64, 1>(
          queue_, round4, counts_[4], round5,
          [=](const unsigned candidate, const unsigned index) {
        const std::uint32_t right = res6[2 * candidate + index / 2];
        if (index % 2 != 0 || right == ~0u) return right;
        const std::uint32_t child6 = half(candidate, index / 2);
        if (child6 >= L6::slot_count) return ~0u;
        const auto& record = round6[mom_equihash::reference_position<L6>(child6)];
        return mom_equihash::load_left_parent_bucket(record) * L5::bucket_slot_capacity +
               mom_equihash::load_left_parent_slot(record);
      }, root_count_, res5, 0, compact_raw_roots);
    }
    submit_compact_prefix<ActiveArena>(queue_, round5, round6, roots_.get(), root_count_, compact_raw_roots, r4,
                                       valid_.get(), packed_count_, compact_packed_capacity, compact_misses_, res6);
    mom_equihash::submit_resolve_parent_bins<Spec, L4, L3, 8, 256>(
        queue_, round4, round3, counts_[3], r4, r3, packed_count_, compact_misses_, 0, compact_packed_capacity);
    mom_equihash::submit_resolve_parent_bins<Spec, L3, L2, 16, 256>(queue_, round3, round2, counts_[2], r3, r2,
                                                                    packed_count_, compact_misses_, 0,
                                                                    compact_packed_capacity);
    mom_equihash::submit_resolve_parent_bins<Spec, L2, L1, 32, 256>(queue_, round2, round1, counts_[1], r2, r1,
                                                                    packed_count_, compact_misses_, 0,
                                                                    compact_packed_capacity);
    if constexpr (mom_equihash::keeps_parent_bin<typename ActiveArena::Round1Record>) {
      mom_equihash::submit_resolve_parent_bins<Spec, L1, L0, 64, 256>(queue_, round1, level0, counts_[0], r1, r0,
                                                                      packed_count_, compact_misses_, 0,
                                                                      compact_packed_capacity);
      return submit_compact_gather<ActiveArena>(queue_, level0, round1, r0, packed_count_, 0, compact_packed_capacity,
                                                compact_packed_capacity, leaves_.get(), valid_.get(), compact_misses_);
    } else {
      return submit_compact_gather<ActiveArena>(queue_, level0, round1, r1, packed_count_, 0, compact_packed_capacity,
                                                compact_packed_capacity, leaves_.get(), valid_.get(), compact_misses_);
    }
  }

  // Read back the synchronous solve's status and candidate proofs (its queue is idle), then verify them.
  template <typename ActiveArena>
  std::vector<Solution> finish_layout(const std::uint8_t (&header)[Spec::header_length], std::uint32_t (&status)[4],
                                      const std::array<sycl::event, 9>& stages,
                                      const std::chrono::steady_clock::time_point started, const bool profile) {
    using ActiveRound0 = LaunchLayout<Round0WorkGroup, typename ActiveArena::Level0Layout>;
    using ActiveRound1 = LaunchLayout<Round1WorkGroup, typename ActiveArena::Round1Layout>;
    using ActiveRound2 = LaunchLayout<Round2WorkGroup, typename ActiveArena::Round2Layout>;
    using ActiveRound3 = LaunchLayout<Round3WorkGroup, typename ActiveArena::Round3Layout>;
    using ActiveRound4 = LaunchLayout<Round4WorkGroup, typename ActiveArena::Round4Layout>;
    using ActiveRound5 = LaunchLayout<Round5WorkGroup, typename ActiveArena::Round5Layout>;
    constexpr unsigned active_root_work_group = is_hybrid_arena<ActiveArena> ? 512 : RootWorkGroup;
    using ActiveRound6 = LaunchLayout<active_root_work_group, typename ActiveArena::Round6Layout>;
    constexpr std::size_t status_bytes = (compact<ActiveArena> ? 4u : 2u) * sizeof(std::uint32_t);
    // The queue is idle now. HIP waits for the small result copies natively: polling each of them cost a ~0.25-ms
    // wakeup per solve (RX 9060 XT +0.5 %). Other backends keep the low-CPU poll.
#ifdef MOM_SYCL_HAS_HIP
    queue_.memcpy(status, overflow_, status_bytes).wait_and_throw();
#else
    sycl_wait_and_throw(queue_.memcpy(status, overflow_, status_bytes), queue_.get_device());
#endif
    std::uint32_t overflow = status[0], root_count = status[1];
    if constexpr (compact<ActiveArena>) {
      const std::uint32_t packed = status[2], misses = status[3];
      if (overflow != 0 || root_count > compact_raw_roots || packed > compact_packed_capacity || misses != 0)
        throw BucketArenaOverflow(misses != 0 ? " (compact miss)"
                                  : root_count > compact_raw_roots ? " (compact roots)"
                                  : packed > compact_packed_capacity ? " (compact packed)"
                                                                     : " (compact)");
      root_count = packed;
    }
    if (overflow != 0) {
      std::string detail;
      std::vector<std::uint32_t> bucket_counts(count_stride);
      MomSyclHostTransferGuard overflow_transfer(queue_, "equihash192_7 overflow readback");
      constexpr std::array<std::uint32_t, 7> capacities{
          ActiveRound0::bucket_slot_capacity, ActiveRound1::bucket_slot_capacity, ActiveRound2::bucket_slot_capacity,
          ActiveRound3::bucket_slot_capacity, ActiveRound4::bucket_slot_capacity, ActiveRound5::bucket_slot_capacity,
          ActiveRound6::bucket_slot_capacity};
      for (unsigned round = 0; round < counts_.size(); ++round) {
        sycl_wait_and_throw(
            queue_.memcpy(bucket_counts.data(), counts_[round], bucket_counts.size() * sizeof(bucket_counts[0])),
            queue_.get_device());
        const auto maximum = *std::max_element(bucket_counts.begin(), bucket_counts.end());
        if (maximum > capacities[round]) detail += " r" + std::to_string(round) + "=" + std::to_string(maximum);
      }
      throw BucketArenaOverflow(detail);
    }
    if (root_count > root_capacity)
      throw std::overflow_error("Equihash(192,7) root arena overflow: " + std::to_string(root_count));
    const auto device_done = std::chrono::steady_clock::now();
    std::vector<std::uint32_t> leaves(static_cast<std::size_t>(root_count) * Spec::proof_indices);
    std::vector<std::uint8_t> valid(root_count);
    MomSyclHostTransferGuard result_transfer(queue_, "equihash192_7 readback");
    if (root_count != 0) {
      queue_.memcpy(valid.data(), valid_, valid.size());
#ifdef MOM_SYCL_HAS_HIP
      queue_.memcpy(leaves.data(), leaves_, leaves.size() * sizeof(leaves[0])).wait_and_throw();
#else
      sycl_wait_and_throw(queue_.memcpy(leaves.data(), leaves_, leaves.size() * sizeof(leaves[0])),
                          queue_.get_device());
#endif
    }
    std::vector<Solution> solutions = verified(header, root_count, leaves.data(), valid.data());
    const auto host_done = std::chrono::steady_clock::now();
    if (profile) {
      std::array<double, 9> stage_ms{};
      for (unsigned i = 0; i < stages.size(); ++i) stage_ms[i] = mom_event_ms(stages[i]);
      const auto elapsed_ms = [](const auto begin, const auto end) {
        return std::chrono::duration<double, std::milli>(end - begin).count();
      };
      std::fprintf(stderr,
                   "equihash192_7 profile layout=%ux%u/%ux%u/%ux%u/%ux%u/%ux%u/%ux%u/%ux%u "
                   "roots=%u unique=%zu wall_ms=%.3f host_ms=%.3f "
                   "stage_ms=gen:%.3f,r0:%.3f,r1:%.3f,r2:%.3f,r3:%.3f,r4:%.3f,r5:%.3f,root:%.3f,"
                   "recover:%.3f\n",
                   ActiveRound0::bucket_count, ActiveRound0::bucket_slot_capacity, ActiveRound1::bucket_count,
                   ActiveRound1::bucket_slot_capacity, ActiveRound2::bucket_count, ActiveRound2::bucket_slot_capacity,
                   ActiveRound3::bucket_count, ActiveRound3::bucket_slot_capacity, ActiveRound4::bucket_count,
                   ActiveRound4::bucket_slot_capacity, ActiveRound5::bucket_count, ActiveRound5::bucket_slot_capacity,
                   ActiveRound6::bucket_count, ActiveRound6::bucket_slot_capacity, root_count, solutions.size(),
                   elapsed_ms(started, device_done), elapsed_ms(device_done, host_done), stage_ms[0], stage_ms[1],
                   stage_ms[2], stage_ms[3], stage_ms[4], stage_ms[5], stage_ms[6], stage_ms[7], stage_ms[8]);
    }
    return solutions;
  }

  // Test: MOM_EQUIHASH192_7_OVERFLOW_TEST=1 treats the Hybrid layout as overflowed, =2 the Retry layout too,
  // so the vectors cover the Hybrid -> Retry -> full arena fallback (and, queued, the re-run behind it).
  static unsigned forced_overflow() {
    static const unsigned forced = [] {
      const char* const value = std::getenv("MOM_EQUIHASH192_7_OVERFLOW_TEST");
      return value ? static_cast<unsigned>(std::atoi(value)) : 0u;
    }();
    return forced;
  }

  // Encode, verify and deduplicate the candidates the recovery kernel marked valid.
  static std::vector<Solution> verified(const std::uint8_t (&header)[Spec::header_length], const std::uint32_t roots,
                                        const std::uint32_t* leaves, const std::uint8_t* valid) {
    std::vector<Solution> solutions;
    for (std::uint32_t candidate = 0; candidate < roots; ++candidate) {
      if (!valid[candidate]) continue;
      Solution solution;
      std::copy_n(leaves + candidate * Spec::proof_indices, Spec::proof_indices, solution.indices.begin());
      mom_equihash::encode_indices<Spec>(solution.indices.data(), solution.encoded.data());
      if (mom_equihash::verify_solution<Spec>(header, solution.encoded.data())) solutions.push_back(solution);
    }
    std::sort(solutions.begin(), solutions.end(),
              [](const auto& left, const auto& right) { return left.encoded < right.encoded; });
    solutions.erase(std::unique(solutions.begin(), solutions.end(),
                                [](const auto& left, const auto& right) { return left.encoded == right.encoded; }),
                    solutions.end());
    return solutions;
  }

public:
  // Queued solves on HIP and Linux Alchemist (mom_equihash::QueuedSolves): each slot owns its input staging and one
  // host-USM result packet (status triple, then the first queued_roots packed candidates' valid flags and leaves),
  // copied behind its solve, so the card starts the next header while the host verifies this one. They run the
  // backend's default layout with left-parent records in the last two rounds (QueuedArena: Arc A770 19.51 against
  // 18.95 I/s with HybridArena's full records there; RX 9060 XT 21.86 against 21.22 I/s synchronous and 21.45 queued
  // with full records); overflow, more than resolved_roots root candidates or more packed ones than the packet holds
  // re-runs the header with run(), whose arena fallback is unchanged. Profiling and the explicit layout knobs stay
  // synchronous.
  static constexpr std::uint32_t queued_roots = 256, resolved_roots = 1024;
  static_assert(queued_roots <= resolved_roots && resolved_roots <= root_capacity);
  struct QueuedReport {
    std::vector<Solution> solutions;
    bool needs_rerun = false;
  };

  bool queue_ready() {
#ifdef MOM_EQUIHASH192_7_HAS_COMPACT
#ifdef MOM_SYCL_HAS_HIP
    if (compact_ && mom_env_flag("MOM_EQUIHASH192_7_COMPACT_COMPARE").value_or(false)) return false;
#else
    if (compact_) return false;
#endif
#endif
    if (!(mom_is_hip(queue_.get_device()) || (level_zero_ && mom_is_linux_alchemist(queue_.get_device()))) ||
        mom_env_flag("MOM_EQUIHASH192_7_PROFILE").value_or(false) ||
        mom_env_flag("MOM_EQUIHASH192_7_HYBRID_ARENA").value_or(false) ||
        mom_env_flag("MOM_EQUIHASH192_7_RETRY_ARENA").value_or(false))
      return false;
    if (slots_.slots[1].ready()) return true;
    if (!queue_.get_device().has(sycl::aspect::usm_host_allocations)) return false;
    if constexpr (resolves_right_parents<QueuedArena>)
      if (!compact_) resolved_ = allocate<std::uint32_t>(6 * resolved_roots);
    return slots_.ensure([&](QueuedSolve& slot) {
      slot.packet = UsmPtr<Packet>(sycl::malloc_host<Packet>(1, queue_), queue_);
      slot.input = UsmPtr<std::uint64_t>(sycl::malloc_host<std::uint64_t>(10, queue_), queue_);
      return slot.packet && slot.input;
    });
  }

  int queued_slot(const std::uint8_t* const header) const { return slots_.find(header); }
  bool slot_busy(const int slot) const { return slots_.busy(slot); }

  void queue_solve(const int slot, const std::uint8_t (&header)[Spec::header_length]) {
    QueuedSolve& queued = slots_.slots[slot];
    std::memcpy(queued.header, header, Spec::header_length);
    std::array<sycl::event, 9> stages;
#ifdef MOM_SYCL_HAS_HIP
    if (compact_) {
      if (compact_left_parent_) {
        if (wide_start_) {
          if (cache_partition_inputs_) submit_solve<CompactWideLeftArena, true>(header, queued.input.get(), stages);
          else submit_solve<CompactWideLeftArena, false>(header, queued.input.get(), stages);
        } else if (cache_partition_inputs_) {
          submit_solve<CompactProdLeftArena, true>(header, queued.input.get(), stages);
        } else {
          submit_solve<CompactProdLeftArena, false>(header, queued.input.get(), stages);
        }
      } else if (wide_start_) {
        if (cache_partition_inputs_) submit_solve<CompactArena<RetryArena>, true>(header, queued.input.get(), stages);
        else submit_solve<CompactArena<RetryArena>, false>(header, queued.input.get(), stages);
      } else if (cache_partition_inputs_) {
        submit_solve<CompactArena<Arena>, true>(header, queued.input.get(), stages);
      } else {
        submit_solve<CompactArena<Arena>, false>(header, queued.input.get(), stages);
      }
      Packet* packet = queued.packet.get();
      queue_.memcpy(packet->status, overflow_, sizeof(packet->status));
      queue_.memcpy(packet->valid, valid_, compact_packed_capacity * sizeof(std::uint8_t));
      queued.done = queue_.memcpy(packet->leaves, leaves_,
                                  compact_packed_capacity * Spec::proof_indices * sizeof(std::uint32_t));
      queued.busy = true;
      return;
    }
    if (wide_start_) {
      if (cache_partition_inputs_) submit_solve<WideQueuedArena, true>(header, queued.input.get(), stages);
      else submit_solve<WideQueuedArena, false>(header, queued.input.get(), stages);
    } else if (cache_partition_inputs_) submit_solve<QueuedArena, true>(header, queued.input.get(), stages);
    else
#endif
      submit_solve<QueuedArena, false>(header, queued.input.get(), stages);
    Packet* packet = queued.packet.get();
    queue_.memcpy(packet->status, overflow_, sizeof(packet->status));
    queue_.memcpy(packet->valid, valid_, sizeof(packet->valid));
    queued.done = queue_.memcpy(packet->leaves, leaves_, sizeof(packet->leaves));
    queued.busy = true;
  }

  // Wait for a slot's packet (the next solve keeps the card busy meanwhile) and verify its proofs.
  QueuedReport take_solve(const int slot) {
    QueuedSolve& queued = slots_.slots[slot];
    queued.busy = false;
    sycl_wait_and_throw(queued.done, queue_.get_device());
    const Packet& packet = *queued.packet;
    // Left-parent and compact arenas pack their distinct candidates (status[2]); compact stores misses in status[3].
    const std::uint32_t roots = packet.status[1];
#ifdef MOM_SYCL_HAS_HIP
    if (wide_start_) {
      count_wide_start(packet.status[0] != 0);
      overflowed_queued_ = packet.status[0] != 0;
      if (overflowed_queued_) std::memcpy(overflowed_header_, queued.header, Spec::header_length);
    }
    if (compact_) {
      const std::uint32_t packed = packet.status[2], misses = packet.status[3];
      if (forced_overflow() >= 1 || packet.status[0] != 0 || roots > compact_raw_roots ||
          packed > compact_packed_capacity || misses != 0)
        return {{}, true};
      return {verified(queued.header, packed, packet.leaves, packet.valid), false};
    }
#endif
    const std::uint32_t candidates = resolves_right_parents<QueuedArena> ? packet.status[2] : roots;
    if (forced_overflow() >= 1 || packet.status[0] != 0 || roots > resolved_roots || candidates > queued_roots)
      return {{}, true};
    return {verified(queued.header, candidates, packet.leaves, packet.valid), false};
  }

  void drop_solve(const int slot) { slots_.drop(slot, queue_.get_device()); }
  void drain_solves() { slots_.drain(queue_.get_device()); }

private:
  struct Packet {
    std::uint32_t status[4]; // arena overflow, root candidates, packed candidates, compact misses
    std::uint8_t valid[queued_roots];
    std::uint32_t leaves[queued_roots * Spec::proof_indices];
  };
  struct QueuedSolve {
    UsmPtr<Packet> packet;
    UsmPtr<std::uint64_t> input;
    std::uint8_t header[Spec::header_length]{};
    sycl::event done; // the packet's last copy, the slot's last command
    bool busy = false;
    bool ready() const noexcept { return static_cast<bool>(packet); }
  };

#ifdef MOM_SYCL_HAS_HIP
  // The queued form of the 13-bit start (prefers_equihash192_7_13bit_start): its overflow re-runs the header with run().
  using WideQueuedArena = LeftParentArena<RetryArena>;
  using CompactWideLeftArena = LeftParentArena<CompactArena<RetryArena>>;
  using CompactProdLeftArena = LeftParentArena<CompactArena<Arena>>;
  static_assert(resolves_right_parents<WideQueuedArena> == resolves_right_parents<QueuedArena>);

  // Calculate the worst cached-input local-memory demand across this arena's collision stages.
  template <typename ActiveArena> static constexpr std::size_t cache_local_bytes() {
    return std::max({mom_equihash::cached_collision_local_bytes<typename ActiveArena::Level0Layout,
                                                                hip_partitions<ActiveArena>(0), 6>,
                     mom_equihash::cached_collision_local_bytes<typename ActiveArena::Round1Layout,
                                                                hip_partitions<ActiveArena>(1),
                                                                ActiveArena::Round1Record::word_count>,
                     mom_equihash::cached_collision_local_bytes<typename ActiveArena::Round2Layout,
                                                                hip_partitions<ActiveArena>(2),
                                                                ActiveArena::Round2Record::word_count>,
                     mom_equihash::cached_collision_local_bytes<typename ActiveArena::Round3Layout,
                                                                hip_partitions<ActiveArena>(3),
                                                                ActiveArena::Round3Record::word_count>,
                     mom_equihash::cached_collision_local_bytes<typename ActiveArena::Round4Layout,
                                                                hip_partitions<ActiveArena>(4),
                                                                ActiveArena::Round4Record::word_count>,
                     mom_equihash::cached_collision_local_bytes<typename ActiveArena::Round5Layout,
                                                                hip_partitions<ActiveArena>(5),
                                                                ActiveArena::Round5Record::word_count>});
  }

  // log_level 3 (compute core debug): how often the 13-bit start overflowed into the 12-bit layout, at every power
  // of two of overflows and every 4096 headers.
  void count_wide_start(const bool overflowed) {
    ++wide_headers_;
    if (overflowed) ++wide_overflows_;
    const bool power = overflowed && (wide_overflows_ & (wide_overflows_ - 1)) == 0;
    if (debug_log_ && (power || wide_headers_ % 4096 == 0))
      std::fprintf(stderr, "equihash192_7: 13-bit start overflowed on %llu of %llu headers\n",
                   static_cast<unsigned long long>(wide_overflows_), static_cast<unsigned long long>(wide_headers_));
  }

  static constexpr std::size_t required_cache_local_bytes =
      std::max({cache_local_bytes<Arena>(), cache_local_bytes<RetryArena>(), cache_local_bytes<HybridArena>()});

  static constexpr unsigned compact_l2_two_part_cap = 2496;
  using CompactWideL2 =
      mom_equihash::CappedSelection<typename CompactArena<RetryArena>::Round2Layout, compact_l2_two_part_cap>;
  static constexpr std::size_t compact_l3_two_part_local_bytes =
      mom_equihash::cached_collision_local_bytes<typename CompactArena<RetryArena>::Round3Layout, 2,
                                                 CompactArena<RetryArena>::Round3Record::word_count>;
  static constexpr std::size_t compact_l2_two_part_local_bytes =
      mom_equihash::cached_collision_local_bytes<CompactWideL2, 2, CompactArena<RetryArena>::Round2Record::word_count>;
  static_assert(compact_l3_two_part_local_bytes == 60500 && compact_l2_two_part_local_bytes == 64004);
#endif

  template <typename ActiveArena>
  static constexpr std::size_t compact_resolver_local_bytes() {
    std::size_t need = std::max({
        mom_equihash::resolve_parent_bins_local_bytes<typename ActiveArena::Round4Record,
                                                      typename ActiveArena::Round3Layout>(),
        mom_equihash::resolve_parent_bins_local_bytes<typename ActiveArena::Round3Record,
                                                      typename ActiveArena::Round2Layout>(),
        mom_equihash::resolve_parent_bins_local_bytes<typename ActiveArena::Round2Record,
                                                      typename ActiveArena::Round1Layout>(),
    });
    if constexpr (mom_equihash::keeps_parent_bin<typename ActiveArena::Round1Record>)
      need = std::max(need, mom_equihash::resolve_parent_bins_local_bytes<typename ActiveArena::Round1Record,
                                                                          typename ActiveArena::Level0Layout>());
    return need;
  }

#ifdef MOM_SYCL_HAS_HIP
  static_assert(compact_resolver_local_bytes<CompactArena<RetryArena>>() == 26668);
  static_assert(compact_resolver_local_bytes<CompactArena<ProductionArena>>() == 53324);
#endif
#ifdef MOM_EQUIHASH192_7_TILED_ARENA
  static_assert(compact_resolver_local_bytes<CompactArena<TiledHybridArena>>() == 55308);
  static_assert(compact_resolver_local_bytes<CompactArena<HybridArena>>() == 53324);
#endif

  // Words per round's counter array: the widest layout's buckets, each mom_equihash::bucket_count_stride words apart.
  static constexpr std::size_t count_stride =
      std::max({Layout::bucket_count, RetryArena::Layout::bucket_count, HybridArena::Layout::bucket_count}) *
      mom_equihash::bucket_count_stride;
  // UsmPtr members free on queue_, so they follow it; the plain pointers alias counts_storage_.
  // run_layout reinterprets the record arenas per active layout through .get().
  sycl::queue queue_;
  const bool level_zero_;
  bool tiled_; // the Hybrid layout is TiledHybridArena
  // Slots of each level's arena: TiledHybridArena's where it runs; the other layouts use a prefix of them.
  std::size_t arena_slots_ = tiled_ ? tiled_slot_count : Layout::slot_count;
  UsmPtr<std::uint64_t> input_;
  UsmPtr<typename Arena::Level0Record> level0_;
  UsmPtr<typename Arena::Round1Record> round1_;
  UsmPtr<typename Arena::Round2Record> round2_;
#ifdef MOM_SYCL_HAS_HIP
  UsmPtr<typename Arena::Round3Record> round3_;
#else
  UsmPtr<mom_equihash::SplitRecordHead> round3_heads_;
  UsmPtr<std::uint32_t> round3_tails_;
  // DPC++ CUDA: round 2 writes heads only and the tails of recovered records are rebuilt (SplitRecordHeadOutput);
  // split_refs_ holds the round-three references of each root candidate for that.
  bool head_only_round3_ = false;
  UsmPtr<std::uint32_t> split_refs_;
#endif
  UsmPtr<typename Arena::Round4Record> round4_;
  UsmPtr<typename Arena::Round5Record> round5_;
  UsmPtr<typename Arena::Round6Record> round6_;
  UsmPtr<std::uint32_t> counts_storage_;
  std::array<std::uint32_t*, 7> counts_{};
  unsigned profile_reports_ = 0;
  // CUDA's first layout, with the other as its overflow fallback: 1 is the 13-bit RetryArena. AdaptiveCpp measures it
  // at the first solve (select_cuda_arena); DPC++ sets it from the device.
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  int cuda_arena_ = -1;
  bool cuda_ranges_ = false; // cuda_ranges_sm
  bool cuda_wide_ranges_ = false; // cuda_wide_ranges_sm
#else
  int cuda_arena_ = 0;
#endif
#ifdef MOM_SYCL_HAS_HIP
  bool cache_partition_inputs_ = false;
  bool wide_start_ = false; // the 13-bit layout first (prefers_equihash192_7_13bit_start), the 12-bit one on overflow
  bool compact_target_ = false;
  bool compact_l2_two_part_ = false;
  bool compact_l3_two_part_ = false;
  bool compact_left_parent_ = false;
  bool debug_log_ = false;
  std::uint64_t wide_headers_ = 0, wide_overflows_ = 0;
  bool overflowed_queued_ = false; // overflowed_header_ is the last queued 13-bit solve's overflowed header
  std::uint8_t overflowed_header_[Spec::header_length]{};
#endif
  bool compact_ = false;
  UsmPtr<std::uint32_t> compact_refs_;
  std::uint32_t* overflow_ = nullptr;
  UsmPtr<typename Arena::RootRecord> roots_;
  std::uint32_t* root_count_ = nullptr;
  std::uint32_t* packed_count_ = nullptr;
  std::uint32_t* compact_misses_ = nullptr;
  UsmPtr<std::uint32_t> leaves_;
  UsmPtr<std::uint8_t> valid_;
  UsmPtr<std::uint32_t> resolved_; // right parents of QueuedArena's candidates, allocated by queue_ready
  MomQueuedSlotPair<QueuedSolve, Spec::header_length> slots_; // queue_ready allocates their host packets

  template <typename T> UsmPtr<T> allocate(const std::size_t count) {
    return mom_usm_alloc<T>(queue_, count, false, "Equihash(192,7) session device allocation failed");
  }

#ifdef MOM_EQUIHASH192_7_TILED_ARENA
  static constexpr std::size_t tiled_slot_count = TiledHybridArena::Layout::slot_count;
  static_assert(tiled_slot_count >= Layout::slot_count);
#else
  static constexpr std::size_t tiled_slot_count = 0;
#endif

  // Device memory of a session whose levels hold `slots` records each, with headroom for the runtime.
  static constexpr std::uint64_t required_bytes(const std::size_t slots) {
    return Arena::arena_bytes / Layout::slot_count * slots + 7ull * count_stride * sizeof(std::uint32_t) +
           512ull * 1024ull * 1024ull;
  }

  // Battlemage's Hybrid layout is TiledHybridArena (layout.h) where its larger arenas fit the device.
  // MOM_EQUIHASH192_7_TILED=0 is the diagnostic opt-out.
  static bool tiled_hybrid_fits([[maybe_unused]] const sycl::device& device) {
#ifdef MOM_EQUIHASH192_7_TILED_ARENA
    return mom_is_bmg(device) && mom_env_flag("MOM_EQUIHASH192_7_TILED").value_or(true) &&
           device.get_info<sycl::info::device::global_mem_size>() >= required_bytes(tiled_slot_count) &&
           device.get_info<sycl::info::device::local_mem_size>() >= TiledHybridArena::Round3Layout::local_memory_bytes;
#else
    return false;
#endif
  }

  // Check device headroom, then allocate all retained levels. Called only from the constructor:
  // a throw unwinds the members allocated so far (or the constructor frees them for a second, smaller attempt).
  void allocate() {
    const auto device = queue_.get_device();
    const std::uint64_t required = required_bytes(arena_slots_);
    // An explicit device too small for the arena (automatic tuning never offers one): name the shortfall.
    const uint64_t mib = 1ull << 20, memory = device.get_info<sycl::info::device::global_mem_size>();
    if (memory < required)
      throw std::runtime_error("Equihash(192,7) needs " + std::to_string((required + mib - 1) / mib) +
                               " MiB of device memory; this GPU has " + std::to_string(memory / mib) + " MiB");
    if (!mom_has_usm_device(device) ||
        device.get_info<sycl::info::device::max_work_group_size>() < Root::collision_work_group ||
        device.get_info<sycl::info::device::local_mem_size>() < Layout::local_memory_bytes)
      throw std::runtime_error("Equihash(192,7) direct arena is unsupported on this device");
    input_ = allocate<std::uint64_t>(10);
    level0_ = allocate<typename Arena::Level0Record>(arena_slots_);
    round1_ = allocate<typename Arena::Round1Record>(arena_slots_);
    round2_ = allocate<typename Arena::Round2Record>(arena_slots_);
#ifdef MOM_SYCL_HAS_HIP
    round3_ = allocate<typename Arena::Round3Record>(arena_slots_);
#else
    round3_heads_ = allocate<mom_equihash::SplitRecordHead>(arena_slots_);
    round3_tails_ = allocate<std::uint32_t>(arena_slots_);
    if (head_only_round3_) split_refs_ = allocate<std::uint32_t>(root_capacity * split_refs_per_candidate);
#endif
    round4_ = allocate<typename Arena::Round4Record>(arena_slots_);
    round5_ = allocate<typename Arena::Round5Record>(arena_slots_);
    round6_ = allocate<typename Arena::Round6Record>(arena_slots_);
    // One counter allocation holds the seven per-round bucket counts, then the overflow, root, packed and compact-miss
    // counts read back as one status tuple.
    counts_storage_ = allocate<std::uint32_t>(7 * count_stride + 4);
    for (unsigned i = 0; i < counts_.size(); ++i) counts_[i] = counts_storage_ + i * count_stride;
    overflow_ = counts_storage_ + 7 * count_stride;
    root_count_ = overflow_ + 1;
    packed_count_ = overflow_ + 2;
    compact_misses_ = overflow_ + 3;
    roots_ = allocate<typename Arena::RootRecord>(root_capacity);
    leaves_ = allocate<std::uint32_t>(root_capacity * Spec::proof_indices);
    valid_ = allocate<std::uint8_t>(root_capacity);
  }

  // Enable compact parent-bin solving after the regular slot arenas succeed; any shortfall keeps slots.
  void init_compact() {
#ifdef MOM_EQUIHASH192_7_HAS_COMPACT
    if (!mom_env_flag("MOM_EQUIHASH192_7_COMPACT").value_or(true) ||
        mom_env_flag("MOM_EQUIHASH192_7_HYBRID_ARENA").value_or(false) ||
        mom_env_flag("MOM_EQUIHASH192_7_RETRY_ARENA").value_or(false))
      return;
    const auto device = queue_.get_device();
    const std::size_t local_mem = device.get_info<sycl::info::device::local_mem_size>();
    const std::uint64_t memory = device.get_info<sycl::info::device::global_mem_size>();
    if (memory < required_bytes(arena_slots_) + compact_refs_bytes) return;
#ifdef MOM_SYCL_HAS_HIP
    if (!compact_target_) return;
    if (reinterpret_cast<std::uintptr_t>(round3_.get()) % alignof(typename CompactArena<Arena>::Round3Record) != 0)
      return;
    const std::size_t resolver_need = wide_start_ ? compact_resolver_local_bytes<CompactArena<RetryArena>>()
                                                  : compact_resolver_local_bytes<CompactArena<Arena>>();
    if (local_mem < resolver_need) return;
    compact_left_parent_ =
        reinterpret_cast<std::uintptr_t>(round6_.get()) % alignof(typename CompactWideLeftArena::Round6Record) == 0;
    if (wide_start_ && cache_partition_inputs_) {
      compact_l3_two_part_ = local_mem >= compact_l3_two_part_local_bytes;
      compact_l2_two_part_ = local_mem >= compact_l2_two_part_local_bytes;
    }
#elif defined(MOM_EQUIHASH192_7_TILED_ARENA)
    if (!level_zero_ || !mom_is_bmg(device)) return;
    const std::size_t resolver_need = tiled_ ? compact_resolver_local_bytes<CompactArena<TiledHybridArena>>()
                                             : compact_resolver_local_bytes<CompactArena<HybridArena>>();
    if (local_mem < resolver_need) return;
#endif
    try {
      compact_refs_ = allocate<std::uint32_t>(compact_ref_words);
      compact_ = true;
    } catch (...) {
      compact_refs_ = {};
      compact_ = false;
    }
#endif
  }

  // Reset attempt counters in queue order; prior record bytes remain unreachable behind zero counts.
  void clear() { queue_.fill(counts_storage_, 0u, 7 * count_stride + 4); }
};

} // namespace mom_equihash192_7::direct
