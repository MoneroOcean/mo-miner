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
#include "layout.h"

namespace mom_equihash192_7::direct {

#if defined(MOM_SYCL_HAS_HIP)
constexpr unsigned default_round0_partitions = 8;
#else
constexpr unsigned default_round0_partitions = 2;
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

  // Create an ordered queue and allocate persistent storage after checking the device limits.
  // MOM_EQUIHASH192_7_PROFILE enables queue profiling and per-stage timing reports.
  explicit Session(const sycl::device& device)
      : queue_(device, mom_in_order_properties(mom_env_flag("MOM_EQUIHASH192_7_PROFILE").value_or(false))),
        level_zero_(sycl_is_level_zero_gpu(device)) {
#ifdef MOM_SYCL_HAS_HIP
    cache_partition_inputs_ = device.get_info<sycl::info::device::local_mem_size>() >= required_cache_local_bytes;
#endif
    allocate();
  }

  // Drain live submissions before the UsmPtr members free their storage.
  ~Session() {
    sycl_cleanup_noexcept("equihash192_7 session wait", [&] { queue_.wait_and_throw(); });
  }

  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  // Choose a locally supported cached-input variant and return independently verified canonical proofs.
  std::vector<Solution> run(const std::uint8_t (&header)[Spec::header_length]) {
#ifdef MOM_SYCL_HAS_HIP
    if (cache_partition_inputs_) return run_with_cache<true>(header);
#endif
    return run_with_cache<false>(header);
  }

private:
  template <bool CacheInput>
  // Retry the same header after bounded arena overflow; explicit diagnostic layout overrides stay strict.
  std::vector<Solution> run_with_cache(const std::uint8_t (&header)[Spec::header_length]) {
    if (mom_env_flag("MOM_EQUIHASH192_7_HYBRID_ARENA").value_or(false))
      return run_layout<HybridArena, CacheInput>(header);
    if (mom_env_flag("MOM_EQUIHASH192_7_RETRY_ARENA").value_or(false))
      return run_layout<RetryArena, CacheInput>(header);
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    if constexpr (std::is_same_v<Arena, ProductionArena>) {
      // Profiling and explicit geometry diagnostics retain their single-layout contract.
      if (mom_is_cuda(queue_.get_device()) && !mom_env_flag("MOM_EQUIHASH192_7_PROFILE").value_or(false)) {
        if (cuda_arena_ < 0) return select_cuda_arena<CacheInput>(header);
        if (cuda_arena_ == 1) {
          try {
            return run_layout<RetryArena, CacheInput>(header);
          } catch (const BucketArenaOverflow&) { return run_layout<Arena, CacheInput>(header); }
        }
      }
    }
#endif
    if (level_zero_) {
      try {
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
    constexpr unsigned forced_rank = std::is_same_v<ActiveArena, HybridArena>  ? 1u
                                     : std::is_same_v<ActiveArena, RetryArena> ? 2u
                                                                               : 3u;
    if (forced_overflow() >= forced_rank) throw BucketArenaOverflow(" (test)");
    const auto started = std::chrono::steady_clock::now();
    const bool profile = mom_env_flag("MOM_EQUIHASH192_7_PROFILE").value_or(false) && profile_reports_ < 8;
    if (profile) { ++profile_reports_; }
    static_assert(ActiveArena::Layout::slot_count == Layout::slot_count);
    std::array<std::uint64_t, 10> input{};
    std::uint32_t status[2]{};
    MomSyclHostTransferGuard input_transfer(queue_, "equihash192_7 input upload");
    std::array<sycl::event, 9> stages;
    submit_solve<ActiveArena, CacheInput>(header, input.data(), stages);
    // A D2H submission behind live kernels can itself busy-spin. Complete recovery first so the
    // low-CPU result-copy wait starts after submission has become nonblocking.
    sycl_wait_and_throw(stages.back(), queue_.get_device());
    return finish_layout<ActiveArena>(header, status, stages, started, profile);
  }

  // Upload `header`'s input (staged in `input`, host memory that outlives the copy) and queue every solver stage.
  template <typename ActiveArena, bool CacheInput>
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
    constexpr unsigned round0_partitions = is_hybrid_arena<ActiveArena> ? 2 : Round0Partitions;
    stages[1] = mom_equihash::submit_bucket_round_bucketed_full<Spec, ActiveRound0, ActiveRound1,
                                                                typename ActiveArena::Round1Record, round0_partitions>(
        queue_, level0, counts_[0], round1, counts_[1], overflow_);
#ifdef MOM_SYCL_HAS_HIP
    stages[2] =
        mom_equihash::submit_collision_round_bucketed_partitioned<Spec, 7, ActiveRound1, ActiveRound2,
                                                                  typename ActiveArena::Round1Record,
                                                                  typename ActiveArena::Round2Record, 8, CacheInput>(
            queue_, round1, counts_[1], round2, counts_[2], overflow_);
    stages[3] =
        mom_equihash::submit_collision_round_bucketed_partitioned<Spec, 6, ActiveRound2, ActiveRound3,
                                                                  typename ActiveArena::Round2Record,
                                                                  typename ActiveArena::Round3Record, 8, CacheInput>(
            queue_, round2, counts_[2], round3, counts_[3], overflow_);
    stages[4] =
        mom_equihash::submit_collision_round_bucketed_partitioned<Spec, 5, ActiveRound3, ActiveRound4,
                                                                  typename ActiveArena::Round3Record,
                                                                  typename ActiveArena::Round4Record, 8, CacheInput>(
            queue_, round3, counts_[3], round4, counts_[4], overflow_);
    stages[5] =
        mom_equihash::submit_collision_round_bucketed_partitioned<Spec, 4, ActiveRound4, ActiveRound5,
                                                                  typename ActiveArena::Round4Record,
                                                                  typename ActiveArena::Round5Record, 4, CacheInput>(
            queue_, round4, counts_[4], round5, counts_[5], overflow_);
    stages[6] =
        mom_equihash::submit_collision_round_bucketed_partitioned<Spec, 3, ActiveRound5, ActiveRound6,
                                                                  typename ActiveArena::Round5Record,
                                                                  typename ActiveArena::Round6Record, 4, CacheInput>(
            queue_, round5, counts_[5], round6, counts_[6], overflow_);
#else
    if (level_zero_) {
      constexpr unsigned partitions = 1u << (15 - ActiveRound1::bucket_bits);
      stages[2] =
          mom_equihash::submit_collision_round_bucketed_partitioned<Spec, 7, ActiveRound1, ActiveRound2,
                                                                    typename ActiveArena::Round1Record,
                                                                    typename ActiveArena::Round2Record, partitions>(
              queue_, round1, counts_[1], round2, counts_[2], overflow_);
    } else {
      stages[2] = mom_equihash::submit_collision_round_bucketed<
          Spec, 7, ActiveRound1, ActiveRound2, typename ActiveArena::Round1Record, typename ActiveArena::Round2Record>(
          queue_, round1, counts_[1], round2, counts_[2], overflow_);
    }
    const mom_equihash::SplitRecordOutput round3{round3_heads_, round3_tails_};
    if (level_zero_) {
      constexpr unsigned partitions = is_hybrid_arena<ActiveArena> ? 2 : 4;
      stages[3] =
          mom_equihash::submit_collision_round_bucketed_partitioned<Spec, 6, ActiveRound2, ActiveRound3,
                                                                    typename ActiveArena::Round2Record,
                                                                    typename ActiveArena::Round3Record, partitions>(
              queue_, round2, counts_[2], round3, counts_[3], overflow_);
      stages[4] = mom_equihash::submit_split_collision_round_bucketed_partitioned<
          Spec, ActiveRound3, ActiveRound4, typename ActiveArena::Round3Record, typename ActiveArena::Round4Record, 4>(
          queue_, round3_heads_, round3_tails_, counts_[3], round4, counts_[4], overflow_);
    } else {
      stages[3] = mom_equihash::submit_collision_round_bucketed<
          Spec, 6, ActiveRound2, ActiveRound3, typename ActiveArena::Round2Record, typename ActiveArena::Round3Record>(
          queue_, round2, counts_[2], round3, counts_[3], overflow_);
      stages[4] = mom_equihash::submit_split_collision_round_bucketed<
          Spec, ActiveRound3, ActiveRound4, typename ActiveArena::Round3Record, typename ActiveArena::Round4Record>(
          queue_, round3_heads_, round3_tails_, counts_[3], round4, counts_[4], overflow_);
    }
    if (level_zero_) {
      stages[5] = mom_equihash::submit_collision_round_bucketed_partitioned<Spec, 4, ActiveRound4, ActiveRound5,
                                                                            typename ActiveArena::Round4Record,
                                                                            typename ActiveArena::Round5Record, 2>(
          queue_, round4, counts_[4], round5, counts_[5], overflow_);
      stages[6] = mom_equihash::submit_collision_round_bucketed_partitioned<Spec, 3, ActiveRound5, ActiveRound6,
                                                                            typename ActiveArena::Round5Record,
                                                                            typename ActiveArena::Round6Record, 2>(
          queue_, round5, counts_[5], round6, counts_[6], overflow_);
    } else {
      stages[5] = mom_equihash::submit_collision_round_bucketed<
          Spec, 4, ActiveRound4, ActiveRound5, typename ActiveArena::Round4Record, typename ActiveArena::Round5Record>(
          queue_, round4, counts_[4], round5, counts_[5], overflow_);
      stages[6] = mom_equihash::submit_collision_round_bucketed<
          Spec, 3, ActiveRound5, ActiveRound6, typename ActiveArena::Round5Record, typename ActiveArena::Round6Record>(
          queue_, round5, counts_[5], round6, counts_[6], overflow_);
    }
#endif
    stages[7] = mom_equihash::submit_zero_root_round_bucketed<Spec, ActiveRound6>(queue_, round6, counts_[6], roots_,
                                                                                  root_count_, root_capacity);
    // The left-parent last round (QueuedArena) resolves its candidates' right parents first, for the first
    // queued_roots candidates only: the queued packet carries no more, and a solve with more re-runs synchronously.
    std::uint32_t candidates = root_capacity;
    if constexpr (resolves_right_parents<ActiveArena>) {
      candidates = queued_roots;
      mom_equihash::submit_resolve_right_parents<Spec, typename ActiveArena::Round6Layout,
                                                 typename ActiveArena::Round5Record, typename ActiveArena::Round6Record,
                                                 typename ActiveArena::Round5Layout>(
          queue_, round5, counts_[5], round6, roots_.get(), root_count_, resolved_.get(), 0, candidates);
    }
    stages[8] = submit_recover_leaves<ActiveArena>(
#ifdef MOM_SYCL_HAS_HIP
        queue_, level0, round1, round2, round3, round4, round5, round6,
#else
        queue_, level0, round1, round2, round3_heads_, round3_tails_, round4, round5, round6,
#endif
        roots_, root_count_, candidates, leaves_, valid_, resolved_.get());
  }

  // Read back the synchronous solve's status and candidate proofs (its queue is idle), then verify them.
  template <typename ActiveArena>
  std::vector<Solution> finish_layout(const std::uint8_t (&header)[Spec::header_length], std::uint32_t (&status)[2],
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
    // The queue is idle now. HIP waits for the small result copies natively: polling each of them cost a ~0.25-ms
    // wakeup per solve (RX 9060 XT +0.5 %). Other backends keep the low-CPU poll.
#ifdef MOM_SYCL_HAS_HIP
    queue_.memcpy(status, overflow_, sizeof(status)).wait_and_throw();
#else
    sycl_wait_and_throw(queue_.memcpy(status, overflow_, sizeof(status)), queue_.get_device());
#endif
    const std::uint32_t overflow = status[0], root_count = status[1];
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
  // Queued solves on Linux Alchemist (mom_equihash::QueuedSolves): each slot owns its input staging and one host-USM
  // result packet (status pair, then the first queued_roots candidates' valid flags and leaves), copied behind its
  // solve, so the card starts the next header while the host verifies this one. They run the default Level Zero
  // layout with 8-byte last-round records (QueuedArena: Arc A770 19.22 against 18.95 I/s with HybridArena's 12-byte
  // ones); overflow or more candidates than the packet holds re-runs the header with run(), whose
  // Hybrid -> Retry -> full arena fallback is unchanged. Profiling and the explicit layout knobs stay synchronous.
  static constexpr std::uint32_t queued_roots = 256;
  struct QueuedReport {
    std::vector<Solution> solutions;
    bool needs_rerun = false;
  };

  bool queue_ready() {
    if (!level_zero_ || !mom_is_linux_alchemist(queue_.get_device()) ||
        mom_env_flag("MOM_EQUIHASH192_7_PROFILE").value_or(false) ||
        mom_env_flag("MOM_EQUIHASH192_7_HYBRID_ARENA").value_or(false) ||
        mom_env_flag("MOM_EQUIHASH192_7_RETRY_ARENA").value_or(false))
      return false;
    if (slots_[1].packet) return true;
    if (!queue_.get_device().has(sycl::aspect::usm_host_allocations)) return false;
    if constexpr (resolves_right_parents<QueuedArena>) resolved_ = allocate<std::uint32_t>(2 * queued_roots);
    for (QueuedSolve& slot : slots_) {
      slot.packet = UsmPtr<Packet>(sycl::malloc_host<Packet>(1, queue_), queue_);
      slot.input = UsmPtr<std::uint64_t>(sycl::malloc_host<std::uint64_t>(10, queue_), queue_);
      if (!slot.packet || !slot.input) {
        for (QueuedSolve& reset : slots_) reset = QueuedSolve{};
        return false;
      }
    }
    return true;
  }

  int queued_slot(const std::uint8_t (&header)[Spec::header_length]) const {
    for (int slot = 0; slot < 2; ++slot)
      if (slots_[slot].busy && std::memcmp(slots_[slot].header, header, Spec::header_length) == 0) return slot;
    return -1;
  }
  bool slot_busy(const int slot) const { return slots_[slot].busy; }

  void queue_solve(const int slot, const std::uint8_t (&header)[Spec::header_length]) {
    QueuedSolve& queued = slots_[slot];
    std::memcpy(queued.header, header, Spec::header_length);
    std::array<sycl::event, 9> stages;
    submit_solve<QueuedArena, false>(header, queued.input.get(), stages);
    Packet* packet = queued.packet.get();
    queue_.memcpy(packet->status, overflow_, sizeof(packet->status));
    queue_.memcpy(packet->valid, valid_, sizeof(packet->valid));
    queued.done = queue_.memcpy(packet->leaves, leaves_, sizeof(packet->leaves));
    queued.busy = true;
  }

  // Wait for a slot's packet (the next solve keeps the card busy meanwhile) and verify its proofs.
  QueuedReport take_solve(const int slot) {
    QueuedSolve& queued = slots_[slot];
    queued.busy = false;
    sycl_wait_and_throw(queued.done, queue_.get_device());
    const Packet& packet = *queued.packet;
    if (forced_overflow() >= 1 || packet.status[0] != 0 || packet.status[1] > queued_roots) return {{}, true};
    return {verified(queued.header, packet.status[1], packet.leaves, packet.valid), false};
  }

  void drop_solve(const int slot) {
    if (!slots_[slot].busy) return;
    slots_[slot].busy = false;
    sycl_wait_and_throw(slots_[slot].done, queue_.get_device());
  }

private:
  struct Packet {
    std::uint32_t status[2];
    std::uint8_t valid[queued_roots];
    std::uint32_t leaves[queued_roots * Spec::proof_indices];
  };
  struct QueuedSolve {
    UsmPtr<Packet> packet;
    UsmPtr<std::uint64_t> input;
    std::uint8_t header[Spec::header_length]{};
    sycl::event done; // the packet's last copy, the slot's last command
    bool busy = false;
  };

#ifdef MOM_SYCL_HAS_HIP
  // Calculate the worst cached-input local-memory demand across this arena's collision stages.
  template <typename ActiveArena> static constexpr std::size_t cache_local_bytes() {
    return std::max({mom_equihash::cached_collision_local_bytes<typename ActiveArena::Round1Layout, 8,
                                                                ActiveArena::Round1Record::word_count>,
                     mom_equihash::cached_collision_local_bytes<typename ActiveArena::Round2Layout, 8,
                                                                ActiveArena::Round2Record::word_count>,
                     mom_equihash::cached_collision_local_bytes<typename ActiveArena::Round3Layout, 8,
                                                                ActiveArena::Round3Record::word_count>,
                     mom_equihash::cached_collision_local_bytes<typename ActiveArena::Round4Layout, 4,
                                                                ActiveArena::Round4Record::word_count>,
                     mom_equihash::cached_collision_local_bytes<typename ActiveArena::Round5Layout, 4,
                                                                ActiveArena::Round5Record::word_count>});
  }

  static constexpr std::size_t required_cache_local_bytes =
      std::max({cache_local_bytes<Arena>(), cache_local_bytes<RetryArena>(), cache_local_bytes<HybridArena>()});
#endif

  // Words per round's counter array: the widest layout's buckets, each mom_equihash::bucket_count_stride words apart.
  static constexpr std::size_t count_stride =
      std::max({Layout::bucket_count, RetryArena::Layout::bucket_count, HybridArena::Layout::bucket_count}) *
      mom_equihash::bucket_count_stride;
  // UsmPtr members free on queue_, so they follow it; the plain pointers alias counts_storage_.
  // run_layout reinterprets the record arenas per active layout through .get().
  sycl::queue queue_;
  const bool level_zero_;
  UsmPtr<std::uint64_t> input_;
  UsmPtr<typename Arena::Level0Record> level0_;
  UsmPtr<typename Arena::Round1Record> round1_;
  UsmPtr<typename Arena::Round2Record> round2_;
#ifdef MOM_SYCL_HAS_HIP
  UsmPtr<typename Arena::Round3Record> round3_;
#else
  UsmPtr<mom_equihash::SplitRecordHead> round3_heads_;
  UsmPtr<std::uint32_t> round3_tails_;
#endif
  UsmPtr<typename Arena::Round4Record> round4_;
  UsmPtr<typename Arena::Round5Record> round5_;
  UsmPtr<typename Arena::Round6Record> round6_;
  UsmPtr<std::uint32_t> counts_storage_;
  std::array<std::uint32_t*, 7> counts_{};
  unsigned profile_reports_ = 0;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  int cuda_arena_ = -1;
#endif
#ifdef MOM_SYCL_HAS_HIP
  bool cache_partition_inputs_ = false;
#endif
  std::uint32_t* overflow_ = nullptr;
  UsmPtr<typename Arena::RootRecord> roots_;
  std::uint32_t* root_count_ = nullptr;
  UsmPtr<std::uint32_t> leaves_;
  UsmPtr<std::uint8_t> valid_;
  UsmPtr<std::uint32_t> resolved_; // right parents of QueuedArena's candidates, allocated by queue_ready
  QueuedSolve slots_[2]; // queue_ready allocates their host packets

  template <typename T> UsmPtr<T> allocate(const std::size_t count) {
    return mom_usm_alloc<T>(queue_, count, false, "Equihash(192,7) session device allocation failed");
  }

  // Check device headroom, then allocate all retained levels. Called only from the constructor:
  // a throw unwinds the members allocated so far.
  void allocate() {
    const auto device = queue_.get_device();
    const std::uint64_t required =
        Arena::arena_bytes + 7ull * count_stride * sizeof(std::uint32_t) + 512ull * 1024ull * 1024ull;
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
    level0_ = allocate<typename Arena::Level0Record>(Layout::slot_count);
    round1_ = allocate<typename Arena::Round1Record>(Layout::slot_count);
    round2_ = allocate<typename Arena::Round2Record>(Layout::slot_count);
#ifdef MOM_SYCL_HAS_HIP
    round3_ = allocate<typename Arena::Round3Record>(Layout::slot_count);
#else
    round3_heads_ = allocate<mom_equihash::SplitRecordHead>(Layout::slot_count);
    round3_tails_ = allocate<std::uint32_t>(Layout::slot_count);
#endif
    round4_ = allocate<typename Arena::Round4Record>(Layout::slot_count);
    round5_ = allocate<typename Arena::Round5Record>(Layout::slot_count);
    round6_ = allocate<typename Arena::Round6Record>(Layout::slot_count);
    // One counter allocation holds the seven per-round bucket counts, then the overflow and
    // root counts that run_layout reads back as one status pair.
    counts_storage_ = allocate<std::uint32_t>(7 * count_stride + 2);
    for (unsigned i = 0; i < counts_.size(); ++i) counts_[i] = counts_storage_ + i * count_stride;
    overflow_ = counts_storage_ + 7 * count_stride;
    root_count_ = overflow_ + 1;
    roots_ = allocate<typename Arena::RootRecord>(root_capacity);
    leaves_ = allocate<std::uint32_t>(root_capacity * Spec::proof_indices);
    valid_ = allocate<std::uint8_t>(root_capacity);
  }

  // Reset attempt counters in queue order; prior record bytes remain unreachable behind zero counts.
  void clear() { queue_.fill(counts_storage_, 0u, 7 * count_stride + 2); }
};

} // namespace mom_equihash192_7::direct
