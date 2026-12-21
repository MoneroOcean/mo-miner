#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../equihash-sycl.h"
#include "../lib-internal.h"
#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
#include "../nvidia-features.h"
#endif
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif
#include "../amd-features.h"
#include "../hiprtc-api.h"
#endif
#include "session-layout.h"

namespace mom_zhash {

struct SessionOptions {
  // The session does not know about another algorithm's allocations.  Keep a reserve for the
  // backend/runtime unless the caller supplies a stricter absolute device-byte limit.
  std::uint64_t safety_reserve_bytes = 512ull * 1024ull * 1024ull, max_device_bytes = 0;
  // Round totals are diagnostic only; dedicated overflow counters guard every bounded arena.
  bool collect_round_counts = false, collect_stage_times = false;
};

struct Solution {
  std::array<std::uint8_t, ZHashSpec::solution_length> encoded{};
};

struct RunReport {
  SessionStatus status = SessionStatus::idle;
  std::uint64_t device_bytes = 0;
  std::array<std::uint32_t, 5> flat_counts{};
  std::array<std::uint32_t, 5> overflow_counts{}; // generation, then four bucket rounds
  std::array<double, 6> stage_ms{};               // generation, four collision rounds, zero-root round
  std::uint32_t root_count = 0, zero_root_count = 0;
  std::uint32_t parent_misses = 0; // parent-bin records the recovery did not resolve to one pair
  std::string error;
  std::vector<Solution> solutions;
  bool needs_rerun = false; // take_solve: solve the header again with run(), its arenas are already reused
};

// A synchronous, one-header controller for one SYCL device.  It intentionally owns no miner ABI:
// callers provide a queue and receive validated canonical solutions.  All persistent records use
// device USM; only bounded result metadata and candidate leaves are copied to the host.
template <typename Layout = DefaultZHashArenaLayout> class Session {
public:
  using Spec = ZHashSpec;
  using Level0Record = typename Layout::Level0Record;
  using Round1Record = typename Layout::Round1Record;
  using Round2Record = typename Layout::Round2Record;
  using Round3Record = typename Layout::Round3Record;
  using Round4Record = typename Layout::Round4Record;
  using RootRecord = typename Layout::RootRecord;
  using InitialLayout = typename Layout::InitialLayout;
  using LaterLayout = typename Layout::LaterLayout;
  static constexpr bool parent_bin_records = Layout::parent_bin_records;
#ifdef MOM_SYCL_HAS_HIP
  // Cached partitions of rounds 3 and 4 on HIP: four per 12-bit bucket, two per 13-bit one (half the key rescans).
  static constexpr unsigned later_partitions = LaterLayout::bucket_bits == 13 ? 2u : 4u;
  static constexpr std::size_t required_cache_local_bytes =
      std::max({mom_equihash::cached_collision_local_bytes<InitialLayout, 8, 4>,
                mom_equihash::cached_collision_local_bytes<InitialLayout, 4, 4>,
                mom_equihash::cached_collision_local_bytes<LaterLayout, later_partitions, Round2Record::word_count>,
                mom_equihash::cached_collision_local_bytes<LaterLayout, later_partitions, Round3Record::word_count>});
#endif
  // Most headers stay within this one-pass window; rare graph bursts recover only their tail.
  static constexpr unsigned fast_candidate_roots =
      Layout::max_candidate_roots < 256 ? Layout::max_candidate_roots : 256;

  // Create an independent ordered queue and allocate only a device-supported arena plan.
  explicit Session(const sycl::queue& source, const SessionOptions& options = {})
      : queue_(source.get_context(), source.get_device(), mom_in_order_properties(options.collect_stage_times)),
        options_(options), lifecycle_(Layout::slot_count) {
#ifdef MOM_SYCL_HAS_HIP
    cache_partition_inputs_ =
        queue_.get_device().get_info<sycl::info::device::local_mem_size>() >= required_cache_local_bytes;
#endif
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
    round1_quarters_ = mom::hip_tuning_enabled(queue_, [&] { return mom_is_hip(queue_.get_device()); },
                                               mom::amd::prefers_zhash_round1_quarters);
#endif
#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
    cuda_partition_plan_ = cuda_partition_plan(mom::nvidia::compute_capability(queue_.get_device()));
#endif
    allocate();
  }

  // Drain live submissions before the UsmPtr members free their storage.
  ~Session() {
    sycl_cleanup_noexcept("zhash session wait", [&] { queue_.wait_and_throw(); });
  }

  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  // The flat CUDA schedule's round 1 writes heads only (Layout::head_only_round1); the partitioned rounds keep tails.
#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
  bool head_only_round1() const { return Layout::head_only_round1 && !cuda_partition_; }
#else
  static constexpr bool head_only_round1() { return false; }
#endif

#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
  // Change scheduling only between completed runs; both paths share the same bounded arenas.
  void set_cuda_partition(const bool enabled) { cuda_partition_ = enabled; }
  const char* cuda_partition_plan_name() const {
    constexpr const char* names[]{"plain", "non_coherent", "cached"}; // CudaPartitionPlan's order
    return names[static_cast<unsigned>(cuda_partition_plan_)];
  }
#endif

  // Run a complete header attempt with overflow accounting, then recover and independently verify bounded roots.
  RunReport run(const std::uint8_t (&header)[Spec::header_length]) {
    RunReport report;
    if (!begin_report(report)) return report;

    try {
      clear_device_state();
      alignas(std::uint64_t) std::uint8_t fallback_input[input_storage_bytes];
      std::uint8_t* const input = host_input_ != nullptr ? host_input_ : fallback_input;
      pack_input(header, input);
      MomSyclHostTransferGuard input_transfer(queue_, "zhash input upload");
      queue_.memcpy(input_storage_, input, input_storage_bytes);

      std::array<sycl::event, 6> stages;
      const sycl::event verified = submit_solve(header, stages);
      FastReadback fallback_fast_readback{};
      FastReadback* const fast_readback = fast_readback_ != nullptr ? fast_readback_ : &fallback_fast_readback;
      MomSyclHostTransferGuard fast_readback_guard(queue_, "zhash fast readback");
      // Host USM lets the ordered queue copy results without a separate host wakeup. Stack
      // destinations can busy-spin during submission, so retain their verification pre-wait.
      if (fast_readback_ == nullptr || options_.collect_round_counts)
        sycl_wait_and_throw(verified, queue_.get_device());
      if (options_.collect_round_counts)
        queue_.memcpy(report.flat_counts.data(), flat_counts_, sizeof(report.flat_counts));
      const sycl::event readback_ready = queue_.memcpy(fast_readback, result_counts_storage_, sizeof(*fast_readback));
      sycl_wait_and_throw(readback_ready, queue_.get_device());
      unpack_counts(report, *fast_readback);
      if (options_.collect_stage_times)
        for (unsigned i = 0; i < stages.size(); ++i) report.stage_ms[i] = mom_event_ms(stages[i]);

      if (!admit(report)) return report;
      if (report.zero_root_count <= fast_candidate_roots) {
        recover_roots(report, fast_readback->leaves.data(), fast_readback->valid.data());
      } else {
        recover(fast_candidate_roots, report.zero_root_count - fast_candidate_roots);
        const sycl::event tail_verified = mom_equihash::submit_verify_recovered_leaves<Spec>(
            queue_, device_header_, device_midstate_, zero_root_count_, recovered_leaves_, verified_fields_,
            recovered_valid_, fast_candidate_roots, report.zero_root_count - fast_candidate_roots);
        sycl_wait_and_throw(tail_verified, queue_.get_device());
        std::vector<std::uint32_t> leaves(static_cast<std::size_t>(report.zero_root_count) * Spec::proof_indices);
        std::vector<std::uint8_t> valid(report.zero_root_count);
        std::copy(fast_readback->leaves.begin(), fast_readback->leaves.end(), leaves.begin());
        std::copy_n(fast_readback->valid.begin(), fast_candidate_roots, valid.begin());
        const std::size_t tail = report.zero_root_count - fast_candidate_roots;
        MomSyclHostTransferGuard tail_readback(queue_, "zhash tail readback");
        queue_.memcpy(leaves.data() + fast_candidate_roots * Spec::proof_indices,
                      recovered_leaves_ + fast_candidate_roots * Spec::proof_indices,
                      tail * Spec::proof_indices * sizeof(leaves[0]));
        sycl_wait_and_throw(
            queue_.memcpy(valid.data() + fast_candidate_roots, recovered_valid_ + fast_candidate_roots, tail),
            queue_.get_device());
        if constexpr (Layout::parent_bin_records) {
          sycl_wait_and_throw(queue_.memcpy(&report.parent_misses, parent_misses_, sizeof(std::uint32_t)),
                              queue_.get_device());
          if (!admit_parents(report)) return report;
        }
        recover_roots(report, leaves.data(), valid.data());
      }
      lifecycle_.finish(!report.solutions.empty());
      report.status = lifecycle_.status();
      return report;
    } catch (const sycl::exception& error) {
      return device_error_report(report, error.what());
    } catch (const std::exception& error) { return device_error_report(report, error.what()); }
  }

private:
  // This prefix matches the contiguous device result packet; the rare tail stays device-resident.
  struct FastReadback {
    std::array<std::uint32_t, Layout::result_counts> counts;
    std::array<std::uint8_t, Layout::max_candidate_roots> valid;
    std::array<std::uint32_t, fast_candidate_roots * Spec::proof_indices> leaves;
  };
  static_assert(Layout::recovered_valid_bytes == Layout::max_candidate_roots);
  static_assert(offsetof(FastReadback, valid) == Layout::result_counts * sizeof(std::uint32_t));
  static_assert(offsetof(FastReadback, leaves) ==
                Layout::result_counts * sizeof(std::uint32_t) + Layout::recovered_valid_bytes);
  static_assert(sizeof(FastReadback) == Layout::result_counts * sizeof(std::uint32_t) + Layout::recovered_valid_bytes +
                                            fast_candidate_roots * Spec::proof_indices * sizeof(std::uint32_t));

  bool begin_report(RunReport& report) {
    report.device_bytes = Layout::device_bytes;
    if (lifecycle_.begin()) return true;
    report.status = SessionStatus::device_error;
    report.error = "ZHash session is already running";
    return false;
  }

  static void pack_input(const std::uint8_t (&header)[Spec::header_length], std::uint8_t* input) {
    std::uint64_t midstate[8];
    mom_equihash::hash_header_midstate<Spec>(header, midstate);
    std::memset(input, 0, input_storage_bytes);
    std::memcpy(input, header, Spec::header_length);
    std::memcpy(input + midstate_offset, midstate, sizeof(midstate));
  }

  static void unpack_counts(RunReport& report, const FastReadback& readback) {
    std::copy_n(readback.counts.begin(), report.overflow_counts.size(), report.overflow_counts.begin());
    report.zero_root_count = readback.counts[5];
    if constexpr (Layout::parent_bin_records) report.parent_misses = readback.counts[6];
  }

  struct QueuedSolve {
    UsmPtr<FastReadback> readback;
    UsmPtr<std::uint8_t> input;
    std::uint8_t header[Spec::header_length]{};
    sycl::event done; // the result packet copy, the slot's last command
    bool busy = false;
    bool ready() const noexcept { return static_cast<bool>(readback); }
  };

  // Queue the kernels of one solve after its input upload, through verification of the fast candidate window.
  sycl::event submit_solve(const std::uint8_t (&header)[Spec::header_length], std::array<sycl::event, 6>& stages) {
    stages[0] = mom_equihash::submit_generation_bucketed<Spec, InitialLayout>(
        queue_, device_midstate_, mom_equihash::load64_le(header + 128), mom_equihash::load32_le(header + 136),
        level0_heads_, level0_tails_, bucket_counts_[0], overflow_counts_);
    if (head_only_round1()) {
      // One store per round-one record; round 2 then cannot check its pairs for a shared parent, which repeats a
      // leaf, and the verification of recovered leaves rejects those (RTX 5060 Ti rounds 1 + 2 8.09 -> 6.71 ms).
      stages[1] = mom_equihash::submit_split_collision_round_bucketed<Spec, InitialLayout, InitialLayout, Level0Record,
                                                                      Round1Record>(
          queue_, level0_heads_, level0_tails_, bucket_counts_[0], mom_equihash::SplitRecordHeadOutput{round1_heads_},
          bucket_counts_[1], overflow_counts_ + 1);
      stages[2] = mom_equihash::submit_split_collision_round_bucketed<Spec, InitialLayout, LaterLayout, Round1Record,
                                                                      Round2Record, false>(
          queue_, round1_heads_, round1_tails_, bucket_counts_[1], round2_.get(), bucket_counts_[2],
          overflow_counts_ + 2);
    } else {
      // Parent-bin round-one records are whole heads (no tails).
      const auto round1_output = [&] {
        if constexpr (Layout::parent_bin_records) return mom_equihash::SplitRecordHeadOutput{round1_heads_};
        else return mom_equihash::SplitRecordOutput{round1_heads_, round1_tails_};
      }();
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
      stages[1] = round1_quarters_
                      ? submit_split_round<Level0Record, Round1Record, InitialLayout, 4>(level0_heads_, level0_tails_,
                                                                                           round1_output)
                      : submit_split_round<Level0Record, Round1Record, InitialLayout, 8>(level0_heads_, level0_tails_,
                                                                                           round1_output);
#else
      stages[1] = submit_split_round<Level0Record, Round1Record, InitialLayout, 8>(level0_heads_, level0_tails_,
                                                                                   round1_output);
#endif
      stages[2] =
          submit_split_round<Round1Record, Round2Record, LaterLayout, 4>(round1_heads_, round1_tails_, round2_.get());
    }
    stages[3] = submit_later_round(round2_.get(), round3_.get());
    stages[4] = submit_later_round(round3_.get(), round4_.get());

    stages[5] = submit_zero_root_round();
    if (options_.collect_round_counts) {
      mom_equihash::submit_sum_bucket_counts<InitialLayout>(queue_, bucket_counts_[1], flat_counts_);
      for (unsigned round = 1; round < 4; ++round)
        mom_equihash::submit_sum_bucket_counts<LaterLayout>(queue_, bucket_counts_[round + 1], flat_counts_ + round);
    }

    recover(0, fast_candidate_roots);
    return mom_equihash::submit_verify_recovered_leaves<Spec>(queue_, device_header_, device_midstate_,
                                                              zero_root_count_, recovered_leaves_, verified_fields_,
                                                              recovered_valid_, 0, fast_candidate_roots);
  }

  // Recover the leaves of candidates [begin, begin + size), first resolving the right parents that 8-byte round-4
  // records do not store and the round-one tails that head-only round-one records do not store.
  void recover(const std::uint32_t begin, const std::uint32_t size) {
    if constexpr (Layout::resolves_right_parents)
      mom_equihash::submit_resolve_right_parents<Spec, LaterLayout>(
          queue_, round3_.get(), bucket_counts_[3], round4_.get(), candidate_roots_.get(), zero_root_count_,
          resolved_parents_.get(), begin, size);
    if constexpr (Layout::parent_bin_records) {
      // Round-two references from the slot records above them, then the parent pairs of rounds two and one.
      constexpr std::size_t candidates = Layout::max_candidate_roots;
      std::uint32_t* const round2_refs = parent_refs_.get();
      std::uint32_t* const round1_refs = round2_refs + candidates * (Spec::proof_indices / 4);
      std::uint32_t* const level0_refs = round1_refs + candidates * (Spec::proof_indices / 2);
      const mom_equihash::SplitRecordInput<Round1Record> round1{round1_heads_, nullptr};
      mom_equihash::submit_recover_root_leaves<Spec, InitialLayout, LaterLayout, Round1Record, Round2Record>(
          queue_, level0_heads_, level0_tails_, round1_heads_, nullptr, round2_, round3_.get(), round4_.get(),
          candidate_roots_, zero_root_count_, recovered_leaves_, recovered_valid_, begin, size,
          resolved_parents_.get(), round2_refs);
      mom_equihash::submit_resolve_parent_bins<Spec, LaterLayout, InitialLayout, Spec::proof_indices / 4>(
          queue_, round2_.get(), round1, bucket_counts_[1], round2_refs, round1_refs, zero_root_count_,
          parent_misses_, begin, size);
      mom_equihash::submit_resolve_parent_bins<Spec, InitialLayout, InitialLayout, Spec::proof_indices / 2>(
          queue_, round1, mom_equihash::SplitRecordInput<Level0Record>{level0_heads_, level0_tails_},
          bucket_counts_[0], round1_refs, level0_refs, zero_root_count_, parent_misses_, begin, size);
      mom_equihash::submit_level0_leaves<Spec, InitialLayout>(queue_, level0_heads_, level0_tails_, level0_refs,
                                                              zero_root_count_, recovered_leaves_, recovered_valid_,
                                                              begin, size);
    } else {
      recover_slots(begin, size);
    }
  }

  // Recovery through stored parent slots (stock records).
  void recover_slots(const std::uint32_t begin, const std::uint32_t size) {
    if (head_only_round1()) {
      // The candidates' round-one references, then those records' tails. Earlier candidates of the same solve keep
      // their references, so resolving them again rewrites the same tails.
      mom_equihash::submit_recover_root_leaves<Spec, InitialLayout, LaterLayout, Round1Record, Round2Record>(
          queue_, level0_heads_, level0_tails_, round1_heads_, round1_tails_, round2_, round3_.get(), round4_.get(),
          candidate_roots_, zero_root_count_, recovered_leaves_, recovered_valid_, begin, size,
          resolved_parents_.get(), round1_refs_.get());
      mom_equihash::submit_resolve_split_tails<Spec, InitialLayout, Round1Record, InitialLayout>(
          queue_, mom_equihash::SplitRecordInput<Level0Record>{level0_heads_, level0_tails_}, bucket_counts_[0],
          round1_heads_, round1_tails_, round1_refs_.get(), zero_root_count_, begin + size, Spec::proof_indices / 2);
    }
    mom_equihash::submit_recover_root_leaves<Spec, InitialLayout, LaterLayout, Round1Record, Round2Record>(
        queue_, level0_heads_, level0_tails_, round1_heads_, round1_tails_, round2_, round3_.get(), round4_.get(),
        candidate_roots_, zero_root_count_, recovered_leaves_, recovered_valid_, begin, size, resolved_parents_.get());
  }

  // Admit a result packet's counts to the lifecycle; false after a capacity report.
  bool admit(RunReport& report) {
    if (!lifecycle_.generated(report.overflow_counts[0])) {
      capacity_report(report, "level-zero bucket arena overflow");
      return false;
    }
    for (unsigned round = 0; round < 4; ++round) {
      if (!lifecycle_.flat_output(report.flat_counts[round])) {
        capacity_report(report, "flat collision output exceeded arena capacity");
        return false;
      }
      if (!lifecycle_.scattered(report.overflow_counts[round + 1])) {
        capacity_report(report, "collision bucket arena overflow");
        return false;
      }
    }
    report.root_count = report.zero_root_count;
    report.flat_counts[4] = report.root_count;
    if (!lifecycle_.flat_output(report.root_count) || !lifecycle_.roots(report.root_count, report.zero_root_count)) {
      capacity_report(report, "root output exceeded arena capacity");
      return false;
    }
    if (report.zero_root_count > Layout::max_candidate_roots) {
      capacity_report(report, "zero-root candidate capacity exceeded");
      return false;
    }
    return admit_parents(report);
  }

  // A parent-bin record without one parent pair makes the attempt incomplete: State::run solves the header again on
  // slot records (Session<>), as after an arena overflow.
  bool admit_parents(RunReport& report) {
    if (lifecycle_.parents_resolved(report.parent_misses)) return true;
    capacity_report(report, "parent-bin records without a unique parent pair");
    return false;
  }

  // UsmPtr members free on queue_, so they follow it; the plain pointers alias owned storage.
  // Kernel helpers that deduce a record type from its pointer take .get().
  sycl::queue queue_;
  SessionOptions options_;
  ZHashSessionLifecycle lifecycle_;
  // Optional host USM; null selects the guarded stack fallback in run().
  UsmPtr<FastReadback> fast_readback_;
  UsmPtr<std::uint8_t> host_input_;
#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
  bool cuda_partition_ = false;
  // The partitioned schedule's variant per SM; both measured variants also split the zero-root round into 4 bin
  // ranges. non_coherent: read-only partner loads with per-record reservations (GTX 1080 Ti ZHash Sol/s: plain 44.33,
  // with sub-group reservations as well 51.19, non_coherent 52.78). cached: bin ranges in every round keep their
  // selected records in local memory, with sub-group reservations (V100 ZHash 73.15 -> 80.13 Sol/s; rounds 1-4 in
  // cached_partitions). plain: master's rounds.
  enum class CudaPartitionPlan { plain, non_coherent, cached };
  static constexpr CudaPartitionPlan cuda_partition_plan(const int sm) {
    if (sm == 61) return CudaPartitionPlan::non_coherent;
    if (sm == 70) return CudaPartitionPlan::cached;
    return CudaPartitionPlan::plain;
  }
  CudaPartitionPlan cuda_partition_plan_ = CudaPartitionPlan::plain;
  // Local memory of a cached round 1-4 work-group in `Partitions` bin ranges.
  template <unsigned Partitions>
  static constexpr std::size_t cached_local_bytes() {
    return std::max({mom_equihash::cached_collision_local_bytes<InitialLayout, Partitions, 4>,
                     mom_equihash::cached_collision_local_bytes<LaterLayout, Partitions, Round2Record::word_count>,
                     mom_equihash::cached_collision_local_bytes<LaterLayout, Partitions, Round3Record::word_count>});
  }
  // The cached rounds 1-4 in five bin ranges where they fit the 48 KiB every CUDA work-group may use (the fast
  // 8704-slot layout: 48,344 bytes, still two 1024-lane groups per SM 7.0 multiprocessor), else eight: each range
  // rescans the whole bucket, so five ranges cut the scans of rounds 1-4 by three eighths. V100 SXM2 at 300 W: 80.11
  // -> 89.79 and 79.52 -> 89.52 Sol/s, 7.19 -> 6.31-6.36 J per solve.
  static constexpr unsigned cached_partitions() {
    static_assert(cached_local_bytes<8>() <= 48u * 1024u);
    return cached_local_bytes<5>() <= 48u * 1024u ? 5u : 8u;
  }
#endif
  MomQueuedSlotPair<QueuedSolve, Spec::header_length> slots_; // queue_solve / take_solve

  std::uint8_t* device_header_ = nullptr;
  std::uint64_t* device_midstate_ = nullptr;
  UsmPtr<std::uint8_t> input_storage_;
  UsmPtr<mom_equihash::SplitRecordHead> level0_heads_;
  UsmPtr<std::uint32_t> level0_tails_;
  UsmPtr<mom_equihash::SplitRecordHead> round1_heads_;
  UsmPtr<std::uint32_t> round1_tails_;
  UsmPtr<Round2Record> round2_;
  UsmPtr<Round3Record> round3_;
  UsmPtr<Round4Record> round4_;
  std::array<std::uint32_t*, 5> bucket_counts_{};
  UsmPtr<std::uint32_t> flat_counts_;
  std::uint32_t* overflow_counts_ = nullptr;
  std::uint32_t* zero_root_count_ = nullptr;
  UsmPtr<RootRecord> candidate_roots_;
  std::uint32_t* recovered_leaves_ = nullptr;
  std::uint8_t* recovered_valid_ = nullptr;
  UsmPtr<std::uint32_t> verified_fields_;
  UsmPtr<std::uint32_t> resolved_parents_; // Layout::resolves_right_parents only
  UsmPtr<std::uint32_t> round1_refs_;      // Layout::head_only_round1 only
  UsmPtr<std::uint32_t> parent_refs_;      // Layout::parent_bin_records only
  std::uint32_t* parent_misses_ = nullptr; // the result packet's seventh count (Layout::parent_bin_records)
  UsmPtr<std::uint32_t> counts_storage_;
  std::uint32_t* bucket_counts_storage_ = nullptr;
  std::uint32_t* result_counts_storage_ = nullptr;

  static constexpr std::size_t midstate_offset = (Spec::header_length + 7u) & ~std::size_t{7};
  static constexpr std::size_t input_storage_bytes = midstate_offset + 8u * sizeof(std::uint64_t);
  // Words of the five bucket-counter arrays (each counter mom_equihash::bucket_count_stride words apart).
  static constexpr std::size_t bucket_count_size =
      (2u * InitialLayout::bucket_count + 3u * LaterLayout::bucket_count) * mom_equihash::bucket_count_stride;
  static_assert(Layout::recovered_valid_bytes % sizeof(std::uint32_t) == 0);
  static_assert(Layout::recovered_leaf_bytes % sizeof(std::uint32_t) == 0);
  static constexpr std::size_t counts_storage_words =
      bucket_count_size + Layout::result_counts +
      (Layout::recovered_valid_bytes + Layout::recovered_leaf_bytes) / sizeof(std::uint32_t);
#ifdef MOM_SYCL_HAS_HIP
  bool cache_partition_inputs_ = false;
#endif
  bool round1_quarters_ = false;  // round 1 in four partitions (mom::amd::prefers_zhash_round1_quarters)

  template <typename T> UsmPtr<T> allocate_objects(const std::size_t count) {
    return mom_usm_alloc<T>(queue_, count, false, "ZHash session device allocation failed");
  }

  // Validate memory, allocation, launch, and counter-width limits before allocating persistent arenas.
  void allocate() {
    const sycl::device device = queue_.get_device();
    if (!mom_has_usm_device(device)) throw std::runtime_error("ZHash session requires device USM");
#ifdef MOM_SYCL_HAS_HIP
    if constexpr (Layout::parent_bin_records)
      if (!cache_partition_inputs_)
        throw std::runtime_error("ZHash parent-bin HIP arena requires cached local memory");
#endif
    const std::uint64_t global_bytes = device.get_info<sycl::info::device::global_mem_size>();
    const std::uint64_t max_alloc = device.get_info<sycl::info::device::max_mem_alloc_size>();
    const std::uint64_t limit =
        options_.max_device_bytes != 0
            ? options_.max_device_bytes
            : global_bytes -
                  (global_bytes > options_.safety_reserve_bytes ? options_.safety_reserve_bytes : global_bytes);
    if (Layout::device_bytes > limit) throw std::runtime_error("ZHash arena plan exceeds the device memory budget");
    if (!Layout::holds_logical_rows())
      throw std::runtime_error("ZHash session layout does not hold the complete logical row space");
    if (Layout::level0_bytes > max_alloc || Layout::round1_bytes > max_alloc || Layout::round2_bytes > max_alloc ||
        Layout::round3_bytes > max_alloc || Layout::round4_bytes > max_alloc ||
        Layout::candidate_root_bytes > max_alloc || counts_storage_words * sizeof(std::uint32_t) > max_alloc)
      throw std::runtime_error("ZHash arena plan exceeds the device allocation limit");
    if (Layout::collision_work_group > device.get_info<sycl::info::device::max_work_group_size>() ||
        Layout::local_memory_bytes > device.get_info<sycl::info::device::local_mem_size>())
      throw std::runtime_error("ZHash bucket layout exceeds the device work-group/local-memory limits");
    if (InitialLayout::slot_count >= std::numeric_limits<std::uint32_t>::max() ||
        LaterLayout::slot_count >= std::numeric_limits<std::uint32_t>::max())
      throw std::runtime_error("ZHash arena slot count does not fit kernel counters");

    // Called only from the constructor: a throw here unwinds the members allocated so far.
    // Keep transfers session-owned when supported; each null host allocation independently
    // falls back to guarded stack storage. Backend errors still propagate.
    if (device.has(sycl::aspect::usm_host_allocations)) {
      fast_readback_ = UsmPtr<FastReadback>(sycl::malloc_host<FastReadback>(1, queue_), queue_);
      host_input_ = UsmPtr<std::uint8_t>(sycl::malloc_host<std::uint8_t>(input_storage_bytes, queue_), queue_);
    }
    input_storage_ = allocate_objects<std::uint8_t>(input_storage_bytes);
    device_header_ = input_storage_;
    device_midstate_ = reinterpret_cast<std::uint64_t*>(input_storage_ + midstate_offset);
    level0_heads_ = allocate_objects<mom_equihash::SplitRecordHead>(InitialLayout::slot_count);
    level0_tails_ = allocate_objects<std::uint32_t>(InitialLayout::slot_count);
    round1_heads_ = allocate_objects<mom_equihash::SplitRecordHead>(InitialLayout::slot_count);
    if constexpr (!Layout::parent_bin_records) round1_tails_ = allocate_objects<std::uint32_t>(InitialLayout::slot_count);
    round2_ = allocate_objects<Round2Record>(LaterLayout::slot_count);
    round3_ = allocate_objects<Round3Record>(LaterLayout::slot_count);
    round4_ = allocate_objects<Round4Record>(LaterLayout::slot_count);
    // One counter allocation holds the bucket counts, then the contiguous result packet
    // (overflow counts, zero-root count, valid bytes, leaves) that run() reads back at once.
    counts_storage_ = allocate_objects<std::uint32_t>(counts_storage_words);
    bucket_counts_storage_ = counts_storage_;
    bucket_counts_[0] = bucket_counts_storage_;
    bucket_counts_[1] = bucket_counts_[0] + InitialLayout::bucket_count * mom_equihash::bucket_count_stride;
    bucket_counts_[2] = bucket_counts_[1] + InitialLayout::bucket_count * mom_equihash::bucket_count_stride;
    for (unsigned round = 3; round < 5; ++round)
      bucket_counts_[round] = bucket_counts_[round - 1] + LaterLayout::bucket_count * mom_equihash::bucket_count_stride;
    flat_counts_ = allocate_objects<std::uint32_t>(5);
    result_counts_storage_ = counts_storage_ + bucket_count_size;
    overflow_counts_ = result_counts_storage_;
    zero_root_count_ = result_counts_storage_ + 5;
    if constexpr (Layout::parent_bin_records) parent_misses_ = result_counts_storage_ + 6;
    candidate_roots_ = allocate_objects<RootRecord>(Layout::max_candidate_roots);
    recovered_valid_ = reinterpret_cast<std::uint8_t*>(result_counts_storage_ + Layout::result_counts);
    recovered_leaves_ = reinterpret_cast<std::uint32_t*>(recovered_valid_ + Layout::recovered_valid_bytes);
    verified_fields_ =
        allocate_objects<std::uint32_t>(Layout::max_candidate_roots * Spec::proof_indices * Spec::rounds);
    if constexpr (Layout::resolves_right_parents)
      resolved_parents_ = allocate_objects<std::uint32_t>(Layout::resolved_parent_bytes / sizeof(std::uint32_t));
    if constexpr (Layout::head_only_round1)
      round1_refs_ = allocate_objects<std::uint32_t>(Layout::round1_ref_bytes / sizeof(std::uint32_t));
    if constexpr (Layout::parent_bin_records)
      parent_refs_ = allocate_objects<std::uint32_t>(Layout::parent_ref_bytes / sizeof(std::uint32_t));
  }

  // Reset attempt counters in queue order; retained arena records are bounded by the new counts.
  void clear_device_state() {
    if (options_.collect_round_counts) { queue_.fill(flat_counts_, 0u, 5); }
    queue_.fill(counts_storage_, 0u, bucket_count_size + Layout::result_counts);
  }

  template <typename InputRecord, typename OutputRecord, typename OutputLayout, unsigned Partitions, typename Output>
  sycl::event submit_split_round(const mom_equihash::SplitRecordHead* heads, const std::uint32_t* tails,
                                 Output output) {
    constexpr unsigned round = Spec::rounds - OutputRecord::field_count;
    auto* input_counts = bucket_counts_[round - 1];
    auto* output_counts = bucket_counts_[round];
    auto* overflow = overflow_counts_ + round;
#if defined(MOM_SYCL_HAS_HIP) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
#ifdef MOM_SYCL_HAS_HIP
    if constexpr (Layout::parent_bin_records)
      return mom_equihash::submit_split_collision_round_bucketed_partitioned<
          Spec, InitialLayout, OutputLayout, InputRecord, OutputRecord, Partitions, true>(
          queue_, heads, tails, input_counts, output, output_counts, overflow);
    else {
      if (cache_partition_inputs_)
        return mom_equihash::submit_split_collision_round_bucketed_partitioned<
            Spec, InitialLayout, OutputLayout, InputRecord, OutputRecord, Partitions, true>(
            queue_, heads, tails, input_counts, output, output_counts, overflow);
      return mom_equihash::submit_split_collision_round_bucketed_partitioned<Spec, InitialLayout, OutputLayout,
                                                                             InputRecord, OutputRecord, Partitions>(
          queue_, heads, tails, input_counts, output, output_counts, overflow);
    }
#else
    // CUDA measures both schedules. HIP's cached variant can exceed CUDA's 48 KiB budget (cached_partitions).
    if (cuda_partition_ && cuda_partition_plan_ == CudaPartitionPlan::cached)
      return mom_equihash::submit_split_collision_round_bucketed_partitioned<
          Spec, InitialLayout, OutputLayout, InputRecord, OutputRecord, cached_partitions(), true, true>(
          queue_, heads, tails, input_counts, output, output_counts, overflow);
    if (cuda_partition_ && cuda_partition_plan_ == CudaPartitionPlan::non_coherent)
      return mom_equihash::submit_split_collision_round_bucketed_partitioned<
          Spec, InitialLayout, OutputLayout, InputRecord, OutputRecord, Partitions, false, false, true>(
          queue_, heads, tails, input_counts, output, output_counts, overflow);
    if (cuda_partition_)
      return mom_equihash::submit_split_collision_round_bucketed_partitioned<Spec, InitialLayout, OutputLayout,
                                                                             InputRecord, OutputRecord, Partitions>(
          queue_, heads, tails, input_counts, output, output_counts, overflow);
#endif
#endif
#ifndef MOM_SYCL_HAS_HIP
    return mom_equihash::submit_split_collision_round_bucketed<Spec, InitialLayout, OutputLayout, InputRecord,
                                                               OutputRecord>(queue_, heads, tails, input_counts, output,
                                                                             output_counts, overflow);
#endif
  }

  template <typename InputRecord, typename OutputRecord>
  sycl::event submit_later_round(const InputRecord* input, OutputRecord* output) {
    constexpr unsigned fields = InputRecord::field_count;
    constexpr unsigned round = Spec::rounds - OutputRecord::field_count;
    auto* input_counts = bucket_counts_[round - 1];
    auto* output_counts = bucket_counts_[round];
    auto* overflow = overflow_counts_ + round;
#if defined(MOM_SYCL_HAS_HIP) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
#ifdef MOM_SYCL_HAS_HIP
    if constexpr (Layout::parent_bin_records)
      return mom_equihash::submit_collision_round_bucketed_partitioned<Spec, fields, LaterLayout, LaterLayout,
                                                                       InputRecord, OutputRecord, later_partitions,
                                                                       true>(
          queue_, input, input_counts, output, output_counts, overflow);
    else {
      if (cache_partition_inputs_)
        return mom_equihash::submit_collision_round_bucketed_partitioned<Spec, fields, LaterLayout, LaterLayout,
                                                                         InputRecord, OutputRecord, later_partitions,
                                                                         true>(
            queue_, input, input_counts, output, output_counts, overflow);
      return mom_equihash::submit_collision_round_bucketed_partitioned<Spec, fields, LaterLayout, LaterLayout,
                                                                       InputRecord, OutputRecord, 4>(
          queue_, input, input_counts, output, output_counts, overflow);
    }
#else
    if (cuda_partition_ && cuda_partition_plan_ == CudaPartitionPlan::cached)
      return mom_equihash::submit_collision_round_bucketed_partitioned<Spec, fields, LaterLayout, LaterLayout,
                                                                       InputRecord, OutputRecord, cached_partitions(),
                                                                       true, true>(
          queue_, input, input_counts, output, output_counts, overflow);
    if (cuda_partition_ && cuda_partition_plan_ == CudaPartitionPlan::non_coherent)
      return mom_equihash::submit_collision_round_bucketed_partitioned<
          Spec, fields, LaterLayout, LaterLayout, InputRecord, OutputRecord, 4, false, false, true>(
          queue_, input, input_counts, output, output_counts, overflow);
    if (cuda_partition_)
      return mom_equihash::submit_collision_round_bucketed_partitioned<Spec, fields, LaterLayout, LaterLayout,
                                                                       InputRecord, OutputRecord, 4>(
          queue_, input, input_counts, output, output_counts, overflow);
#endif
#endif
#ifndef MOM_SYCL_HAS_HIP
    return mom_equihash::submit_collision_round_bucketed<Spec, fields, LaterLayout, LaterLayout, InputRecord,
                                                         OutputRecord>(queue_, input, input_counts, output,
                                                                       output_counts, overflow);
#endif
  }

  sycl::event submit_zero_root_round() {
#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
    // A skewed bin range counts as a round-4 overflow, so the caller retries the header with the safe layout.
    if (cuda_partition_ && cuda_partition_plan_ == CudaPartitionPlan::cached)
      return mom_equihash::submit_zero_root_round_bucketed_partitioned<Spec, LaterLayout, Round4Record, 4, true>(
          queue_, round4_.get(), bucket_counts_[4], candidate_roots_, zero_root_count_, Layout::max_candidate_roots,
          overflow_counts_ + 4);
    if (cuda_partition_ && cuda_partition_plan_ == CudaPartitionPlan::non_coherent)
      return mom_equihash::submit_zero_root_round_bucketed_partitioned<Spec, LaterLayout, Round4Record, 4, false, true>(
          queue_, round4_.get(), bucket_counts_[4], candidate_roots_, zero_root_count_, Layout::max_candidate_roots,
          overflow_counts_ + 4);
#endif
    return mom_equihash::submit_zero_root_round_bucketed<Spec, LaterLayout>(
        queue_, round4_.get(), bucket_counts_[4], candidate_roots_, zero_root_count_, Layout::max_candidate_roots);
  }

  // Publish truncation as an incomplete attempt instead of returning potentially missing solutions.
  RunReport& capacity_report(RunReport& report, const char* const message) {
    report.status = SessionStatus::capacity_overflow;
    report.error = message;
    return report;
  }

  // Mark runtime failure terminal for this attempt and retain its diagnostic for the caller.
  RunReport& device_error_report(RunReport& report, const char* const message) {
    lifecycle_.device_error();
    report.status = SessionStatus::device_error;
    report.error = message;
    return report;
  }

  // Only admitted packets reach here. Encode verified leaves and deduplicate canonical proofs.
  void recover_roots(RunReport& report, const std::uint32_t* leaves, const std::uint8_t* valid) {
    for (std::size_t candidate = 0; candidate < report.zero_root_count; ++candidate) {
      if (!valid[candidate]) continue;
      Solution solution{};
      mom_equihash::encode_indices<Spec>(leaves + candidate * Spec::proof_indices, solution.encoded.data());
      if (std::none_of(report.solutions.begin(), report.solutions.end(),
                       [&](const Solution& previous) { return previous.encoded == solution.encoded; }))
        report.solutions.push_back(solution);
    }
  }

public:
  // When State::queued_solves permits it, the next solve runs while the host collects the current
  // result and recovers its proofs. Each slot owns its upload staging and result packet in host USM.
  // The solves reuse the same arenas in queue order.
  // Profiling and round-count diagnostics keep the synchronous run().
  bool queue_ready() {
    if (options_.collect_round_counts || options_.collect_stage_times) return false;
    if (slots_.slots[1].ready()) return true;
    if (!queue_.get_device().has(sycl::aspect::usm_host_allocations)) return false;
    return slots_.ensure([&](QueuedSolve& slot) {
      slot.readback = UsmPtr<FastReadback>(sycl::malloc_host<FastReadback>(1, queue_), queue_);
      slot.input = UsmPtr<std::uint8_t>(sycl::malloc_host<std::uint8_t>(input_storage_bytes, queue_), queue_);
      return slot.readback && slot.input;
    });
  }

  // Slot holding `header`'s queued solve, or -1.
  int queued_slot(const std::uint8_t* const header) const { return slots_.find(header); }
  bool slot_busy(const int slot) const { return slots_.busy(slot); }

  // Queue `header`'s solve in an idle slot (its previous solve taken or dropped), ending with the result packet copy.
  void queue_solve(const int slot, const std::uint8_t (&header)[Spec::header_length]) {
    QueuedSolve& queued = slots_.slots[slot];
    std::memcpy(queued.header, header, Spec::header_length);
    clear_device_state();
    pack_input(header, queued.input.get());
    queue_.memcpy(input_storage_, queued.input.get(), input_storage_bytes);
    std::array<sycl::event, 6> stages;
    submit_solve(header, stages);
    queued.done = queue_.memcpy(queued.readback.get(), result_counts_storage_, sizeof(FastReadback));
    queued.busy = true;
  }

  // Wait for a slot's solve and recover its proofs. Overflow and the rare candidate tail beyond the fast window need
  // the solve's arenas, which the next queued solve may already overwrite: those report needs_rerun, and the caller
  // drops the other slot and solves the header again with run().
  RunReport take_solve(const int slot) {
    QueuedSolve& queued = slots_.slots[slot];
    queued.busy = false;
    RunReport report;
    if (!begin_report(report)) return report;
    try {
      sycl_wait_and_throw(queued.done, queue_.get_device());
      const FastReadback& readback = *queued.readback;
      unpack_counts(report, readback);
      if (report.zero_root_count > fast_candidate_roots || report.parent_misses != 0 ||
          std::any_of(report.overflow_counts.begin(), report.overflow_counts.end(), [](auto n) { return n != 0; })) {
        lifecycle_.reset();
        report.needs_rerun = true;
        return report;
      }
      if (!admit(report)) return report;
      recover_roots(report, readback.leaves.data(), readback.valid.data());
      lifecycle_.finish(!report.solutions.empty());
      report.status = lifecycle_.status();
      return report;
    } catch (const sycl::exception& error) {
      return device_error_report(report, error.what());
    } catch (const std::exception& error) { return device_error_report(report, error.what()); }
  }

  // Wait for a queued solve and discard it (a mispredicted header, or before a synchronous run).
  void drop_solve(const int slot) { slots_.drop(slot, queue_.get_device()); }
  void drain_solves() { slots_.drain(queue_.get_device()); }
};

} // namespace mom_zhash
