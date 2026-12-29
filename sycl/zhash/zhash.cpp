// ZHash Equihash(144,5) SYCL solver and miner adapter.
//
// Performance/portability notes:
// - Generation and the complete Wagner solve are checked against the strict BTCGPU vector; reported
//   speed counts every recovered solution on every vendor.
// - Proof counts vary by input, so performance comparisons use longer sample sets with outliers
//   trimmed; a short-window median can understate the same steady solver.
// - Non-final zero remainders are pruned like other optimized Equihash solvers because duplicate
//   provenance otherwise floods the late arenas; every emitted proof is independently verified.
// - The compact layout avoids an Intel local-memory occupancy cliff. A bounded overflow frees that
//   arena, retries the same header with the safe layout, then restores the compact path; only one
//   arena is resident at a time, preserving support for 4 GiB devices.
// - Parent-bin records retain enough information to find the parents again during recovery. The smaller
//   records change the traffic model. The old B580 estimate of 81.4 Sol/s predates this layout.
// - Two queued solves can hide host recovery and submission on HIP, CUDA and Linux Alchemist. Parent-bin
//   layouts run synchronously because a root overflow would discard both solves (State::queued_solves).
// - The final compute event completes through the shared low-CPU wait before result-copy submission.
//   Some runtimes otherwise busy-spin while enqueuing the copy behind live kernels.
// - Navi 31, 32 and 48 solve rounds 2-4 on 13-bit buckets (WideLaterState,
//   mom::amd::prefers_zhash_13bit_later_rounds).

#include <cmath>
#include <string_view>

#include "session.h"

namespace mom_zhash {

class ZHashGenerationTestKernel;
using FastSession = Session<FastZHashArenaLayout>;

// Discovery admits exactly the local memory the fast session and its safe-layout retry require; 0 skips the device.
unsigned zhash_intensity(const sycl::device& device) {
  return sycl_local_memory_fits(
             device, std::max(FastZHashArenaLayout::local_memory_bytes, DefaultZHashArenaLayout::local_memory_bytes))
             ? 1u
             : 0u;
}

// Return a bounded device-generated reference row without allocating the full solver arenas.
static int run_generation_test(const std::string& device_name, const std::uint8_t* input, std::uint8_t* output) {
  sycl::queue queue{get_dev(device_name)};
  return mom_equihash::generation_test<ZHashGenerationTestKernel, ZHashSpec::header_length, EQUIHASH_ROW_LEN>(
      queue, input, output, [](const std::uint8_t* header, const auto& result) {
    mom_equihash::Row<ZHashSpec> row{};
    mom_equihash::row_from_index<ZHashSpec>(header, 0, row);
    for (unsigned field = 0; field < ZHashSpec::rounds; ++field)
      for (unsigned byte = 0; byte < 3; ++byte)
        result[field * 3 + byte] = static_cast<std::uint8_t>(row.fields[field] >> (8 * byte));
    result[18] = result[19] = 0;
  });
}

#ifdef MOM_ZHASH_INTEL_LATE_BUCKETS
using DefaultTiledLayout = TiledZHashArenaLayout;
#else
using DefaultTiledLayout = void; // no tiled session
#endif

// MOM_ZHASH_PROFILE: means over every `period` solves. Stage times and roots are the fast-layout attempt's; a
// safe-layout retry's device time is counted apart (retry_ms), so wall minus staged time stays recovery plus host
// work. Overflows and parent-bin misses count fast-layout attempts that such a retry repeated.
struct ProfileTotals {
  static constexpr unsigned period = 1000;
  unsigned solves = 0, retries = 0, overflows = 0, parent_misses = 0, roots_over_window = 0, roots_max = 0;
  double wall_ms = 0, staged_ms = 0, retry_ms = 0, roots = 0, solutions = 0;
  std::array<double, 6> stage_ms{};
  bool retrying = false; // the next solve() report is a safe retry's

  static double staged(const RunReport& report) {
    double total = 0;
    for (const double elapsed : report.stage_ms) total += elapsed;
    return total;
  }
  // Every fast-layout attempt, before the retry decision; `retry` tells whether a safe-layout retry follows.
  void fast(const RunReport& report, const unsigned fast_window, const bool retry) {
    for (unsigned i = 0; i < stage_ms.size(); ++i) stage_ms[i] += report.stage_ms[i];
    staged_ms += staged(report), roots += report.zero_root_count;
    roots_max = std::max(roots_max, report.zero_root_count);
    roots_over_window += report.zero_root_count > fast_window;
    retrying = retry;
    if (!retry) return;
    ++retries;
    if (report.parent_misses != 0) ++parent_misses;
    else if (report.status == SessionStatus::capacity_overflow) ++overflows;
  }
  // The solve's final report. Returns true when it completed a period, printed its summary and restarted the totals.
  bool solve(const RunReport& report, const double wall, const unsigned fast_window) {
    if (retrying) {
      const double retry = staged(report);
      retry_ms += retry, staged_ms += retry;
      retrying = false;
    }
    wall_ms += wall, solutions += report.solutions.size();
    if (++solves < period) return false;
    const double n = period;
    std::fprintf(stderr,
                 "ZHash profile summary solves=%u wall_ms=%.3f staged_ms=%.3f unstaged_ms=%.3f stage_ms="
                 "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f retries=%u retry_ms=%.3f roots_mean=%.1f roots_max=%u "
                 "roots_over_%u=%u overflows=%u parent_misses=%u solutions_mean=%.3f\n",
                 period, wall_ms / n, staged_ms / n, (wall_ms - staged_ms) / n, stage_ms[0] / n, stage_ms[1] / n,
                 stage_ms[2] / n, stage_ms[3] / n, stage_ms[4] / n, stage_ms[5] / n, retries, retry_ms / n, roots / n,
                 roots_max, fast_window, roots_over_window, overflows, parent_misses, solutions / n);
    *this = {};
    return true;
  }
};

template <typename Fast, typename TiledLayout = DefaultTiledLayout> class StateT {
public:
  sycl::queue queue;
  const SessionOptions session_options;
  std::unique_ptr<Fast> fast_session;
  std::mutex mutex;
  const bool profile;
  unsigned profile_reports = 0;
  ProfileTotals profile_totals;
  static constexpr unsigned fast_window = Fast::fast_candidate_roots; // roots recovered in the fast readback
#ifdef MOM_ZHASH_INTEL_LATE_BUCKETS
  // Battlemage solves in the tiled arena; other Intel devices keep FastZHashArenaLayout.
  const bool tiled = mom_is_bmg_g21(queue.get_device());
  std::unique_ptr<Session<TiledLayout>> tiled_session;
#endif

  static SessionOptions options() {
    SessionOptions value;
    // Diagnostic: collect per-stage solve timings.
    value.collect_stage_times = mom_env_flag("MOM_ZHASH_PROFILE").value_or(false);
    return value;
  }

  explicit StateT(const std::string& device_name)
      : queue(get_dev(device_name), sycl::property_list{sycl::property::queue::in_order{}}), session_options(options()),
        profile(session_options.collect_stage_times) {
#ifdef MOM_ZHASH_INTEL_LATE_BUCKETS
    if (tiled) return; // run_tiled creates the tiled session
#endif
    create_fast_session();
  }

  // Retry an overflowing compact solve with the safe layout; only one large arena remains resident.
  RunReport run(const std::uint8_t (&header)[ZHashSpec::header_length], const bool force_safe_retry) {
#ifdef MOM_ZHASH_INTEL_LATE_BUCKETS
    if (tiled) return run_tiled(header, force_safe_retry);
#endif
    if (!fast_session) create_fast_session();
    RunReport report;
#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
    if (cuda_schedule_ < 0 && !profile && mom_is_cuda(queue.get_device())) report = select_cuda_schedule(header);
    else
#endif
      report = fast_session->run(header);
    if (profile && profile_reports < 8)
      std::fprintf(stderr, "ZHash fast overflow=%u,%u,%u,%u,%u parent_misses=%u bytes=%llu\n",
                   report.overflow_counts[0], report.overflow_counts[1], report.overflow_counts[2],
                   report.overflow_counts[3], report.overflow_counts[4], report.parent_misses,
                   static_cast<unsigned long long>(report.device_bytes));
    if (retry_safe(fast_session, header, report, force_safe_retry, "ZHash compact and safe layouts disagree"))
      create_fast_session();
    return report;
  }

  // Mining and benchmark calls keep the next header's solve queued behind this one (mom_equihash::QueuedSolves).
  RunReport run_queued(const std::uint8_t (&header)[ZHashSpec::header_length], const std::uint64_t nonce) {
    if (!fast_session) create_fast_session();
    return queued_.run(*fast_session, header, nonce, [&](const auto& again) { return run(again, false); });
  }

  // HIP, CUDA and Linux Alchemist devices queue solves (run_queued) when the fast session can hold two result packets
  // in host USM (Arc A770 with the 8-byte last-round records: 71.45 -> 71.81 Sol/s). Parent-bin records skip
  // parent-overlap pruning in rounds 1-2, roughly doubling zero_root_count so rare headers exceed fast_candidate_roots
  // (256) and force QueuedSolves to discard and re-solve two in-flight headers (W6800 82.30 -> 86.25 Sol/s, RX 9060 XT
  // 86.46 -> 91.07 Sol/s unqueued), so parent-bin layouts run synchronously.
  bool queued_solves() {
    if constexpr (Fast::parent_bin_records) {
      return false;
    } else {
      const sycl::device device = queue.get_device();
      if (profile || !(mom_is_hip(device) || mom_is_cuda(device) || mom_is_linux_alchemist(device))) return false;
#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
      // The first CUDA call goes through run(), whose ABBA probe picks the schedule the queued solves then keep.
      if (cuda_schedule_ < 0 && mom_is_cuda(device)) return false;
#endif
      if (!fast_session) create_fast_session();
      return fast_session->queue_ready();
    }
  }

  // Drop queued solves before a synchronous run() (a test or profile follows mining).
  void drain_queued() {
    if (fast_session) fast_session->drain_solves();
  }

private:
  mom_equihash::QueuedSolves<ZHashSpec::header_length> queued_;

  // MOM_ZHASH_RETRY_TEST: a forced safe retry's proofs against the first solve's. Tests fail on any difference;
  // benchmarks (compare_only) log one line per header and go on with the safe solve's proofs.
  void compare_retry(const RunReport& first, RunReport& safe, const char* const mismatch) const {
    if (safe.status == SessionStatus::device_error || safe.status == SessionStatus::capacity_overflow) return;
    if (compare_only) {
      std::size_t shared = 0;
      for (const Solution& solution : first.solutions)
        shared += std::any_of(safe.solutions.begin(), safe.solutions.end(),
                              [&](const Solution& other) { return solution.encoded == other.encoded; });
      std::fprintf(stderr, "ZHash retry compare: first %zu safe %zu shared %zu misses %u%s\n", first.solutions.size(),
                   safe.solutions.size(), shared, first.parent_misses,
                   shared == first.solutions.size() && shared == safe.solutions.size() ? "" : " DIFFER");
      return;
    }
    if (!same_solutions(first, safe)) {
      safe.status = SessionStatus::device_error;
      safe.error = mismatch;
    }
  }

public:
  bool compare_only = false; // see compare_retry

private:
  // Session deduplicates canonical proofs, but parallel schedules need not return them in order.
  static bool same_solutions(const RunReport& left, const RunReport& right) {
    return left.status == right.status && left.solutions.size() == right.solutions.size() &&
           std::all_of(left.solutions.begin(), left.solutions.end(), [&](const Solution& solution) {
      return std::any_of(right.solutions.begin(), right.solutions.end(),
                         [&](const Solution& other) { return solution.encoded == other.encoded; });
    });
  }

#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
  // MOM_ZHASH_CUDA_SCHEDULE=flat|partitioned skips the probe, so a profile times the schedule mining would run.
  static int cuda_schedule_override() {
    const char* const value = std::getenv("MOM_ZHASH_CUDA_SCHEDULE");
    if (!value || !*value) return -1;
    if (std::string_view(value) == "flat") return 0;
    if (std::string_view(value) == "partitioned") return 1;
    throw std::string("MOM_ZHASH_CUDA_SCHEDULE must be flat or partitioned");
  }
  int cuda_schedule_ = cuda_schedule_override();

  // Warm both existing schedules, then compare ABBA on one header without extra allocations.
  // Return its first result only; probes must agree on every proof and never hide a device fault.
  RunReport select_cuda_schedule(const std::uint8_t (&header)[ZHashSpec::header_length]) {
    RunReport first;
    double seconds[2]{};
    bool valid_timings = true;
    const int schedules[]{0, 1, 0, 1, 1, 0};
    for (unsigned step = 0; step < 6; ++step) {
      const int schedule = schedules[step];
      fast_session->set_cuda_partition(schedule != 0);
      const auto begin = std::chrono::steady_clock::now();
      RunReport report = fast_session->run(header);
      const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
      if (report.status == SessionStatus::device_error) return report;
      if (report.status == SessionStatus::capacity_overflow) {
        // Leave bounded recovery to the normal safe-layout retry, with the legacy schedule.
        cuda_schedule_ = 0;
        fast_session->set_cuda_partition(false);
        return report;
      }
      if (step == 0) {
        first = report;
      } else if (!same_solutions(first, report)) {
        report.status = SessionStatus::device_error;
        report.error = "ZHash CUDA scheduling proof mismatch";
        return report;
      }
      if (step >= 2) {
        valid_timings = valid_timings && std::isfinite(elapsed) && elapsed > 0;
        seconds[schedule] += elapsed;
      }
    }
    valid_timings = valid_timings && std::isfinite(seconds[0]) && std::isfinite(seconds[1]);
    cuda_schedule_ = valid_timings && seconds[1] <= seconds[0] / 1.05 ? 1 : 0;
    fast_session->set_cuda_partition(cuda_schedule_ != 0);
    if (valid_timings)
      std::fprintf(stderr, "ZHash: selected %s scheduling, %s plan (flat %.2f, partitioned %.2f I/s)\n",
                   cuda_schedule_ ? "partitioned" : "flat", fast_session->cuda_partition_plan_name(), 2 / seconds[0],
                   2 / seconds[1]);
    return first;
  }
#endif

#ifdef MOM_ZHASH_INTEL_LATE_BUCKETS
  // run() for Battlemage: the tiled arena under the same overflow and retry-comparison contract; only one large arena
  // is resident at a time, and the tiled session returns on the next run after a safe retry.
  RunReport run_tiled(const std::uint8_t (&header)[ZHashSpec::header_length], const bool force_safe_retry) {
    if (!tiled_session) tiled_session = std::make_unique<Session<TiledLayout>>(queue, session_options);
    RunReport report = tiled_session->run(header);
    retry_safe(tiled_session, header, report, force_safe_retry, "ZHash tiled and safe layouts disagree");
    return report;
  }
#endif

  // True only after a successful retry. Release the original arena before allocating its replacement.
  template <typename Active>
  bool retry_safe(std::unique_ptr<Active>& session, const std::uint8_t (&header)[ZHashSpec::header_length],
                  RunReport& report, const bool force_safe_retry, const char* mismatch) {
    const bool retry = report.status != SessionStatus::device_error &&
                       (report.status == SessionStatus::capacity_overflow || force_safe_retry);
    if (profile) profile_totals.fast(report, fast_window, retry);
    if (!retry) return false;

    RunReport first;
    const bool compare_retries = force_safe_retry && report.status != SessionStatus::capacity_overflow;
    if (compare_retries) first = report;
    else if (compare_only) std::fprintf(stderr, "ZHash retry compare: first retried (%s)\n", report.error.c_str());
    session.reset();
    {
      Session<> safe_session(queue, session_options);
      report = safe_session.run(header);
    }
    if (compare_retries) compare_retry(first, report, mismatch);
    return report.status != SessionStatus::capacity_overflow && report.status != SessionStatus::device_error;
  }

  // Restore the measured fast schedule after the temporary, always-conservative safe retry.
  void create_fast_session() {
    fast_session = std::make_unique<Fast>(queue, session_options);
#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
    fast_session->set_cuda_partition(cuda_schedule_ == 1);
#endif
  }
};

using State = StateT<FastSession>;
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
using WideLaterState = StateT<Session<WideLaterZHashArenaLayout>>;
static_assert(WideLaterZHashArenaLayout::local_memory_bytes == FastZHashArenaLayout::local_memory_bytes,
              "zhash_intensity admits the device by FastZHashArenaLayout");
#endif
#ifdef MOM_ZHASH_HAS_PARENT_BINS
#ifdef MOM_ZHASH_INTEL_LATE_BUCKETS
using ParentBinState = StateT<Session<ParentBinZHashArenaLayout>, ParentBinTiledZHashArenaLayout>;
#else
using ParentBinState = StateT<Session<ParentBinZHashArenaLayout>>;
#endif
static_assert(ParentBinZHashArenaLayout::local_memory_bytes == FastZHashArenaLayout::local_memory_bytes,
              "zhash_intensity admits the device by FastZHashArenaLayout");
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
using ParentBinWideLaterState = StateT<Session<ParentBinWideLaterZHashArenaLayout>>;
#endif

// Per device: the arena family that solves. HIP takes WideLaterZHashArenaLayout's 13-bit later rounds by
// mom::amd::prefers_zhash_13bit_later_rounds, and parent-bin records (ParentBinZHashArenaLayout) by
// mom::amd::prefers_zhash_parent_bin_records; Intel takes parent-bin records on Battlemage (Arc B580 190 W:
// 81.44 -> 88.14 Sol/s, +8.24%; ABBA +8.18%, BAAB +8.30%).
struct LayoutPlan {
  bool wide = false, parent_bins = false;
  explicit LayoutPlan([[maybe_unused]] const std::string& device_name) {
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
    bool cached_fits = false;
    try {
      sycl::queue queue{get_dev(device_name)};
      const auto device = queue.get_device();
      const std::size_t local_mem = device.get_info<sycl::info::device::local_mem_size>();
      cached_fits = local_mem >= std::max(Session<ParentBinZHashArenaLayout>::required_cache_local_bytes,
                                          Session<ParentBinWideLaterZHashArenaLayout>::required_cache_local_bytes);
      std::string architecture;
      if (mom_is_hip(device) && mom::hip_queue_architecture(queue, architecture, nullptr)) {
        wide = mom::amd::prefers_zhash_13bit_later_rounds(architecture);
        parent_bins = mom::amd::prefers_zhash_parent_bin_records(architecture);
      }
    } catch (...) {
      // Optional performance information must not make an otherwise usable device fail.
    }
    parent_bins = cached_fits && parent_bins;
#else
    try {
      parent_bins = mom_is_bmg(get_dev(device_name));
    } catch (...) {
      parent_bins = false;
    }
#endif
  }
};
#endif

// Release cached mining sessions at ordered shutdown without propagating cleanup failures.
void zhash_cleanup_states() noexcept {
  clearPersistentDeviceStates<State>("zhash");
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
  clearPersistentDeviceStates<WideLaterState>("zhash");
  clearPersistentDeviceStates<ParentBinWideLaterState>("zhash");
#endif
#ifdef MOM_ZHASH_HAS_PARENT_BINS
  clearPersistentDeviceStates<ParentBinState>("zhash");
#endif
}

} // namespace mom_zhash

template <typename State>
static int zhash_solve(State& state, const std::uint8_t* input, std::uint8_t* solution_out, std::uint64_t* nonce,
                       const std::uint8_t* target, const bool is_test, const bool is_benchmark) {
  std::lock_guard<std::mutex> lock(state.mutex);
  std::uint8_t header[mom_zhash::ZHashSpec::header_length];
  std::memcpy(header, input, sizeof(header));
  std::chrono::steady_clock::time_point run_start;
  if (state.profile) run_start = std::chrono::steady_clock::now();
  // MOM_ZHASH_RETRY_TEST forces the safe-layout retry to compare both schedules: tests fail on a difference, and a
  // benchmark logs one comparison per header (StateT::compare_retry).
  static const bool retry_test = mom_env_flag("MOM_ZHASH_RETRY_TEST").value_or(false);
  state.compare_only = retry_test && !is_test;
  const bool queued = !is_test && !retry_test && nonce && state.queued_solves();
  if (!queued) state.drain_queued();
  auto report = queued ? state.run_queued(header, *nonce) : state.run(header, retry_test && (is_test || is_benchmark));
  const double wall_ms =
      state.profile ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - run_start).count()
                    : 0;
  if (state.profile) state.profile_totals.solve(report, wall_ms, State::fast_window);
  if (state.profile && state.profile_reports++ < 8) {
    const double staged_ms = mom_zhash::ProfileTotals::staged(report);
    std::fprintf(stderr,
                 "ZHash profile wall_ms=%.3f staged_ms=%.3f stage_ms="
                 "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f roots=%u solutions=%zu\n",
                 wall_ms, staged_ms, report.stage_ms[0], report.stage_ms[1], report.stage_ms[2], report.stage_ms[3],
                 report.stage_ms[4], report.stage_ms[5], report.zero_root_count, report.solutions.size());
  }
  if (report.status == mom_zhash::SessionStatus::capacity_overflow ||
      report.status == mom_zhash::SessionStatus::device_error)
    throw report.error.empty() ? std::string("zhash solver failed") : report.error;

  const unsigned count =
      mom_equihash::pow::emit_solutions(report.solutions, mom_zhash::ZHashSpec::solution_length, is_test, is_benchmark,
                                        header, sizeof(header), target, solution_out);
  // Bench and mining report distinct proofs (Sol/s); mining submits the solution_out[0] payload.
  return is_test ? static_cast<int>(count) : static_cast<int>(report.solutions.size());
}

// Adapt canonical solver results to the count-prefixed miner ABI, filtering targets only in mining mode.
int zhash(unsigned, std::uint32_t, const std::uint8_t* input, const unsigned input_size, std::uint8_t* solution_out,
          std::uint64_t* nonce, const std::uint8_t* target, const unsigned intensity, const bool is_test,
          const bool is_benchmark, const std::string& device_name) {
  mom_equihash::pow::require_entry("zhash", input, input_size, mom_zhash::ZHashSpec::header_length, solution_out,
                                   target, intensity, is_test, is_benchmark);
  // Test mode checks generation unless MOM_ZHASH_SOLVE requests the full solve.
  if (is_test && !mom_env_flag("MOM_ZHASH_SOLVE").value_or(false))
    return mom_zhash::run_generation_test(device_name, input, solution_out);
  const auto solve = [&](auto& state) {
    return zhash_solve(state, input, solution_out, nonce, target, is_test, is_benchmark);
  };
#ifdef MOM_ZHASH_HAS_PARENT_BINS
  const auto& plan = persistentDeviceState<mom_zhash::LayoutPlan>(device_name);
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
  if (plan.wide && plan.parent_bins) return solve(persistentDeviceState<mom_zhash::ParentBinWideLaterState>(device_name));
  if (plan.wide) return solve(persistentDeviceState<mom_zhash::WideLaterState>(device_name));
#endif
  if (plan.parent_bins) return solve(persistentDeviceState<mom_zhash::ParentBinState>(device_name));
#endif
  return solve(persistentDeviceState<mom_zhash::State>(device_name));
}
