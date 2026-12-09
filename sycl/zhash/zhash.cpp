// ZHash Equihash(144,5) SYCL solver and miner adapter.
//
// Performance/portability notes:
// - Generation and the complete Wagner solve are checked against the strict BTCGPU vector; reported
//   speed counts every recovered solution on every vendor.
// - Proof counts vary by input, so performance comparisons use longer sample sets with outliers
//   trimmed; a short-window median can understate the same steady solver.
// - The same RX 9060 XT runs lolMiner at 83.1 Sol/s on Linux and 83.0 Sol/s on Windows, so the
//   remaining matched-card gap is real but is not evidence of an OS or hardware limit.
// - Non-final zero remainders are pruned like other optimized Equihash solvers because duplicate
//   provenance otherwise floods the late arenas; every emitted proof is independently verified.
// - The compact layout avoids an Intel local-memory occupancy cliff. A bounded overflow frees that
//   arena, retries the same header with the safe layout, then restores the compact path; only one
//   arena is resident at a time, preserving support for 4 GiB devices.
// - Intel's dedicated worker uses 13 bucket bits throughout, with 4480 slots per initial bucket and
//   5632 per later bucket. This removes the early-round bottleneck without overflowing ordinary
//   jobs, cuts the steady B580 solve from about 36.6 to 33.0 ms, and raises Linux throughput from
//   52.26 to 57.94 Sol/s. Keeping its first collision data in the split record head cuts that round
//   further and reaches 59.20 Sol/s. Adding a B580 AOT image to the Linux dpcpp worker raises the
//   measured rate from 59.20 to 60.77 Sol/s. The oneAPI, AdaptiveCpp, and OpenCL workers retain
//   their established layouts; the combined dpcpp fallback images share the vector-checked B13
//   layout because compile-time layout selection applies to the whole translation unit.
//   A bounded 24-hour tuning pass did not prove a B580 hardware/compiler ceiling, so the best-peer
//   gap remains open rather than being attributed to hardware.
// - HIP divides the first four collision rounds into 8/4/4/4 disjoint bin ranges and caches each
//   selected record when that layout fits the device's reported local memory. This preserves every
//   collision and the same overflow retry while raising RX 9060 XT Linux throughput from 42.01 to
//   55.84 Sol/s. CUDA measures the uncached partitioned schedule against one workgroup per bucket;
//   other backends retain the latter. Keeping the last
//   round's parent references bucket-relative reduces its HIP record from 16 to 12 bytes and raises
//   the same card to 57.89 Sol/s. Round three also omits trailing field bits that cannot exclude a
//   valid proof; the final full-proof rehash rejects the extra candidates. Its 12-byte HIP record
//   raises the same card to 61.11 Sol/s. The remaining reference gap is not a proven hardware cap.
// - HIP's fast arena now has 8720 slots per bucket instead of 8704: bucket starts for the 16-byte
//   heads advance by 256 bytes modulo 4 KiB instead of repeating the same offset. This small
//   spacing change reduced RX 9060 XT generation/first-collision times from about 7.7/10.2 to
//   6.1/6.5 ms. It adds 5 MiB across the retained arenas; bounded writes and the 9216-slot safe
//   retry are unchanged. The timing supports an address-layout bottleneck, not a hardware ceiling.
// - The final compute event completes through the shared low-CPU wait before result-copy submission;
//   some runtimes otherwise busy-spin while enqueuing that copy behind live kernels.
// - HIP mining keeps the next header's solve queued behind the current one (State::run_queued), so the
//   card does not idle while the host takes a result and submits the next header (RX 9060 XT 0.49 -> 0.21 ms
//   idle per solve). Its last round stores 8-byte records with the left parent only; the right parent of the
//   few root records is found again after the zero-root scan (Layout::resolves_right_parents).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>

#include "../equihash-pow.h"
#include "../lib-internal.h"
#include "../../native/consts.h"
#include "../equihash-sycl.h"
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
  std::array<std::uint8_t, ZHashSpec::header_length> header;
  std::array<std::uint8_t, EQUIHASH_ROW_LEN> row_bytes{};
  std::memcpy(header.data(), input, header.size());
  sycl::queue queue{get_dev(device_name)};
  {
    sycl::buffer<std::uint8_t> bytes(row_bytes.data(), sycl::range<1>(row_bytes.size()));
    queue.submit([&](sycl::handler& handler) {
      sycl::accessor result(bytes, handler, sycl::write_only, sycl::no_init);
      handler.single_task<ZHashGenerationTestKernel>([=] {
        mom_equihash::Row<ZHashSpec> row{};
        mom_equihash::row_from_index<ZHashSpec>(header.data(), 0, row);
        for (unsigned field = 0; field < ZHashSpec::rounds; ++field)
          for (unsigned byte = 0; byte < 3; ++byte)
            result[field * 3 + byte] = static_cast<std::uint8_t>(row.fields[field] >> (8 * byte));
        result[18] = result[19] = 0;
      });
    });
  }
  mom_equihash::pow::emit_test_rows(output, row_bytes.data(), row_bytes.size());
  return 1;
}

class State {
public:
  sycl::queue queue;
  const SessionOptions session_options;
  std::unique_ptr<FastSession> fast_session;
  std::mutex mutex;
  const bool profile;
  unsigned profile_reports = 0;
#ifdef MOM_ZHASH_INTEL_LATE_BUCKETS
  // Battlemage solves in the tiled arena; other Intel devices keep FastZHashArenaLayout.
  const bool tiled = mom_is_bmg_g21(queue.get_device());
  std::unique_ptr<Session<TiledZHashArenaLayout>> tiled_session;
#endif

  static SessionOptions options() {
    SessionOptions value;
    // Diagnostic: collect per-stage solve timings.
    value.collect_stage_times = mom_env_flag("MOM_ZHASH_PROFILE").value_or(false);
    return value;
  }

  explicit State(const std::string& device_name)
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
      std::fprintf(stderr, "ZHash fast overflow=%u,%u,%u,%u,%u bytes=%llu\n", report.overflow_counts[0],
                   report.overflow_counts[1], report.overflow_counts[2], report.overflow_counts[3],
                   report.overflow_counts[4], static_cast<unsigned long long>(report.device_bytes));
    if (report.status == SessionStatus::device_error) return report;
    if (report.status != SessionStatus::capacity_overflow && !force_safe_retry) return report;

    RunReport fast_report;
    const bool compare_retries = force_safe_retry && report.status != SessionStatus::capacity_overflow;
    if (compare_retries) fast_report = report;
    fast_session.reset();
    {
      Session<> safe_session(queue, session_options);
      report = safe_session.run(header);
    }
    if (compare_retries && report.status != SessionStatus::device_error &&
        report.status != SessionStatus::capacity_overflow && !same_solutions(fast_report, report)) {
      report.status = SessionStatus::device_error;
      report.error = "ZHash compact and safe layouts disagree";
    }
    if (report.status != SessionStatus::capacity_overflow && report.status != SessionStatus::device_error)
      create_fast_session();
    return report;
  }

  // Mining and benchmark calls on HIP keep the next header's solve queued behind this one (Session::queue_ready): a
  // call takes the solve the previous call queued for its header and, before waiting for it, queues the predicted
  // next header (its 8-byte little-endian nonce counter advanced by the caller's last step). A new job, an extranonce
  // or a nonce jump queues the real header behind the mispredicted solve, which still runs (one lost solve per miss).
  // A queued solve that overflowed or has more candidates than the fast window is solved again synchronously.
  RunReport run_queued(const std::uint8_t (&header)[ZHashSpec::header_length], const std::uint64_t nonce) {
    if (!fast_session) create_fast_session();
    FastSession& session = *fast_session;
    int current = session.queued_slot(header);
    if (current < 0) {
      if (session.slot_busy(0) && session.slot_busy(1)) {
        session.drop_solve(0);
        session.drop_solve(1);
      }
      current = session.slot_busy(0) ? 1 : 0;
      session.queue_solve(current, header);
    }
    const int next = current ^ 1;
    session.drop_solve(next); // a stale prediction ahead of this header in the queue
    std::uint8_t predicted[ZHashSpec::header_length];
    if (predict_next(header, nonce, predicted)) session.queue_solve(next, predicted);
    RunReport report = session.take_solve(current);
    if (!report.needs_rerun) return report;
    session.drop_solve(next); // both slots idle: run() owns the arenas again
    return run(header, false);
  }

  // HIP devices and Linux Alchemist queue solves (run_queued) when the fast session can hold two result packets in
  // host USM (Arc A770 with the 8-byte last-round records: 71.45 -> 71.81 Sol/s).
  bool queued_solves() {
    if (profile || !(mom_is_hip(queue.get_device()) || mom_is_linux_alchemist(queue.get_device()))) return false;
    if (!fast_session) create_fast_session();
    return fast_session->queue_ready();
  }

  // Drop queued solves before a synchronous run() (a test or profile follows mining).
  void drain_queued() {
    if (!fast_session) return;
    fast_session->drop_solve(0);
    fast_session->drop_solve(1);
  }

private:
  std::uint8_t previous_header_[ZHashSpec::header_length]{};
  std::uint64_t previous_nonce_ = 0;
  bool have_previous_ = false;

  // The next header of a nonce loop: the caller's 8-byte counter lies inside the 32-byte nonce (bytes 108-139,
  // native/job/setup.inc) and advances by the difference to the previous call's counter (1 at first).
  bool predict_next(const std::uint8_t (&header)[ZHashSpec::header_length], const std::uint64_t nonce,
                    std::uint8_t (&predicted)[ZHashSpec::header_length]) {
    constexpr unsigned first = 108, last = ZHashSpec::header_length - 8;
    int at = -1;
    std::uint64_t step = 1;
    for (unsigned offset = first; offset <= last; ++offset) {
      if (mom_equihash::load64_le(header + offset) != nonce) continue;
      if (at < 0) at = static_cast<int>(offset);
      // Prefer the offset at which only the counter changed since the previous call.
      if (have_previous_ && mom_equihash::load64_le(previous_header_ + offset) == previous_nonce_ &&
          std::memcmp(previous_header_, header, offset) == 0 &&
          std::memcmp(previous_header_ + offset + 8, header + offset + 8, ZHashSpec::header_length - offset - 8) == 0) {
        at = static_cast<int>(offset);
        if (nonce != previous_nonce_) step = nonce - previous_nonce_;
        break;
      }
    }
    std::memcpy(previous_header_, header, sizeof(previous_header_));
    previous_nonce_ = nonce;
    have_previous_ = true;
    if (at < 0) return false;
    std::memcpy(predicted, header, sizeof(predicted));
    const std::uint64_t next = nonce + step;
    for (unsigned byte = 0; byte < 8; ++byte) predicted[at + byte] = static_cast<std::uint8_t>(next >> (8 * byte));
    return true;
  }

  // Session deduplicates canonical proofs, but parallel schedules need not return them in order.
  static bool same_solutions(const RunReport& left, const RunReport& right) {
    return left.status == right.status && left.solutions.size() == right.solutions.size() &&
           std::all_of(left.solutions.begin(), left.solutions.end(), [&](const Solution& solution) {
      return std::any_of(right.solutions.begin(), right.solutions.end(),
                         [&](const Solution& other) { return solution.encoded == other.encoded; });
    });
  }

#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
  int cuda_schedule_ = -1;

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
      std::fprintf(stderr, "ZHash: selected %s scheduling (flat %.2f, partitioned %.2f I/s)\n",
                   cuda_schedule_ ? "partitioned" : "flat", 2 / seconds[0], 2 / seconds[1]);
    return first;
  }
#endif

#ifdef MOM_ZHASH_INTEL_LATE_BUCKETS
  // run() for Battlemage: the tiled arena under the same overflow and retry-comparison contract; only one large arena
  // is resident at a time, and the tiled session returns on the next run after a safe retry.
  RunReport run_tiled(const std::uint8_t (&header)[ZHashSpec::header_length], const bool force_safe_retry) {
    if (!tiled_session) tiled_session = std::make_unique<Session<TiledZHashArenaLayout>>(queue, session_options);
    RunReport report = tiled_session->run(header);
    if (report.status == SessionStatus::device_error) return report;
    if (report.status != SessionStatus::capacity_overflow && !force_safe_retry) return report;
    RunReport tiled_report;
    const bool compare_retries = force_safe_retry && report.status != SessionStatus::capacity_overflow;
    if (compare_retries) tiled_report = report;
    tiled_session.reset();
    {
      Session<> safe_session(queue, session_options);
      report = safe_session.run(header);
    }
    if (compare_retries && report.status != SessionStatus::device_error &&
        report.status != SessionStatus::capacity_overflow && !same_solutions(tiled_report, report)) {
      report.status = SessionStatus::device_error;
      report.error = "ZHash tiled and safe layouts disagree";
    }
    return report;
  }
#endif

  // Restore the measured fast schedule after the temporary, always-conservative safe retry.
  void create_fast_session() {
    fast_session = std::make_unique<FastSession>(queue, session_options);
#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
    fast_session->set_cuda_partition(cuda_schedule_ == 1);
#endif
  }
};

// Release cached mining sessions at ordered shutdown without propagating cleanup failures.
void zhash_cleanup_states() noexcept { clearPersistentDeviceStates<State>("zhash"); }

} // namespace mom_zhash

// Adapt canonical solver results to the count-prefixed miner ABI, filtering targets only in mining mode.
int zhash(unsigned, std::uint32_t, const std::uint8_t* input, const unsigned input_size, std::uint8_t* solution_out,
          std::uint64_t* nonce, const std::uint8_t* target, const unsigned intensity, const bool is_test,
          const bool is_benchmark, const std::string& device_name) {
  mom_equihash::pow::require_entry("zhash", input, input_size, mom_zhash::ZHashSpec::header_length, solution_out,
                                   target, intensity, is_test, is_benchmark);
  // Test mode checks generation unless MOM_ZHASH_SOLVE requests the full solve.
  if (is_test && !mom_env_flag("MOM_ZHASH_SOLVE").value_or(false))
    return mom_zhash::run_generation_test(device_name, input, solution_out);
  auto& state = persistentDeviceState<mom_zhash::State>(device_name);
  std::lock_guard<std::mutex> lock(state.mutex);
  std::uint8_t header[mom_zhash::ZHashSpec::header_length];
  std::memcpy(header, input, sizeof(header));
  std::chrono::steady_clock::time_point run_start;
  if (state.profile) run_start = std::chrono::steady_clock::now();
  // MOM_ZHASH_QUEUE=0 is a diagnostic opt-out of the queued HIP solves (State::run_queued).
  static const bool queue_enabled = mom_env_flag("MOM_ZHASH_QUEUE").value_or(true);
  // MOM_ZHASH_RETRY_TEST forces the safe-layout retry in tests to compare both schedules.
  const bool queued = queue_enabled && !is_test && nonce && state.queued_solves();
  if (!queued) state.drain_queued();
  auto report = queued ? state.run_queued(header, *nonce)
                       : state.run(header, is_test && mom_env_flag("MOM_ZHASH_RETRY_TEST").value_or(false));
  if (state.profile && state.profile_reports++ < 8) {
    const auto run_end = std::chrono::steady_clock::now();
    const double wall_ms = std::chrono::duration<double, std::milli>(run_end - run_start).count();
    double staged_ms = 0;
    for (const double elapsed : report.stage_ms) staged_ms += elapsed;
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
