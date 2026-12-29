#include "selection-fixture.h"

struct ZHashSpec {
  static constexpr unsigned header_length = 1, proof_indices = 2, solution_length = 2;
};
#include "reports.inc"
namespace fixture_clock {
static unsigned reads;
static std::array<double, 6> elapsed;
struct steady_clock {
  static std::chrono::duration<double> now() {
    const unsigned read = reads++;
    require(read < 12, "calibration repeated its timing loop");
    return std::chrono::duration<double>(read % 2 ? elapsed[read / 2] : 0);
  }
};
using std::chrono::duration;
} // namespace fixture_clock
struct Control {
  std::vector<int> calls;
  unsigned fast_created = 0, active_fast = 0, active_safe = 0, fast_calls = 0;
  int fault_call = -1, throw_call = -1, mismatch_call = -1, mismatch_kind = 0;
  SessionStatus fault = SessionStatus::device_error, safe_status = SessionStatus::solved;
  bool safe_mismatch = false, safe_throw = false, fail_allocation = false, empty = false;
  std::uint32_t fast_roots = 0, safe_roots = 0; // zero-root counts of the fast and safe attempts
  double safe_stage_ms = 0;
  void overflowAt(int step) {
    fault_call = step;
    fault = SessionStatus::capacity_overflow;
  }
  RunReport result(bool partition, bool safe) {
    calls.push_back(safe ? 2 : partition ? 1 : 0);
    const unsigned call = safe ? 0 : ++fast_calls;
    if ((!safe && static_cast<int>(call) == throw_call) || (safe && safe_throw))
      throw std::runtime_error(safe ? "safe runtime fault" : "fast runtime fault");
    RunReport report;
    report.status = empty ? SessionStatus::no_solution : SessionStatus::solved;
    report.device_bytes = 1000 + call;
    report.root_count = call;
    report.flat_counts.fill(call);
    report.stage_ms.fill(safe ? safe_stage_ms : call);
    report.zero_root_count = safe ? safe_roots : fast_roots;
    const bool mismatch = safe ? safe_mismatch : static_cast<int>(call) == mismatch_call;
    if (!empty)
      report.solutions =
          proof_pair<Solution>(partition, mismatch && mismatch_kind == 0, mismatch && mismatch_kind == 1);
    if (mismatch && mismatch_kind == 2) report.status = SessionStatus::no_solution;
    if (safe || static_cast<int>(call) == fault_call) {
      report.status = safe ? safe_status : fault;
      if (report.status == SessionStatus::device_error || report.status == SessionStatus::capacity_overflow)
        report.error = safe ? "safe reported fault" : "fast reported fault";
    }
    return report;
  }
};
struct SessionOptions {};
template <bool Safe> struct ArenaSession {
  Control& control;
  bool cuda_partition_ = false;
  ArenaSession(Queue queue, const SessionOptions&) : control(*queue.control) {
    require(!control.active_fast && !control.active_safe, "overlapping arenas");
    if (Safe && control.fail_allocation) throw std::bad_alloc();
    if (!Safe) ++control.fast_created;
    ++active();
  }
  unsigned& active() { return Safe ? control.active_safe : control.active_fast; }
  ~ArenaSession() { --active(); }
#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
#include "set_cuda_partition.inc"
  const char* cuda_partition_plan_name() const { return "plain"; }
#endif
  RunReport run(const std::uint8_t (&header)[ZHashSpec::header_length]) {
    require(header[0] == 0x3a, "calibration or retry changed its header");
    return control.result(!Safe && cuda_partition_, Safe);
  }
};
using FastSession = ArenaSession<false>;
template <typename = void> using Session = ArenaSession<true>;
struct MiningState {
  using Fast = FastSession; // StateT's session parameter
  Control control;
  Queue queue;
  SessionOptions session_options;
  std::unique_ptr<FastSession> fast_session;
  bool profile, compare_only = false;
  unsigned profile_reports = 0;
  ProfileTotals profile_totals;
  static constexpr unsigned fast_window = 256;
#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
#include "cuda_schedule_override.inc"
  int cuda_schedule_ = cuda_schedule_override();
#else
  int cuda_schedule_ = -1;
#endif
  MiningState(bool profiling = false, bool cuda = true) : queue{{cuda}, &control}, profile(profiling) {
    fixture_clock::reads = 0;
    fixture_clock::elapsed = {1, .9, 1, .9, .9, 1};
    create_fast_session();
  }
  // Recreate an already selected schedule before exercising the retry path.
  void restoreSchedule(int choice) {
    cuda_schedule_ = choice;
    fast_session.reset();
    create_fast_session();
  }
#include "compare_retry.inc"
#include "retry_safe.inc"
#include "same_solutions.inc"
#include "run.inc"
#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
#include "select_cuda_schedule.inc"
#endif
#include "create_fast_session.inc"
};
static const std::uint8_t header[]{0x3a};
static void expect_calls(const MiningState& state, std::initializer_list<int> expected) {
  require(state.control.calls == std::vector<int>(expected), "unexpected scheduling/retry order");
}

static void expect_runtime_fault(MiningState& state, bool safe = false) {
  expect_runtime_error([&] { state.run(header, safe); }, safe ? "safe runtime fault" : "fast runtime fault");
}

static void checks() {
  MiningState base;
  const auto first = base.run(header, false);
  require(first.root_count == 1 && first.device_bytes == 1001 && first.flat_counts[0] == 1 && first.stage_ms[0] == 1 &&
              first.solutions.front().encoded[0] == 1,
          "selector did not return the original flat report");
#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
  expect_calls(base, {0, 1, 0, 1, 1, 0});
  require(base.cuda_schedule_ == 1 && base.fast_session->cuda_partition_, "material gain ignored");
  require(base.control.fast_created == 1, "calibration allocated another arena");
  base.run(header, false);
  expect_calls(base, {0, 1, 0, 1, 1, 0, 1});
  for (double flat : {1.0, 1.0499, 1.05}) {
    MiningState threshold;
    fixture_clock::elapsed = {99, .01, flat, 1, 1, flat};
    threshold.run(header, false);
    require(threshold.cuda_schedule_ == (flat == 1.05 ? 1 : 0), "five-percent boundary or warmup bias");
  }
  for (int step = 2; step <= 6; ++step)
    for (int kind = 0; kind < 3; ++kind) {
      MiningState mismatch;
      mismatch.control.mismatch_call = step;
      mismatch.control.mismatch_kind = kind;
      const auto report = mismatch.run(header, false);
      require(report.status == SessionStatus::device_error && report.error == "ZHash CUDA scheduling proof mismatch",
              "full proof/status mismatch ignored");
      TEST_REQUIRE(mismatch.cuda_schedule_ == -1 && mismatch.control.fast_calls == static_cast<unsigned>(step));
    }
  for (unsigned step = 2; step < 6; ++step)
    for (double invalid :
         {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
      MiningState timing;
      fixture_clock::elapsed[step] = invalid;
      timing.run(header, false);
      require(timing.cuda_schedule_ == 0 && !timing.fast_session->cuda_partition_, "invalid timing selected partition");
    }
  MiningState sum_overflow;
  fixture_clock::elapsed.fill(std::numeric_limits<double>::max());
  sum_overflow.run(header, false);
  require(sum_overflow.cuda_schedule_ == 0, "nonfinite timing sum selected partition");
  MiningState empty;
  empty.control.empty = true;
  TEST_REQUIRE(empty.run(header, false).status == SessionStatus::no_solution && empty.cuda_schedule_ == 1);
  for (int step = 1; step <= 6; ++step) {
    MiningState device;
    device.control.fault_call = step;
    const auto report = device.run(header, true);
    TEST_REQUIRE(report.status == SessionStatus::device_error && report.error == "fast reported fault");
    TEST_REQUIRE(device.cuda_schedule_ == -1 && device.control.fast_calls == static_cast<unsigned>(step));
    MiningState overflow;
    overflow.control.overflowAt(step);
    require(overflow.run(header, false).status == SessionStatus::solved, "bounded overflow did not retry");
    require(overflow.cuda_schedule_ == 0 && !overflow.fast_session->cuda_partition_ &&
                overflow.control.fast_calls == static_cast<unsigned>(step) && overflow.control.calls.back() == 2,
            "overflow did not stop calibration with conservative retry");
    overflow.run(header, false);
    require(overflow.control.calls.back() == 0, "overflow fallback choice not cached");
    MiningState thrown;
    thrown.control.throw_call = step;
    expect_runtime_fault(thrown);
    TEST_REQUIRE(thrown.cuda_schedule_ == -1 && thrown.control.fast_calls == static_cast<unsigned>(step));
  }
  // MOM_ZHASH_CUDA_SCHEDULE skips the probe, also while profiling (which otherwise times only flat).
  for (const auto& [value, choice] : {std::pair{"flat", 0}, std::pair{"partitioned", 1}}) {
    setenv("MOM_ZHASH_CUDA_SCHEDULE", value, 1);
    for (bool profile : {false, true}) {
      MiningState forced(profile);
      forced.run(header, false);
      expect_calls(forced, {choice});
      TEST_REQUIRE(forced.cuda_schedule_ == choice && forced.fast_session->cuda_partition_ == (choice == 1));
    }
  }
  setenv("MOM_ZHASH_CUDA_SCHEDULE", "tiled", 1);
  require(test::throws<std::string>([] { MiningState invalid; }), "invalid schedule override accepted");
  unsetenv("MOM_ZHASH_CUDA_SCHEDULE");
#else
  expect_calls(base, {0});
#endif
  for (bool profile : {false, true}) {
    MiningState bypass(profile, profile);
    bypass.run(header, false);
    expect_calls(bypass, {0});
    require(bypass.cuda_schedule_ == -1, "profile/non-CUDA calibrated");
  }
  for (int choice : {0, 1}) {
    MiningState later;
    later.restoreSchedule(choice);
#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
    const int effective_choice = choice;
    require(later.fast_session->cuda_partition_ == (choice == 1), "recreated session lost preference");
#else
    const int effective_choice = 0;
#endif
    later.control.overflowAt(1);
    later.run(header, false);
    expect_calls(later, {effective_choice, 2});
    require(later.fast_session != nullptr, "successful safe retry failed to restore fast session");
    later.run(header, false);
    require(later.control.calls.back() == effective_choice, "safe retry lost cached schedule");
    MiningState device;
    device.restoreSchedule(choice);
    device.control.fault_call = 1;
    const auto device_report = device.run(header, true);
    require(device_report.status == SessionStatus::device_error && device_report.error == "fast reported fault" &&
                device.cuda_schedule_ == choice,
            "cached device fault changed preference or was masked");
    expect_calls(device, {effective_choice});
    MiningState runtime;
    runtime.restoreSchedule(choice);
    runtime.control.throw_call = 1;
    expect_runtime_fault(runtime);
    expect_calls(runtime, {effective_choice});
    for (auto status : {SessionStatus::device_error, SessionStatus::capacity_overflow}) {
      MiningState failure;
      failure.restoreSchedule(choice);
      failure.control.safe_status = status;
      const auto report = failure.run(header, true);
      require(report.status == status && report.error == "safe reported fault", "safe fault overwritten");
      expect_calls(failure, {effective_choice, 2});
      require(!failure.fast_session, "safe failure restored a fast session");
    }
  }
  MiningState allocation(true);
  allocation.control.fail_allocation = true;
  require(test::throws<std::bad_alloc>([&] { allocation.run(header, true); }), "safe allocation failure swallowed");
  require(!allocation.fast_session && !allocation.control.active_safe, "arena survived failed safe allocation");
  MiningState logging(true);
  logging.compare_only = logging.control.safe_mismatch = true;
  require(logging.run(header, true).status == SessionStatus::solved, "compare-only rejected safe proofs");
  MiningState safe_thrown(true);
  safe_thrown.control.safe_throw = true;
  expect_runtime_fault(safe_thrown, true);
  for (bool mismatch : {false, true}) {
    MiningState forced(true);
    forced.control.safe_mismatch = mismatch;
    const auto report = forced.run(header, true);
    require(report.status == (mismatch ? SessionStatus::device_error : SessionStatus::solved),
            "forced safe comparison failed");
    if (mismatch) require(report.error == "ZHash compact and safe layouts disagree", "wrong proof mismatch error");
    expect_calls(forced, {0, 2});
  }
  // MOM_ZHASH_PROFILE: fast-layout overflows that a safe retry repeated, then means over a full period.
  MiningState profiled(true, false);
  profiled.control.overflowAt(1);
  profiled.run(header, false);
  profiled.run(header, false);
  TEST_REQUIRE(profiled.profile_totals.overflows == 1 && profiled.profile_totals.parent_misses == 0 &&
               profiled.profile_totals.retries == 1);
  // A fast attempt with 300 roots overflows and the safe retry finds 150: the roots over the fast window and the six
  // stage times are the fast attempt's, the retry's device time is counted apart and not as unstaged time.
  {
    MiningState retried(true, false);
    retried.control.overflowAt(1);
    retried.control.fast_roots = 300;
    retried.control.safe_roots = 150;
    retried.control.safe_stage_ms = 10;
    const RunReport report = retried.run(header, false);
    require(report.zero_root_count == 150, "the safe retry's report is the solve's");
    ProfileTotals& totals = retried.profile_totals;
    totals.solve(report, 100, MiningState::fast_window);
    TEST_REQUIRE(totals.retries == 1 && totals.overflows == 1 && totals.roots_over_window == 1 &&
                 totals.roots_max == 300 && totals.roots == 300);
    TEST_REQUIRE(totals.stage_ms[0] == 1 && totals.stage_ms[5] == 1 && totals.retry_ms == 60 &&
                 totals.staged_ms == 66 && totals.wall_ms == 100 && !totals.retrying);
  }
  ProfileTotals totals;
  RunReport sample;
  sample.stage_ms = {1, 2, 3, 4, 5, 6};
  sample.zero_root_count = 300;
  sample.solutions.resize(2);
  for (unsigned i = 1; i < ProfileTotals::period; ++i) {
    totals.fast(sample, 256, false);
    require(!totals.solve(sample, 30, 256), "profile summary before its period");
  }
  TEST_REQUIRE(totals.solves == ProfileTotals::period - 1 && totals.roots_over_window == totals.solves &&
               totals.roots_max == 300 && totals.staged_ms == 21.0 * totals.solves &&
               totals.solutions == 2.0 * totals.solves);
  totals.fast(sample, 256, false);
  TEST_REQUIRE(totals.solve(sample, 30, 256) && totals.solves == 0 && totals.wall_ms == 0);
}

int main() { return run_checked_test("PASS actual-source ZHash scheduling selection", checks, "FAIL: "); }
