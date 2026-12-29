#include <mutex>
#include <unordered_map>
#define MOM_TEST_NO_INTEL_UNCOMPRESSED
#define MOM_TEST_CUSTOM_SYCL
#include "fault-harness.h"

#include "../native/job-boundary.h"

#define MOM_SYCL_KERNEL_ARGS_RESTRICT
struct Trace {
  int setup = 0;
  std::string tables; // Table allocation attempts, in order, including failed ones.
  int headroom = 0, submits = 0, copies = 0, waits = 0;
  int searches = 0, monolithic = 0, query = 0, cache_query = 0, readbacks = 0;
  int pending = 0, cleanup_waits = 0, free_before_drain = 0, free_faults = 0;
  int async_errors = 0, async_drains = 0;
  unsigned probe_allocation_attempts = 0;
  std::vector<uint64_t> scanned_nonces;
  std::unordered_map<void*, unsigned> release_attempts;
  void* failed_retirement = nullptr;
  std::exception_ptr probe_primary, injected;
} counts;

struct Scenario {
  std::string fault;
  int error_kind = 0, allocation_step = 0;
  bool first_only = false, numerical_mismatch = false;
  bool found_candidate = true, invalid_candidate = false;
  bool cleanup_wait_error = false, retire_then_throw = false, probe_mode = false;
  bool cpu_device = false, monolithic_test_enabled = false, later_winner = false;
  unsigned probe_free_fault_mask = 0;
  size_t expected_uncertain_allocations = 0;
  std::unordered_map<std::string, bool> env_flags;
} scenario;

constexpr uint64_t mib = uint64_t{1} << 20, gib = 1024 * mib;
// Default to a 10 GiB SM 12.0 class with a 32 MiB L2. Zero free bytes models an unavailable query.
struct Model {
  uint64_t memory = 10 * gib;
  int sm = 120;
  uint64_t l2 = 32 * mib, free = 0;
  bool cuda = false, bmg = false;
  std::string arch{};
} model;

// Retain the typed deleter even for an uncertain free. Reclaim leftovers only after checking the trace.
struct Allocation {
  size_t count;
  std::shared_ptr<void> owner;
};
static std::unordered_map<void*, Allocation> allocations;
static void* readback_destination = nullptr;

static void inject(const char* stage, bool forced = false) {
  if (!forced && scenario.fault != stage) return;
  try {
    // nexapow-fault maps 0->sycl::exception, 1->std::string, 2->std::runtime_error, else->int(37).
    const int mapped = scenario.error_kind == 0 ? 3 : scenario.error_kind == 1 ? 1 : scenario.error_kind == 2 ? 0 : 2;
    throw_fault_kind(mapped, "submitted fixture fault", nullptr, &counts.injected);
  } catch (...) {
    if (scenario.probe_mode && !counts.probe_primary) counts.probe_primary = counts.injected;
    throw;
  }
}
struct U256 {
  uint32_t w[8]{};
};
struct Point {
  U256 x{}, y{};
};
static void complete_readback() {
  if (!readback_destination) return;
  std::memset(readback_destination, 0, sizeof(Point));
  if (scenario.numerical_mismatch && (!scenario.first_only || counts.setup == 1))
    static_cast<Point*>(readback_destination)->x.w[0] = 1;
  readback_destination = nullptr;
}
namespace sycl_pipeline {
constexpr uint32_t kWorkGroup = 128, kCompactPoints = 4;
struct TableLayout {
  uint32_t wide_bits, wide_rows, narrow_bits, total_rows;
  bool glv = false, signed_digits = false;
};
constexpr TableLayout kSmallTable{22, 4, 21, 12}, kLargeTable{24, 3, 23, 11}, kL2Table{15, 4, 14, 18};
constexpr TableLayout kMixedTable{15, 10, 23, 15}, kCacheTable{16, 4, 24, 12}, kGlvTable{26, 3, 25, 5, true};
constexpr TableLayout kGlv6Hot12{17, 3, 26, 6, true};
constexpr TableLayout kSignedLargeTable{24, 3, 23, 11, false, true};
// Preserve the actual byte thresholds of the capacity checks. Shrink allocations below.
constexpr uint32_t table_points(TableLayout v) {
  if (v.signed_digits) return 58720256u;
  if (v.total_rows == 11) return 117440501u;
  if (v.total_rows == 6) return 88801280u;
  return v.total_rows == 18 ? 5 : v.total_rows == 15 ? 6 : v.total_rows == 5 ? 8 : v.wide_bits == 16 ? 7 : 2;
}
constexpr uint32_t table_row_entries(TableLayout, uint32_t) { return 1; }
constexpr uint32_t table_start(TableLayout, uint32_t) { return 0; }
constexpr uint32_t table_offset(TableLayout, uint32_t) { return 0; }
struct Field {
  uint32_t n[10];
};
using AffineTablePoint = Point;
using CurvePoint = Point;
struct PointPlanes {
  Field *x = nullptr, *y = nullptr, *z = nullptr;
};
struct SearchResult {
  uint32_t count = 0, pad = 0;
  uint64_t nonce = 0;
};
inline CurvePoint infinity() { return {}; }
inline CurvePoint add_affine(CurvePoint a, U256, U256) { return a; }
inline Point affine(Point a) { return a; }
inline Point multiply_layout(U256, const Point*, TableLayout) { return {}; }
inline Point multiply_form(U256, const Point*, TableLayout, uint32_t) { return {}; }
class MultiplyCheckKernel;
class ShiftedTableKernel;
class LargeTableKernel;
class TableCheckKernel;
}
using GeneratorTable = Point[sycl_pipeline::kCompactPoints];
inline const GeneratorTable& np_generator_table() {
  static GeneratorTable table{};
  return table;
}
inline Point np_affine(Point p) { return p; }
inline Point np_scalar_mul(U256) { return {}; }
inline Point np_generator_mul(U256) { return {}; }
inline std::vector<U256> glv_check_scalars(uint32_t extra) { return std::vector<U256>(extra + 16u); }
inline int np_cmp(U256 a, U256 b) { return std::memcmp(&a, &b, sizeof(a)); }
class SearchKernel;
namespace sycl {
struct device {
  bool is_cpu() const { return scenario.cpu_device; }
  template <typename T> uint64_t get_info() const {
    if (std::is_same_v<T, info::device::global_mem_cache_size>) {
      ++counts.cache_query;
      inject("cache-query");
      return model.l2;
    }
    ++counts.query;
    inject("memory-query");
    return model.memory;
  }
};
struct handler {
  template <typename K, typename F> void parallel_for(range<1>, F f) {
    if constexpr (std::is_same_v<K, SearchKernel>) f(id<1>{0});
  }
  template <typename K, typename F> void single_task(F f) {
    if (scenario.probe_mode) f();
  }
};
struct event {
  bool copy;
};
struct queue {
  device get_device() const { return {}; }
  event memcpy(void* dest, const void* source, size_t bytes) {
    ++counts.copies;
    if (scenario.probe_mode && counts.copies == 2) inject("probe-copy");
    if (bytes == sizeof(Point)) {
      ++counts.readbacks;
      inject("readback");
      require(!readback_destination, "previous host readback was not completed");
      readback_destination = dest;
    } else {
      inject("copy");
      std::memcpy(dest, source, bytes);
    }
    ++counts.pending;
    return {true};
  }
  event memset(void* dest, int value, size_t bytes) {
    std::memset(dest, value, bytes);
    return {true};
  }
  template <typename F> event submit(F f) {
    ++counts.submits;
    if (scenario.probe_mode) inject("probe-dispatch");
    inject("dispatch");
    if (counts.submits == 2) inject("table-row-dispatch");
    if (counts.submits == 13) inject("selfcheck-dispatch");
    handler h;
    f(h);
    ++counts.pending;
    return {false};
  }
  void wait_and_throw() {
    ++counts.cleanup_waits;
    complete_readback();
    counts.pending = 0;
    if (scenario.cleanup_wait_error) throw std::runtime_error("cleanup wait fixture error");
  }
};
template <typename T> static T* track_alloc(size_t count) {
  auto* result = new T[count]{};
  allocations.emplace(result, Allocation{count, {result, std::default_delete<T[]>{}}});
  return result;
}
static bool allocation_fault(const char* stage) {
  if (scenario.error_kind == -1) return scenario.fault == stage;
  inject(stage);
  return false;
}
template <typename T> T* malloc_device(size_t count, queue&) {
  if (scenario.probe_mode) {
    ++counts.probe_allocation_attempts;
    if (counts.probe_allocation_attempts == unsigned(scenario.allocation_step) && allocation_fault("probe-allocation"))
      return nullptr;
    return track_alloc<T>(count);
  }
  // The headroom probe beside a large table below 10 GiB (the only byte allocation but the 32-byte target): counted,
  // faultable, backed by one byte.
  if (std::is_same_v<T, uint8_t> && count != 32) {
    ++counts.headroom;
    if (allocation_fault("headroom")) {
      ++counts.async_errors;
      return nullptr;
    }
    return track_alloc<T>(1);
  }
  if (count == sycl_pipeline::table_points(sycl_pipeline::kLargeTable)) count = 3;
  if (count == sycl_pipeline::table_points(sycl_pipeline::kGlv6Hot12)) count = 9;
  if (count == sycl_pipeline::table_points(sycl_pipeline::kSignedLargeTable)) count = 10;
  // The multiplication check's scalars and results (glv_check_scalars) are neither seed nor table allocations.
  if (std::is_same_v<T, U256> || count > 7 * sycl_pipeline::kCompactPoints) {
    if (std::is_same_v<T, U256> && allocation_fault("check-allocation")) return nullptr;
    return track_alloc<T>(count);
  }
  int step = count == sycl_pipeline::kCompactPoints ? 1 : count == 7 * sycl_pipeline::kCompactPoints ? 2 : 3;
  if (step == 1) ++counts.setup;
  if (step == 3) {
    // Mock point counts distinguish small, large, L2, mixed, cache, GLV, hot12 and signed-large.
    static const std::unordered_map<size_t, char> labels{{2, 'S'}, {3, 'L'}, {5, '2'}, {6, 'M'},
                                                         {7, 'C'}, {8, 'G'}, {9, 'H'}, {10, 'D'}};
    counts.tables += labels.at(count);
  }
  if (step == scenario.allocation_step && (!scenario.first_only || counts.setup == 1) && allocation_fault("allocation"))
    return nullptr;
  return track_alloc<T>(count);
}
template <typename T> void free(T* value, queue&) {
  ++counts.release_attempts[value];
  if (counts.pending) ++counts.free_before_drain;
  const size_t size = allocations.at(value).count;
  if (scenario.probe_mode && (scenario.probe_free_fault_mask & (size == 49 ? 1u : 2u))) {
    ++counts.free_faults;
    if (scenario.retire_then_throw) require(allocations.erase(value) == 1, "probe free retired a foreign pointer");
    inject(size == 49 ? "probe-free-input" : "probe-free-output", true);
  }
  const char* cleanup_stage = size == sycl_pipeline::kCompactPoints       ? "free-compact"
                              : size == 7 * sycl_pipeline::kCompactPoints ? "free-shifted"
                                                                          : "free-table";
  if (!counts.free_faults && scenario.fault == cleanup_stage) {
    ++counts.free_faults;
    counts.failed_retirement = value;
    if (scenario.retire_then_throw)
      require(allocations.erase(value) == 1, "retirement error released a foreign pointer");
    inject(cleanup_stage);
  }
  require(allocations.erase(value) == 1, "allocation released twice or foreign allocation");
}
}
static void sycl_wait_and_throw(sycl::event event, const sycl::device&) {
  if (!counts.monolithic) ++counts.waits;
  // AdaptiveCpp also records a failed allocation for the next wait unless drained.
  if (counts.async_errors) throw sycl::exception("recorded allocation error");
  inject(event.copy ? "readback-wait" : "kernel-wait");
  if (scenario.probe_mode) inject("probe-wait");
  complete_readback();
  counts.pending = 0;
}
// Declared before cleanup.inc, whose MOM_SYCL_CLEANUP_DEBUG check reads it.
static std::optional<bool> mom_env_flag(const char* name) {
  const auto flag = scenario.env_flags.find(name);
  if (flag != scenario.env_flags.end()) return flag->second;
  return std::nullopt;
}
static uint64_t mom_planned_memory(const sycl::device& device, const char*) {
  return device.get_info<sycl::info::device::global_mem_size>();
}
#include "pow-intensity.h"
#include "cleanup.inc"
static void mom_clear_async_errors() noexcept {
  counts.async_drains += counts.async_errors > 0;
  counts.async_errors = 0;
}
// The table choice reads the device family; this fixture models a device that prefers the large table.
static bool mom_is_linux_alchemist(const sycl::device&) { return false; }
static bool mom_is_bmg(const sycl::device&) { return model.bmg; }
static bool mom_is_cuda(const sycl::device&) { return model.cuda; }
// The L2-table gate is the shipped source, reading the modelled card's compute capability and L2 size.
namespace mom::nvidia {
static int compute_capability(const sycl::device&) { return model.sm; }
static uint64_t free_memory(const sycl::device&) { return model.free; }
#include "nvidia-gates.inc"
} // namespace mom::nvidia
// The cache-table gate likewise reads the modelled HIP architecture.
static bool mom_is_hip(const sycl::device&) { return !model.arch.empty(); }
namespace mom {
static bool hip_queue_architecture(sycl::queue&, std::string& architecture, std::string*) {
  architecture = model.arch;
  return true;
}
#include "hip-tuning.inc"
} // namespace mom
#include "amd-features.h"
#define MOM_NEXAPOW_SYCL_NATIVE_FIELD
#define MOM_SYCL_HAS_CUDA
#define MOM_SYCL_ADAPTIVECPP
#define MOM_SYCL_HAS_HIP
#include "l2-gate.inc"
#undef MOM_SYCL_HAS_HIP
#undef MOM_SYCL_ADAPTIVECPP
#undef MOM_SYCL_HAS_CUDA

class TestShaKernel;
namespace mom_sha256 {
template <unsigned Length> static void hashDoubleFixed(const uint8_t input[Length], uint8_t output[32]) {
  static_assert(Length == 49);
  // Probe lifecycle tests isolate allocation/retirement, not SHA numerical qualification.
  for (unsigned i = 0; i < 32; ++i) output[i] = input[i] ^ input[48] ^ uint8_t(i);
}
} // namespace mom_sha256
#include "probe.inc"

#include "search-prefix.inc"
uint32_t search(sycl::queue&, const uint8_t[32], const uint8_t[8], uint64_t first, const uint8_t[32], uint32_t count,
                unsigned, uint64_t found[]) {
  ++counts.searches;
  inject("search");
  found[0] = first + (scenario.invalid_candidate ? count : count == 1 ? 0 : 1);
  return scenario.found_candidate ? 1 : 0;
}
}
;

static bool np_hash_one(const uint8_t*, const uint8_t*, uint64_t, uint8_t*, unsigned, const void* = nullptr);
#include "pow-target.h"
#include "caller-support.inc"
struct State {
  sycl::device device;
  sycl::queue queue;
  NexaPowSyclSearch portable;
  bool staged_failure_logged = false;
  std::mutex mutex;
  uint8_t header_storage[32]{}, extra_storage[8]{}, target_storage[32]{};
  uint8_t *header = header_storage, *extranonce = extra_storage, *target = target_storage;
  Result result_storage{};
  Result* result = &result_storage;
  struct {
    const void* get() const { return nullptr; }
  } generator;
  void init_portable() { ++counts.monolithic; }
  ~State() { portable.release(queue); }
};
static std::unique_ptr<State> state;
template <typename StateType> static StateType& persistentDeviceState(const std::string&) { return *state; }
static bool mom_portable_test_requested() { return scenario.monolithic_test_enabled; }
static void test_recorded_vector(State&, const uint8_t*, uint8_t*, uint64_t*) {
  throw std::logic_error("unexpected recorded-vector path");
}
static constexpr uint8_t kRecordedHeader[32]{}, kRecordedExtranonce[8]{};
static constexpr uint8_t kRecordedMinerNonceBytes[8]{}, kRecordedHash[32]{};
static constexpr uint64_t kRecordedMinerNonce = 0;
static bool np_hash_one(const uint8_t*, const uint8_t*, uint64_t nonce, uint8_t* output, unsigned, const void*) {
  std::memset(output, scenario.later_winner && counts.scanned_nonces.empty() ? 0x22 : 0x11, 32);
  counts.scanned_nonces.push_back(nonce);
  return true;
}
// One launch per batch, as before the fallback was chunked; nexapow-submission.cpp covers the chunking.
static unsigned nexapow_monolithic_chunk(const sycl::device&) { return 1u << 20; }
#include "caller.inc"

static void reset() {
  state.reset();
  require(allocations.empty(), "previous case leaked allocations");
  require(!readback_destination, "previous case left a host readback pending");
  counts = {};
  scenario = {};
  model = {};
  state = std::make_unique<State>();
}

enum class Mode { mining, test, benchmark };
struct Attempt {
  uint8_t input[48]{}, output[Result::kCapacity * 32], target[32];
  uint64_t nonce[Result::kCapacity]{};
  unsigned intensity;
  int result = -1;
  std::exception_ptr error;

  // Every case starts from fresh poisoned outputs. Keep the result and any fault together for the caller's checks.
  static Attempt run(Mode mode = Mode::mining, unsigned width = 44, unsigned intensity = 2, uint64_t first = 19,
                     uint8_t target = 0xff) {
    Attempt a;
    a.intensity = intensity;
    a.nonce[0] = first;
    std::memset(a.output, 0xcc, sizeof(a.output));
    std::memset(a.target, target, sizeof(a.target));
    a.error = capture_exception([&] {
      a.result = nexapow(0, 0, a.input, width, a.output, nullptr, a.nonce, a.target, nullptr, a.intensity,
                         mode == Mode::test, mode == Mode::benchmark, "same-device-epoch");
    });
    return a;
  }

  void unchanged() const {
    require(nonce[0] == 19, "failed attempt committed nonce");
    for (uint8_t v : output) require(v == 0xcc, "failed attempt committed output");
  }

  static void expect_fault(const char* stage, int kind, const char* message) {
    scenario.fault = stage;
    scenario.error_kind = kind;
    const auto a = run();
    const bool null_allocation = scenario.fault == "check-allocation" && kind == -1;
    require(a.error && (null_allocation || a.error == counts.injected), message);
    a.unchanged();
  }
};

// Trace all attempted layouts, including failed allocations. A fallback must still search exactly once.
static void expect_route(const std::string& tables, bool staged = true, unsigned intensity = 2) {
  const auto attempt = Attempt::run(Mode::mining, 44, intensity);
  require(!attempt.error && attempt.result == 1, "completed availability path lost the hit");
  require(counts.setup == int(tables.size()) && counts.tables == tables, "unexpected table allocation sequence");
  require(counts.searches == staged && counts.monolithic == !staged, "wrong search or fallback count");
}

static int passed = 0, failed = 0;
static void run_case(const std::string& name, const std::function<void()>& body) {
  reset();
  try {
    body();
    state.reset();
    require(allocations.size() == scenario.expected_uncertain_allocations,
            "case retained unexpected allocations or hid uncertain retirement");
    std::printf("ok %d - %s\n", passed + failed + 1, name.c_str());
    ++passed;
  } catch (const std::exception& error) {
    std::printf("not ok %d - %s\n  # %s\n", passed + failed + 1, name.c_str(), error.what());
    ++failed;
  } catch (...) {
    std::printf("not ok %d - %s\n  # unexpected exception type\n", passed + failed + 1, name.c_str());
    ++failed;
  }
  // Only reclaim test-owned mock memory after a recorded negative; never native/GPU state.
  state.reset();
  allocations.clear();
}

static void check_probe(const std::string& stage, int step, int kind, unsigned mask, bool retired) {
  state.reset();
  scenario.probe_mode = true;
  scenario.fault = stage;
  scenario.allocation_step = step;
  scenario.error_kind = kind;
  scenario.probe_free_fault_mask = mask;
  scenario.retire_then_throw = retired;
  scenario.expected_uncertain_allocations = retired ? 0 : sycl::popcount(mask);

  uint8_t input[49], output[32]{};
  for (unsigned i = 0; i < 49; ++i) input[i] = uint8_t(i + 17);
  sycl::queue queue;
  auto error = capture_exception([&] { nexapow_test_sha256d_49(queue, input, output); });
  require(!counts.free_before_drain && !counts.pending, "probe released memory with pending work");
  for (const auto& attempt : counts.release_attempts)
    require(attempt.second == 1, "probe retried an uncertain or retired pointer");
  // Both allocations run before the null check. An exception on the first one skips the second.
  const unsigned owned = !step ? 2 : step == 1 && kind >= 0 ? 0 : 1;
  require(counts.release_attempts.size() == owned, "wrong probe retirement count");
  require(counts.free_faults == int(sycl::popcount(mask)), "wrong number of probe cleanup faults");

  if (stage.empty() && !mask) {
    require(!error && counts.copies == 2 && counts.submits == 1 && counts.waits == 1 && !counts.cleanup_waits,
            "healthy probe changed completion/free trace");
    for (unsigned i = 0; i < 32; ++i)
      require(output[i] == uint8_t(input[i] ^ input[48] ^ uint8_t(i)), "probe digest changed");
    return;
  }
  require(bool(error), "probe failure was hidden");
  if (kind >= 0) require(error == counts.probe_primary, "probe primary exception was replaced");
  else {
    try {
      std::rethrow_exception(error);
    } catch (const std::runtime_error& value) {
      TEST_REQUIRE(std::string(value.what()) == "NexaPoW test probe allocation failed");
    }
  }
  if (step) {
    require(!counts.copies && !counts.submits && !counts.cleanup_waits, "probe partial allocation queued work");
    require(allocations.size() == scenario.expected_uncertain_allocations, "probe partial allocation leaked");
  } else if (stage.empty()) require(counts.cleanup_waits <= 1, "probe repeated cleanup after a failed free");
  else require(counts.cleanup_waits == 1, "probe did not drain exactly once after a submission fault");
}

static void probe_tests() {
  run_case("probe success completes copies then frees once", [] { check_probe("", 0, 0, 0, false); });
  // A second allocation can fail while releasing the first. Submitted faults fail both frees,
  // and after successful completion each nonempty subset of the two frees fails in turn.
  const auto cases = [](const std::string& stage, int step, unsigned mask) {
    for (int kind = step ? -1 : 0; kind <= 3; ++kind)
      for (bool retired : {false, true}) {
        if (!mask && retired) continue;
        const auto label = (stage.empty() ? "probe completed" : stage) + " step=" + std::to_string(step) +
                           " kind=" + std::to_string(kind) + " free mask=" + std::to_string(mask) +
                           (mask ? retired ? " retired" : " uncertain" : "");
        run_case(label, [&] { check_probe(stage, step, kind, mask, retired); });
      }
  };
  cases("probe-allocation", 1, 0);
  cases("probe-allocation", 2, 0);
  cases("probe-allocation", 2, 1);
  for (const char* stage : {"probe-copy", "probe-dispatch", "probe-wait"}) cases(stage, 0, 3);
  for (unsigned mask : {1u, 2u, 3u}) cases("", 0, mask);
}

static void search_tests() {
  const auto cpu_scan = [](const std::string& name, unsigned width, unsigned intensity, uint8_t target,
                           std::vector<uint64_t> scanned, std::vector<uint64_t> winners, bool is_test = false) {
    run_case("CPU " + name, [&] {
      scenario.cpu_device = true;
      scenario.later_winner = target == 0x11;
      const auto a = Attempt::run(is_test ? Mode::test : Mode::mining, width, intensity, scanned.front(), target);
      require(!a.error && a.result == int(winners.size()), "CPU search result mismatch");
      require(counts.scanned_nonces == scanned, "CPU scan skipped or reordered nonces");
      TEST_REQUIRE(!counts.query && !counts.setup && !counts.submits && !counts.monolithic && !counts.searches &&
                   !counts.copies);
      if (winners.empty()) a.unchanged();
      for (size_t i = 0; i < winners.size(); ++i)
        require(a.nonce[i] == winners[i] && a.output[32 * i] == 0x11, "wrong CPU winner or hash");
    });
  };
  for (unsigned width : {40u, 44u, 48u}) {
    const auto name = "complete scan width=" + std::to_string(width);
    cpu_scan(name + " nohit", width, 3, 0, {19, 20, 21}, {});
    cpu_scan(name + " hit", width, 3, 0xff, {19, 20, 21}, {19, 20, 21});
  }
  cpu_scan("equal target and later winner", 44, 3, 0x11, {19, 20, 21}, {20, 21});
  cpu_scan("nonce wraps through uint64 boundary", 44, 2, 0xff, {UINT64_MAX, 0}, {UINT64_MAX, 0});
  cpu_scan("count one test ignores target", 40, 2, 0, {19}, {19}, true);
  cpu_scan("count one production nohit leaves outputs unchanged", 44, 1, 0, {19}, {});
  for (bool cpu : {true, false}) {
    run_case(cpu ? "CPU staged test opt-in retains SYCL search" : "GPU test ignores CPU-only monolithic switch", [=] {
      scenario.cpu_device = cpu;
      if (cpu) scenario.env_flags["MOM_NEXAPOW_STAGED_TEST"] = true;
      else scenario.monolithic_test_enabled = true;
      const auto a = Attempt::run(Mode::test, 40);
      TEST_REQUIRE(!a.error && a.result == 1 && counts.setup == 1 && counts.searches == 1 && !counts.monolithic);
    });
  }
  for (bool portable : {false, true}) {
    run_case(portable ? "CPU monolithic test rejects a required staged route" : "CPU staged require fails closed", [=] {
      scenario.cpu_device = true;
      scenario.monolithic_test_enabled = portable;
      scenario.env_flags["MOM_NEXAPOW_STAGED_REQUIRE"] = true;
      if (!portable) model.memory = 4 * gib;
      const auto a = portable ? Attempt::run(Mode::test, 40) : Attempt::run();
      TEST_REQUIRE(a.error && !counts.monolithic && !counts.setup && !counts.submits && counts.scanned_nonces.empty());
      a.unchanged();
    });
  }
  run_case("CPU portable test executes one SYCL hash without staged setup", [] {
    scenario.cpu_device = scenario.monolithic_test_enabled = true;
    const auto a = Attempt::run(Mode::test, 48);
    require(!a.error && a.result == 1 && a.nonce[0] == kRecordedMinerNonce && counts.scanned_nonces.size() == 1,
            "portable CPU test bypassed the recorded-nonce SYCL hash");
    TEST_REQUIRE(counts.monolithic == 1 && counts.submits == 1 && !counts.query && !counts.setup && !counts.searches);
  });
  for (const bool benchmark : {false, true}) {
    run_case(std::string("CPU compact test switch does not change ") + (benchmark ? "benchmarking" : "mining"), [=] {
      scenario.cpu_device = scenario.monolithic_test_enabled = true;
      const auto a = Attempt::run(benchmark ? Mode::benchmark : Mode::mining);
      require(!a.error && a.result == 2 && counts.scanned_nonces.size() == a.intensity && !counts.monolithic &&
                  !counts.setup && !counts.submits,
              "test switch changed production CPU routing");
    });
  }
  // The staged route admits exactly the cards automatic admission offers NexaPoW: the 5 GiB class less
  // card_class_reserved (448 MiB). A card reporting 4.5625 to 4.75 GiB once fell to the monolithic fallback.
  const auto check_card = [](std::string name, Model card, std::string table, const char* flag = nullptr,
                             bool value = false) {
    if (flag) name += std::string(" ") + flag + (value ? "=1" : "=0");
    run_case(name, [&] {
      model = card;
      if (flag) scenario.env_flags[flag] = value;
      expect_route(table, !table.empty());
      if (card.memory < 10 * gib)
        require(counts.headroom == (table == "D" || table == "L"), "wrong table headroom probe");
      if (card.cuda && card.sm == 86 && card.memory >= 10 * gib)
        require(!state->portable.nonce_peel(), "wrong nonce peel for SM 8.6 glv gate");
      if (card.memory == 10 * gib && !flag && card.arch.empty())
        require(!counts.headroom, "unexpected headroom probe for the large table");
    });
  };
  check_card("threshold 4 GiB", {4 * gib}, "");
  check_card("threshold 5 GiB less 448 MiB and one byte", {5 * gib - 448 * mib - 1}, "");
  check_card("threshold 5 GiB less 448 MiB", {5 * gib - 448 * mib}, "D");
  check_card("threshold 5 GiB less 300 MiB", {5 * gib - 300 * mib}, "D");
  check_card("threshold 5 GiB", {5 * gib}, "D");
  check_card("threshold 10 GiB", {10 * gib}, "L");

  // Cases without a free-memory query preserve the capacity and Ada cache choices.
  // Real table sizes, 2^21 nonces, 937.25 MiB of headroom and eight mock seed banks.
  constexpr uint64_t reserve = 937 * mib + mib / 4 + 8 * sycl_pipeline::kCompactPoints * sizeof(Point);
  constexpr uint64_t hot_min = 5817 * mib + reserve, large_min = 7168 * mib - 11 * sizeof(Point) + reserve;
  struct CudaCase {
    int sm;
    unsigned gib, l2;
    std::optional<uint64_t> free;
    const char* table;
  };
  const CudaCase cuda_cards[] = {{120, 16, 32, {}, "L"},
                                 {89, 8, 32, {}, "M"},
                                 {89, 12, 36, {}, "M"},
                                 {89, 8, 24, {}, "D"},
                                 {86, 8, 4, {}, "D"},
                                 {86, 12, 32, {}, "L"},
                                 {86, 10, 32, {}, "L"},
                                 {0, 16, 64, {}, "L"},
                                 {120, 16, 32, 15000 * mib, "L"},
                                 {89, 12, 36, 11000 * mib, "M"},
                                 {86, 12, 3, 11000 * mib, "G"},
                                 {89, 8, 32, 7857 * mib, "H"},
                                 {120, 8, 32, 7857 * mib, "H"},
                                 {80, 8, 24, hot_min, "H"},
                                 {89, 8, 23, 7857 * mib, "D"},
                                 {86, 8, 4, 7857 * mib, "D"},
                                 {75, 8, 32, 7857 * mib, "D"},
                                 {120, 8, 32, hot_min - 1, "D"},
                                 {89, 8, 32, hot_min - 1, "M"},
                                 {120, 8, 32, large_min, "D"},
                                 {120, 8, 32, large_min - 1, "H"},
                                 {89, 8, 32, 0, "M"}};
  for (const CudaCase card : cuda_cards) {
    const auto name = "SM " + std::to_string(card.sm) + " " + std::to_string(card.gib) + " GiB, L2 MiB " +
                      std::to_string(card.l2) + (card.free ? " free " + std::to_string(*card.free) : " capacity");
    run_case(name, [=] {
      model = {card.gib * gib, card.sm, card.l2 * mib, card.free.value_or(0), card.free.has_value()};
      expect_route(card.table, true, card.free ? 1u << 21 : 2);
      if (!card.free) require(counts.cache_query == (card.sm == 89), "wrong L2 query gate");
      if (std::string(card.table) == "H")
        TEST_REQUIRE(counts.headroom == 1 && state->portable.defer_y() && state->portable.nonce_peel() &&
                     std::string(state->portable.table_name()) == "glv6-hot12");
    });
  }
  const auto hot12_card = [](int sm) { model = {8 * gib, sm, 32 * mib, 7200 * mib, true}; };
  run_case("glv6-hot12 requires a successful cache query", [=] {
    hot12_card(120);
    scenario.fault = "cache-query";
    expect_route("D");
  });
  const auto fail_first_table = [](const char* stage, const char* tables) {
    scenario.fault = stage;
    scenario.numerical_mismatch = scenario.fault == "mismatch";
    scenario.first_only = true;
    scenario.allocation_step = 3;
    scenario.error_kind = -1;
    expect_route(tables);
    require(!counts.free_before_drain && !counts.async_errors, "fallback retained pending work or errors");
  };
  for (int sm : {89, 120})
    for (const char* stage : {"allocation", "headroom", "mismatch"}) {
      run_case("glv6-hot12 SM " + std::to_string(sm) + " fallback on " + stage, [=] {
        hot12_card(sm);
        const bool mixed = sm == 89;
        fail_first_table(stage, mixed ? "HM" : "HS");
        TEST_REQUIRE(state->portable.defer_y() == mixed && state->portable.nonce_peel() == mixed);
      });
    }
  // Navi 33 and Navi 44 (32 MiB of Infinity Cache) take the cache table where 11 GiB allow it; larger caches take
  // the glv table there, and the large table below.
  const auto hip_card = [](const char* arch, unsigned memory) {
    Model card{memory * gib};
    card.arch = arch;
    return card;
  };
  const auto hip = [&](const char* arch, unsigned memory, const char* table) {
    check_card(std::string(arch) + " " + std::to_string(memory) + " GiB", hip_card(arch, memory), table);
  };
  for (auto arch : {"gfx1200", "gfx1102"}) hip(arch, 16, "C");
  for (auto arch : {"gfx1201", "gfx1103"}) hip(arch, 16, "L");
  hip("gfx1100:sramecc-", 20, "L");
  hip("gfx1101", 12, "G");
  hip("gfx1200", 10, "L");
  hip("gfx1200", 8, "D");
  hip("gfx1030", 32, "G");
  hip("gfx1102:xnack-", 12, "C");
  // The cache and small tables both have twelve rows: a failed cache table must still try the small one.
  for (const char* stage : {"allocation", "mismatch"}) {
    run_case(std::string("cache table on gfx1200 16 GiB falls back to small on ") + stage, [=] {
      model = hip_card("gfx1200", 16);
      fail_first_table(stage, "CS");
    });
  }
  const Model ada{10 * gib, 89};
  constexpr auto large = "MOM_NEXAPOW_LARGE_TABLE", mixed = "MOM_NEXAPOW_MIXED_TABLE", l2 = "MOM_NEXAPOW_L2_TABLE";
  check_card("SM 120", {}, "M", l2, true);
  check_card("SM 120", {}, "M", mixed, true);
  check_card("SM 89", ada, "2", mixed);
  check_card("SM 89", ada, "L", l2);
  check_card("SM 89", ada, "L", large, true);
  check_card("SM 89", ada, "S", large);
  check_card("SM 120", {16 * gib}, "C", "MOM_NEXAPOW_CACHE_TABLE", true);
  const Model tight{8 * gib, 75, 32 * mib, 0, true};
  for (int sm : {75, 86, 89})
    check_card("tight CUDA SM " + std::to_string(sm), {8 * gib, sm, 32 * mib, 0, true}, sm == 89 ? "M" : "D");
  check_card("tight CUDA SM 75", tight, "S", large);
  check_card("tight non-CUDA", {8 * gib, 75}, "D");
  check_card("tight non-CUDA", {8 * gib, 75}, "L", large, true);
  for (int kind : {-1, 0, 1}) {
    run_case("failed headroom probe (" + std::to_string(kind) + ") falls back to the small table", [=] {
      model = tight;
      scenario.fault = "headroom";
      scenario.error_kind = kind;
      expect_route("DS");
      require(counts.headroom == 1, "headroom failure did not fall back to the small table");
      // A null probe left its recorded error for the small table's first wait (RTX 2060 SUPER 8 GB, Linux).
      require(counts.async_drains == (kind == -1), "the failed probe's recorded allocation error was not drained");
    });
  }
  // An explicit request on the cache table's class: off, or a large or small table, keeps the capacity choice.
  const auto navi = hip_card("gfx1200", 10);
  check_card("gfx1200", navi, "L", "MOM_NEXAPOW_CACHE_TABLE");
  check_card("gfx1200", navi, "L", large, true);
  check_card("gfx1200", navi, "S", large);
  // GLV defaults and overrides on both sides of the 11 GiB boundary.
  constexpr auto glv = "MOM_NEXAPOW_GLV";
  check_card("default 11 GiB", {11 * gib}, "L");
  check_card("default 16 GiB", {16 * gib}, "L", glv);
  check_card("default 16 GiB", {16 * gib}, "L", large, true);
  check_card("default 16 GiB", {16 * gib}, "S", large);
  check_card("default 10 GiB", {10 * gib}, "G", glv, true);
  for (bool cuda : {false, true}) {
    const std::string name = cuda ? "SM 8.6" : "Battlemage";
    Model card{12 * gib, cuda ? 86 : 120, 32 * mib, 0, cuda, !cuda};
    check_card(name + " 12 GiB", card, "G");
    check_card(name + " 12 GiB", card, "L", glv);
    if (cuda) check_card(name + " 12 GiB", card, "L", large, true);
    card.memory = 10 * gib;
    check_card(name + " 10 GiB", card, "L");
  }
  for (bool peel : {true, false}) {
    run_case(peel ? "SM 8.9 honors an explicit mixed table over glv6-hot12" : "SM 8.9 honors MOM_NEXAPOW_NONCE_PEEL=0",
             [=] {
      hot12_card(89);
      scenario.env_flags[peel ? mixed : "MOM_NEXAPOW_NONCE_PEEL"] = peel;
      expect_route("M");
      require(state->portable.nonce_peel() == peel, "wrong SM 8.9 peeled nonce selection");
    });
  }
  run_case("GLV excludes the peeled nonce", [=] {
    model = {12 * gib, 89, 32 * mib, 0, true};
    scenario.env_flags["MOM_NEXAPOW_GLV"] = scenario.env_flags["MOM_NEXAPOW_NONCE_PEEL"] = true;
    expect_route("G");
    require(!state->portable.nonce_peel(), "peeled nonce stayed active with a GLV layout");
  });
  run_case("completed glv numeric mismatch selects the capacity table", [=] {
    model = hip_card("gfx1030", 16);
    scenario.numerical_mismatch = scenario.first_only = true;
    expect_route("GL");
  });
  // The mixed table falls back to the L2 table, and the L2 table (mixed switched off) to the small one.
  for (bool mixed : {true, false})
    for (bool only : {true, false}) {
      run_case(std::string("completed ") + (mixed ? "mixed" : "L2") + " numeric mismatch selects " +
                   (!only   ? "monolithic"
                    : mixed ? "L2"
                            : "small"),
               [=] {
        model.sm = 89;
        if (!mixed) scenario.env_flags["MOM_NEXAPOW_MIXED_TABLE"] = false;
        scenario.numerical_mismatch = true;
        scenario.first_only = only;
        expect_route(mixed ? "M2" : "2S", only);
      });
    }
  run_case("L2 size query fault keeps the capacity table", [=] {
    model.sm = 89;
    scenario.fault = "cache-query";
    expect_route("L");
    require(counts.cache_query == 1, "failed L2 size query did not keep the capacity table");
  });
  for (int step : {1, 2, 3}) {
    for (int kind : {-1, 0, 1, 2, 3})
      for (bool only : {true, false}) {
        run_case("allocation step=" + std::to_string(step) + " kind=" + std::to_string(kind) +
                     (only ? " first-only" : " both-layouts"),
                 [=] {
          scenario.fault = "allocation";
          scenario.allocation_step = step;
          scenario.error_kind = kind;
          scenario.first_only = only;
          // A failed seed bank can prevent the corresponding table allocation.
          const auto a = Attempt::run();
          require(!a.error && a.result == 1 && counts.setup == 2, "allocation absence skipped fallback");
          require(counts.monolithic == !only && counts.searches == only, "wrong staged allocation decision");
        });
      }
  }
  for (bool only : {true, false}) {
    run_case(only ? "completed numeric mismatch selects small" : "completed numeric mismatch selects monolithic", [=] {
      scenario.numerical_mismatch = true;
      scenario.first_only = only;
      expect_route("LS", only);
      // Two waits per setup's self-check, and two for the multiplication check of the table that was kept.
      require(counts.readbacks == 2 && counts.waits == (only ? 6 : 4),
              "numeric fallback occurred before completed self-check");
    });
  }
  const auto setup_fault = [](const char* stage, int kind, bool cleanup_error) {
    scenario.cleanup_wait_error = cleanup_error;
    Attempt::expect_fault(stage, kind, "setup exception was swallowed/replaced");
    TEST_REQUIRE(counts.setup == 1 && counts.tables == "L" && !counts.searches && !counts.monolithic);
    require(allocations.empty(), "setup fault retained table allocations");
    // Check allocation fails before submission, so only submitted stages need a best-effort drain.
    if (scenario.fault != "check-allocation")
      require(counts.cleanup_waits == 1 && !counts.free_before_drain, "submitted catch freed before draining");
    require(!readback_destination, "setup fault left its host readback pending");
    scenario.fault.clear();
    expect_route("LL");
  };
  for (const char* stage :
       {"copy", "dispatch", "table-row-dispatch", "selfcheck-dispatch", "kernel-wait", "readback", "readback-wait"}) {
    for (int kind : {0, 1, 2, 3})
      for (bool cleanup_error : {false, true}) {
        run_case(std::string(stage) + " error=" + std::to_string(kind) +
                     (cleanup_error ? " cleanup-wait-error abort/retry" : " drain/abort/retry"),
                 [=] { setup_fault(stage, kind, cleanup_error); });
      }
  }
  // A multiplication check that throws after a completed table build must not keep the table: the retry's setup
  // would overwrite the pointer and lose up to 8.28 GiB.
  for (int kind : {-1, 0, 1, 2, 3}) {
    run_case("multiplication check error=" + std::to_string(kind) + " releases the table and retries",
             [=] { setup_fault("check-allocation", kind, false); });
  }
  for (const char* stage : {"free-compact", "free-shifted", "free-table"}) {
    for (int kind : {0, 1, 2, 3})
      for (bool retired : {false, true}) {
        run_case(std::string(stage) + " completed-cleanup error=" + std::to_string(kind) +
                     (retired ? " retired-then-threw" : " threw-before-retirement"),
                 [=] {
          scenario.retire_then_throw = retired;
          scenario.expected_uncertain_allocations = retired ? 0 : 1;
          scenario.numerical_mismatch = std::strcmp(stage, "free-table") == 0;
          Attempt::expect_fault(stage, kind, "completed cleanup error was hidden/replaced");
          require(counts.setup == 1 && counts.tables.find('S') == std::string::npos && counts.monolithic == 0 &&
                      counts.searches == 0,
                  "cleanup failure enabled smaller/monolithic/search fallback");
          require(counts.failed_retirement && counts.release_attempts.at(counts.failed_retirement) == 1,
                  "uncertain or retired allocation was released more than once");
          require(allocations.size() == scenario.expected_uncertain_allocations && counts.cleanup_waits == 1 &&
                      counts.free_before_drain == 0,
                  "cleanup failure did not drain/reclaim safely");
        });
      }
  }
  for (int kind : {0, 1, 2, 3}) {
    run_case("search error=" + std::to_string(kind) + " propagates without commit", [=] {
      Attempt::expect_fault("search", kind, "search exception was swallowed/replaced");
      TEST_REQUIRE(counts.setup == 1 && counts.searches == 1 && counts.monolithic == 0);
    });
    run_case("memory query error=" + std::to_string(kind) + " does not latch", [=] {
      Attempt::expect_fault("memory-query", kind, "memory-query fault changed");
      require(counts.setup == 0, "memory-query fault reached setup");
      scenario.fault.clear();
      expect_route("L");
      require(counts.query == 2, "failed memory query latched unavailable");
    });
  }
  // A bad device candidate must not stop the job. Neither case may change nonce or output.
  for (bool invalid : {false, true}) {
    run_case(invalid ? "invalid candidate is dropped without commit or fallback"
                     : "completed search with no candidate is not fallback",
             [=] {
      scenario.found_candidate = invalid;
      scenario.invalid_candidate = invalid;
      const auto a = Attempt::run();
      require(!a.error && a.result == 0 && !counts.monolithic, "empty or invalid result committed, threw or retried");
      a.unchanged();
    });
  }
  state.reset();
}

int main(int argc, char** argv) {
  std::puts("TAP version 13");
  if (argc < 2 || std::string(argv[1]) != "probe") search_tests();
  probe_tests();
  std::printf("1..%d\n# tests %d\n# pass %d\n# fail %d\n# skipped 0\n", passed + failed, passed + failed, passed,
              failed);
  return failed ? 1 : 0;
}
