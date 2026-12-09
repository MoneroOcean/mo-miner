#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../native/job-boundary.h"

#define MOM_SYCL_KERNEL_ARGS_RESTRICT
struct Trace {
  int setup = 0, large = 0, small = 0, submits = 0, copies = 0, waits = 0;
  int searches = 0, monolithic = 0, query = 0, readbacks = 0;
  int pending = 0, cleanup_waits = 0, free_before_drain = 0, free_faults = 0;
} counts;
static std::string fault;
static int error_kind = 0, allocation_step = 0;
static bool first_only = false, numerical_mismatch = false;
static bool found_candidate = true, invalid_candidate = false;
static bool cleanup_wait_error = false;
static bool retire_then_throw = false;
static bool probe_mode = false, cpu_device = false;
static bool staged_test_enabled = false, staged_require_enabled = false;
static bool monolithic_test_enabled = false;
static unsigned hash_calls = 0;
static bool later_winner = false;
static std::vector<uint64_t> scanned_nonces;
static unsigned probe_allocation_attempts = 0, probe_free_fault_mask = 0;
static std::exception_ptr probe_primary;
static void* failed_retirement = nullptr;
static size_t expected_uncertain_allocations = 0;
static std::exception_ptr injected;
static std::unordered_set<void*> allocations;
static std::unordered_map<void*, std::function<void()>> mock_owners;
static std::unordered_map<void*, size_t> mock_sizes;
static std::unordered_map<void*, unsigned> release_attempts;
static uint64_t device_memory = uint64_t{16} << 30;
static void* readback_destination = nullptr;

static void require(bool value, const char* reason) {
  if (!value) throw std::logic_error(reason);
}
namespace sycl {
struct exception : std::runtime_error {
  using std::runtime_error::runtime_error;
};
}
static void inject(const char* stage, bool forced = false) {
  if (!forced && fault != stage) return;
  try {
    if (error_kind == 0) throw sycl::exception("submitted fixture fault");
    if (error_kind == 1) throw std::string("submitted fixture fault");
    if (error_kind == 2) throw std::runtime_error("submitted fixture fault");
    throw 37;
  } catch (...) {
    injected = std::current_exception();
    if (probe_mode && !probe_primary) probe_primary = injected;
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
  if (numerical_mismatch && (!first_only || counts.setup == 1)) static_cast<Point*>(readback_destination)->x.w[0] = 1;
  readback_destination = nullptr;
}
namespace sycl_pipeline {
constexpr uint32_t kWorkGroup = 128, kCompactPoints = 4;
struct TableLayout {
  uint32_t wide_bits, wide_rows, narrow_bits, total_rows;
};
constexpr TableLayout kSmallTable{22, 4, 21, 12}, kLargeTable{24, 3, 23, 11};
// Only geometry/math is mocked. No virtual GiB allocation or device operation occurs.
constexpr uint32_t table_points(TableLayout v) { return v.wide_bits == 24 ? 3 : 2; }
constexpr uint32_t table_entries(uint32_t) { return 1; }
constexpr uint32_t table_bits(TableLayout, uint32_t) { return 1; }
constexpr uint32_t table_start(TableLayout, uint32_t) { return 0; }
constexpr uint32_t table_offset(TableLayout, uint32_t) { return 0; }
using Field = U256;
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
inline Point multiply(U256, const Point*, TableLayout) { return {}; }
class ShiftedTableKernel;
class LargeTableKernel;
class TableCheckKernel;
}
static Point kGeneratorWindow8[sycl_pipeline::kCompactPoints]{};
inline Point np_affine(Point p) { return p; }
inline Point np_scalar_mul(U256) { return {}; }
inline int np_cmp(U256 a, U256 b) { return std::memcmp(&a, &b, sizeof(a)); }
class SearchKernel;
namespace sycl {
namespace info {
namespace device {
struct global_mem_size {};
}
}
struct device {
  bool is_cpu() const { return cpu_device; }
  template <typename T> uint64_t get_info() const {
    ++counts.query;
    inject("memory-query");
    return device_memory;
  }
};
template <int N> struct range {
  size_t size;
  range(size_t n) : size(n) {}
};
template <int N> struct id {
  size_t value;
  size_t operator[](int) const { return value; }
};
struct handler {
  template <typename K, typename F> void parallel_for(range<1>, F f) {
    if constexpr (std::is_same_v<K, SearchKernel>) f(id<1>{0});
  }
  template <typename K, typename F> void single_task(F f) {
    if (probe_mode) f();
  }
};
struct event {
  bool copy;
};
struct queue {
  device get_device() const { return {}; }
  event memcpy(void* dest, const void* source, size_t bytes) {
    ++counts.copies;
    if (probe_mode && counts.copies == 2) inject("probe-copy");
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
    if (probe_mode) inject("probe-dispatch");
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
    if (cleanup_wait_error) throw std::runtime_error("cleanup wait fixture error");
  }
};
template <typename T> T* malloc_device(size_t count, queue&) {
  if (probe_mode) {
    ++probe_allocation_attempts;
    if (fault == "probe-allocation" && probe_allocation_attempts == unsigned(allocation_step)) {
      if (error_kind == -1) return nullptr;
      inject("probe-allocation");
    }
    auto* result = new T[count]{};
    allocations.insert(result);
    mock_owners[result] = [=] { delete[] result; };
    mock_sizes[result] = count;
    return result;
  }
  int step = count == sycl_pipeline::kCompactPoints ? 1 : count == 7 * sycl_pipeline::kCompactPoints ? 2 : 3;
  if (step == 1) ++counts.setup;
  if (step == 3) count == 3 ? ++counts.large : ++counts.small;
  if (fault == "allocation" && step == allocation_step && (!first_only || counts.setup == 1)) {
    if (error_kind == -1) return nullptr;
    inject("allocation");
  }
  auto* result = new T[count]{};
  allocations.insert(result);
  mock_owners[result] = [=] { delete[] result; };
  mock_sizes[result] = count;
  return result;
}
template <typename T> void free(T* value, queue&) {
  ++release_attempts[value];
  if (counts.pending) ++counts.free_before_drain;
  const size_t size = mock_sizes.at(value);
  if (probe_mode && (probe_free_fault_mask & (size == 49 ? 1u : 2u))) {
    ++counts.free_faults;
    if (retire_then_throw) {
      require(allocations.erase(value) == 1, "probe free retired a foreign pointer");
      mock_owners.erase(value);
      mock_sizes.erase(value);
      delete[] value;
    }
    inject(size == 49 ? "probe-free-input" : "probe-free-output", true);
  }
  const char* cleanup_stage = size == sycl_pipeline::kCompactPoints       ? "free-compact"
                              : size == 7 * sycl_pipeline::kCompactPoints ? "free-shifted"
                                                                          : "free-table";
  if (!counts.free_faults && fault == cleanup_stage) {
    ++counts.free_faults;
    failed_retirement = value;
    if (retire_then_throw) {
      require(allocations.erase(value) == 1, "retirement error released a foreign pointer");
      mock_owners.erase(value);
      mock_sizes.erase(value);
      delete[] value;
    }
    inject(cleanup_stage);
  }
  require(allocations.erase(value) == 1, "allocation released twice or foreign allocation");
  mock_owners.erase(value);
  mock_sizes.erase(value);
  delete[] value;
}
enum class memory_order { relaxed };
enum class memory_scope { device };
namespace access { enum class address_space { global_space }; }
template <typename T, memory_order, memory_scope, access::address_space> struct atomic_ref {
  T& value;
  explicit atomic_ref(T& v) : value(v) {}
  T fetch_add(T n) {
    const T old = value;
    value += n;
    return old;
  }
};
}
static void sycl_wait_and_throw(sycl::event event, const sycl::device&) {
  if (!counts.monolithic) ++counts.waits;
  inject(event.copy ? "readback-wait" : "kernel-wait");
  if (probe_mode) inject("probe-wait");
  complete_readback();
  counts.pending = 0;
}
// Declared before cleanup.inc, whose MOM_SYCL_CLEANUP_DEBUG check reads it.
static std::optional<bool> mom_env_flag(const char* name) {
  if ((std::strcmp(name, "MOM_NEXAPOW_STAGED_TEST") == 0 && staged_test_enabled) ||
      (std::strcmp(name, "MOM_NEXAPOW_STAGED_REQUIRE") == 0 && staged_require_enabled))
    return true;
  return std::nullopt;
}
#include "cleanup.inc"
// The table choice reads the device family; this fixture models a device that prefers the large table.
static bool mom_is_linux_alchemist(const sycl::device&) { return false; }

class TestShaKernel;
namespace mom_sha256 {
template <unsigned Length> static void hashDoubleFixed(const uint8_t input[Length], uint8_t output[32]) {
  static_assert(Length == 49);
  // Probe lifecycle tests isolate allocation/retirement, not SHA numerical qualification.
  for (unsigned i = 0; i < 32; ++i) output[i] = input[i] ^ input[48] ^ uint8_t(i);
}
} // namespace mom_sha256
#include "probe.inc"

// The fixtures never request uncompressed Intel allocations (sycl/intel-uncompressed.inc).
inline void* mom_intel_alloc_uncompressed(sycl::queue&, std::size_t) { return nullptr; }
inline bool mom_intel_free_uncompressed(void*) noexcept { return false; }
#include "search-prefix.inc"
uint32_t search(sycl::queue&, const uint8_t[32], const uint8_t[8], uint64_t first, const uint8_t[32], uint32_t count,
                unsigned, uint64_t found[]) {
  ++counts.searches;
  inject("search");
  found[0] = first + (invalid_candidate ? count : count == 1 ? 0 : 1);
  return found_candidate ? 1 : 0;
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
  bool staged_logged = false, staged_failure_logged = false;
  std::mutex mutex;
  uint8_t header_storage[32]{}, extra_storage[8]{}, target_storage[32]{};
  Result result_storage{};
  uint8_t *header = header_storage, *extranonce = extra_storage, *target = target_storage;
  Result* result = &result_storage;
  struct {
    const void* get() const { return nullptr; }
  } generator;
  void init_portable() { ++counts.monolithic; }
  ~State() { portable.release(queue); }
};
static std::unique_ptr<State> state;
template <typename StateType> static StateType& persistentDeviceState(const std::string&) { return *state; }
static bool mom_portable_test_requested() { return monolithic_test_enabled; }
static const char* staged_field_name(const sycl::device&) { return "host-fixture"; }
static void test_recorded_vector(State&, const uint8_t*, uint8_t*, uint64_t*) {
  throw std::logic_error("unexpected recorded-vector path");
}
static constexpr uint8_t kRecordedHeader[32]{}, kRecordedExtranonce[8]{};
static constexpr uint8_t kRecordedMinerNonceBytes[8]{}, kRecordedHash[32]{};
static constexpr uint64_t kRecordedMinerNonce = 0;
static bool np_hash_one(const uint8_t*, const uint8_t*, uint64_t nonce, uint8_t* output, unsigned, const void*) {
  scanned_nonces.push_back(nonce);
  std::memset(output, later_winner && !hash_calls ? 0x22 : 0x11, 32);
  ++hash_calls;
  return true;
}
#include "caller.inc"

static void reset() {
  state.reset();
  require(allocations.empty(), "previous case leaked allocations");
  require(!readback_destination, "previous case left a host readback pending");
  counts = {};
  fault.clear();
  injected = {};
  error_kind = allocation_step = 0;
  first_only = numerical_mismatch = invalid_candidate = false;
  cleanup_wait_error = false;
  retire_then_throw = false;
  probe_mode = false;
  cpu_device = staged_test_enabled = staged_require_enabled = later_winner = false;
  monolithic_test_enabled = false;
  hash_calls = 0;
  scanned_nonces.clear();
  probe_allocation_attempts = probe_free_fault_mask = 0;
  probe_primary = {};
  failed_retirement = nullptr;
  expected_uncertain_allocations = 0;
  release_attempts.clear();
  found_candidate = true;
  device_memory = uint64_t{16} << 30;
  state = std::make_unique<State>();
}
struct Attempt {
  uint8_t input[48]{}, output[Result::kCapacity * 32], target[32];
  uint64_t nonce[Result::kCapacity] = {19};
  unsigned input_size = 44, intensity = 2;
  bool is_test = false, is_benchmark = false;
  int result = -1;
  std::exception_ptr error;
  Attempt() {
    std::memset(output, 0xcc, sizeof(output));
    std::memset(target, 0xff, sizeof(target));
  }
  void run() {
    try {
      result = nexapow(0, 0, input, input_size, output, nullptr, nonce, target, nullptr, intensity, is_test,
                       is_benchmark, "same-device-epoch");
    } catch (...) { error = std::current_exception(); }
  }

  void unchanged() const {
    require(nonce[0] == 19, "failed attempt committed nonce");
    for (uint8_t v : output) require(v == 0xcc, "failed attempt committed output");
  }
};
static int passed = 0, failed = 0;
static void test(const std::string& name, const std::function<void()>& body) {
  reset();
  try {
    body();
    state.reset();
    require(allocations.size() == expected_uncertain_allocations,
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
  for (const auto& owner : mock_owners) owner.second();
  mock_owners.clear();
  mock_sizes.clear();
  allocations.clear();
}

static void probe_tests() {
  const auto probe_test = [](const std::string& name, const std::function<void()>& body) {
    test("probe " + name, [&] {
      state.reset();
      probe_mode = true;
      body();
      require(counts.free_before_drain == 0, "probe freed pending device memory");
      for (const auto& attempt : release_attempts)
        require(attempt.second == 1, "probe retried an uncertain or retired pointer");
    });
  };
  const auto run = [] {
    uint8_t input[49], output[32]{};
    for (unsigned i = 0; i < 49; ++i) input[i] = uint8_t(i + 17);
    sycl::queue queue;
    try {
      nexapow_test_sha256d_49(queue, input, output);
    } catch (...) { return std::current_exception(); }
    for (unsigned i = 0; i < 32; ++i)
      require(output[i] == uint8_t(input[i] ^ input[48] ^ uint8_t(i)),
              "probe cleanup changed successful mock digest bytes");
    return std::exception_ptr{};
  };
  probe_test("success completes copies then frees once", [&] {
    require(!run(), "healthy probe failed");
    require(counts.copies == 2 && counts.submits == 1 && counts.waits == 1 && counts.cleanup_waits == 0 &&
                release_attempts.size() == 2,
            "healthy probe changed completion/free trace");
  });
  for (int step : {1, 2}) {
    for (int kind : {-1, 0, 1, 2, 3}) {
      probe_test("allocation step=" + std::to_string(step) + " kind=" + std::to_string(kind), [=] {
        fault = "probe-allocation";
        allocation_step = step;
        error_kind = kind;
        const auto error = run();
        require(bool(error), "probe allocation failure was hidden");
        if (kind >= 0) require(error == probe_primary, "probe allocation exception was replaced");
        require(allocations.empty() && counts.copies == 0 && counts.submits == 0 && counts.cleanup_waits == 0,
                "probe partial allocation leaked or queued work");
      });
    }
  }
  for (int kind : {-1, 0, 1, 2, 3}) {
    for (bool retired : {false, true}) {
      probe_test("second allocation with free fault kind=" + std::to_string(kind) +
                     (retired ? " retired" : " uncertain"),
                 [=] {
        fault = "probe-allocation";
        allocation_step = 2;
        error_kind = kind;
        probe_free_fault_mask = 1;
        retire_then_throw = retired;
        expected_uncertain_allocations = retired ? 0 : 1;
        const auto error = run();
        require(bool(error), "probe second allocation failure hidden");
        if (kind >= 0) require(error == probe_primary, "probe free replaced the allocation exception");
        else {
          try {
            std::rethrow_exception(error);
          } catch (const std::runtime_error& value) {
            require(std::string(value.what()) == "NexaPoW test probe allocation failed",
                    "probe free replaced null-allocation failure");
          }
        }
        require(release_attempts.size() == 1 && counts.cleanup_waits == 0,
                "probe allocation cleanup attempted an absent pointer or queue work");
      });
    }
  }
  for (const char* stage : {"probe-copy", "probe-dispatch", "probe-wait"}) {
    for (int kind : {0, 1, 2, 3}) {
      for (bool retired : {false, true}) {
        probe_test(std::string(stage) + " dual cleanup fault kind=" + std::to_string(kind) +
                       (retired ? " retired" : " uncertain"),
                   [=] {
          fault = stage;
          error_kind = kind;
          probe_free_fault_mask = 3;
          retire_then_throw = retired;
          expected_uncertain_allocations = retired ? 0 : 2;
          const auto error = run();
          require(error && error == probe_primary, "probe cleanup replaced submitted failure");
          require(release_attempts.size() == 2 && counts.free_faults == 2 && counts.cleanup_waits == 1 &&
                      counts.pending == 0,
                  "probe primary cleanup skipped a pointer or drain");
        });
      }
    }
  }
  for (unsigned mask : {1u, 2u, 3u}) {
    for (int kind : {0, 1, 2, 3}) {
      for (bool retired : {false, true}) {
        probe_test("completed free mask=" + std::to_string(mask) + " kind=" + std::to_string(kind) +
                       (retired ? " retired" : " uncertain"),
                   [=] {
          error_kind = kind;
          probe_free_fault_mask = mask;
          retire_then_throw = retired;
          expected_uncertain_allocations = retired ? 0 : unsigned(bool(mask & 1)) + unsigned(bool(mask & 2));
          const auto error = run();
          require(error && error == probe_primary, "probe success free failure was hidden/replaced");
          require(release_attempts.size() == 2 && counts.cleanup_waits <= 1 && counts.pending == 0,
                  "probe success free failure skipped peer cleanup or retried retirement");
        });
      }
    }
  }
}

int main(int argc, char** argv) {
  std::puts("TAP version 13");
  if (argc > 1 && std::string(argv[1]) == "probe") {
    probe_tests();
    std::printf("1..%d\n# tests %d\n# pass %d\n# fail %d\n# skipped 0\n", passed + failed, passed + failed, passed,
                failed);
    return failed ? 1 : 0;
  }
  for (unsigned width : {40u, 44u, 48u}) {
    for (bool hit : {false, true}) {
      test("CPU complete scan width=" + std::to_string(width) + (hit ? " hit" : " nohit"), [=] {
        cpu_device = true;
        Attempt a;
        a.input_size = width;
        a.intensity = 3;
        if (!hit) std::memset(a.target, 0, 32);
        a.run();
        require(!a.error && a.result == (hit ? 3 : 0), "CPU search result mismatch");
        require(hash_calls == 3 && scanned_nonces == std::vector<uint64_t>{19, 20, 21},
                "CPU did not scan entire accounted batch");
        require(!counts.query && !counts.setup && !counts.submits && !counts.monolithic && !counts.searches &&
                    !counts.copies,
                "CPU entered a SYCL search path");
        if (hit)
          require(a.nonce[0] == 19 && a.nonce[1] == 20 && a.nonce[2] == 21 && a.output[0] == 0x11 &&
                      a.output[64] == 0x11,
                  "CPU did not report every winner in batch order");
        else a.unchanged();
      });
    }
  }
  test("CPU equal target and later winner", [] {
    cpu_device = later_winner = true;
    Attempt a;
    std::memset(a.target, 0x11, 32);
    a.intensity = 3;
    a.run();
    require(!a.error && a.result == 2 && a.nonce[0] == 20 && a.nonce[1] == 21 && hash_calls == 3,
            "CPU equal target or later winner mismatch");
  });
  test("CPU nonce wraps through uint64 boundary", [] {
    cpu_device = true;
    Attempt a;
    a.nonce[0] = UINT64_MAX;
    a.run();
    require(!a.error && a.result == 2 && a.nonce[0] == UINT64_MAX && a.nonce[1] == 0 &&
                scanned_nonces == std::vector<uint64_t>{UINT64_MAX, 0},
            "CPU unsigned nonce progression changed");
  });
  test("CPU count one test ignores target", [] {
    cpu_device = true;
    Attempt a;
    a.input_size = 40;
    a.is_test = true;
    std::memset(a.target, 0, 32);
    a.run();
    require(!a.error && a.result == 1 && a.nonce[0] == 19 && hash_calls == 1 && !counts.setup,
            "CPU count-one test semantics changed");
  });
  test("CPU count one production nohit leaves outputs unchanged", [] {
    cpu_device = true;
    Attempt a;
    a.intensity = 1;
    std::memset(a.target, 0, 32);
    a.run();
    require(!a.error && a.result == 0 && hash_calls == 1 && !counts.setup, "CPU count-one nohit mismatch");
    a.unchanged();
  });
  test("CPU staged test opt-in retains SYCL search", [] {
    cpu_device = staged_test_enabled = true;
    Attempt a;
    a.input_size = 40;
    a.is_test = true;
    a.run();
    require(!a.error && a.result == 1 && counts.setup == 1 && counts.searches == 1,
            "CPU staged-test opt-in bypassed staged search");
  });
  test("CPU staged require retains fail-closed contract", [] {
    cpu_device = staged_require_enabled = true;
    device_memory = uint64_t{4} << 30;
    Attempt a;
    a.run();
    require(a.error && !counts.monolithic && !hash_calls, "CPU staged requirement did not fail closed");
    a.unchanged();
  });
  test("CPU portable test executes one SYCL hash without staged setup", [] {
    cpu_device = monolithic_test_enabled = true;
    Attempt a;
    a.input_size = 48;
    a.is_test = true;
    a.run();
    require(!a.error && a.result == 1 && a.nonce[0] == kRecordedMinerNonce && hash_calls == 1,
            "portable CPU test bypassed the recorded-nonce SYCL hash");
    require(counts.monolithic == 1 && counts.submits == 1 && !counts.query && !counts.setup && !counts.searches,
            "portable CPU test built the staged table or skipped SYCL");
  });
  for (const bool benchmark : {false, true}) {
    test(std::string("CPU compact test switch does not change ") + (benchmark ? "benchmarking" : "mining"), [=] {
      cpu_device = monolithic_test_enabled = true;
      Attempt a;
      a.is_benchmark = benchmark;
      a.run();
      require(!a.error && a.result == 2 && hash_calls == a.intensity && !counts.monolithic && !counts.setup &&
                  !counts.submits,
              "test switch changed production CPU routing");
    });
  }
  test("GPU test ignores CPU-only monolithic switch", [] {
    monolithic_test_enabled = true;
    Attempt a;
    a.is_test = true;
    a.input_size = 40;
    a.run();
    require(!a.error && a.result == 1 && counts.setup == 1 && counts.searches == 1 && !counts.monolithic,
            "CPU test switch changed GPU routing");
  });
  test("CPU monolithic test rejects a required staged route", [] {
    cpu_device = monolithic_test_enabled = staged_require_enabled = true;
    Attempt a;
    a.is_test = true;
    a.input_size = 40;
    a.run();
    require(a.error && !counts.monolithic && !counts.setup && !counts.submits && !hash_calls,
            "conflicting test routes were not rejected before work");
    a.unchanged();
  });
  for (unsigned gib : {4u, 5u, 10u}) {
    test("memory threshold " + std::to_string(gib) + " GiB", [=] {
      device_memory = uint64_t{gib} << 30;
      Attempt a;
      a.run();
      require(!a.error && a.result == 1, "completed availability path failed");
      require(counts.setup == (gib < 5 ? 0 : 1), "wrong setup admission threshold");
      require(counts.monolithic == (gib < 5 ? 1 : 0), "wrong availability fallback");
      require(counts.large == (gib >= 10 ? 1 : 0), "wrong layout admission");
      require(counts.small == (gib == 5 ? 1 : 0), "wrong small layout admission");
    });
  }
  for (int step : {1, 2, 3}) {
    for (int kind : {-1, 0, 1, 2, 3}) {
      for (bool only : {true, false}) {
        test("allocation step=" + std::to_string(step) + " kind=" + std::to_string(kind) +
                 (only ? " first-only" : " both-layouts"),
             [=] {
          fault = "allocation";
          allocation_step = step;
          error_kind = kind;
          first_only = only;
          Attempt a;
          a.run();
          require(!a.error && a.result == 1, "allocation absence did not retain fallback");
          require(counts.setup == 2, "allocation absence did not try smaller layout");
          require(counts.monolithic == (only ? 0 : 1), "wrong allocation fallback route");
          require(counts.searches == (only ? 1 : 0), "wrong staged allocation decision");
        });
      }
    }
  }
  for (bool only : {true, false}) {
    test(only ? "completed numeric mismatch selects small" : "completed numeric mismatch selects monolithic", [=] {
      numerical_mismatch = true;
      first_only = only;
      Attempt a;
      a.run();
      require(!a.error && a.result == 1, "completed numerical mismatch was fatal");
      require(counts.setup == 2 && counts.readbacks == 2 && counts.waits == 4,
              "numeric fallback occurred before completed self-check");
      require(counts.monolithic == (only ? 0 : 1), "wrong completed numeric fallback");
    });
  }
  for (const char* stage :
       {"copy", "dispatch", "table-row-dispatch", "selfcheck-dispatch", "kernel-wait", "readback", "readback-wait"}) {
    for (int kind : {0, 1, 2, 3}) {
      for (bool cleanup_error : {false, true}) {
        test(std::string(stage) + " error=" + std::to_string(kind) +
                 (cleanup_error ? " cleanup-wait-error abort/retry" : " drain/abort/retry"),
             [=] {
          fault = stage;
          error_kind = kind;
          cleanup_wait_error = cleanup_error;
          Attempt a;
          a.run();
          require(a.error && a.error == injected, "submitted exception was swallowed/replaced");
          a.unchanged();
          require(counts.setup == 1 && counts.small == 0, "submitted fault tried smaller table");
          require(counts.searches == 0 && counts.monolithic == 0, "submitted fault searched/fell back");
          require(allocations.empty(), "submitted fault retained table allocations");
          require(counts.cleanup_waits == 1 && counts.free_before_drain == 0,
                  "submitted catch freed pointers before its best-effort drain");
          require(!readback_destination, "submitted catch left its host readback pending");
          fault.clear();
          Attempt retry;
          retry.run();
          require(!retry.error && retry.result == 1, "explicit same-epoch retry failed");
          require(counts.setup == 2 && counts.large == 2 && counts.small == 0,
                  "checked latch skipped setup after incomplete decision");
          require(counts.monolithic == 0 && counts.searches == 1, "retry silently fell back");
        });
      }
    }
  }
  for (const char* stage : {"free-compact", "free-shifted", "free-table"}) {
    for (int kind : {0, 1, 2, 3}) {
      for (bool retired : {false, true}) {
        test(std::string(stage) + " completed-cleanup error=" + std::to_string(kind) +
                 (retired ? " retired-then-threw" : " threw-before-retirement"),
             [=] {
          fault = stage;
          error_kind = kind;
          retire_then_throw = retired;
          expected_uncertain_allocations = retired ? 0 : 1;
          numerical_mismatch = fault == "free-table";
          Attempt a;
          a.run();
          require(a.error && a.error == injected, "completed cleanup error was hidden/replaced");
          a.unchanged();
          require(counts.setup == 1 && counts.small == 0 && counts.monolithic == 0 && counts.searches == 0,
                  "cleanup failure enabled smaller/monolithic/search fallback");
          require(failed_retirement && release_attempts.at(failed_retirement) == 1,
                  "uncertain or retired allocation was released more than once");
          require(allocations.size() == expected_uncertain_allocations && counts.cleanup_waits == 1 &&
                      counts.free_before_drain == 0,
                  "cleanup failure did not drain/reclaim safely");
        });
      }
    }
  }
  for (int kind : {0, 1, 2, 3}) {
    test("search error=" + std::to_string(kind) + " propagates without commit", [=] {
      fault = "search";
      error_kind = kind;
      Attempt a;
      a.run();
      require(a.error && a.error == injected, "search exception was swallowed/replaced");
      a.unchanged();
      require(counts.setup == 1 && counts.searches == 1 && counts.monolithic == 0,
              "failed search disabled/retried fallback");
    });
    test("memory query error=" + std::to_string(kind) + " does not latch", [=] {
      fault = "memory-query";
      error_kind = kind;
      Attempt a;
      a.run();
      require(a.error && a.error == injected && counts.setup == 0, "memory-query fault changed");
      a.unchanged();
      fault.clear();
      Attempt retry;
      retry.run();
      require(!retry.error && retry.result == 1 && counts.query == 2 && counts.setup == 1,
              "failed memory query latched unavailable");
    });
  }
  test("completed search with no candidate is not fallback", [] {
    found_candidate = false;
    Attempt a;
    a.run();
    require(!a.error && a.result == 0 && counts.monolithic == 0, "no candidate triggered fallback");
    a.unchanged();
  });
  // One bad device candidate (e.g. from an unstable GPU) must not stop the job until the next one.
  test("invalid candidate is dropped without commit or fallback", [] {
    invalid_candidate = true;
    Attempt a;
    a.run();
    require(!a.error && a.result == 0 && counts.monolithic == 0, "invalid candidate was committed, thrown, or retried");
    a.unchanged();
  });
  state.reset();
  probe_tests();
  std::printf("1..%d\n# tests %d\n# pass %d\n# fail %d\n# skipped 0\n", passed + failed, passed + failed, passed,
              failed);
  return failed ? 1 : 0;
}
