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
  int setup = 0, large = 0, small = 0, l2 = 0, mixed = 0, cache = 0, glv = 0, hot12 = 0;
  int headroom = 0, submits = 0, copies = 0, waits = 0;
  int searches = 0, monolithic = 0, query = 0, cache_query = 0, readbacks = 0;
  int pending = 0, cleanup_waits = 0, free_before_drain = 0, free_faults = 0;
} counts;
static std::string fault;
static int error_kind = 0, allocation_step = 0;
// AdaptiveCpp records a failed allocation as an asynchronous error too, raised by the next wait unless drained.
static int async_errors = 0, async_drains = 0;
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
// The modelled card: memory, CUDA compute capability and L2 size. The default is a 10 GiB SM 12.0 class with a 32 MiB
// L2, which must keep the capacity-selected large table. Zero free bytes models an unavailable query.
static uint64_t device_memory = uint64_t{10} << 30, device_l2 = uint64_t{32} << 20;
static uint64_t device_free = 0;
static int device_sm = 120;
static bool device_cuda = false;
static bool device_bmg = false;
// The modelled HIP architecture; empty for a device that is not HIP.
static std::string device_arch;
static std::unordered_map<std::string, bool> env_flags;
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
  bool glv = false;
};
constexpr TableLayout kSmallTable{22, 4, 21, 12}, kLargeTable{24, 3, 23, 11}, kL2Table{15, 4, 14, 18};
constexpr TableLayout kMixedTable{15, 10, 23, 15}, kCacheTable{16, 4, 24, 12}, kGlvTable{26, 3, 25, 5, true};
constexpr TableLayout kGlv6Hot12{17, 3, 26, 6, true};
// Preserve the actual byte thresholds for the two tables compared with free memory. Shrink allocations below.
constexpr uint32_t table_points(TableLayout v) {
  if (v.total_rows == 11) return 117440501u;
  if (v.total_rows == 6) return 88801280u;
  return v.total_rows == 18 ? 5 : v.total_rows == 15 ? 6 : v.total_rows == 5 ? 8 : v.wide_bits == 16 ? 7 : 2;
}
constexpr uint32_t table_entries(uint32_t) { return 1; }
constexpr uint32_t table_last_bits(TableLayout) { return 1; }
constexpr uint32_t table_bits(TableLayout, uint32_t) { return 1; }
constexpr uint32_t table_start(TableLayout, uint32_t) { return 0; }
constexpr uint32_t table_offset(TableLayout, uint32_t) { return 0; }
struct Field { uint32_t n[10]; };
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
static Point kGeneratorWindow8[sycl_pipeline::kCompactPoints]{};
inline Point np_affine(Point p) { return p; }
inline Point np_scalar_mul(U256) { return {}; }
inline Point np_generator_mul(U256) { return {}; }
constexpr uint32_t glv_entries(uint32_t, uint32_t) { return 1; }
inline std::vector<U256> glv_check_scalars(uint32_t extra) { return std::vector<U256>(extra + 16u); }
inline int np_cmp(U256 a, U256 b) { return std::memcmp(&a, &b, sizeof(a)); }
class SearchKernel;
namespace sycl {
namespace info {
namespace device {
struct global_mem_size {};
struct global_mem_cache_size {};
}
}
struct device {
  bool is_cpu() const { return cpu_device; }
  template <typename T> uint64_t get_info() const {
    if (std::is_same_v<T, info::device::global_mem_cache_size>) {
      ++counts.cache_query;
      inject("cache-query");
      return device_l2;
    }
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
  // The headroom probe beside a large table below 10 GiB (the only byte allocation but the 32-byte target): counted,
  // faultable, backed by one byte.
  if (std::is_same_v<T, uint8_t> && count != 32) {
    ++counts.headroom;
    if (fault == "headroom") {
      if (error_kind == -1) {
        ++async_errors;
        return nullptr;
      }
      inject("headroom");
    }
    auto* result = new T[1]{};
    allocations.insert(result);
    mock_owners[result] = [=] { delete[] result; };
    mock_sizes[result] = 1;
    return result;
  }
  if (count == sycl_pipeline::table_points(sycl_pipeline::kLargeTable)) count = 3;
  if (count == sycl_pipeline::table_points(sycl_pipeline::kGlv6Hot12)) count = 9;
  // The multiplication check's scalars and results (glv_check_scalars) are neither seed nor table allocations.
  if (std::is_same_v<T, U256> || count > 7 * sycl_pipeline::kCompactPoints) {
    auto* result = new T[count]{};
    allocations.insert(result);
    mock_owners[result] = [=] { delete[] result; };
    mock_sizes[result] = count;
    return result;
  }
  int step = count == sycl_pipeline::kCompactPoints ? 1 : count == 7 * sycl_pipeline::kCompactPoints ? 2 : 3;
  if (step == 1) ++counts.setup;
  if (step == 3 && count == 9) ++counts.hot12;
  else if (step == 3 && count == 8) ++counts.glv;
  else if (step == 3 && count == 7) ++counts.cache;
  else if (step == 3 && count == 6) ++counts.mixed;
  else if (step == 3 && count == 5) ++counts.l2;
  else if (step == 3) count == 3 ? ++counts.large : ++counts.small;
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
  if (async_errors) throw sycl::exception("recorded allocation error");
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
  const auto flag = env_flags.find(name);
  if (flag != env_flags.end()) return flag->second;
  return std::nullopt;
}
// No numeric overrides (MOM_NEXAPOW_OVERLAP) in these fixtures: the device-class defaults apply.
static bool mom_parse_env_ulong(const char*, unsigned long&) { return false; }
#include "cleanup.inc"
static void mom_clear_async_errors() noexcept {
  async_drains += async_errors > 0;
  async_errors = 0;
}
// The table choice reads the device family; this fixture models a device that prefers the large table.
static bool mom_is_linux_alchemist(const sycl::device&) { return false; }
static bool mom_is_bmg(const sycl::device&) { return device_bmg; }
static bool mom_is_cuda(const sycl::device&) { return device_cuda; }
// The L2-table gate is the shipped source, reading the modelled card's compute capability and L2 size.
namespace mom::nvidia {
static int compute_capability(const sycl::device&) { return device_sm; }
static uint64_t free_memory(const sycl::device&) { return device_free; }
#include "nvidia-gates.inc"
} // namespace mom::nvidia
// The cache-table gate likewise reads the modelled HIP architecture.
static bool mom_is_hip(const sycl::device&) { return !device_arch.empty(); }
namespace mom {
static bool hip_queue_architecture(sycl::queue&, std::string& architecture, std::string*) {
  architecture = device_arch;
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
  async_errors = async_drains = 0;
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
  device_memory = uint64_t{10} << 30;
  device_l2 = uint64_t{32} << 20;
  device_free = 0;
  device_sm = 120;
  device_cuda = false;
  device_bmg = false;
  device_arch.clear();
  env_flags.clear();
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
      require(!counts.headroom, "headroom probe without a tight large table");
    });
  }
  // 'L' large, 'S' small, '2' L2, 'M' mixed, 'C' cache, 'G' glv, 'H' glv6-hot12.
  struct Card {
    const char* name;
    unsigned gib;
    int sm;
    unsigned l2_mib;
    char table;
  };
  const auto chose = [](const char table) {
    return counts.setup == 1 && counts.searches == 1 && !counts.monolithic && counts.large == (table == 'L') &&
           counts.small == (table == 'S') && counts.l2 == (table == '2') && counts.mixed == (table == 'M') &&
           counts.cache == (table == 'C') && counts.glv == (table == 'G') && counts.hot12 == (table == 'H');
  };
  // An unavailable free-memory query preserves the old capacity and Ada cache choices.
  const Card cards[] = {
      {"SM 12.0 16 GiB with a 32 MiB L2", 16, 120, 32, 'L'}, {"SM 8.9 8 GiB with a 32 MiB L2", 8, 89, 32, 'M'},
      {"SM 8.9 12 GiB with a 36 MiB L2", 12, 89, 36, 'M'},   {"SM 8.9 8 GiB with a 24 MiB L2", 8, 89, 24, 'S'},
      {"SM 8.6 8 GiB with a 4 MiB L2", 8, 86, 4, 'S'},       {"SM 8.6 12 GiB with a 32 MiB L2", 12, 86, 32, 'L'},
      {"SM 8.6 10 GiB with a 32 MiB L2", 10, 86, 32, 'L'}, {"unknown SM 16 GiB with a 64 MiB L2", 16, 0, 64, 'L'}};
  for (const Card card : cards) {
    test(std::string("table choice ") + card.name, [=] {
      device_memory = uint64_t{card.gib} << 30;
      device_l2 = uint64_t{card.l2_mib} << 20;
      device_sm = card.sm;
      Attempt a;
      a.run();
      require(!a.error && a.result == 1 && chose(card.table), "wrong table for the card class");
      require(counts.cache_query == (card.sm == 89), "L2 size was queried outside the gated architecture");
    });
  }
  // Real table sizes, 2^21 nonces, 937.25 MiB of headroom and eight mock seed banks.
  constexpr uint64_t mib = uint64_t{1} << 20;
  constexpr uint64_t reserve = 937 * mib + mib / 4 + 8 * sycl_pipeline::kCompactPoints * sizeof(Point);
  constexpr uint64_t hot_min = 5817 * mib + reserve, large_min = 7168 * mib - 11 * sizeof(Point) + reserve;
  struct CudaCase {
    int sm;
    unsigned gib, l2;
    uint64_t free;
    char table;
  };
  const CudaCase cuda_cards[] = {
      {120, 16, 32, 15000 * mib, 'L'}, {89, 12, 36, 11000 * mib, 'M'}, {86, 12, 3, 11000 * mib, 'G'},
      {89, 8, 32, 7857 * mib, 'H'},    {120, 8, 32, 7857 * mib, 'H'},  {80, 8, 24, hot_min, 'H'},
      {89, 8, 23, 7857 * mib, 'L'},    {86, 8, 4, 7857 * mib, 'L'},    {75, 8, 32, 7857 * mib, 'L'},
      {120, 8, 32, hot_min - 1, 'L'},  {89, 8, 32, hot_min - 1, 'M'},  {120, 8, 32, large_min, 'L'},
      {120, 8, 32, large_min - 1, 'H'}, {89, 8, 32, 0, 'M'}};
  for (const CudaCase card : cuda_cards) {
    test("CUDA SM " + std::to_string(card.sm) + " L2 MiB " + std::to_string(card.l2) + " free " +
             std::to_string(card.free), [=] {
      device_cuda = true;
      device_memory = uint64_t{card.gib} << 30;
      device_sm = card.sm;
      device_l2 = card.l2 * mib;
      device_free = card.free;
      Attempt a;
      a.intensity = 1u << 21;
      a.run();
      require(!a.error && a.result == 1 && chose(card.table), "wrong CUDA table");
      if (card.table == 'H')
        require(counts.headroom == 1 && state->portable.defer_y() && state->portable.nonce_peel() &&
                    std::string(state->portable.table_name()) == "glv6-hot12",
                "missing glv6-hot12 probe or curve schedule");
    });
  }
  test("glv6-hot12 requires a successful cache query", [=] {
    device_cuda = true;
    device_memory = 8 * 1024 * mib;
    device_free = 7200 * mib;
    fault = "cache-query";
    Attempt a;
    a.run();
    require(!a.error && a.result == 1 && chose('L'), "failed cache query did not keep capacity table");
  });
  for (const int sm : {89, 120}) {
    for (const char* stage : {"allocation", "headroom", "mismatch"}) {
      test(std::string("glv6-hot12 SM ") + std::to_string(sm) + " falls back to " +
               (sm == 89 ? "mixed" : "small") + " on " + stage,
           [=] {
        device_cuda = true;
        device_sm = sm;
        device_memory = 8 * 1024 * mib;
        device_free = 7200 * mib;
        fault = stage;
        numerical_mismatch = fault == "mismatch";
        first_only = true;
        allocation_step = 3;
        error_kind = -1;
        Attempt a;
        a.run();
        const bool expect_mixed = sm == 89;
        require(!a.error && a.result == 1 && counts.setup == 2 && counts.hot12 == 1 &&
                    counts.mixed == (expect_mixed ? 1 : 0) && counts.small == (expect_mixed ? 0 : 1) &&
                    counts.searches == 1 && !counts.monolithic &&
                    state->portable.defer_y() == expect_mixed && state->portable.nonce_peel() == expect_mixed &&
                    !counts.free_before_drain && !async_errors,
                "glv6-hot12 fallback retained resources or the wrong schedule");
      });
    }
  }
  // Navi 33 and Navi 44 (32 MiB of Infinity Cache) take the cache table where 11 GiB allow it; larger caches take
  // the glv table there, and the large table below.
  struct HipCard {
    const char* arch;
    unsigned gib;
    char table;
  };
  const HipCard hip_cards[] = {{"gfx1200", 16, 'C'},       {"gfx1201", 16, 'L'}, {"gfx1100:sramecc-", 20, 'L'},
                               {"gfx1101", 12, 'G'},       {"gfx1102", 16, 'C'}, {"gfx1200", 10, 'L'},
                               {"gfx1200", 8, 'S'},        {"gfx1030", 32, 'G'}, {"gfx1103", 16, 'L'},
                               {"gfx1102:xnack-", 12, 'C'}};
  for (const HipCard card : hip_cards) {
    test(std::string("table choice HIP ") + card.arch + " " + std::to_string(card.gib) + " GiB", [=] {
      device_memory = uint64_t{card.gib} << 30;
      device_arch = card.arch;
      Attempt a;
      a.run();
      require(!a.error && a.result == 1 && chose(card.table), "wrong table for the HIP card class");
    });
  }
  struct Request {
    const char* flag;
    bool value;
    int sm;
    char table;
    unsigned gib = 0;  // the card's memory where the request needs more than the default
  };
  const Request requests[] = {{"MOM_NEXAPOW_L2_TABLE", true, 120, 'M'},
                              {"MOM_NEXAPOW_MIXED_TABLE", true, 120, 'M'},
                              {"MOM_NEXAPOW_MIXED_TABLE", false, 89, '2'},
                              {"MOM_NEXAPOW_L2_TABLE", false, 89, 'L'},
                              {"MOM_NEXAPOW_LARGE_TABLE", true, 89, 'L'},
                              {"MOM_NEXAPOW_LARGE_TABLE", false, 89, 'S'},
                              {"MOM_NEXAPOW_CACHE_TABLE", true, 120, 'C', 16}};
  for (const Request request : requests) {
    test(std::string("table request ") + request.flag + (request.value ? "=1" : "=0") + " on SM " +
             std::to_string(request.sm),
         [=] {
      env_flags[request.flag] = request.value;
      device_sm = request.sm;
      if (request.gib) device_memory = uint64_t{request.gib} << 30;
      Attempt a;
      a.run();
      require(!a.error && a.result == 1 && chose(request.table), "explicit table request was not honoured");
    });
  }
  // Below 10 GiB: the large table by default only on CUDA, on request anywhere, never when switched off; a failed
  // headroom probe (absent or thrown) falls back to the small table without an error.
  struct Tight {
    const char* name;
    bool cuda;
    int sm;
    int request;  // -1 none, 0 or 1 MOM_NEXAPOW_LARGE_TABLE
    char table;
  };
  const Tight tights[] = {{"CUDA SM 7.5 8 GiB takes the large table", true, 75, -1, 'L'},
                          {"CUDA SM 8.6 8 GiB takes the large table", true, 86, -1, 'L'},
                          {"CUDA SM 8.9 8 GiB with a 32 MiB L2 keeps the mixed table", true, 89, -1, 'M'},
                          {"CUDA SM 7.5 8 GiB LARGE_TABLE=0 keeps the small table", true, 75, 0, 'S'},
                          {"non-CUDA 8 GiB keeps the small table", false, 75, -1, 'S'},
                          {"non-CUDA 8 GiB LARGE_TABLE=1 takes the large table", false, 75, 1, 'L'}};
  for (const Tight tight : tights) {
    test(std::string("tight table ") + tight.name, [=] {
      device_memory = uint64_t{8} << 30;
      device_sm = tight.sm;
      device_cuda = tight.cuda;
      if (tight.request >= 0) env_flags["MOM_NEXAPOW_LARGE_TABLE"] = tight.request == 1;
      Attempt a;
      a.run();
      require(!a.error && a.result == 1 && chose(tight.table), "wrong table below the 10 GiB class");
      require(counts.headroom == (tight.table == 'L'), "headroom probe did not follow the large table");
    });
  }
  for (int kind : {-1, 0, 1}) {
    test("failed headroom probe (" + std::to_string(kind) + ") falls back to the small table", [=] {
      device_memory = uint64_t{8} << 30;
      device_sm = 75;
      device_cuda = true;
      fault = "headroom";
      error_kind = kind;
      Attempt a;
      a.run();
      require(!a.error && a.result == 1 && counts.headroom == 1 && counts.setup == 2 && counts.large == 1 &&
                  counts.small == 1 && counts.searches == 1 && !counts.monolithic,
              "headroom failure did not fall back to the small table");
      // A null probe left its recorded error for the small table's first wait (RTX 2060 SUPER 8 GB, Linux).
      require(async_drains == (kind == -1), "the failed probe's recorded allocation error was not drained");
    });
  }
  // An explicit request on the cache table's class: off, or a large or small table, keeps the capacity choice.
  const Request hip_requests[] = {{"MOM_NEXAPOW_CACHE_TABLE", false, 0, 'L'},
                                  {"MOM_NEXAPOW_LARGE_TABLE", true, 0, 'L'},
                                  {"MOM_NEXAPOW_LARGE_TABLE", false, 0, 'S'}};
  for (const Request request : hip_requests) {
    test(std::string("table request ") + request.flag + (request.value ? "=1" : "=0") + " on gfx1200", [=] {
      env_flags[request.flag] = request.value;
      device_arch = "gfx1200";
      Attempt a;
      a.run();
      require(!a.error && a.result == 1 && chose(request.table), "explicit table request was not honoured");
    });
  }
  // The glv table: the default from 11 GiB where the large table is on prefers_nexapow_glv targets (none for this
  // non-HIP fixture), off for an explicit large or small request or
  // MOM_NEXAPOW_GLV=0, forced by MOM_NEXAPOW_GLV=1 wherever it fits beside the batch, never where it does not.
  struct GlvCase {
    const char* name;
    unsigned gib;
    const char* flag;
    bool value;
    char table;
  };
  const GlvCase glv_cases[] = {{"11 GiB", 11, nullptr, false, 'L'},
                               {"GLV=0 at 16 GiB", 16, "MOM_NEXAPOW_GLV", false, 'L'},
                               {"LARGE_TABLE=1 at 16 GiB", 16, "MOM_NEXAPOW_LARGE_TABLE", true, 'L'},
                               {"LARGE_TABLE=0 at 16 GiB", 16, "MOM_NEXAPOW_LARGE_TABLE", false, 'S'},
                               {"GLV=1 at 10 GiB", 10, "MOM_NEXAPOW_GLV", true, 'G'}};
  for (const GlvCase glv_case : glv_cases) {
    test(std::string("glv table ") + glv_case.name, [=] {
      device_memory = uint64_t{glv_case.gib} << 30;
      if (glv_case.flag) env_flags[glv_case.flag] = glv_case.value;
      Attempt a;
      a.run();
      require(!a.error && a.result == 1 && chose(glv_case.table), "wrong table for the glv gate");
    });
  }
  const GlvCase bmg_glv_cases[] = {{"12 GiB", 12, nullptr, false, 'G'},
                                   {"10 GiB", 10, nullptr, false, 'L'},
                                   {"GLV=0 at 12 GiB", 12, "MOM_NEXAPOW_GLV", false, 'L'}};
  for (const GlvCase glv_case : bmg_glv_cases) {
    test(std::string("Battlemage glv table ") + glv_case.name, [=] {
      device_bmg = true;
      device_memory = uint64_t{glv_case.gib} << 30;
      if (glv_case.flag) env_flags[glv_case.flag] = glv_case.value;
      Attempt a;
      a.run();
      require(!a.error && a.result == 1 && chose(glv_case.table), "wrong table for Battlemage glv gate");
    });
  }
  const GlvCase sm86_glv_cases[] = {{"12 GiB", 12, nullptr, false, 'G'},
                                    {"10 GiB", 10, nullptr, false, 'L'},
                                    {"GLV=0 at 12 GiB", 12, "MOM_NEXAPOW_GLV", false, 'L'},
                                    {"LARGE_TABLE=1 at 12 GiB", 12, "MOM_NEXAPOW_LARGE_TABLE", true, 'L'}};
  for (const GlvCase glv_case : sm86_glv_cases) {
    test(std::string("SM 8.6 glv table ") + glv_case.name, [=] {
      device_cuda = true;
      device_sm = 86;
      device_memory = uint64_t{glv_case.gib} << 30;
      if (glv_case.flag) env_flags[glv_case.flag] = glv_case.value;
      Attempt a;
      a.run();
      require(!a.error && a.result == 1 && chose(glv_case.table) && !state->portable.nonce_peel(),
              "wrong table or nonce peel for SM 8.6 glv gate");
    });
  }
  test("SM 8.9 honors an explicit mixed table over glv6-hot12", [=] {
    device_cuda = true;
    device_sm = 89;
    device_memory = uint64_t{8} << 30;
    device_free = 7200 * mib;
    env_flags["MOM_NEXAPOW_MIXED_TABLE"] = true;
    Attempt a;
    a.run();
    require(!a.error && a.result == 1 && chose('M') && state->portable.nonce_peel(),
            "SM 8.9 did not enable peeled nonce by default");
  });
  test("SM 8.9 honors MOM_NEXAPOW_NONCE_PEEL=0", [=] {
    device_cuda = true;
    device_sm = 89;
    device_memory = uint64_t{8} << 30;
    device_free = 7200 * mib;
    env_flags["MOM_NEXAPOW_NONCE_PEEL"] = false;
    Attempt a;
    a.run();
    require(!a.error && a.result == 1 && chose('M') && !state->portable.nonce_peel(),
            "MOM_NEXAPOW_NONCE_PEEL=0 did not disable peeled nonce");
  });
  test("GLV excludes the peeled nonce", [=] {
    device_cuda = true;
    device_sm = 89;
    device_memory = uint64_t{12} << 30;
    env_flags["MOM_NEXAPOW_GLV"] = env_flags["MOM_NEXAPOW_NONCE_PEEL"] = true;
    Attempt a;
    a.run();
    require(!a.error && a.result == 1 && chose('G') && !state->portable.nonce_peel(),
            "peeled nonce stayed active with a GLV layout");
  });
  test("completed glv numeric mismatch selects the capacity table", [] {
    device_memory = uint64_t{16} << 30;
    device_arch = "gfx1030";
    numerical_mismatch = first_only = true;
    Attempt a;
    a.run();
    require(!a.error && a.result == 1 && counts.setup == 2 && counts.glv == 1 && counts.large == 1 &&
                counts.searches == 1 && !counts.monolithic,
            "glv table mismatch did not fall back to the capacity table");
  });
  // The mixed table falls back to the L2 table, and the L2 table (mixed switched off) to the small one.
  for (bool mixed : {true, false}) {
    for (bool only : {true, false}) {
      test(std::string("completed ") + (mixed ? "mixed" : "L2") + " numeric mismatch selects " +
               (!only ? "monolithic" : mixed ? "L2" : "small"),
           [=] {
        device_sm = 89;
        if (!mixed) env_flags["MOM_NEXAPOW_MIXED_TABLE"] = false;
        numerical_mismatch = true;
        first_only = only;
        Attempt a;
        a.run();
        require(!a.error && a.result == 1, "completed Ada table numerical mismatch was fatal");
        require(counts.setup == 2 && counts.mixed == mixed && counts.l2 == 1 && counts.small == !mixed &&
                    !counts.large,
                "Ada table mismatch did not try the next smaller table");
        require(counts.monolithic == (only ? 0 : 1) && counts.searches == (only ? 1 : 0),
                "wrong completed Ada numeric fallback");
      });
    }
  }
  test("L2 size query fault keeps the capacity table", [] {
    device_sm = 89;
    fault = "cache-query";
    Attempt a;
    a.run();
    require(!a.error && a.result == 1 && counts.cache_query == 1 && counts.setup == 1 && counts.large == 1 &&
                !counts.l2 && !counts.mixed && counts.searches == 1,
            "failed L2 size query did not keep the capacity table");
  });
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
      // Two waits per setup's self-check, and two for the multiplication check of the table that was kept.
      require(counts.setup == 2 && counts.readbacks == 2 && counts.waits == (only ? 6 : 4),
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
