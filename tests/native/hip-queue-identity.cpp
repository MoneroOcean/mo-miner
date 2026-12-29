#include "hip-fixture.h"
#include <new>
#define MOM_TEST_CUSTOM_SYCL
#include "fault-harness.h"

enum class Stage {
  success,
  submit,
  native_queue,
  interop_wait,
  prepare,
  prepare_wait,
  make_a,
  gemm,
  finish,
  completion,
  compiler_exception,
  queue_allocation,
  buffer_allocation,
  unavailable,
  hip_status,
  changed_points,
  non_hip
};

struct Counters {
  int interop = 0, api = 0, allocations = 0;
  int prepare = 0, make_a = 0, gemm = 0;
  int finish = 0, completion = 0, drains = 0, walk = 0;
} counts;

static Stage failure_stage;
static int error_kind;
static const void* thrown_address;
static bool checked_at_destroy;
static int device_at_destroy = -1;
static bool cleanup_fault, b_toom, walk_toom = true, walk_enabled = true;
static constexpr int selected_device = 7;

static void inject(Stage stage) {
  if (stage == Stage::success || failure_stage != stage) return;
  thrown_address = nullptr;
  throw_fault_kind(error_kind, "interop fault", &thrown_address);
}

constexpr hipError_t hipErrorUnknown = 999;
static hipError_t hipStreamGetDevice(hipStream_t, hipDevice_t* device) {
  ++counts.api;
  if (failure_stage == Stage::hip_status) {
    *device = 987654;
    return error_kind;
  }
  *device = selected_device;
  return hipSuccess;
}
static const char* hipGetErrorString(hipError_t status) {
  switch (status) {
  case 1: return "hipErrorInvalidValue";
  case 3: return "hipErrorNotInitialized";
  case 4: return "hipErrorDeinitialized";
  case 201: return "hipErrorInvalidContext";
  case 400: return "hipErrorInvalidHandle";
  case 709: return "hipErrorContextIsDestroyed";
  default: return "hipErrorUnknown";
  }
}
static hipError_t hipSetDevice(hipDevice_t) { return hipSuccess; }

namespace sycl {
struct device {
  bool hip = true;
};
struct context {};
struct interop_handle {
  template <backend> hipStream_t get_native_queue() {
    inject(Stage::native_queue);
    return reinterpret_cast<void*>(17);
  }
};
struct event {
  Stage completion_stage = Stage::success;
  void wait_and_throw() const {
    if (completion_stage == Stage::completion) ++counts.completion;
    inject(completion_stage);
  }
};
struct queue : host::ImmediateTransfers<event> {
  bool hip = true;
  queue() = default;
  queue(context, device, property_list) {
    if (failure_stage == Stage::queue_allocation) throw std::bad_alloc();
  }
  template <typename Callback> event AdaptiveCpp_enqueue_custom_operation(Callback callback) {
    ++counts.interop;
    inject(Stage::submit);
    if (!hip) throw std::runtime_error("not a HIP queue");
    interop_handle handle;
    callback(handle);
    return {Stage::interop_wait};
  }
  context get_context() const { return {}; }
  device get_device() const { return {hip}; }
  void wait_and_throw() {
    ++counts.drains;
    if (cleanup_fault) throw std::runtime_error("secondary slot cleanup failure");
  }
};
template <typename T> T* malloc_device(size_t, queue&) {
  if (failure_stage == Stage::buffer_allocation) throw std::bad_alloc();
  ++counts.allocations;
  static T storage[2]{};
  return storage;
}
template <typename T> T* malloc_host(size_t, queue&) {
  static T storage[2]{};
  return storage;
}
template <typename T> T* aligned_alloc_device(size_t, size_t count, queue& queue) {
  return malloc_device<T>(count, queue);
}
template <typename T> void free(T*, queue&) {}
}

[[maybe_unused]] static bool mom_is_hip(sycl::device device) { return device.hip; }

#include "identity.inc"

constexpr unsigned NativeSlots = 2, NativeProducts = 6, NativeM = 64, NativeN = 1024;
constexpr unsigned NativeK = 1024, NativeGroups = 2, NativeSubgroup = 32;
using NativeProduct = int32_t;
struct FastModData {
  uint32_t divisor = 0;
};
constexpr unsigned HASH_LEN = 32, GPU_MAX_HITS = 15;
static std::optional<bool> mom_env_flag(const char* name) {
  if (std::strcmp(name, "MOM_OCTOPUS_CARRY") == 0) return true;
  return walk_enabled;
}
struct Result {
  uint32_t count = 0;
  uint64_t nonce[GPU_MAX_HITS]{};
  uint8_t hash[GPU_MAX_HITS][HASH_LEN]{};
};

struct OctopusAmdWmma {
  hipDevice_t device = -1;
  void* kernel = nullptr;
  unsigned rows = 0, units = 1;
  bool checked = false, walk_toom = ::walk_toom, walk_split = false;
  static constexpr unsigned WalkRows = 16;
  unsigned walk_words() const { return 2 * WalkRows * 1024; }
  bool ensure_walk(uint32_t pages) { return pages == 1; }
#include "wmma-init.inc"
  inject(Stage::compiler_exception);
  if (failure_stage == Stage::unavailable) return false;
  kernel = &counts;
  return true;
} ~OctopusAmdWmma() {
  checked_at_destroy = checked;
  device_at_destroy = device;
}
}
;

#include "gemm-context.inc"
static sycl::event octopus_amd_walk(sycl::queue&, OctopusAmdWmma& wmma, const uint8_t*, const uint32_t*, const int8_t*,
                                    int32_t*, uint64_t, uint32_t, const uint8_t*, void*, uint32_t, uint64_t = 0) {
  ++counts.walk;
  require(b_toom == wmma.walk_toom, "persistent walk received the wrong B encoding");
  return {};
}
static void sycl_wait_and_throw(const sycl::event event, sycl::device) { event.wait_and_throw(); }
template <bool Toom = false> static sycl::event native_make_b(sycl::queue&, const uint32_t*, int8_t*, bool = false) {
  ++counts.prepare;
  inject(Stage::prepare);
  b_toom = Toom;
  return {Stage::prepare_wait};
}
static unsigned native_groups(const sycl::device&, bool) { return NativeGroups; }
static void native_make_a(sycl::queue&, const uint8_t*, uint64_t, int8_t*, unsigned) {
  ++counts.make_a;
  inject(Stage::make_a);
}
static void native_gemm(sycl::queue&, NativeGemmContext&, const int8_t*, const int8_t*, NativeProduct*, unsigned) {
  require(!b_toom, "fallback GEMM received five-plane B");
  ++counts.gemm;
  inject(Stage::gemm);
}
enum class FinishWalk { Default, Coalesced, Pair };
template <FinishWalk>
static sycl::event native_finish(sycl::queue&, const uint8_t*, const uint32_t*, FastModData, const NativeProduct*,
                                 uint64_t, unsigned, const uint8_t*, Result*, bool, unsigned) {
  ++counts.finish;
  inject(Stage::finish);
  return {Stage::completion};
}

#include "octopus.inc"

struct SearchFixture {
  OctopusSyclNativeSearch search;
  uint8_t header[32]{};
  uint32_t points[1024]{};
  Result result;

  bool run(sycl::queue& queue, uint64_t version = 42, uint32_t pages = 0) {
    return search.search(queue, header, nullptr, {pages}, points, version, 5, 130, nullptr, &result, false);
  }
};

template <typename Fn> static bool caught_fault(Fn run, bool status = false) {
  if (!status) {
    const auto fault = catch_search_fault(error_kind, thrown_address, run);
    require(!fault.caught || fault.same_exception, "interop fault identity or type changed");
    return fault.caught;
  }
  try {
    run();
    return false;
  } catch (const std::string& error) {
    TEST_REQUIRE(error == std::string("hipStreamGetDevice: ") + hipGetErrorString(error_kind));
    return true;
  }
}

// Keep the search owner alive after the fault: destruction alone must not hide pending slot work.
static void retry_after_fault(sycl::queue& queue, bool fail_cleanup) {
  SearchFixture search;
  cleanup_fault = fail_cleanup;
  require(caught_fault([&] { search.run(queue); }), "slot cleanup swallowed the original search failure");
  require(counts.drains == 3, "native search returned with undrained slot queues");
  require(counts.allocations == 6, "fixture did not fail after pipeline allocation");
  cleanup_fault = false;
  failure_stage = Stage::success;
  require(search.run(queue), "native search could not retry after retirement");
  require(counts.allocations == 12, "retry reused the faulted pipeline allocations");
}

static void switch_b_encoding(sycl::queue& queue) {
  SearchFixture search;
  for (const uint32_t pages : {1u, 1u, 2u, 2u, 1u})
    require(search.run(queue, 42, pages), "gfx11 route did not produce a result");
  require(counts.prepare == (walk_enabled && walk_toom ? 3 : 1), "B encoding invalidated the cache incorrectly");
  require(counts.walk == (walk_enabled ? 3 : 0), "unexpected number of persistent walks");
}

int main(int argc, char** argv) {
  int target, stage;
  if (!read_fault_args(argc, argv, {&target, &stage, &error_kind})) return 2;
  failure_stage = static_cast<Stage>(stage);
  sycl::queue queue;
  queue.hip = failure_stage != Stage::non_hip;
  hipDevice_t device = -1;
  hipStream_t stream = nullptr;
  const char* success_line =
      target >= 5 ? "PASS Octopus B encoding cache" : "PASS actual-source HIP interop/Octopus fault boundary";
  return run_checked_test(success_line, [&] {
    const bool allocation = failure_stage == Stage::queue_allocation || failure_stage == Stage::buffer_allocation;
    const bool unavailable = failure_stage == Stage::unavailable || failure_stage == Stage::non_hip;
    const bool success = failure_stage == Stage::success || failure_stage == Stage::changed_points;
    bool returned = false;
    const bool caught = caught_fault([&] {
      if (target >= 5) {
        walk_toom = target != 6;
        walk_enabled = target != 7;
        switch_b_encoding(queue);
      } else if (target == 3 || target == 4) {
        retry_after_fault(queue, target == 4);
      } else if (target < 2) {
        if (target == 0) mom::hip_queue_identity(queue, device, stream);
        else mom::hip_queue_device(queue, device);
        returned = true;
      } else {
        SearchFixture search;
        returned = search.run(queue);
        if (returned && success) returned = search.run(queue, failure_stage == Stage::changed_points ? 43 : 42);
      }
    }, failure_stage == Stage::hip_status);
    if (target >= 3) {
      require(!caught, "unexpected fault during cache check or live-owner retry");
      return;
    }
    const bool fault = !allocation && !unavailable && !success;
    require(caught == fault, "submitted/interop fault was converted to unavailable");
    if (fault) {
      if (target < 2) require(device == -1 && stream == nullptr, "failed identity committed partial outputs");
      if (target == 2 && (failure_stage == Stage::submit || failure_stage == Stage::native_queue ||
                          failure_stage == Stage::interop_wait || failure_stage == Stage::hip_status)) {
        require(!checked_at_destroy, "identity fault latched WMMA as checked");
        require(device_at_destroy == -1, "identity fault leaked a device into cleanup");
      }
    } else {
      require(returned == success, "success/unavailability behavior changed");
    }
    if (target < 2) {
      require(counts.interop == 1, "identity query retried");
      if (success) {
        require(device == selected_device, "selected HIP device changed");
        if (target == 0) require(stream == reinterpret_cast<void*>(17), "selected HIP stream changed");
      }
    } else if (success) {
      require(counts.interop == 1 && counts.api == 1, "cached ensure repeated HIP interop");
      require(counts.allocations == 6, "cached pipeline buffers were reallocated");
      require(counts.prepare == (failure_stage == Stage::changed_points ? 2 : 1),
              "point-version preparation cache changed");
      TEST_REQUIRE(counts.make_a == 6 && counts.gemm == 6 && counts.finish == 6 && counts.completion == 4);
    } else {
      require(counts.interop == (failure_stage == Stage::non_hip ? 0 : 1),
              "non-HIP fallback queried HIP or a failed attempt retried");
      if (allocation || unavailable) TEST_REQUIRE(counts.prepare == 0 && counts.make_a == 0 && counts.finish == 0);
    }
  });
}
