#include "../../sycl/nvidia-features.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <stdexcept>

static int init_result = 0, fail_attribute = 0, native_seen = -1, attribute_calls = 0;
static int major = 7, minor = 0;
static bool throws_attribute = false;

static int fake_init(unsigned) { return init_result; }

static int fake_attribute(int* out, int attribute, int native) {
  ++attribute_calls;
  native_seen = native;
  if (throws_attribute) throw std::runtime_error("driver");
  if (attribute == fail_attribute) return 1;
  *out = attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR ? major : minor;
  return 0;
}

static int fake_unused(...) { return 0; }

// Primary-context and memory queries of free_memory; `retained` and `pushed` must return to zero.
static int retain_result = 0, push_result = 0, info_result = 0, retained = 0, pushed = 0;
static size_t free_bytes = 6ull << 30, total_bytes = 8ull << 30;

static int fake_retain(void** context, int native) {
  native_seen = native;
  if (retain_result) return retain_result;
  ++retained;
  *context = &retained;
  return 0;
}

static int fake_release(int) {
  --retained;
  return 0;
}

static int fake_push(void* context) {
  if (push_result) return push_result;
  if (context == &retained) ++pushed;
  return 0;
}

static int fake_pop(void** context) {
  --pushed;
  *context = &retained;
  return 0;
}

static int fake_memory_info(size_t* free, size_t* total) {
  if (info_result) return info_result;
  *free = free_bytes;
  *total = total_bytes;
  return 0;
}

void* mock_dlopen(const char*, int) { return reinterpret_cast<void*>(1); }

void* mock_dlsym(void*, const char* name) {
  if (std::strcmp(name, "cuInit") == 0) return reinterpret_cast<void*>(&fake_init);
  if (std::strcmp(name, "cuDeviceGetAttribute") == 0) return reinterpret_cast<void*>(&fake_attribute);
  if (std::strcmp(name, "cuDevicePrimaryCtxRetain") == 0) return reinterpret_cast<void*>(&fake_retain);
  if (std::strcmp(name, "cuDevicePrimaryCtxRelease") == 0) return reinterpret_cast<void*>(&fake_release);
  if (std::strcmp(name, "cuCtxPushCurrent_v2") == 0) return reinterpret_cast<void*>(&fake_push);
  if (std::strcmp(name, "cuCtxPopCurrent_v2") == 0) return reinterpret_cast<void*>(&fake_pop);
  // The unversioned cuMemGetInfo reports 32-bit sizes: only the _v2 entry point may be loaded.
  if (std::strcmp(name, "cuMemGetInfo_v2") == 0) return reinterpret_cast<void*>(&fake_memory_info);
  if (std::strcmp(name, "cuMemGetInfo") == 0) return nullptr;
  // The actual loader requires non-null unused symbols to instantiate; none are called.
  return reinterpret_cast<void*>(&fake_unused);
}

int main() {
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  constexpr auto kind = sycl::backend::cuda;
#else
  constexpr auto kind = sycl::backend::ext_oneapi_cuda;
#endif
  sycl::device selected{kind, 5};
  using mom::nvidia::compute_capability;
  assert(compute_capability(selected) == 70);
  assert(native_seen == 5 && attribute_calls == 2 && sycl::native_calls == 1);
  const int before = attribute_calls;
  assert(compute_capability(sycl::device{sycl::backend::other, 0}) == 0);
  assert(attribute_calls == before && sycl::native_calls == 1);
  major = 8;
  minor = 9;
  selected.native = 11;
  assert(compute_capability(selected) == 89);
  assert(native_seen == 11);
  major = 7;
  minor = 0;
  auto& driver = mom::CudaDriverApi::instance();
  const auto init = driver.init;
  const auto attribute = driver.device_attribute;
  driver.init = nullptr;
  assert(compute_capability(selected) == 0);
  driver.init = init;
  driver.device_attribute = nullptr;
  assert(compute_capability(selected) == 0);
  driver.device_attribute = attribute;
  init_result = 1;
  assert(compute_capability(selected) == 0);
  init_result = 0;
  fail_attribute = CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR;
  assert(compute_capability(selected) == 0);
  fail_attribute = CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR;
  assert(compute_capability(selected) == 0);
  fail_attribute = 0;
  selected.throws = true;
  assert(compute_capability(selected) == 0);
  selected.throws = false;
  throws_attribute = true;
  assert(compute_capability(selected) == 0);
  throws_attribute = false;
  major = 0;
  assert(compute_capability(selected) == 0);
  major = 7;
  minor = 10;
  assert(compute_capability(selected) == 0);
  minor = -1;
  assert(compute_capability(selected) == 0);

  using mom::nvidia::free_memory;
  minor = 0;
  assert(free_memory(selected) == free_bytes && native_seen == 11 && retained == 0 && pushed == 0);
  native_seen = -1;
  assert(free_memory(sycl::device{sycl::backend::other, 0}) == 0 && native_seen == -1);
  free_bytes = total_bytes + 1; // a report past the device's size is not believed
  assert(free_memory(selected) == 0 && retained == 0 && pushed == 0);
  free_bytes = 6ull << 30;
  info_result = 1;
  assert(free_memory(selected) == 0 && retained == 0 && pushed == 0);
  info_result = 0;
  push_result = 1;
  assert(free_memory(selected) == 0 && retained == 0 && pushed == 0);
  push_result = 0;
  retain_result = 1;
  assert(free_memory(selected) == 0 && retained == 0);
  retain_result = 0;
  selected.throws = true;
  assert(free_memory(selected) == 0 && retained == 0);
  selected.throws = false;
  const auto memory_info = driver.memory_info;
  driver.memory_info = nullptr;
  assert(free_memory(selected) == 0);
  driver.memory_info = memory_info;
  assert(free_memory(selected) == free_bytes && retained == 0 && pushed == 0);
  std::puts("selected-device nonzero native IDs, mismatch, missing functions, init/query failures, exceptions and "
            "malformed attributes PASS");
}
