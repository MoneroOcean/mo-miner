#pragma once

#define MOM_TEST_CUSTOM_DEVICE
#include "fault-harness.h"

// Keep queries observable even when the test switch should short-circuit device discovery.
namespace sycl {
inline unsigned host_unified_memory_queries = 0;
struct device {
  bool cpu = false, integrated = false;
  bool is_cpu() const { return cpu; }
  bool is_gpu() const { return !cpu; }
  template <typename Info> bool get_info() const {
    static_assert(std::is_same_v<Info, info::device::host_unified_memory>);
    ++host_unified_memory_queries;
    return integrated;
  }
};
} // namespace sycl

inline void set_portable_flag(const char* value) {
  constexpr char name[] = "MOM_SYCL_PORTABLE_TEST";
#ifdef _WIN32
  const int result = _putenv_s(name, value ? value : "");
#else
  const int result = value ? setenv(name, value, 1) : unsetenv(name);
#endif
  require(result == 0, "failed to configure MOM_SYCL_PORTABLE_TEST");
}
