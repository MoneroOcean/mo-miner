// Shared lightweight C++17 SYCL stand-in and fault-injection harness for host-only native tests.
// Files that need custom sycl::device, sycl::event or sycl::queue behavior define
// MOM_TEST_CUSTOM_DEVICE / MOM_TEST_CUSTOM_EVENT / MOM_TEST_CUSTOM_QUEUE, or MOM_TEST_CUSTOM_SYCL for all three.
#pragma once

#include "test-check.h"
#include "sycl-types.h"

#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <system_error>

namespace sycl {
enum class errc { memory_allocation, feature_not_supported, invalid, runtime };

class error_category final : public std::error_category {
public:
  const char* name() const noexcept override { return "fixture-sycl"; }
  std::string message(const int value) const override { return "fixture error " + std::to_string(value); }
};

inline const std::error_category& sycl_category() noexcept {
  static const error_category category;
  return category;
}

inline std::error_code make_error_code(const errc error) noexcept { return {static_cast<int>(error), sycl_category()}; }

struct exception : std::runtime_error {
  using std::runtime_error::runtime_error;
  explicit exception(errc error, const std::string& message = "fixture SYCL failure")
      : exception(make_error_code(error), message) {}
  exception(std::error_code code, const std::string& message) : std::runtime_error(message), code_(code) {}
  const std::error_code& code() const noexcept { return code_; }

private:
  std::error_code code_{};
};

using exception_list = std::vector<std::exception_ptr>;
using async_handler = std::function<void(exception_list)>;

enum class backend { ext_oneapi_cuda, cuda, hip, ext_oneapi_level_zero, opencl, other };
enum class aspect {
  usm_host_allocations,
  usm_device_allocations,
  usm_shared_allocations,
  ext_intel_gpu_eu_simd_width,
  fp64
};

namespace info {
namespace device {
struct vendor {};
struct vendor_id {};
struct name {};
struct global_mem_size {};
struct max_mem_alloc_size {};
struct global_mem_cache_size {};
struct max_compute_units {};
struct host_unified_memory {};
struct local_mem_size {};
struct max_work_group_size {};
template <int Dimensions> struct max_work_item_sizes {};
struct sub_group_sizes {};
} // namespace device
namespace event {
struct command_execution_status {};
} // namespace event
enum class event_command_status { submitted, running, complete };
} // namespace info

namespace property::queue {
struct in_order {};
struct enable_profiling {};
} // namespace property::queue

struct property_list {
  property_list() = default;
  template <typename... Args> explicit property_list(const Args&...) {}
};

struct uint4 {
  std::uint32_t v[4]{};
  uint4() = default;
  uint4(const std::uint32_t x, const std::uint32_t y, const std::uint32_t z, const std::uint32_t w) : v{x, y, z, w} {}
  std::uint32_t x() const { return v[0]; }
  std::uint32_t y() const { return v[1]; }
  std::uint32_t z() const { return v[2]; }
  std::uint32_t w() const { return v[3]; }
  std::uint32_t& operator[](const int i) { return v[i]; }
  std::uint32_t operator[](const int i) const { return v[i]; }
};
struct ulong4 {
  template <typename... T> explicit ulong4(T...) {}
};
template <typename T, int N> struct vec {
  T values[N]{};
  T& operator[](const int i) { return values[i]; }
  const T& operator[](const int i) const { return values[i]; }
};

template <typename T, memory_order, memory_scope, access::address_space> struct atomic_ref {
  T& value;
  explicit atomic_ref(T& target) : value(target) {}
  T load() const { return value; }
  void store(const T operand) const { value = operand; }
  T exchange(T operand) const { return std::exchange(value, operand); }
  T fetch_add(T operand) const { return exchange(value + operand); }
  T fetch_min(T operand) const { return exchange(std::min(value, operand)); }
  T fetch_or(T operand) const { return exchange(value | operand); }
};

template <typename To, typename From> inline To bit_cast(const From& src) noexcept {
  static_assert(sizeof(To) == sizeof(From));
  To dst{};
  std::memcpy(&dst, &src, sizeof(To));
  return dst;
}
template <typename T> inline T max(const T a, const T b) { return std::max(a, b); }
inline std::uint32_t clz(const std::uint32_t x) { return x ? static_cast<std::uint32_t>(__builtin_clz(x)) : 32u; }
inline std::uint32_t popcount(const std::uint32_t x) { return static_cast<std::uint32_t>(__builtin_popcount(x)); }
inline std::uint32_t rotate(const std::uint32_t value, const std::uint32_t count) {
  const unsigned shift = count & 31u;
  return shift ? (value << shift) | (value >> (32u - shift)) : value;
}
inline std::uint64_t rotate(const std::uint64_t value, const std::uint64_t count) {
  const unsigned shift = static_cast<unsigned>(count & 63u);
  return shift ? (value << shift) | (value >> (64u - shift)) : value;
}
inline std::uint64_t bitselect(const std::uint64_t a, const std::uint64_t b, const std::uint64_t c) {
  return (a & ~c) | (b & c);
}

struct device;
struct event;
#ifndef MOM_TEST_CUSTOM_SYCL
#ifndef MOM_TEST_CUSTOM_DEVICE
struct device {
  bool is_cpu() const { return false; }
  bool is_gpu() const { return true; }
};
#endif
#ifndef MOM_TEST_CUSTOM_EVENT
struct event {
  void wait_and_throw() const {}
};
#endif
#ifndef MOM_TEST_CUSTOM_QUEUE
struct queue : host::ImmediateTransfers<event> {
  template <typename D = device> D get_device() const { return {}; }
  void wait_and_throw() {}
};
#endif
#endif
} // namespace sycl

namespace std {
template <> struct is_error_code_enum<sycl::errc> : true_type {};
} // namespace std

#ifndef MOM_TEST_CUSTOM_REQUIRE
using test::require;
#endif

struct PendingCopy {
  void* destination;
  const void* source;
  std::size_t bytes;
  void complete() const { std::memcpy(destination, source, bytes); }
};

struct PendingCopyQueue {
  std::vector<PendingCopy> items;

  void enqueue(void* const destination, const void* const source, const std::size_t bytes) {
    items.push_back({destination, source, bytes});
  }
  std::size_t drain() {
    const std::size_t count = items.size();
    for (const PendingCopy& copy : items) copy.complete();
    items.clear();
    return count;
  }
  bool empty() const { return items.empty(); }
  void clear() { items.clear(); }
  bool touches_source(const void* const base, const std::size_t size) const {
    const auto begin = reinterpret_cast<std::uintptr_t>(base);
    for (const PendingCopy& copy : items)
      if (const auto source = reinterpret_cast<std::uintptr_t>(copy.source); source >= begin && source - begin < size)
        return true;
    return false;
  }
};

// Use the caller's catch type for address comparisons and keep the first address through cleanup.
template <typename Fault, typename Caught = Fault, typename Arg>
[[noreturn]] inline void throw_and_record_address(const Arg value, const void** address) {
  try {
    throw Fault(value);
  } catch (const Caught& error) {
    if (address && !*address) *address = &error;
    throw;
  }
}

// Throw the requested fault category and record either the thrown object address or exception_ptr.
// kind: 0 = std::runtime_error, 1 = std::string, 2 = int, 3 = sycl::exception.
[[noreturn]] inline void throw_fault_kind(const int kind, const char* const message, const void** address = nullptr,
                                          std::exception_ptr* captured = nullptr, const int code = 37) {
  try {
    if (kind == 1) throw_and_record_address<std::string>(message, address);
    if (kind == 2) throw_and_record_address<int>(code, address);
    if (kind == 3) throw_and_record_address<sycl::exception>(message, address);
    throw_and_record_address<std::runtime_error, std::exception>(message, address);
  } catch (...) {
    if (captured) *captured = std::current_exception();
    throw;
  }
}

// Transfer tests use only runtime_error, string and int. Unknown selectors throw an int.
inline int transfer_fault_kind(const char* selector) {
  const int kind = std::atoi(selector);
  return kind == 0 || kind == 1 ? kind : 2;
}

template <typename Fn> static std::exception_ptr capture_exception(Fn&& fn) {
  try {
    fn();
  } catch (...) { return std::current_exception(); }
  return {};
}

// Source extracts that discard cleanup faults can import this stand-in. Other tests
// track cleanup failures explicitly or compile the real implementation.
namespace test {
template <typename Fn> void sycl_cleanup_noexcept(const char*, Fn&& fn) noexcept { capture_exception(fn); }
} // namespace test

// Numeric fault fixtures check arity before writing any selector and retain their atoi semantics.
inline bool read_fault_args(int argc, char** argv, std::initializer_list<int*> selectors) {
  if (argc != 1 + static_cast<int>(selectors.size())) return false;
  int index = 1;
  for (int* selector : selectors) *selector = std::atoi(argv[index++]);
  return true;
}

// Build the primary exception once so every unwind path can check its identity.
inline std::exception_ptr transfer_fault(int kind, const char* message, int code = 37) {
  return capture_exception([&] { throw_fault_kind(kind, message, nullptr, nullptr, code); });
}

struct SearchFault {
  bool caught, same_exception;
};

// The injected address is recorded during the call. Compare it while the caught object is alive.
template <typename Fn> inline SearchFault catch_search_fault(int kind, const void* const& address, Fn&& fn) {
  try {
    fn();
  } catch (const std::string& error) {
    return {true, kind == 1 && &error == address};
  } catch (const std::exception& error) { return {true, kind == 0 && &error == address}; } catch (const int& error) {
    return {true, kind == 2 && &error == address};
  }
  return {false, false};
}

#ifdef MOM_TEST_NO_INTEL_UNCOMPRESSED
template <typename Queue> inline void* mom_intel_alloc_uncompressed(Queue&, std::size_t) { return nullptr; }
inline bool mom_intel_free_uncompressed(void*) noexcept { return false; }
#endif
