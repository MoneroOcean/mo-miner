#pragma once

#include "test-common.h"

// Shared value types. Atomic operations, event waits and lifetime tracking depend on the execution model.
namespace sycl {
template <int Dimensions = 1> struct range {
  std::size_t size = 0;
  range() = default;
  range(const std::size_t value) : size(value) {}
};
template <int Dimensions = 1> struct id {
  std::size_t value = 0;
  std::size_t operator[](int) const { return value; }
};
template <int Dimensions = 1> struct nd_range {
  std::size_t global = 0, local = 0;
  nd_range(const range<Dimensions> g, const range<Dimensions> l) : global(g.size), local(l.size) {}
};

struct uint2 {
  std::uint32_t a = 0, b = 0;
  uint2() = default;
  uint2(const std::uint32_t x, const std::uint32_t y) : a(x), b(y) {}
  std::uint32_t x() const { return a; }
  std::uint32_t y() const { return b; }
};

enum class memory_order { relaxed, acq_rel };
enum class memory_scope { work_group, device };
namespace access {
enum class address_space { local_space, global_space };
enum class fence_space { local_space };
} // namespace access

template <typename T> inline T min(const T a, const T b) { return std::min(a, b); }
} // namespace sycl

namespace host {
// Only queues that complete transfers synchronously may use this implementation.
template <typename Event> struct ImmediateTransfers {
  Event memcpy(void* destination, const void* source, std::size_t bytes) {
    std::memcpy(destination, source, bytes);
    return {};
  }
  Event memset(void* destination, int value, std::size_t bytes) {
    std::memset(destination, value, bytes);
    return {};
  }
};
} // namespace host
