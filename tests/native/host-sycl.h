// Host stand-in for the SYCL subset sycl/equihash-sycl.h uses, shared by the partition-plan tests (their build puts an
// empty sycl/sycl.hpp on the include path). Every work-item of a work-group runs on its own thread, so work-group
// barriers and the 32-lane sub-group collectives of NVIDIA hardware synchronize for real. A local accessor aborts on
// any index past its range.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <numeric>
#include <thread>
#include <vector>

namespace host {
constexpr unsigned sub_group_width = 32;

[[noreturn]] inline void fail(const char* const message) {
  std::fprintf(stderr, "FAIL: %s\n", message);
  std::abort();
}

struct SubGroup {
  explicit SubGroup(const unsigned lanes) : sync(lanes) {}
  std::barrier<> sync;
  std::array<std::array<std::uint32_t, sub_group_width>, 2> values{};
};

struct WorkGroup {
  WorkGroup(const unsigned size, const std::size_t local_bytes) : barrier(size), local(local_bytes) {
    for (unsigned first = 0; first < size; first += sub_group_width)
      sub_groups.emplace_back(std::min(size - first, sub_group_width));
  }
  std::barrier<> barrier;
  std::deque<SubGroup> sub_groups; // barriers cannot move
  std::vector<std::byte> local;
};
inline thread_local WorkGroup* work_group = nullptr;
inline thread_local unsigned collectives = 0; // this work-item's sub-group collectives so far

// The last nd_range launch's local memory and sub-group scans tell the plans' kernels apart.
inline std::size_t launch_local_bytes = 0;
inline std::atomic<unsigned> launch_scans{0};
} // namespace host

namespace sycl {
enum class memory_order { relaxed };
enum class memory_scope { work_group, device };
namespace access {
enum class address_space { global_space, local_space };
} // namespace access

template <int Dimensions = 1> struct range {
  range(const std::size_t value) : size(value) {}
  std::size_t size;
};
template <int Dimensions = 1> struct nd_range {
  nd_range(const range<1> global_range, const range<1> local_range)
      : global(global_range.size), local(local_range.size) {}
  std::size_t global, local;
};
template <int Dimensions = 1> struct id {
  std::size_t value;
  std::size_t operator[](int) const { return value; }
};
struct event {};
struct alignas(16) uint4 {
  uint4(std::uint32_t x, std::uint32_t y, std::uint32_t z, std::uint32_t w) : words{x, y, z, w} {}
  std::uint32_t words[4];
};
template <typename T = void> struct plus {
  T operator()(const T& left, const T& right) const { return left + right; }
};

struct group {};
inline void group_barrier(group) { host::work_group->barrier.arrive_and_wait(); }

struct sub_group {
  unsigned index, lane, size;
  unsigned get_local_linear_id() const { return lane; }
  unsigned get_local_linear_range() const { return size; }
};

template <int Dimensions = 1> struct nd_item {
  std::size_t group_id;
  unsigned local_id, local_range;
  std::size_t get_group(int) const { return group_id; }
  sycl::group get_group() const { return {}; }
  std::size_t get_local_id(int) const { return local_id; }
  std::size_t get_local_range(int) const { return local_range; }
  std::size_t get_global_id(int) const { return group_id * local_range + local_id; }
  sub_group get_sub_group() const {
    const unsigned first = local_id / host::sub_group_width * host::sub_group_width;
    return {local_id / host::sub_group_width, local_id - first, std::min(local_range - first, host::sub_group_width)};
  }
};

// Every lane publishes a value; each computes its result once the whole sub-group has published. Collectives alternate
// two value buffers: a lane rewrites one only after the next collective's barrier, which every lane reaches after
// reading it.
template <typename Result> std::uint32_t exchange_lanes(const sub_group sg, const std::uint32_t value, Result result) {
  host::SubGroup& lanes = host::work_group->sub_groups[sg.index];
  auto& values = lanes.values[host::collectives++ % 2];
  values[sg.lane] = value;
  lanes.sync.arrive_and_wait();
  return result(values, sg.lane);
}
template <typename T, typename Op> T exclusive_scan_over_group(const sub_group sg, const T value, const Op op) {
  ++host::launch_scans;
  return exchange_lanes(sg, value, [op](const auto& values, const unsigned lane) {
    return std::accumulate(values.begin(), values.begin() + lane, T{}, op);
  });
}
template <typename T> T select_from_group(const sub_group sg, const T value, const unsigned source) {
  return exchange_lanes(sg, value, [source](const auto& values, unsigned) { return values[source]; });
}

template <typename T, memory_order, memory_scope, access::address_space> class atomic_ref {
public:
  explicit atomic_ref(T& value) : value_(value) {}
  T fetch_add(const T operand) const { return value_.fetch_add(operand, std::memory_order_relaxed); }
  T exchange(const T operand) const { return value_.exchange(operand, std::memory_order_relaxed); }

private:
  std::atomic_ref<T> value_;
};

class handler {
public:
  template <typename Name, typename Kernel> void single_task(const Kernel kernel) { kernel(); }
  // Local accessors share one 16-byte-aligned allocation per work-group.
  std::size_t reserve(const std::size_t bytes) {
    const std::size_t offset = (end_ + 15) & ~std::size_t{15};
    end_ = offset + bytes;
    requested_ += bytes;
    return offset;
  }
  template <typename Name, typename Kernel> void parallel_for(const nd_range<1> launch, const Kernel kernel) {
    host::launch_local_bytes = requested_;
    host::launch_scans = 0;
    // One thread per work-item runs the work-groups in turn. They share the local memory, so each work-group waits for
    // the last and starts from a fill pattern: nothing it did not write carries over.
    const auto size = static_cast<unsigned>(launch.local);
    host::WorkGroup work_group(size, end_);
    std::vector<std::thread> items;
    for (unsigned item = 0; item < size; ++item)
      items.emplace_back([&, item] {
        host::work_group = &work_group;
        for (std::size_t group_id = 0; group_id < launch.global / launch.local; ++group_id) {
          if (item == 0) std::fill(work_group.local.begin(), work_group.local.end(), std::byte{0xa5});
          work_group.barrier.arrive_and_wait();
          kernel(nd_item<1>{group_id, item, size});
          work_group.barrier.arrive_and_wait();
        }
      });
    for (std::thread& item : items) item.join();
  }

private:
  std::size_t end_ = 0, requested_ = 0;
};

// Model host write-back at buffer destruction for the bounded generation tests.
struct WriteOnly {};
struct NoInit {};
inline constexpr WriteOnly write_only{};
inline constexpr NoInit no_init{};
template <typename T> struct buffer {
  T* out;
  std::vector<T> data;
  buffer(T* dest, range<1> size) : out(dest), data(size.size) {}
  ~buffer() { std::copy(data.begin(), data.end(), out); }
};
template <typename T> struct accessor {
  buffer<T>& bytes;
  accessor(buffer<T>& b, handler&, WriteOnly, NoInit) : bytes(b) {}
  T& operator[](std::size_t i) const { return bytes.data.at(i); }
};

template <typename T, int Dimensions = 1> class local_accessor {
public:
  local_accessor(const range<1> size, handler& h) : offset_(h.reserve(size.size * sizeof(T))), size_(size.size) {}
  T& operator[](const std::size_t index) const {
    if (index >= size_) host::fail("local accessor index past its range");
    return reinterpret_cast<T*>(host::work_group->local.data() + offset_)[index];
  }

private:
  std::size_t offset_, size_;
};
template <typename T> class local_accessor<T, 0> {
public:
  explicit local_accessor(handler& h) : offset_(h.reserve(sizeof(T))) {}
  operator T&() const { return *reinterpret_cast<T*>(host::work_group->local.data() + offset_); }
  const local_accessor& operator=(const T& value) const {
    static_cast<T&>(*this) = value;
    return *this;
  }

private:
  std::size_t offset_;
};

class queue {
public:
  template <typename CommandGroup> event submit(const CommandGroup command_group) {
    handler h;
    command_group(h);
    return {};
  }
  template <typename Name, typename Kernel> event parallel_for(const nd_range<1> launch, const Kernel kernel) {
    handler h;
    h.parallel_for<Name>(launch, kernel);
    return {};
  }
  template <typename Name, typename Kernel> event parallel_for(const range<1> launch, const Kernel kernel) {
    for (std::size_t i = 0; i < launch.size; ++i) kernel(id<1>{i});
    return {};
  }
};
} // namespace sycl
