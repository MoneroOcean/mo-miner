// Host stand-in for the SYCL subset sycl/equihash-sycl.h and sycl/qpow/qpow.cpp use, shared by the partition-plan tests
// and the QPoW segment test (their build puts an empty sycl/sycl.hpp on the include path). Every work-item of a
// work-group runs on its own thread, so work-group barriers and the 32-lane sub-group collectives of NVIDIA hardware
// synchronize for real. A local accessor aborts on any index past its range.
#pragma once

#include "sycl-types.h"

#include <atomic>
#include "test-threads.h"
#include <deque>
#include <numeric>
#if defined(__linux__) && !defined(MOM_HOST_SYCL_DROP_ON_RETURN)
#include <pthread.h>
#endif

namespace host {
constexpr unsigned sub_group_width = 32;

[[noreturn]] inline void fail(const char* const message) {
  static std::mutex first;
  first.lock();
  std::fprintf(stderr, "FAIL: %s\n", message);
  std::abort();
}
[[noreturn]] inline void fail(const std::string& message) { fail(message.c_str()); }
inline void require(const bool condition, const char* const message) {
  if (!condition) fail(message);
}

#if defined(__linux__) && !defined(MOM_HOST_SYCL_DROP_ON_RETURN)
// The fixed-size host groups can use the native blocking barrier directly.
class GroupBarrier {
  pthread_barrier_t barrier;

public:
  explicit GroupBarrier(unsigned size) {
    if (pthread_barrier_init(&barrier, nullptr, size)) fail("barrier initialization failed");
  }
  GroupBarrier(const GroupBarrier&) = delete;
  GroupBarrier& operator=(const GroupBarrier&) = delete;
  ~GroupBarrier() { pthread_barrier_destroy(&barrier); }
  void arrive_and_wait() { pthread_barrier_wait(&barrier); }
};
#else
using GroupBarrier = test::Barrier;
#endif

struct SubGroup {
  explicit SubGroup(const unsigned lanes) : sync(lanes) {}
  GroupBarrier sync;
  std::array<std::array<std::uint64_t, sub_group_width>, 2> values{};
  std::array<std::array<std::uint32_t, sub_group_width>, 2> stamps{};
};

struct WorkGroup {
  WorkGroup(const unsigned size, const std::size_t local_bytes) : barrier(size), local(local_bytes, std::byte{0xa5}) {
    for (unsigned first = 0; first < size; first += sub_group_width)
      sub_groups.emplace_back(std::min(size - first, sub_group_width));
  }
  GroupBarrier barrier;
  std::deque<SubGroup> sub_groups; // barriers cannot move
  std::vector<std::byte> local;
};
inline thread_local WorkGroup* work_group = nullptr;
inline thread_local unsigned collectives = 0; // this work-item's sub-group collectives so far

// The last nd_range launch's local memory, sub-group scans and kernel tag tell the plans' kernels apart.
inline std::size_t launch_local_bytes = 0;
inline std::atomic<unsigned> launch_scans{0};
template <typename Name> inline char kernel_tag;
inline const char* last_kernel = nullptr;
} // namespace host

namespace sycl {
struct event {};
struct device {
  int sm = 0;
};
struct alignas(16) uint4 {
  uint4(std::uint32_t x, std::uint32_t y, std::uint32_t z, std::uint32_t w) : words{x, y, z, w} {}
  std::uint32_t words[4];
};
template <typename T, int N> struct vec {
  T values[N];
  T& operator[](const int index) { return values[index]; }
  const T& operator[](const int index) const { return values[index]; }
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
  std::array<unsigned, 1> get_local_id() const { return {lane}; }
};

template <int Dimensions = 1> struct nd_item {
  std::size_t group_id;
  unsigned local_id, local_range;
  std::size_t get_group(int) const { return group_id; }
  sycl::group get_group() const { return {}; }
  std::size_t get_local_id(int) const { return local_id; }
  std::size_t get_local_range(int) const { return local_range; }
  std::size_t get_global_id(int) const { return group_id * local_range + local_id; }
  void barrier(access::fence_space) const { host::work_group->barrier.arrive_and_wait(); }
  sub_group get_sub_group() const {
    const unsigned first = local_id / host::sub_group_width * host::sub_group_width;
    return {local_id / host::sub_group_width, local_id - first, std::min(local_range - first, host::sub_group_width)};
  }
};

// Every lane publishes a value; each computes its result once the whole sub-group has published. Collectives alternate
// two value buffers: a lane rewrites one only after the next collective's barrier, which every lane reaches after
// reading it.
template <typename T, typename Result> T exchange_lanes(const sub_group sg, const T value, Result result) {
  host::SubGroup& lanes = host::work_group->sub_groups[sg.index];
  const std::uint32_t collective = ++host::collectives;
  const unsigned slot = collective % 2;
  auto& values = lanes.values[slot];
  auto& stamps = lanes.stamps[slot];
  values[sg.lane] = static_cast<std::uint64_t>(value);
  stamps[sg.lane] = collective;
  lanes.sync.arrive_and_wait();
  return result(values, stamps, collective, sg.lane);
}
template <typename T, typename Op> T exclusive_scan_over_group(const sub_group sg, const T value, const Op op) {
  ++host::launch_scans;
  return exchange_lanes(sg, value, [op](const auto& values, const auto&, std::uint32_t, const unsigned lane) {
    T acc{};
    for (unsigned i = 0; i < lane; ++i) acc = op(acc, static_cast<T>(values[i]));
    return acc;
  });
}
template <typename T> T select_from_group(const sub_group sg, const T value, const unsigned source) {
  return exchange_lanes(sg, value,
                        [sg, source](const auto& values, const auto& stamps, const std::uint32_t collective, unsigned) {
    if (source >= sg.size || stamps[source] != collective) host::fail("shuffle from a lane that took no part");
    return static_cast<T>(values[source]);
  });
}

template <typename T, memory_order, memory_scope, access::address_space> class atomic_ref {
public:
  explicit atomic_ref(T& value) : value_(value) {}
  T load() const { return value_.load(std::memory_order_relaxed); }
  void store(const T operand) const { value_.store(operand, std::memory_order_relaxed); }
  T fetch_add(const T operand) const { return value_.fetch_add(operand, std::memory_order_relaxed); }
  T fetch_or(const T operand) const { return value_.fetch_or(operand, std::memory_order_relaxed); }
  T exchange(const T operand) const { return value_.exchange(operand, std::memory_order_relaxed); }
  bool compare_exchange_strong(T& expected, const T desired) const {
    return value_.compare_exchange_strong(expected, desired, std::memory_order_relaxed);
  }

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
  template <typename Name, typename Kernel> void parallel_for(const nd_range<1> launch, const Kernel& kernel) {
    host::last_kernel = &host::kernel_tag<Name>;
    host::launch_local_bytes = requested_;
    host::launch_scans = 0;
    if (launch.local == 0 || launch.global % launch.local) host::fail("work-groups do not tile the range");
    const auto size = static_cast<unsigned>(launch.local);
    const std::size_t groups = launch.global / launch.local;
    const auto run_items = [&](auto run) {
      host::WorkGroup group(size, end_);
      test::run_threads(size, [&](unsigned item) {
        host::work_group = &group;
        host::collectives = 0;
        run(group, item);
      });
    };
#ifdef MOM_HOST_SYCL_DROP_ON_RETURN
    // A returning lane leaves both barriers permanently, so each group needs fresh threads and barriers.
    for (std::size_t group_id = 0; group_id < groups; ++group_id)
      run_items([&](host::WorkGroup& group, unsigned item) {
        kernel(nd_item<1>{group_id, item, size});
        group.sub_groups[item / host::sub_group_width].sync.arrive_and_drop();
        group.barrier.arrive_and_drop();
      });
#else
    // Reuse threads across groups, resetting local memory between the two group barriers.
    run_items([&](host::WorkGroup& group, unsigned item) {
      for (std::size_t group_id = 0; group_id < groups; ++group_id) {
        if (item == 0) std::fill(group.local.begin(), group.local.end(), std::byte{0xa5});
        group.barrier.arrive_and_wait();
        kernel(nd_item<1>{group_id, item, size});
        group.barrier.arrive_and_wait();
      }
    });
#endif
  }
  template <typename Kernel> void parallel_for(const nd_range<1> launch, const Kernel& kernel) {
    parallel_for<void>(launch, kernel);
  }
  template <typename Properties, typename Kernel>
  void parallel_for(const nd_range<1> launch, const Properties&, const Kernel& kernel) {
    parallel_for<void>(launch, kernel);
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

class queue : public host::ImmediateTransfers<event> {
public:
  queue() = default;
  explicit queue(const int sm) : device_{sm} {}
  device get_device() const { return device_; }
  template <typename CommandGroup> event submit(const CommandGroup& command_group) {
    handler h;
    command_group(h);
    return {};
  }
  template <typename Name, typename Kernel> event parallel_for(const nd_range<1> launch, const Kernel& kernel) {
    handler h;
    h.parallel_for<Name>(launch, kernel);
    return {};
  }
  template <typename Name, typename Kernel> event parallel_for(const range<1> launch, const Kernel& kernel) {
    for (std::size_t i = 0; i < launch.size; ++i) kernel(id<1>{i});
    return {};
  }

private:
  device device_{};
};

namespace ext::intel::experimental {
template <unsigned Size> struct grf_size_key {};
template <unsigned Size> inline constexpr grf_size_key<Size> grf_size{};
} // namespace ext::intel::experimental
namespace ext::oneapi::experimental {
struct properties {
  template <typename... Properties> properties(Properties...) {}
};
} // namespace ext::oneapi::experimental
} // namespace sycl
