// Regression checks for Commit 3 fixes across HIP module cleanup, AdaptiveCpp OOM fallback draining,
// ZelHash stack bit-packing, Equihash queued slots, and 64-bit PearlHash stride indexing.

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using std::size_t;

#define MOM_SYCL_ADAPTIVECPP 1
#define MOM_TEST_HIPSYCL     1

namespace {

int g_active_modules = 0;
int g_unload_calls = 0;
int g_set_device_calls = 0;
int g_fail_load_at = 0;
int g_fail_get_fn_at = 0;
int g_load_calls = 0;
int g_get_fn_calls = 0;
int g_async_errors_queued = 0;
int g_async_errors_popped = 0;
int g_malloc_mode = 0; // 0: ok, 1: nullptr, 2: throw sycl::exception
int g_live_allocs = 0;
int g_wait_calls = 0;

} // namespace

// Mock HIP driver types/functions consumed by HipModule and amd-wmma load_module.
using hipDevice_t = int;
using hipModule_t = void*;
using hipFunction_t = void*;
using hipStream_t = void*;
using hipError_t = int;
constexpr hipError_t hipSuccess = 0;
constexpr hipError_t hipErrorNotFound = 500;

static hipError_t hipSetDevice(hipDevice_t dev) {
  ++g_set_device_calls;
  return dev >= 0 ? hipSuccess : 101;
}
static hipError_t hipModuleLoadData(hipModule_t* mod, const void* img) {
  ++g_load_calls;
  if (!img || (g_fail_load_at && g_load_calls == g_fail_load_at)) {
    *mod = nullptr;
    return 1;
  }
  ++g_active_modules;
  *mod = reinterpret_cast<hipModule_t>(0x1234);
  return hipSuccess;
}
static hipError_t hipModuleGetFunction(hipFunction_t* fn, hipModule_t mod, const char* name) {
  ++g_get_fn_calls;
  if (!mod || !name || (g_fail_get_fn_at && g_get_fn_calls == g_fail_get_fn_at)) {
    *fn = nullptr;
    return hipErrorNotFound;
  }
  *fn = reinterpret_cast<hipFunction_t>(0x5678);
  return hipSuccess;
}
static hipError_t hipModuleUnload(hipModule_t mod) {
  ++g_unload_calls;
  if (mod) --g_active_modules;
  return hipSuccess;
}
static hipError_t hipModuleLaunchKernel(hipFunction_t fn, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                        unsigned, hipStream_t, void**, void**) {
  return fn ? hipSuccess : 1;
}

#include "hip_module.inc"

struct MockWalaLoader {
#include "walahash_load_module.inc"
};
struct MockOctopusLoader {
#include "octopus_load_module.inc"
};

// Mock AdaptiveCpp error queue and minimal SYCL surface consumed by UsmPtr / MomQueuedSlotPair.
namespace hipsycl::rt::application {
struct ErrorQueue {
  template <typename Fn> void pop_each_error(Fn&& fn) {
    while (g_async_errors_queued > 0) {
      --g_async_errors_queued;
      ++g_async_errors_popped;
      fn(std::runtime_error("async oom"));
    }
  }
};
inline ErrorQueue& errors() {
  static ErrorQueue q;
  return q;
}
} // namespace hipsycl::rt::application

namespace sycl {
struct exception : std::runtime_error {
  using std::runtime_error::runtime_error;
};
struct device {};
struct event {
  int id = 0;
};
struct queue {
  device dev;
  const device& get_device() const { return dev; }
};
template <typename T> T* malloc_device(std::size_t n, queue&) {
  if (g_malloc_mode == 1) {
    ++g_async_errors_queued;
    return nullptr;
  }
  if (g_malloc_mode == 2) {
    ++g_async_errors_queued;
    throw exception("mock sycl OOM");
  }
  ++g_live_allocs;
  return new T[n ? n : 1];
}
template <typename T> T* malloc_shared(std::size_t n, queue& q) { return malloc_device<T>(n, q); }
template <typename T> void free(T* p, queue&) {
  if (p) {
    --g_live_allocs;
    delete[] p;
  }
}
} // namespace sycl

static void sycl_wait_and_throw(const sycl::event&, const sycl::device&) { ++g_wait_calls; }
inline std::optional<bool> mom_env_flag(const char*) { return std::nullopt; }

#include "usm.inc"
#include "usm_helpers.inc"

#include "equihash-core.h"

static void test_hip_module_leak_fixes() {
  const int image = 42;
  {
    HipModule m;
    m.set_device(0);
    g_active_modules = g_unload_calls = g_fail_load_at = g_fail_get_fn_at = g_load_calls = g_get_fn_calls = 0;
    g_fail_get_fn_at = 1;
    assert(!m.load(&image, "missing_kernel"));
    assert(!m && m.kernel() == nullptr);
    assert(g_active_modules == 0 && g_unload_calls == 1);

    g_fail_get_fn_at = 0;
    assert(m.load(&image, "good_kernel"));
    assert(static_cast<bool>(m) && m.launch(1, 64, nullptr, nullptr));
    assert(g_active_modules == 1);
  }
  assert(g_active_modules == 0 && g_unload_calls == 2);

  // Also test the standalone load_module copies used when hiprtc-api.h isn't included.
  hipModule_t mod = nullptr;
  hipFunction_t fn = nullptr;
  g_active_modules = g_unload_calls = g_load_calls = g_get_fn_calls = 0;
  g_fail_get_fn_at = 1;
  assert(!MockWalaLoader::load_module(0, mod, fn, &image, "wala"));
  assert(mod == nullptr && fn == nullptr && g_active_modules == 0 && g_unload_calls == 1);

  g_get_fn_calls = 0;
  g_fail_get_fn_at = 1;
  assert(!MockOctopusLoader::load_module(0, mod, fn, &image, "oct"));
  assert(mod == nullptr && fn == nullptr && g_active_modules == 0 && g_unload_calls == 2);
}

static void test_usm_try_alloc_drains_async_errors() {
  sycl::queue q;
  g_live_allocs = 0;

  g_malloc_mode = 1; // returns nullptr -> std::string throw caught
  g_async_errors_queued = g_async_errors_popped = 0;
  auto null_alloc = mom_usm_try_alloc<std::uint32_t>(q, 16, false);
  assert(!null_alloc && g_async_errors_queued == 0 && g_async_errors_popped == 1 && g_live_allocs == 0);

  g_malloc_mode = 2; // throws sycl::exception -> caught
  g_async_errors_queued = g_async_errors_popped = 0;
  auto exc_alloc = mom_usm_try_alloc<std::uint32_t>(q, 16, true);
  assert(!exc_alloc && g_async_errors_queued == 0 && g_async_errors_popped == 1 && g_live_allocs == 0);

  g_malloc_mode = 0;
  auto ok = mom_usm_try_alloc<std::uint32_t>(q, 8, false);
  assert(static_cast<bool>(ok) && g_live_allocs == 1);
  ok.reset();
  assert(g_live_allocs == 0);
}

namespace {
struct ZelSpec {
  static constexpr unsigned proof_indices = 16, index_bits = 26, solution_length = 52;
};
template <std::size_t N> struct Slot {
  bool allocated = false;
  std::uint8_t header[N]{};
  sycl::event done{};
  bool busy = false;
  bool ready() const noexcept { return allocated; }
};
} // namespace

static void test_zelhash_encode_and_queued_slots() {
  const std::array<std::uint32_t, 16> indices{0x0000001u, 0x0123456u, 0x2abcdefu, 0x3ffffffu, 0x0000000u, 0x1555555u,
                                              0x2aaaaaau, 0x3f0f0f0u, 0x0f0f0f0u, 0x1111111u, 0x2222222u, 0x3333333u,
                                              0x0444444u, 0x1888888u, 0x2ccccccu, 0x3fefefeu};
  std::array<std::uint8_t, 52> packed{};
  mom_equihash::encode_indices<16, 26, 52>(indices.data(), packed.data());
  std::array<std::uint32_t, 16> decoded{};
  mom_equihash::decode_indices<ZelSpec>(packed.data(), decoded.data());
  assert(decoded == indices);

  MomQueuedSlotPair<Slot<16>, 16> pair;
  int alloc_attempts = 0;
  // Simulate second slot failing initialization: first slot must be rolled back.
  assert(!pair.ensure([&](Slot<16>& s) {
    s.allocated = true;
    return ++alloc_attempts == 1;
  }));
  assert(!pair.slots[0].allocated && !pair.slots[1].allocated);
  assert(pair.ensure([&](Slot<16>& s) {
    s.allocated = true;
    return true;
  }));
  assert(pair.slots[0].ready() && pair.slots[1].ready());

  std::uint8_t hdr0[16]{1, 2, 3}, hdr1[16]{9, 8, 7};
  std::memcpy(pair.slots[0].header, hdr0, 16);
  std::memcpy(pair.slots[1].header, hdr1, 16);
  pair.slots[0].busy = true;
  assert(pair.find(hdr0) == 0 && pair.find(hdr1) == -1);
  pair.slots[1].busy = true;
  g_wait_calls = 0;
  pair.drain(sycl::device{});
  assert(!pair.busy(0) && !pair.busy(1) && g_wait_calls == 2);

  // Verify QueuedSolves predicts big-endian counter steps accurately for BeamHash III layout.
  struct FakeSession {
    MomQueuedSlotPair<Slot<44>, 44> q;
    std::vector<std::uint64_t> queued_nonces;
    struct Report {
      bool needs_rerun = false;
      std::uint64_t nonce = 0;
    };
    int queued_slot(const std::uint8_t* const h) const { return q.find(h); }
    bool slot_busy(const int s) const { return q.busy(s); }
    void queue_solve(const int s, const std::uint8_t* const h) {
      std::memcpy(q.slots[s].header, h, 44);
      q.slots[s].busy = true;
      queued_nonces.push_back(mom_equihash::QueuedSolves<44, 32, true>::read_u64(h + 32));
    }
    void drop_solve(const int s) { q.drop(s, sycl::device{}); }
    Report take_solve(const int s) {
      const auto n = mom_equihash::QueuedSolves<44, 32, true>::read_u64(q.slots[s].header + 32);
      drop_solve(s);
      return {false, n};
    }
  };
  FakeSession session;
  mom_equihash::QueuedSolves<44, 32, true> scheduler;
  std::uint8_t h1[44]{}, h2[44]{};
  mom_equihash::QueuedSolves<44, 32, true>::write_u64(h1 + 32, 100);
  mom_equihash::QueuedSolves<44, 32, true>::write_u64(h2 + 32, 107);
  auto r1 = scheduler.run(session, h1, 100, [](const auto*) { return FakeSession::Report{}; });
  assert(r1.nonce == 100 && session.queued_nonces.size() == 2 && session.queued_nonces[1] == 101);
  // Mispredicted step -> next call notices step=7 and predicts 114.
  auto r2 = scheduler.run(session, h2, 107, [](const auto*) { return FakeSession::Report{}; });
  assert(r2.nonce == 107 && session.queued_nonces.back() == 114);
}

static void test_pearlhash_stride_size_t() {
  struct Axis {
    uint32_t component(uint32_t i) const { return i; }
  };
  struct {
    Axis proof_rows, proof_cols;
  } B;
  constexpr uint32_t rowBase = 1u << 22, colBase = 1u << 22;
  constexpr int ER = 4, EC = 4, r0 = 0, c0 = 0, k4 = 2048;
#include "pearlhash_offsets.inc"
  assert(a_offset[0] == (size_t{1} << 33));
  assert(b_offset[0] == (size_t{1} << 33));
}

int main() {
  test_hip_module_leak_fixes();
  test_usm_try_alloc_drains_async_errors();
  test_zelhash_encode_and_queued_slots();
  test_pearlhash_stride_size_t();
  std::puts("Commit 3 regression tests passed");
  return 0;
}
