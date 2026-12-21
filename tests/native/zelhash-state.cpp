// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../sycl/equihash-pow.h"

static unsigned assertions = 0;
static void require(bool value, const char* label) {
  ++assertions;
  if (value) return;
  std::fprintf(stderr, "ZelHash state regression: %s\n", label);
  std::abort();
}
static std::map<void*, size_t> live;
static unsigned allocations = 0, fail_allocation = 0;
static bool throw_allocation = false, fail_wait = false, fail_memset = false;
namespace sycl {
namespace info::device {
struct global_mem_size {};
struct max_mem_alloc_size {};
struct global_mem_cache_size {};
struct max_compute_units {};
} // namespace info::device
namespace property::queue {
struct in_order {};
} // namespace property::queue
struct property_list {
  template <class T> property_list(T) {}
};
struct device {
  uint64_t memory = 16ull << 30, max_allocation = 4ull << 30;
  bool compact = false;
  int sm = 0;
  size_t shared_memory = 0;
  uint64_t l2 = 32ull << 20, sms = 36;
  bool is_cpu() const { return false; }
  template <class Info> uint64_t get_info() const {
    if constexpr (std::is_same_v<Info, info::device::global_mem_size>) return memory;
    else if constexpr (std::is_same_v<Info, info::device::global_mem_cache_size>) return l2;
    else if constexpr (std::is_same_v<Info, info::device::max_compute_units>) return sms;
    else return max_allocation;
  }
};
struct event {};
struct queue {
  device d;
  queue(device selected, property_list) : d(selected) {}
  void wait_and_throw() {
    if (fail_wait) throw std::runtime_error("wait failure");
  }
  event memset(void*, int, size_t) {
    if (fail_memset) throw std::runtime_error("memset failure");
    return {};
  }
};
template <class T> T* malloc_shared(size_t count, queue&) {
  ++allocations;
  if (allocations == fail_allocation) {
    if (throw_allocation) throw std::runtime_error("allocation failure");
    return nullptr;
  }
  // The boundary records production sizes but allocates only bookkeeping bytes, never GPU arenas.
  void* result = std::malloc(16);
  require(result != nullptr, "fixture allocator");
  live.emplace(result, count * sizeof(T));
  return static_cast<T*>(result);
}
template <class T> T* malloc_device(size_t count, queue& q) { return malloc_shared<T>(count, q); }
template <class T> void free(T* pointer, queue&) {
  require(live.erase(pointer) == 1, "each allocation released exactly once");
  std::free(pointer);
}
} // namespace sycl
static sycl::device configured;
static sycl::device get_dev(const std::string&) { return configured; }
static bool mom_is_cuda(const sycl::device& d) { return d.compact; }
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
namespace mom::nvidia {
static int compute_capability(const sycl::device& d) { return d.sm; }
} // namespace mom::nvidia
#endif
#if defined(MOM_SYCL_HAS_CUDA)
static bool sycl_local_memory_fits(const sycl::device& d, size_t bytes) { return bytes <= d.shared_memory; }
#endif
static bool mom_is_hip(const sycl::device&) { return false; }
static bool mom_has_usm_device(const sycl::device&) { return true; }
static bool mom_has_usm_shared(const sycl::device&) { return true; }
#include "usm_policy.inc"
template <class F> static void sycl_cleanup_noexcept(const char*, F action) noexcept {
  try {
    action();
  } catch (...) {}
}
static void sycl_wait_and_throw(sycl::event, const sycl::device&) {
  if (fail_memset) throw std::runtime_error("event failure");
}
#include "ulong_parser.inc"
// The fixture never requests uncompressed Intel allocations (sycl/intel-uncompressed.inc).
inline void* mom_intel_alloc_uncompressed(sycl::queue&, std::size_t) { return nullptr; }
inline bool mom_intel_free_uncompressed(void*) noexcept { return false; }
#include "usm_ptr.inc"
namespace mom_zelhash {
#include "zelhash_layout_math.inc"
struct EqCandidateRef {
  uint32_t bucket, slot_a, slot_b;
};
struct EqCandidate {
  uint32_t leaves[1u << K];
};
#include "zelhash_state.inc"
} // namespace mom_zelhash
using namespace mom_zelhash;

static void reset_failure(unsigned fail = 0, bool throws = false) {
  allocations = 0;
  fail_allocation = fail;
  throw_allocation = throws;
  fail_memset = false;
  fail_wait = false;
}
static bool entry_rejects(const uint8_t* input, uint8_t* output, const uint8_t* target, unsigned input_size,
                          unsigned intensity, bool is_test, bool is_benchmark) {
  try {
    mom_equihash::pow::require_entry("zelhash", input, input_size, HEADER_LEN, output, target, intensity, is_test,
                                     is_benchmark);
    return false;
  } catch (const std::string&) { return true; }
}

static void test_entry() {
  uint8_t bytes[140] = {};
  for (bool test : {false, true})
    for (bool bench : {false, true}) {
      require(!entry_rejects(bytes, bytes, bytes, 140, 1, test, bench), "valid entry accepted");
      require(entry_rejects(nullptr, bytes, bytes, 140, 1, test, bench), "null input rejected");
      require(entry_rejects(bytes, nullptr, bytes, 140, 1, test, bench), "null output rejected");
      require(entry_rejects(bytes, bytes, nullptr, 140, 1, test, bench) == (!test && !bench), "target contract");
      for (unsigned size : {0u, 139u, 141u, UINT32_MAX})
        require(entry_rejects(bytes, bytes, bytes, size, 1, test, bench), "exact header length");
      for (unsigned intensity : {0u, 2u, UINT32_MAX})
        require(entry_rejects(bytes, bytes, bytes, 140, intensity, test, bench), "single-solve intensity");
    }
}

static void test_capacity() {
  unsetenv("MOM_ZELHASH_SLOTS");
  const unsigned mean = ceil_div_u64(NUM_ENTRIES, NBUCKETS);
  const unsigned minimum = round_up(mean + ceil_sqrt(mean), 16);
  require(MIN_SLOTS == minimum, "minimum is mean plus one deviation");
  sycl::device d;
  require(zelhash_slot_capacity(d) == MAX_SLOTS, "large-device capacity");
  require(zelhash_configured_slots(d) == MAX_SLOTS, "automatic workload capacity");
  const uint64_t bytes_per_slot = uint64_t(NBUCKETS) * level_u32(0, false) * 4;
  d.max_allocation = bytes_per_slot * minimum;
  require(zelhash_slot_capacity(d) == minimum, "exact allocation minimum");
  d.max_allocation = bytes_per_slot * minimum - 1;
  // Discovery calls zelhash_slot_capacity without a try block; it must skip, not throw.
  require(zelhash_slot_capacity(d) == 0, "below allocation minimum skipped by discovery");
  bool rejected = false;
  try {
    (void)zelhash_configured_slots(d);
  } catch (const std::string&) { rejected = true; }
  require(rejected, "below allocation minimum rejected by the workload");
  d = {};
  for (const char* value : {"junk", "1x", "0", "-1", "999999999999999999999999999999999999", "1"}) {
    setenv("MOM_ZELHASH_SLOTS", value, 1);
    require(zelhash_slot_capacity(d) == MAX_SLOTS, "invalid override leaves discovery intact");
    rejected = false;
    try {
      (void)zelhash_configured_slots(d);
    } catch (const std::string&) { rejected = true; }
    require(rejected && allocations == 0 && live.empty(),
            "malformed or out-of-range capacity rejected without allocation");
  }
  const std::string valid = std::to_string(minimum);
  setenv("MOM_ZELHASH_SLOTS", valid.c_str(), 1);
  require(zelhash_configured_slots(d) == minimum, "minimum override");
  const std::string whitespace = " " + valid;
  setenv("MOM_ZELHASH_SLOTS", whitespace.c_str(), 1);
  rejected = false;
  try {
    (void)zelhash_configured_slots(d);
  } catch (const std::string&) { rejected = true; }
  require(rejected && allocations == 0 && live.empty(), "leading whitespace rejected without allocation");
  unsetenv("MOM_ZELHASH_SLOTS");
}

static void test_lifetime() {
#if defined(MOM_ZELHASH_CUDA_TILES)
  // plain, compact, compact with the packed level 2 (DPC++: SM 12.0's direct rounds; AdaptiveCpp: SM 6.1's tiled rounds)
  constexpr unsigned layouts = 3;
#else
  constexpr unsigned layouts = 2;
#endif
  for (unsigned layout = 0; layout < layouts; ++layout) {
    configured = {};
    configured.compact = layout != 0;
#if defined(MOM_SYCL_HAS_CUDA)
    if (layout == 2) {
      configured.sm = 120;
      configured.shared_memory = CUDA_DIRECT_MAX_BYTES;
    }
#elif defined(MOM_ZELHASH_CUDA_TILES)
    if (layout == 2) configured.sm = 61;
#endif
    unsigned arena_attempts = 0;
    {
      reset_failure();
      State state("fixture");
      state.ensure_io();
      require(live.size() == 3, "three actual I/O allocations");
      allocations = 0;
      state.ensure_arenas(false);
      arena_attempts = allocations;
      require(state.arenas_built, "arenas marked complete after retirement");
#if defined(MOM_ZELHASH_CUDA_TILES)
      // The packed layout keeps level 2 in eight bytes per slot and adds round 1's parent tags and counter rows.
      require(state.packed_l2 == (layout == 2), "packed layout under test");
#if defined(MOM_SYCL_HAS_CUDA)
      require(state.cuda_direct == (layout == 2), "direct layout under test");
#else
      require(state.two_passes == (layout == 2), "two-pass rounds with the packed tiled layout");
#endif
      const size_t slots = static_cast<size_t>(NBUCKETS) * state.slot_capacity;
      uint32_t* const level2 = state.level[2];
      require(live.at(level2) == slots * (state.packed_l2 ? 2u : level_u32(2, state.gpu_compact)) * sizeof(uint32_t),
              "level-2 arena bytes");
      if (state.packed_l2) {
        uint32_t* const tags = state.parent_tags;
        uint16_t* const snap = state.parent_snap;
        require(live.at(tags) == static_cast<size_t>(NBUCKETS) * PARENT_TAG_WORDS * sizeof(uint32_t),
                "one tag bitmap per group");
        require(live.at(snap) == static_cast<size_t>(PARENT_SNAP_ROWS) * NBUCKETS * sizeof(uint16_t),
                "one counter row per PARENT_SNAP groups");
      } else require(!state.parent_tags && !state.parent_snap, "parent tags only in the packed layout");
#endif
      const unsigned old_allocations = allocations;
      state.ensure_arenas(false);
      require(allocations == old_allocations, "successful state reused");
    }
    require(live.empty(), "normal destructor releases all");
    for (bool throws : {false, true})
      for (unsigned fail = 1; fail <= 3; ++fail) {
        reset_failure(fail, throws);
        State state("fixture");
        bool rejected = false;
        try {
          state.ensure_io();
        } catch (...) { rejected = true; }
        require(rejected && live.empty(), "partial I/O is failure-atomic");
        require(!state.base_h && !state.base_pending && !state.rows, "I/O pointers reset");
        reset_failure();
        state.ensure_io();
        require(live.size() == 3, "I/O retry succeeds");
      }
    require(live.empty(), "I/O retry teardown");
    for (bool throws : {false, true})
      for (unsigned fail = 1; fail <= arena_attempts; ++fail) {
        reset_failure();
        State state("fixture");
        state.ensure_io();
        reset_failure(fail, throws);
        bool rejected = false;
        try {
          state.ensure_arenas(false);
        } catch (...) { rejected = true; }
        require(rejected && live.size() == 3 && !state.arenas_built, "partial arenas failure-atomic; I/O preserved");
        for (const auto& pointer : state.level) require(!pointer, "level pointer reset");
        require(!state.l0_index && !state.nslots && !state.ref && !state.ref_count && !state.cand && !state.cand_count,
                "arena pointers reset");
#if defined(MOM_ZELHASH_CUDA_TILES)
        require(!state.parent_tags && !state.parent_snap, "parent-tag pointers reset");
#endif
        reset_failure();
        state.ensure_arenas(false);
        require(state.arenas_built, "arena retry succeeds");
      }
    require(live.empty(), "arena retry teardown");
    {
      reset_failure();
      State state("fixture");
      state.ensure_io();
      fail_memset = true;
      bool rejected = false;
      try {
        state.ensure_arenas(false);
      } catch (...) { rejected = true; }
      require(rejected && live.size() == 3 && !state.arenas_built, "retirement failure releases arenas");
      reset_failure();
      state.ensure_arenas(false);
    }
    require(live.empty(), "retirement retry teardown");
    {
      reset_failure();
      State state("fixture");
      state.ensure_io();
      state.ensure_arenas(false);
      fail_wait = true;
    }
    require(live.empty(), "destructor releases even when wait throws");
    reset_failure();
  }
}

int main() {
  test_entry();
  test_capacity();
#if defined(MOM_SYCL_HAS_CUDA)
  configured.compact = true;
  configured.sm = 120;
  configured.shared_memory = CUDA_DIRECT_MAX_BYTES - 1;
  require(!State("fixture").cuda_direct, "direct round shared-memory floor");
  ++configured.shared_memory;
  require(State("fixture").cuda_direct, "direct rounds fit the tuned architecture");
  require(!State("fixture").cuda_tiled_r0, "SM 12.0 runs every round direct");
  configured.l2 = 3ull << 20;
  require(!State("fixture").cuda_tiled_r1, "SM 12.0 keeps the direct round 1 at any L2 size");
  for (const int sm : {86, 89}) {
    configured.sm = sm;
    configured.l2 = 32ull << 20;
    configured.sms = 34;
    require(State("fixture").cuda_direct && State("fixture").cuda_tiled_r0, "SM 8.6 and 8.9 keep the tiled round 0");
    require(!State("fixture").cuda_tiled_r1, "a 32 MiB L2 holds the round-1 buckets in flight");
    configured.l2 = 3ull << 20;
    configured.sms = 28;
    require(State("fixture").cuda_tiled_r1, "a 3 MiB L2 under 28 SMs of buckets takes the tiled round 1");
  }
  configured.l2 = 32ull << 20;
  configured.sms = 36;
  configured.sm = 75;
  require(!State("fixture").cuda_direct, "retain tiled rounds on other architectures");
#elif defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  configured.compact = true;
  for (const int sm : {61, 70}) {
    configured.sm = sm;
    const State state("fixture");
    require(state.packed_l2 && state.two_passes, "SM 6.1 and 7.0 pack level 2 and run two passes");
  }
  configured.sm = 75;
  {
    const State state("fixture");
    require(state.packed_l2 && !state.two_passes, "SM 7.5 packs level 2 in one pass");
  }
  for (const int sm : {0, 52, 60, 80, 86, 89, 120}) {
    configured.sm = sm;
    const State state("fixture");
    require(!state.packed_l2 && !state.two_passes, "other architectures keep the 16-byte level 2 in one pass");
  }
  configured.compact = false;
  configured.sm = 61;
  require(!State("fixture").packed_l2, "only CUDA devices pack level 2");
#endif
  test_lifetime();
  std::printf("ZelHash source-bound CPU entry/capacity/lifetime passed: %u assertions\n", assertions);
}
