// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

// The ProgPoW period bundle cache and the AdaptiveCpp CUDA worker's search form, built from the production sources
// without a SYCL runtime:
// - the bundle cache (state.inc ensure_period_bundle) rebuilds whenever the baked content changes: the DAG size at one
//   period, or the variant at one period (Zano and Epic Cash differ only in the math numbering), and adopts the
//   prefetched next period;
// - the gate (state.inc kawpow_form) selects the architecture's unroll, guard, cold-word and streaming flags for
//   32-register programs. MeowPoW, unknown SMs, HIP and MOM_KAWPOW_ACPP_OVERLAP=0 keep the stock form.
//   MOM_KAWPOW_FORM sets any flags on any NVIDIA card and program, and rejects other values.
// - the work-group policy preserves MeowPoW's 256-thread groups on SM 7.0 and 8.6. The cached prefix of the DAG
//   fits in 32-bit lane offsets even with the largest L2 override.
// - every form of device.inc kawpow_search_form (each flag combination, with or without `never`) gives the stock
//   search's digests for all three program shapes, and its two guards per round run only when they are on and `never`
//   is true. The evict-first load itself is device-only (target reflection); here it is the plain load.
// Each work-item is its own team here (the sub-group mocks return the caller's value). That is not ProgPoW's 16-lane
// exchange, but both forms see the same one, so equal digests show that the form changes no value; the hash vectors
// on the board cover the real exchange.
// - the local-memory exchange (device.inc KawpowSlmExchange::offset) hands every lane its round's offset when the lane
//   group runs as two 8-wide sub-groups and the first one reaches the next round before the second one has read.
#include <chrono>
#include <random>
#define MOM_TEST_CUSTOM_DEVICE
#include "fault-harness.h"
#include "test-threads.h"

static unsigned fences = 0;

namespace sycl {
inline void atomic_fence(memory_order, memory_scope) { ++fences; }
struct sub_group {};
// The local-memory exchange test runs one work-item per thread and installs a real work-group barrier here.
inline void (*barrier_hook)() = nullptr;
template <int Dimensions> struct nd_item {
  void barrier(access::fence_space) const {
    if (barrier_hook) barrier_hook();
  }
};
struct device {
  bool cuda;
  int sm; // what mom::nvidia::compute_capability reports; 0 = unknown
  unsigned units = 48;
  uint64_t cache_bytes = 0;
  bool cpu = false;
  bool is_cpu() const { return cpu; }
  template <typename Property> auto get_info() const {
    assert(cuda);
    if constexpr (std::is_same_v<Property, info::device::max_compute_units>) return units;
    else {
      static_assert(std::is_same_v<Property, info::device::global_mem_cache_size>);
      return cache_bytes;
    }
  }
};
} // namespace sycl

inline uint32_t mom_select_from_group(const sycl::sub_group&, const uint32_t value, uint32_t) { return value; }
inline uint32_t mom_shift_group_left(const sycl::sub_group&, const uint32_t value, uint32_t) { return value; }
inline bool mom_is_cuda(const sycl::device& device) { return device.cuda; }
namespace mom::nvidia {
inline int compute_capability(const sycl::device& device) { return device.sm; }
#include "stream_dag.inc"
} // namespace mom::nvidia

#include "fast_mod.inc"
#include "env_flag.inc"
#include "../../sycl/kawpow/epoch.h"

namespace mom_kawpow {
#include "../../sycl/kawpow/program.inc"
#include "overlap_gate.inc"
} // namespace mom_kawpow
using namespace mom_kawpow;

static void test_gate() {
  const sycl::device cuda{true, 70}, turing{true, 75}, pascal{true, 61}, ampere{true, 86}, blackwell{true, 120},
      unknown{true, 0}, hip{false, 75};
  constexpr unsigned unroll = KAWPOW_FORM_UNROLL, guard = KAWPOW_FORM_GUARD, cold = KAWPOW_FORM_COLD,
                     stream = KAWPOW_FORM_STREAM;
  unsetenv("MOM_KAWPOW_ACPP_OVERLAP");
  unsetenv("MOM_KAWPOW_FORM");
  // The 32-register programs: SM 7.0 (Tesla V100) streams its DAG loads, SM 7.x keeps cold words (GTX 1080 Ti with
  // them: -6.4%), SM 6.1 takes the unrolled and guarded form alone. SM 8.0 and newer stream without guards.
  for (const KawpowVariant* const variant :
       {&KAWPOW_VARIANT, &FIROPOW_VARIANT, &EVRPROGPOW_VARIANT, &PROGPOWZ_VARIANT, &PROGPOW_VARIANT}) {
    assert(kawpow_form(cuda, variant->regs) == (unroll | guard | cold | stream));
    assert(kawpow_form(turing, variant->regs) == (unroll | guard | cold));
    assert(kawpow_form(pascal, variant->regs) == (unroll | guard));
    for (const auto& dev : {sycl::device{true, 80}, ampere, blackwell})
      assert(kawpow_form(dev, variant->regs) == (unroll | cold | stream));
  }
  // The stock form: MeowPoW's 16-register program, SM 6.0 and older, an unknown SM, a HIP device.
  for (auto dev : {cuda, pascal, ampere, blackwell}) assert(kawpow_form(dev, MEOWPOW_VARIANT.regs) == 0);
  for (auto dev : {sycl::device{true, 60}, sycl::device{true, 52}, unknown, hip})
    assert(kawpow_form(dev, KAWPOW_VARIANT.regs) == 0);
  setenv("MOM_KAWPOW_ACPP_OVERLAP", "0", 1);
  assert(kawpow_form(cuda, KAWPOW_VARIANT.regs) == 0 && kawpow_form(pascal, KAWPOW_VARIANT.regs) == 0);
  setenv("MOM_KAWPOW_ACPP_OVERLAP", "1", 1);
  assert(kawpow_form(cuda, KAWPOW_VARIANT.regs) == (unroll | guard | cold | stream));
  assert(kawpow_form(cuda, MEOWPOW_VARIANT.regs) == 0);
  unsetenv("MOM_KAWPOW_ACPP_OVERLAP");

  // MOM_KAWPOW_FORM sets every flag on any NVIDIA card and program, over the defaults and MOM_KAWPOW_ACPP_OVERLAP.
  for (unsigned bits = 0; bits < 16; ++bits) {
    const std::string value = std::to_string(bits);
    setenv("MOM_KAWPOW_FORM", value.c_str(), 1);
    for (const sycl::device& device : {cuda, turing, pascal, ampere, blackwell, unknown, sycl::device{true, 52}}) {
      assert(kawpow_form(device, KAWPOW_VARIANT.regs) == bits);
      assert(kawpow_form(device, MEOWPOW_VARIANT.regs) == bits);
    }
    assert(kawpow_form(hip, KAWPOW_VARIANT.regs) == 0); // never a HIP device
  }
  setenv("MOM_KAWPOW_ACPP_OVERLAP", "0", 1);
  setenv("MOM_KAWPOW_FORM", "3", 1);
  assert(kawpow_form(cuda, KAWPOW_VARIANT.regs) == (unroll | guard));
  unsetenv("MOM_KAWPOW_ACPP_OVERLAP");
  // A value that is no form fails the search instead of silently running the default.
  for (const char* const invalid : {"16", "-1", "-0", "3x", "x", " 3", "0x3", "99999999999999999999"}) {
    setenv("MOM_KAWPOW_FORM", invalid, 1);
    assert(test::throws<std::string>([&] { (void)kawpow_form(cuda, KAWPOW_VARIANT.regs); }));
  }
  setenv("MOM_KAWPOW_FORM", "", 1); // empty: the defaults
  assert(kawpow_form(cuda, KAWPOW_VARIANT.regs) == (unroll | guard | cold | stream));
  unsetenv("MOM_KAWPOW_FORM");
}

static void test_workgroups() {
  sycl::device cpu{false, 0};
  cpu.cpu = true;
  for (const unsigned regs : {KAWPOW_REGS, MEOWPOW_REGS}) {
    assert(kawpow_default_workgroup(cpu, regs) == 128);
    assert(kawpow_default_workgroup({false, 70}, regs) == 256); // HIP never takes CUDA's width policy
    for (const int sm : {0, 61, 70, 75, 80, 86, 89, 120}) {
      for (const unsigned units : {36u, 47u, 48u, 60u}) {
        const sycl::device device{true, sm, units};
#if defined(_WIN32)
        assert(kawpow_default_workgroup(device, regs) == 256);
#else
        const bool meow = regs == MEOWPOW_REGS && (sm == 70 || sm == 86), compact = sm >= 80 && units < 48;
        assert(kawpow_default_workgroup(device, regs) == (meow || compact ? 256u : 128u));
#endif
      }
    }
  }
}

static void test_kept_pages() {
  constexpr uint32_t mib = 1u << 20;
  const sycl::device device{true, 120, 36, 32 * mib};
  unsetenv("MOM_KAWPOW_L2_KEEP_MIB");
  assert(kawpow_l2_keep_pages(device) == 24 * mib / 256);
  assert(kawpow_l2_keep_pages({true, 86, 28, 3 * mib}) == 9 * mib / 4 / 256);
  assert(kawpow_l2_keep_pages({true, 70}) == 0);
  const auto check = [&](const char* value, uint32_t pages) {
    setenv("MOM_KAWPOW_L2_KEEP_MIB", value, 1);
    assert(kawpow_l2_keep_pages(device) == pages);
  };
  check("0", 0);
  check("2", 2 * mib / 256);
  check("4294967295", UINT32_MAX / KAWPOW_LANES);
  check("4294967296", 24 * mib / 256);
  unsetenv("MOM_KAWPOW_L2_KEEP_MIB");
}

// Digests of all 16 lanes of one team for each seed, in the stock search or in kawpow.cpp's form search.
static std::vector<uint32_t> search(const KawpowProgram& program, const FastModData modulus,
                                    std::vector<uint32_t>& cache, const std::vector<DagLoad>& dag,
                                    const std::vector<uint32_t>& seeds, const std::optional<KawpowForm> form) {
  std::vector<uint32_t> digests;
  const KawpowSgExchange exchange{sycl::sub_group{}, 0};
  uint32_t* const c_dag = cache.data();
  for (size_t seed = 0; seed < seeds.size(); seed += 8)
    for (uint32_t lane = 0; lane < KAWPOW_LANES; ++lane) {
      uint32_t digest[8] = {};
      if (form) {
        uint32_t state2[8];
        std::copy_n(&seeds[seed], 8, state2);
        kawpow_search_form(exchange, lane, state2, c_dag, dag.data(), program, modulus, digest, *form);
        assert(std::equal(state2, state2 + 8, &seeds[seed]));
      } else kawpow_search_dev(exchange, lane, &seeds[seed], c_dag, dag.data(), program, modulus, digest);
      digests.insert(digests.end(), digest, digest + 8);
    }
  return digests;
}

// Every form gives the stock digests of each program shape, and its two guards per round run only when they are on
// and `never` is true.
static void test_search(const KawpowVariant& variant) {
  std::mt19937 rng(20261210);
  for (const uint64_t period : {uint64_t{1445000}, uint64_t{rng()}, uint64_t{rng()}}) {
    const uint32_t items = 1009 + rng() % 4000; // 256-byte DAG items
    std::vector<uint32_t> cache(KAWPOW_CACHE_WORDS), seeds(8 * 4);
    std::vector<DagLoad> dag(items * KAWPOW_LANES);
    for (auto& word : cache) word = rng();
    for (auto& load : dag)
      for (auto& word : load.s) word = rng();
    for (auto& word : seeds) word = rng();
    const KawpowProgram program = make_program(period, variant);
    assert(program.regs == variant.regs);
    const FastModData modulus = make_fast_mod_data(items);

    fences = 0;
    const auto stock = search(program, modulus, cache, dag, seeds, std::nullopt);
    assert(fences == 0);
    for (unsigned bits = 0; bits < 16; ++bits)
      for (const bool never : {false, true}) {
        const bool guard = bits & KAWPOW_FORM_GUARD;
        const KawpowForm form{(bits & KAWPOW_FORM_UNROLL) != 0,
                              (bits & KAWPOW_FORM_STREAM) != 0,
                              never,
                              (bits & KAWPOW_FORM_COLD) != 0,
                              guard,
                              bits & KAWPOW_FORM_STREAM ? items / 2 : 0};
        fences = 0;
        assert(search(program, modulus, cache, dag, seeds, form) == stock);
        // Forced on, each guard runs once per round (the second one re-reads the same entry) and nothing changes.
        assert(fences == (guard && never ? seeds.size() / 8 * KAWPOW_LANES * KAWPOW_LANES * KAWPOW_CNT_DAG * 2 : 0));
      }
  }
}

// A reusable barrier of one lane group, with the second sub-group's delay after each release.
static test::Barrier lane_group_barrier(KAWPOW_LANES);
static thread_local uint32_t lane_of_thread;

static void lane_group_wait() {
  lane_group_barrier.arrive_and_wait();
  if (lane_of_thread >= 8) std::this_thread::sleep_for(std::chrono::milliseconds(2));
}

// One lane group of the local-memory exchange, one thread per work-item, through ProgPoW's round sequence. Released
// from each barrier, lanes 8-15 (the second 8-wide sub-group) wait before they go on, so lanes 0-7 run ahead into the
// next round, as a SIMD8 device or a CPU may schedule them. Every lane must read the offset of its own round.
static void test_slm_exchange() {
  constexpr uint32_t rounds = 24;
  uint32_t share[KAWPOW_LANES] = {}, offsets[KAWPOW_OFFSET_SLOTS] = {};
  std::vector<uint32_t> wrong(KAWPOW_LANES);
  sycl::barrier_hook = lane_group_wait;
  test::parallel(KAWPOW_LANES, [&](uint32_t lane) {
    lane_of_thread = lane;
    const KawpowSlmExchange exchange{sycl::nd_item<1>{}, share, offsets, lane};
    for (uint32_t loop = 0; loop < rounds; ++loop) {
      const uint32_t src_lane = loop & (KAWPOW_LANES - 1);
      if (exchange.offset(loop << 8 | lane, src_lane) != (loop << 8 | src_lane)) ++wrong[lane];
    }
  });
  sycl::barrier_hook = nullptr;
  for (uint32_t lane = 0; lane < KAWPOW_LANES; ++lane) {
    if (wrong[lane]) std::fprintf(stderr, "lane %u read %u foreign offsets\n", lane, wrong[lane]);
    assert(wrong[lane] == 0);
  }
}

// The production cache with a counting build in place of the SYCL compile.
struct MomExecutableKernelBundle {
  KawpowBundleKey key;
};
struct BundleCache {
  std::unique_ptr<MomExecutableKernelBundle> period_bundle, next_bundle;
  KawpowBundleKey period_bundle_key{}, next_bundle_key{};
  std::thread prefetch_thread;
  unsigned builds = 0;

  std::unique_ptr<MomExecutableKernelBundle> build_period_bundle(const KawpowBundleKey& key) {
    ++builds;
    return std::make_unique<MomExecutableKernelBundle>(MomExecutableKernelBundle{key});
  }
#include "bundle_cache.inc"
  ~BundleCache() {
    if (prefetch_thread.joinable()) prefetch_thread.join();
  }
};

static void use(BundleCache& cache, const KawpowVariant& variant, const uint64_t period, const uint32_t items,
                const bool prefetch = false) {
  const KawpowBundleKey key = make_bundle_key(period, variant, make_fast_mod_data(items));
  cache.ensure_period_bundle(period, variant, key, prefetch);
  assert(cache.period_bundle && cache.period_bundle->key == key);
}

static void test_bundle_cache() {
  BundleCache cache;
  use(cache, KAWPOW_VARIANT, 7, 320);
  use(cache, KAWPOW_VARIANT, 7, 320);
  assert(cache.builds == 1);
  use(cache, KAWPOW_VARIANT, 7, 16777213); // the compact test DAG, then the full DAG
  assert(cache.builds == 2);
  // Zano and Epic Cash share period, shape, seal and DAG at every height; only the math numbering differs.
  assert(!(make_bundle_key(1, PROGPOWZ_VARIANT, make_fast_mod_data(320)) ==
           make_bundle_key(1, PROGPOW_VARIANT, make_fast_mod_data(320))));
  use(cache, PROGPOWZ_VARIANT, 79157, 8486881);
  use(cache, PROGPOW_VARIANT, 79157, 8486881);
  use(cache, PROGPOWZ_VARIANT, 79157, 8486881);
  assert(cache.builds == 5);
  // A mining job prefetches the next period, and the period switch adopts it.
  use(cache, PROGPOWZ_VARIANT, 79157, 8486881, true);
  cache.prefetch_thread.join();
  assert(cache.builds == 6);
  use(cache, PROGPOWZ_VARIANT, 79158, 8486881);
  assert(cache.builds == 6);
}

int main() {
  test_bundle_cache();
  test_gate();
  test_workgroups();
  test_kept_pages();
  for (const auto* variant : {&KAWPOW_VARIANT, &PROGPOWZ_VARIANT, &PROGPOW_VARIANT, &MEOWPOW_VARIANT})
    test_search(*variant);
  test_slm_exchange();
  std::printf("KawPow bundle reuse, prefetch, CUDA forms, workgroups and L2 bounds passed. "
              "All forms match stock digests for the 32/11/18, 32/12/20 and 16/6/9 programs. "
              "Local-memory exchange keeps each lane on its own round.\n");
}
