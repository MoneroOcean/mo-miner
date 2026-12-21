// Exercise the actual admission and selection code without loading a GPU runtime.
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>

#include "autolykos2-pipeline-selector.inc"
#include "mom_env_flag.inc"

#include "../../sycl/amd-features.h"

#ifndef MOM_TEST_ACPP_HIP
#define MOM_TEST_ACPP_HIP 0
#endif

namespace sycl {
struct device {
  int sm;
  bool bmg_g21 = false;
  const char* hip_architecture = nullptr; // HIP device; an empty name is an unreadable architecture
};
struct queue {
  const device* dev;
};
} // namespace sycl

namespace mom::nvidia {
inline int compute_capability(const sycl::device& dev) { return dev.sm; }
} // namespace mom::nvidia

inline bool mom_is_bmg_g21(const sycl::device& dev) { return dev.bmg_g21; }
inline bool mom_is_hip(const sycl::device& dev) { return dev.hip_architecture != nullptr; }

namespace mom {
inline bool hip_queue_architecture(sycl::queue& queue, std::string& architecture, std::string*) {
  if (!queue.dev->hip_architecture || !*queue.dev->hip_architecture) return false;
  architecture = queue.dev->hip_architecture;
  return true;
}
} // namespace mom

#include "autolykos2-fused-policy.inc"

static bool fused_search_device(const sycl::device& dev) {
  sycl::queue queue{&dev};
  return fused_search_device(dev, device_hip_architecture(dev, queue));
}

// The State members' composition: non-temporal rows only inside the fused search.
static bool nontemporal_rows(const sycl::device& dev) {
  sycl::queue queue{&dev};
  const std::string architecture = device_hip_architecture(dev, queue);
  return fused_search_device(dev, architecture) && nontemporal_rows_device(architecture);
}

// RDNA3 and RDNA4 fuse in the AdaptiveCpp HIP worker alone or combined with CUDA; RDNA2, GCN, unknown targets and an
// unreadable architecture keep the split search, and every other worker leaves HIP devices split.
static void check_hip_fused_search() {
  constexpr bool hip = MOM_TEST_ACPP_HIP;
  for (const char* const architecture : {"gfx1100", "gfx1101", "gfx1102", "gfx1151", "gfx1200", "gfx1201:xnack-"})
    assert(fused_search_device({0, false, architecture}) == hip);
  for (const char* const architecture : {"gfx1030", "gfx1010", "gfx906", "gfx1300", ""})
    assert(!fused_search_device({0, false, architecture}));
  // Non-temporal rows on every fused HIP device, never on split or non-HIP devices; the override turns them off.
  for (const char* const architecture : {"gfx1100", "gfx1101", "gfx1151", "gfx1200", "gfx1201:xnack-"})
    assert(nontemporal_rows({0, false, architecture}) == hip);
  for (const char* const architecture : {"gfx1030", "gfx906", ""}) assert(!nontemporal_rows({0, false, architecture}));
  assert(!nontemporal_rows({80}));
  assert(!nontemporal_rows({0, true}));
  assert(setenv("MOM_AUTOLYKOS2_NONTEMPORAL", "1", 1) == 0);
  assert(!nontemporal_rows({0, false, "gfx1030"}));
  assert(setenv("MOM_AUTOLYKOS2_NONTEMPORAL", "0", 1) == 0);
  assert(!nontemporal_rows({0, false, "gfx1200"}));
  assert(unsetenv("MOM_AUTOLYKOS2_NONTEMPORAL") == 0);
  assert(setenv("MOM_AUTOLYKOS2_FUSED", "0", 1) == 0);
  assert(!fused_search_device({0, false, "gfx1200"}));
  assert(!nontemporal_rows({0, false, "gfx1200"}));
  assert(unsetenv("MOM_AUTOLYKOS2_FUSED") == 0);
}

static void check_fused_search() {
  constexpr char env[] = "MOM_AUTOLYKOS2_FUSED";
  assert(unsetenv(env) == 0);
  check_hip_fused_search();
  assert(!fused_search_device({0}));
  assert(!fused_search_device({60}));
  assert(!fused_search_device({72}));
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  assert(fused_search_device({80}));
  assert(!fused_search_device({0, true}));
#if defined(__linux__)
  assert(fused_search_device({61}));
  assert(fused_search_device({75}));
#else
  assert(!fused_search_device({61}));
  assert(!fused_search_device({75}));
#endif
#else
  assert(!fused_search_device({80}));
  assert(fused_search_device({0, true}));
#endif
#if defined(__linux__) && defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  assert(fused_search_device({70}));
#else
  assert(!fused_search_device({70}));
#endif
  assert(setenv(env, "off", 1) == 0);
  assert(!fused_search_device({70}));
  assert(!fused_search_device({80}));
  assert(!fused_search_device({0, true}));
  assert(setenv(env, "1", 1) == 0);
  assert(!fused_search_device({72}));
  assert(unsetenv(env) == 0);
}

int main() {
  check_fused_search();
  using Selector = AutolykosPipelineSelection;
  assert(Selector::eligible(true, true, false, false, false));
  assert(!Selector::eligible(false, true, false, false, false));
  assert(!Selector::eligible(true, false, false, false, false));
  assert(!Selector::eligible(true, true, true, false, false));
  assert(!Selector::eligible(true, true, false, true, false));
  assert(!Selector::eligible(true, true, false, false, true));
  const auto select = [](Selector& state) { return state.select(70464240, 65536, 64, true, true); };
  const bool order[] = {true, false, true, false, false, true};
  for (const double mono : {100.0, 97.0, 95.3, 100.0 / 1.05, 90.0}) {
    Selector state;
    for (unsigned i = 0; i < 6; ++i) {
      assert(select(state) == order[i]);
      assert(select(state) == order[i]); // Selection alone (or an exception) never advances.
      state.observe(i < 2 ? 1000000 : order[i] ? 100 : mono);
    }
    assert(state.phase == 6);
    assert(select(state) == !(mono <= 100.0 / 1.05));
    state.observe(1);
    assert(state.phase == 6);
    assert(state.select(70464240, 65536, 64, false, true));
    assert(!state.select(70464240, 65536, 64, false, false));
    assert(state.phase == 6); // Explicit/backend bypass leaves the learned state unchanged.
    assert(state.select(70464241, 65536, 64, true, true));
    assert(state.phase == 0);
    state.observe(1);
    assert(state.select(70464241, 65537, 64, true, true));
    assert(state.phase == 0);
    state.observe(1);
    assert(state.select(70464241, 65537, 128, true, true));
    assert(state.phase == 0);
  }
  Selector state;
  for (const double invalid :
       {0.0, -1.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
    assert(select(state));
    state.observe(invalid);
    assert(state.phase == 0);
  }
  state.observe(1);
  state.observe(1);
  state.observe(100);
  for (const double invalid :
       {0.0, -1.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
    state.observe(invalid);
    assert(state.phase == 3 && state.split_us == 100 && state.mono_us == 0);
  }
  // A JIT stall on either measured split dispatch must leave the warm dispatch usable.
  for (const unsigned cold : {2u, 5u}) {
    state = {};
    for (unsigned i = 0; i < 6; ++i) {
      select(state);
      state.observe(i == cold ? std::numeric_limits<double>::max() : order[i] ? 80 : 100);
    }
    assert(state.phase == 6 && select(state));
    assert(state.split_us == 80 && state.mono_us == 100);
  }
  return 0;
}
