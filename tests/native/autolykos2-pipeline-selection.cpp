// Exercise the actual admission and selection code without loading a GPU runtime.
#include "sycl-profile.h"
#include <cmath>
#define MOM_TEST_CUSTOM_DEVICE
#define MOM_TEST_CUSTOM_QUEUE
#include "fault-harness.h"

#include "../../sycl/autolykos2/pipeline-policy.h"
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
  const auto check = [](const char* arch, bool expected) {
    const sycl::device dev{0, false, arch};
    assert(fused_search_device(dev) == expected);
    assert(nontemporal_rows(dev) == expected);
  };
  for (auto arch : {"gfx1100", "gfx1101", "gfx1102", "gfx1151", "gfx1200", "gfx1201:xnack-"}) check(arch, hip);
  for (auto arch : {"gfx1030", "gfx1010", "gfx906", "gfx1300", ""}) check(arch, false);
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
  for (int sm : {0, 60, 72}) assert(!fused_search_device({sm}));
  assert(fused_search_device({80}) == profile::hasCuda);
  assert(fused_search_device({0, true}) == !profile::hasCuda);
  for (int sm : {61, 75}) assert(fused_search_device({sm}) == (profile::linuxHost && profile::hasCuda));
  assert(fused_search_device({70}) == profile::linuxCuda);
  assert(setenv(env, "off", 1) == 0);
  for (int sm : {70, 80}) assert(!fused_search_device({sm}));
  assert(!fused_search_device({0, true}));
  assert(setenv(env, "1", 1) == 0);
  assert(!fused_search_device({72}));
  assert(unsetenv(env) == 0);
}

int main() {
  check_fused_search();
  using Selector = AutolykosPipelineSelection;
  // Start with the eligible tuple, then invert exactly one precondition at a time.
  for (int flip = -1; flip < 5; ++flip)
    assert(Selector::eligible(flip != 0, flip != 1, flip == 2, flip == 3, flip == 4) == (flip == -1));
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
    const auto reset = [&](unsigned n, unsigned intensity, unsigned group) {
      assert(state.select(n, intensity, group, true, true));
      assert(state.phase == 0);
    };
    reset(70464241, 65536, 64);
    state.observe(1);
    reset(70464241, 65537, 64);
    state.observe(1);
    reset(70464241, 65537, 128);
  }
  Selector state;
  const double invalid_times[] = {0, -1, std::numeric_limits<double>::infinity(),
                                  std::numeric_limits<double>::quiet_NaN()};
  for (double invalid : invalid_times) {
    assert(select(state));
    state.observe(invalid);
    assert(state.phase == 0);
  }
  for (double time : {1, 1, 100}) state.observe(time);
  for (double invalid : invalid_times) {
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
}
