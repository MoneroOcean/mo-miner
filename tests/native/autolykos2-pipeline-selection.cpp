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

#include "autolykos2-pipeline-selector.inc"
#include "mom_env_flag.inc"

namespace sycl {
struct device {
  int sm;
  bool bmg_g21 = false;
};
} // namespace sycl

namespace mom::nvidia {
inline int compute_capability(const sycl::device& dev) { return dev.sm; }
} // namespace mom::nvidia

inline bool mom_is_bmg_g21(const sycl::device& dev) { return dev.bmg_g21; }

#include "autolykos2-fused-policy.inc"

static void check_fused_search() {
  constexpr char env[] = "MOM_AUTOLYKOS2_FUSED";
  assert(unsetenv(env) == 0);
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
