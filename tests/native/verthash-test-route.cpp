// Host-only source-derived test for the Verthash bounded-data admission boundary.
// The compiler-policy test extracts the production state_for() definition into the include below;
// this file supplies only a lightweight device, State, and real DeviceStateRegistry harness.

#include "../../sycl/device-state.h"

#include "portable-device.h"

static sycl::device fixture_device;
static unsigned fixture_device_queries = 0, fixture_states_constructed = 0;

struct State {
  std::string device_name;
  bool compact_test_data;

  State(const std::string& name, const bool compact) : device_name(name), compact_test_data(compact) {
    ++fixture_states_constructed;
  }
};

sycl::device get_dev(const std::string&) {
  ++fixture_device_queries;
  return fixture_device;
}

#include "verthash_state_for.inc"

// MOM_SYCL_PORTABLE_TEST uses the shared on/off rule: empty, "0", "false" and "off" stay off.
static bool requested(const char* const env) {
  return env && *env && std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 && std::strcmp(env, "off") != 0;
}

static void test_admission_matrix() {
  constexpr const char* environments[] = {nullptr, "0", "false", "1", "2", "true"};
  for (const char* env : environments) {
    set_portable_flag(env);
    for (const sycl::device device : {sycl::device{}, {false, true}, {true, false}, {true, true}})
      for (bool test : {false, true})
        for (bool benchmark : {false, true}) {
          fixture_device = device;
          persistentDeviceStates<State>().clear();
          const unsigned before = fixture_device_queries;
          State& state = state_for("matrix", test, benchmark);
          const bool query = test && !benchmark && requested(env);
          TEST_REQUIRE(state.compact_test_data == (query && (device.cpu || device.integrated)));
          require(fixture_device_queries == before + query,
                  "unexpected device query for inactive Verthash test switch");
        }
  }
}

static void test_state_keys() {
  const auto select = [](sycl::device device, const char* flag, const char* name, bool test, bool compact) {
    fixture_device = device;
    set_portable_flag(flag);
    persistentDeviceStates<State>().clear();
    State* first = &state_for(name, test, false);
    require(first->compact_test_data == compact, "wrong Verthash route for device");
    require(first == &state_for(name, test, false), "Verthash state key is not reused");
    return first;
  };
  const auto normal = select({true}, nullptr, "normal", false, false);
  require(normal == &state_for("normal", true, false), "official test should reuse the normal Verthash state");
  require(!normal->compact_test_data, "official Verthash test switched the normal state to compact data");

  const auto compact = select({true}, "1", "transition", true, true);
  const auto mining = &state_for("transition", false, false);
  require(mining != compact && !mining->compact_test_data, "compact Verthash state leaked into mining");
  require(mining == &state_for("transition", false, false), "mining Verthash state key is not reused");
  require(compact == &state_for("transition", true, false), "compact state was not retained across mining admission");

  const auto gpu = select({}, "1", "gpu", true, false);
  require(gpu == &state_for("gpu", false, false), "GPU inherited test switch created a second official state");
  const auto integrated = select({false, true}, "1", "integrated", true, true);
  const auto full = &state_for("integrated", true, true);
  require(full != integrated && !full->compact_test_data, "integrated benchmark reused compact Verthash state");
}

int main() {
  return run_checked_main([&] {
    test_admission_matrix();
    test_state_keys();
    require(fixture_states_constructed != 0, "Verthash route fixture constructed no states");
    set_portable_flag(nullptr);
    persistentDeviceStates<State>().clear();
    std::puts("verthash-test-route:passed");
  }, "verthash-test-route: ");
}
