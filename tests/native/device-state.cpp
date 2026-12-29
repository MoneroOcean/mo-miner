#include "../../sycl/device-state.h"

#include "test-check.h"
#include "test-threads.h"

#include <atomic>
#include <memory>

namespace {
test::Failures check{"FAIL: "};

struct State {
  int value;
  std::atomic<unsigned>* destructors;

  State(const int value, std::atomic<unsigned>& destructors) : value(value), destructors(&destructors) {}

  ~State() { destructors->fetch_add(1, std::memory_order_relaxed); }
};

using Registry = DeviceStateRegistry<State>;

struct Fixture {
  std::atomic<unsigned> destructors{0}, factory_calls{0};
  Registry registry;

  auto factory(int value) {
    return [this, value] {
      ++factory_calls;
      return std::make_unique<State>(value, destructors);
    };
  }
};

template <typename Error, typename Factory> void test_retry(const char* key, int value, Factory factory) {
  Fixture f;
  check(test::throws<Error>([&] { f.registry.get(key, factory); }), "failed factory did not throw as expected");
  f.registry.clear([](const auto&) {
    check(false, "failed factory left an entry for clear");
    return true;
  });
  State& retry = f.registry.get(key, f.factory(value));
  check(retry.value == value, "factory retry failed");
  f.registry.clear();
  check(f.destructors == 1, "retried state is destroyed exactly once");
}

void test_cached_factory() {
  Fixture f;
  State& first = persistentDeviceStates<State>().get("cached", f.factory(11));
  State& second = persistentDeviceStates<State>().get("cached", f.factory(12));
  check(&first == &second, "cached get returns the existing state");
  check(f.factory_calls == 1, "cached get does not invoke the factory");
  check(first.value == 11, "cached state keeps its original value");
  clearPersistentDeviceStates<State>("test");
  check(f.destructors == 1, "cached state is destroyed exactly once");
}

void test_selective_cleanup() {
  Fixture f;
  State& keep = f.registry.get("keep", f.factory(21));
  State& erase = f.registry.get("erase", f.factory(22));
  check(keep.value == 21 && erase.value == 22, "different keys create distinct states");
  f.registry.clear([](const auto& entry) { return entry.first == "erase"; });
  check(f.destructors == 1, "selective cleanup destroys only the erased state");
  State& retained = f.registry.get("keep", f.factory(23));
  check(&retained == &keep && retained.value == 21, "selective cleanup retains the other state");
  check(f.factory_calls == 2, "retained state does not invoke its factory");
  State& recreated = f.registry.get("erase", f.factory(24));
  check(recreated.value == 24, "selective cleanup permits erased state recreation");
  f.registry.clear([](const auto& entry) { return entry.first == "keep"; });
  check(f.destructors == 2, "second selective cleanup destroys the retained state");
  f.registry.clear();
  check(f.destructors == 3, "final cleanup destroys the recreated state exactly once");
}

void test_concurrent_factory() {
  Fixture f;
  std::array<State*, 8> addresses{};
  test::parallel(addresses.size(), [&](unsigned i) { addresses[i] = &f.registry.get("concurrent", f.factory(31)); });
  check(f.factory_calls == 1, "concurrent get constructs one state");
  for (State* state : addresses) {
    check(state != nullptr, "concurrent get returns every result");
    check(state == addresses.front(), "concurrent get returns one shared state");
  }
  f.registry.clear();
  check(f.destructors == 1, "concurrent state is destroyed exactly once");
}

} // namespace

int main() {
  test_retry<std::runtime_error>("retry", 7,
                                 []() -> std::unique_ptr<State> { throw std::runtime_error("factory failed"); });
  test_retry<std::logic_error>("null", 8, []() -> std::unique_ptr<State> { return nullptr; });
  test_cached_factory();
  test_selective_cleanup();
  test_concurrent_factory();
  if (check.count) return test::failure("device-state tests failed: %u\n", check.count);
  std::puts("device-state tests passed");
}
