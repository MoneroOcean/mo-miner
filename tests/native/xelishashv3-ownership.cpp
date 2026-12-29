#include <chrono>
#include <map>
#include <set>
#define MOM_TEST_CUSTOM_QUEUE
#define MOM_TEST_NO_INTEL_UNCOMPRESSED
#include "fault-harness.h"

struct Ledger {
  std::set<void*> live;
  std::map<void*, unsigned> frees;
  unsigned free_calls = 0, waits = 0, suppressed = 0;
  bool invalid_free = false;
} ledger;
static bool fail_alloc, throw_free, throw_wait;

namespace sycl {
struct queue {
  void wait_and_throw() const {
    ++ledger.waits;
    if (throw_wait) throw std::runtime_error("original wait failure");
  }
};
template <typename T> T* malloc_device(std::size_t count, const queue&) {
  if (fail_alloc) return nullptr;
  T* pointer = new T[count]{};
  ledger.live.insert(pointer);
  return pointer;
}
template <typename T> T* malloc_shared(std::size_t count, const queue& q) { return malloc_device<T>(count, q); }
template <typename T> void free(T* pointer, const queue&) {
  if (!pointer) return;
  void* raw = pointer;
  if (!ledger.live.erase(raw)) {
    ledger.invalid_free = true;
    return;
  }
  ++ledger.free_calls;
  ++ledger.frees[raw];
  delete[] pointer;
  if (throw_free) throw std::runtime_error("USM free failure");
}
} // namespace sycl
template <typename Fn> void sycl_cleanup_noexcept(const char*, Fn&& fn) noexcept {
  if (capture_exception(fn)) ++ledger.suppressed;
}
#include "usm.inc"
struct Result {};
constexpr std::size_t WORDS = 2;
static std::uint64_t xelishashv3_scratch_capacity(const sycl::device&) { return 100; }
class State {
public:
  sycl::device device;
  sycl::queue queue;
  UsmPtr<std::uint8_t> input, target;
  UsmPtr<std::uint64_t> scratch;
  UsmPtr<double> lut;
  UsmPtr<Result> result;
  unsigned capacity = 0;

#include "ownership.inc"
};
static void reset() {
  require(ledger.live.empty(), "fixture leaked an allocation");
  require(!ledger.invalid_free, "fixture freed an unowned allocation");
  ledger = {};
  fail_alloc = throw_free = throw_wait = false;
}

// Check the full set of five owners even when the queue wait and every release throw.
static void cleanup_case(bool free_fault, bool wait_fault, const char* failure) {
  reset();
  {
    State state;
    state.input = mom_usm_alloc<std::uint8_t>(state.queue, 1, false, "input");
    state.target = mom_usm_alloc<std::uint8_t>(state.queue, 1, false, "target");
    state.scratch = mom_usm_alloc<std::uint64_t>(state.queue, WORDS, false, "scratch");
    state.lut = mom_usm_alloc<double>(state.queue, 1, false, "lut");
    state.result = mom_usm_alloc<Result>(state.queue, 1, false, "result");
    state.capacity = 1;
    throw_free = free_fault;
    throw_wait = wait_fault;
  }
  const unsigned expected = (free_fault ? 5u : 0u) + wait_fault;
  require(ledger.free_calls == 5 && ledger.waits == 1 && ledger.live.empty() && !ledger.invalid_free &&
              ledger.suppressed == expected,
          failure);
}

// A failed allocation must preserve the old scratchpad. A failed release must leave its replacement owned.
static void grow_case(bool allocation_fault) {
  reset();
  State state;
  state.scratch = mom_usm_alloc<std::uint64_t>(state.queue, WORDS, false, "old");
  state.capacity = 1;
  auto* const old = state.scratch.get();
  fail_alloc = allocation_fault;
  throw_free = !allocation_fault;
  const bool caught = test::throws<std::string>([&] { state.ensure(2); });
  if (allocation_fault) {
    TEST_REQUIRE(caught && state.scratch.get() == old && state.capacity == 1 && ledger.free_calls == 0);
    fail_alloc = false;
  } else {
    auto* const replacement = state.scratch.get();
    require(!caught && replacement != old && state.capacity == 2 && ledger.free_calls == 1 && ledger.frees[old] == 1 &&
                !ledger.live.count(old) && ledger.live.count(replacement),
            "scratch growth did not commit the replacement exactly once");
  }
}

int main() {
  return run_checked_test("PASS XelisHashV3 ownership cleanup and growth", [] {
    cleanup_case(false, false, "ordinary teardown leaked or repeated a resource");
    cleanup_case(true, false, "throwing frees did not detach every resource");
    cleanup_case(true, true, "a failed teardown wait skipped a free");
    grow_case(true);
    grow_case(false);
    TEST_REQUIRE(ledger.free_calls == 2 && ledger.live.empty() && !ledger.invalid_free);
  });
}
