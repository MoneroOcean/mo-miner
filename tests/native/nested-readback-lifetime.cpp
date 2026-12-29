// Host-only fixture for source-extracted nested SYCL readbacks.
// The compiler-policy test writes entry.inc from production code and builds this file twice:
// once with the local MomSyclHostTransferGuard and once without it.  MOM_NESTED_ROUTE=1 selects
// HooHash's Result or test digest owner; MOM_NESTED_ROUTE=2 selects BeamHash3's diagnostic vector owner.

#define MOM_TEST_CUSTOM_DEVICE
#include "transfer-queue.h"

using std::size_t;
using std::uint32_t;
using std::uint8_t;

#ifndef MOM_NESTED_ROUTE
#error "MOM_NESTED_ROUTE must select the extracted HooHash or BeamHash3 readback"
#endif

static sycl::queue control;
void sycl::queue::secondary_fault() const {
  if (std::uncaught_exceptions()) throw std::runtime_error("secondary cleanup fault");
}

// The production helper waits the accepted event and is intentionally reduced to the same
// throwing boundary here; the production guard itself is source-extracted into cleanup.inc.
inline void sycl_wait_and_throw(sycl::event event, const sycl::device&) { event.wait_and_throw(); }

#include "mom_env_flag.inc" // the production on/off switch parser (sycl/lib-internal.h)
#include "cleanup.inc"

// HooHash's source Result is deliberately given a destructor in this fixture so a missing local
// guard is detected by ownership state, not by stack poisoning or sanitizer heuristics.
static void release_destination(const void* destination) {
  if (control.pending && control.pending->destination == destination) control.owner_alive = false;
}
struct Result {
  std::uint32_t offset = 0;
  ~Result() { release_destination(&offset); }
};

// The test replaces only the std::vector type of HooHash's digests and BeamHash3's counts with this tracked owner.
template <typename T> struct TrackedVector : std::vector<T> {
  using std::vector<T>::vector;
  ~TrackedVector() { release_destination(this->data()); }
};

constexpr unsigned CHECK_NONCES = 4, HASH_LEN = 32;
struct HooState {
  sycl::queue& queue = control;
  sycl::device device;
  std::uint32_t result[1]{};
  std::uint8_t digests[CHECK_NONCES * HASH_LEN]{};
};

constexpr unsigned NBUCKETS = 8, CUR = 0;
struct BeamState {
  sycl::device device;
  std::uint32_t bucket_ns[2][NBUCKETS]{};
};

static void owner_scope() {
#if MOM_NESTED_ROUTE == 1
  HooState state;
#elif MOM_NESTED_ROUTE == 2
  auto& q = control;
  BeamState state;
  const bool cuda_layout = false;
#else
#error "unknown MOM_NESTED_ROUTE"
#endif

#include "entry.inc"
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const unsigned fault = static_cast<unsigned>(std::atoi(argv[1])); // 1 fails after acceptance, 2 at event completion.
  control.secondary = std::atoi(argv[2]) != 0;
  control.fail_submit = fault == 1;
  control.fail_wait = fault == 2;
  control.primary = std::make_exception_ptr(std::runtime_error("original nested readback fault"));

  const auto caught = capture_exception(owner_scope);
  return run_checked_main([&] {
    require(control.copies == 1, "nested readback retried or skipped its accepted copy");
    require(control.waits == (fault == 1 ? 0u : 1u),
            "nested readback did not respect its submission/completion boundary");
    require(fault ? caught == control.primary : !caught, "nested readback changed or swallowed the original exception");
    require(!control.premature, "nested readback retired after its local owner was destroyed");
    require(!control.pending, "nested readback left an accepted copy pending");
    TEST_REQUIRE(control.drains == (fault ? 1u : 0u));
    std::printf("PASS nested readback route=%d fault=%u secondary=%d waits=%u drains=%u\n", MOM_NESTED_ROUTE, fault,
                control.secondary, control.waits, control.drains);
    return 0;
  }, "FAIL ");
}
