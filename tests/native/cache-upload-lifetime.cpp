#include "transfer-queue.h"

#ifndef MOM_CACHE_GUARDED
#error "MOM_CACHE_GUARDED must select the production guard or its negative control"
#endif
#ifndef MOM_CACHE_HAS_SHARED
#define MOM_CACHE_HAS_SHARED 1
#endif
#ifndef MOM_CACHE_WALA_TILED
#define MOM_CACHE_WALA_TILED 0
#endif

void sycl::queue::secondary_fault() const {
  if (std::uncaught_exceptions()) throw std::runtime_error("secondary cache-upload cleanup fault");
}

#include "mom_env_flag.inc" // the production on/off switch parser (sycl/lib-internal.h)
#include "cleanup.inc"

static std::array<uint8_t, 4096> wala_matrix;
static std::array<uint64_t, 32> fishhash_cache;
static std::array<uint32_t, 32> octopus_points;

struct Uint2 {
  uint32_t x, y;
};
static std::array<Uint2, 24> verthash_lines;

struct WalaState {
  sycl::queue& queue;
  sycl::device& device;
  uint8_t* matrix;
};

// native/consts.h: the prefix of a device function's job refusal.
inline constexpr char JOB_REFUSED[] = "Job refused: ";
[[maybe_unused]] static bool make_matrix(const uint8_t* const input, uint8_t* const matrix) {
  std::fill_n(matrix, 4096, input[0]);
  return true;
}

static void sycl_wait_and_throw(const sycl::event event, const sycl::device&) {
  require(event.owner != nullptr, "cache-upload wait had no active queue");
  event.owner->wait_and_throw();
}

// The registration test supplies this include from the real guard-plus-copy source span. The
// surrounding declarations deliberately keep every source owner local to this invocation.
static void run_scope(sycl::queue& queue, const bool shared) {
  sycl::device device;

  [[maybe_unused]] bool shared_io = shared;
  [[maybe_unused]] bool cpu_data = shared;
  [[maybe_unused]] bool points_ready = true;
  [[maybe_unused]] const bool intel_fast = MOM_CACHE_WALA_TILED != 0;
  [[maybe_unused]] uint8_t input[80]{};
  [[maybe_unused]] uint8_t matrix[4096]{};
  [[maybe_unused]] std::vector<uint32_t> host_cache(16, 0x11223344u);
  [[maybe_unused]] std::vector<uint64_t> hcache(16, 0x1122334455667788ULL);
  [[maybe_unused]] std::vector<uint64_t> host(16, 0x8899aabbccddeeffULL);
  [[maybe_unused]] const size_t data_bytes = host.size() * sizeof(uint64_t);
  [[maybe_unused]] void* data = fishhash_cache.data();
  [[maybe_unused]] std::array<uint32_t, 16> host_points{};
  [[maybe_unused]] const size_t bytes = host_cache.size() * sizeof(uint32_t);
  [[maybe_unused]] const char* scope = "ethash cache upload";
  [[maybe_unused]] void* cache = fishhash_cache.data();
  [[maybe_unused]] void* new_cache = fishhash_cache.data();
  [[maybe_unused]] uint32_t* points = octopus_points.data();
  [[maybe_unused]] WalaState state{queue, device, wala_matrix.data()};
  // Verthash line upload: three lines over the eight 16-byte units of `host`, the last one short, in one slice.
  [[maybe_unused]] constexpr size_t LINE_COUNT = 3, LINE_ELEMENTS = 8, SLICE_LINES = 4, UNIT = 2;
  [[maybe_unused]] const size_t units = host.size() / UNIT;
  [[maybe_unused]] std::vector<Uint2> slice(SLICE_LINES * LINE_ELEMENTS);
  [[maybe_unused]] Uint2* const lined = verthash_lines.data();

  // Route setup is supplied by compiler-policy.js; only the following source-derived transfer
  // span is included here. The route setup aliases the destination expected by that span.
#include "cache_scope.inc"
}

// Each extracted upload runs with fresh queue state. A negative kind selects a healthy copy.
static void check_case(bool shared, int kind, bool secondary) {
  const bool expected_fault = kind >= 0;
  sycl::queue queue;
  queue.fail_submit = !shared && expected_fault;
  queue.secondary = secondary;
  queue.primary = transfer_fault(kind, "original cache-upload fault");
  const auto caught = capture_exception([&] { run_scope(queue, shared); });

  // All source owners in the extracted production span have now left scope. A negative control
  // still has an accepted copy; drain it only to make the lifetime failure deterministic.
  queue.owner_alive = false;
  if (queue.pending) queue.wait_and_throw();

  require(bool(caught) == expected_fault, "cache-upload primary exception was swallowed");
  require(expected_fault ? caught == queue.primary : !caught, "cache-upload exception identity was lost");
  if (expected_fault) {
    try {
      std::rethrow_exception(caught);
    } catch (const std::runtime_error& error) {
      require(kind == 0 && std::string(error.what()) == "original cache-upload fault",
              "cache-upload std::exception was replaced");
    } catch (const std::string& error) {
      require(kind == 1 && error == "original cache-upload fault", "cache-upload std::string exception was replaced");
    } catch (const int error) {
      require(kind == 2 && error == 37, "cache-upload unknown exception was replaced");
    } catch (...) { require(false, "cache-upload exception type changed"); }
  }
  require(!queue.pending, "cache-upload left an accepted copy pending");
  require(queue.premature == (expected_fault && !MOM_CACHE_GUARDED),
          "cache-upload lifetime hazard expectation changed");
  const unsigned expected_copies = shared ? 0u : 1u;
  require(queue.copies == expected_copies, "cache-upload copy count changed");
  if (shared || !expected_fault)
    require(queue.drains == (shared ? 0u : 1u), "healthy cache-upload path added or skipped a queue drain");
  else require(queue.drains >= 1u && queue.drains <= 2u, "cache-upload fault skipped or excessively repeated cleanup");
  if (expected_fault && MOM_CACHE_GUARDED)
    require(caught && !queue.premature, "guarded cache-upload fault changed the original exception boundary");
}

int main() {
  return run_checked_main([] {
    // A successful device copy must be retired by the production wait exactly once. The guard is
    // unwind-only and must not add a second healthy drain.
    check_case(false, -1, false);

    for (const int kind : {0, 1, 2})
      for (const bool secondary : {false, true}) check_case(false, kind, secondary);

#if MOM_CACHE_HAS_SHARED
    // Shared-USM branches perform a synchronous host copy and therefore need no queue drain.
    check_case(true, -1, false);
#endif

    if (MOM_CACHE_GUARDED == 0) return test::failure("FAIL accepted cache upload outlived its local source\n");
    std::puts("PASS actual-source cache upload lifetime and exception preservation");
    return 0;
  }, "FAIL ");
}
