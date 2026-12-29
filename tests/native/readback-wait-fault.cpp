#include <chrono>
#include <thread>
#if defined(__linux__)
#include <sys/prctl.h>
#endif
#define MOM_TEST_CUSTOM_DEVICE
#include "transfer-queue.h"

static sycl::queue control;
void sycl::queue::secondary_fault() const {
  if (triggered) throw std::runtime_error("secondary drain fault");
}

constexpr bool mom_sycl_portable_opencl = false;
bool mom_is_opencl(const sycl::device&) { return false; }
#include "mom_env_flag.inc" // the production on/off switch parser (sycl/lib-internal.h)
#include "wait.inc"
#include "cleanup.inc"
#include "search-result.inc"
#include "monolithic-result.inc"
struct BucketArenaOverflow : std::runtime_error {
  explicit BucketArenaOverflow(const std::string& text) : std::runtime_error(text) {}
};
struct ActiveArena {
  struct Level0Layout {
    static constexpr std::uint32_t bucket_slot_capacity = 1;
  };
  using Round1Layout = Level0Layout;
  using Round2Layout = Level0Layout;
  using Round3Layout = Level0Layout;
  using Round4Layout = Level0Layout;
  using Round5Layout = Level0Layout;
  using Round6Layout = Level0Layout;
};
constexpr std::size_t count_stride = 4;
template <typename> constexpr bool compact = false;
[[maybe_unused]] constexpr std::uint32_t compact_raw_roots = 1, compact_packed_capacity = 1;

static void owner_scope() {
  auto& queue = control;
  [[maybe_unused]] sycl::queue& queue_ = queue;
  SearchResult device_result{1, 0, {7}, {}};
  [[maybe_unused]] SearchResult* result_ = &device_result;
  // Monolithic Nexa uses a different result ABI and passes its cached device to the wait.
  struct {
    sycl::queue& queue;
    sycl::device device;
    Result result_storage{};
    Result* result = &result_storage;
  } state [[maybe_unused]]{queue, {}};
  std::uint32_t device_status[4]{ROUTE == 3 ? 1u : 0u, 0, 0, 0};
  [[maybe_unused]] std::uint32_t* overflow_ = device_status;
  std::uint32_t device_counts[count_stride]{1, 1, 1, 1};
  std::array<std::uint32_t*, 7> counts_{};
  counts_.fill(device_counts);
  // The production kernels are already complete at these readbacks. Only their unrelated
  // work is omitted; declarations, guards, copy expressions and overflow branch are actual.
#include "entry.inc"
#if ROUTE == 2 || ROUTE == 3
  (void)input; // The extracted Equihash owner also backs the omitted upload.
#endif
}

int main(int argc, char** argv) {
  if (argc != 4) return 90;
  const bool fault = std::atoi(argv[1]);
  // Monolithic Nexa already has its device, so the first fallible boundary is its event wait.
  control.trace = true;
  if (fault && ROUTE == 4) control.fail_wait = true;
  else if (fault) control.fail_query = ROUTE == 3 ? 2u : 1u;
  const int kind = transfer_fault_kind(argv[2]);
  control.secondary = std::atoi(argv[3]);
  control.primary = transfer_fault(kind, "primary query fault", 73);
  bool original = false, overflow = false;
  try {
    owner_scope();
  } catch (const BucketArenaOverflow&) { overflow = true; } catch (...) {
    original = std::current_exception() == control.primary;
  }
  // A guard-free baseline may leave a copy accepted. ASan observes the genuine stack/heap
  // owner ending before this drain; no proxy owner or source-spelling assertion is involved.
  if (control.pending) capture_exception([] { control.flush(); });
  const bool okay = fault ? control.triggered && original : (ROUTE != 3 || overflow);
  std::printf("%s original=%d copies=%u waits=%u drains=%u pending=%d\n", okay ? "PASS" : "FAIL", original,
              control.copies, control.waits, control.drains, control.pending.has_value());
  return okay && !control.pending ? 0 : 17;
}
