#include <numeric>
#include <set>
#define MOM_TEST_CUSTOM_SYCL
#define MOM_TEST_NO_INTEL_UNCOMPRESSED
#include "fault-harness.h"

static PendingCopyQueue pending_copies;
static std::exception_ptr injected;
static unsigned copies, submits, queries, waits, completed;
#if defined(MOM_MATRIX_FIXTURE) || (defined(MOM_ENTRY_FIXTURE) && MOM_ENTRY_OCTOPUS)
static unsigned preparations;
#endif
static int stage, kind;
static bool cleanup_error;

#if defined(MOM_ZHASH_USM_FIXTURE)
static unsigned host_alloc_calls, host_free_calls, host_null_call, host_throw_call, fail_wait_call;
static std::set<void*> live_host_allocations;
#endif

namespace sycl {
struct queue;
struct event {
  queue* owner;
};
struct device {
  bool available = false;
  bool has(aspect) const { return available; }
};
struct queue {
  device get_device() const { return {}; }
  event memcpy(void* destination, const void* source, size_t bytes) {
    ++copies;
#if defined(MOM_MATRIX_FIXTURE)
    if (stage == 2 && copies == (MOM_MATRIX_HOO ? 2u : 1u)) std::rethrow_exception(injected);
#elif defined(MOM_NESTED_FIXTURE)
    if (stage && copies == MOM_NESTED_FAIL_COPY) std::rethrow_exception(injected);
#elif !defined(MOM_ZHASH_USM_FIXTURE)
    if (stage == 4 && copies == 2) std::rethrow_exception(injected);
#endif
    pending_copies.enqueue(destination, source, bytes);
    return {this};
  }
  // Keep query and both submission faults inside the real entry's upload guard.
  void finish_dispatch() {
    ++queries;
    if (stage == 3) std::rethrow_exception(injected);
    submit();
    submit();
    wait_and_throw();
  }
  void submit() {
    ++submits;
    if ((stage == 1 && submits == 1) || (stage == 2 && submits == 2)) std::rethrow_exception(injected);
  }
  event memset(void* destination, int value, size_t bytes) {
    submit();
    std::memset(destination, value, bytes);
    return {this};
  }
  void wait_and_throw() {
    ++waits;
#if defined(MOM_ZHASH_USM_FIXTURE)
    if (fail_wait_call && waits == fail_wait_call) {
      fail_wait_call = 0;
      std::rethrow_exception(injected);
    }
#endif
    completed += static_cast<unsigned>(pending_copies.drain());
    if (cleanup_error && std::uncaught_exceptions()) throw std::string("secondary cleanup fault");
  }
};
#if defined(MOM_ZHASH_USM_FIXTURE)
template <typename T> T* malloc_host(size_t count, queue&) {
  ++host_alloc_calls;
  if (host_alloc_calls == host_throw_call) throw std::bad_alloc();
  if (host_alloc_calls == host_null_call) return nullptr;
  if (count > SIZE_MAX / sizeof(T)) throw std::bad_alloc();
  std::unique_ptr<void, decltype(&std::free)> result(std::malloc(count * sizeof(T)), std::free);
  if (!result) throw std::bad_alloc();
  live_host_allocations.insert(result.get());
  return static_cast<T*>(result.release());
}
inline void free(void* pointer, queue&) noexcept {
  if (!live_host_allocations.erase(pointer)) return;
  std::free(pointer);
  ++host_free_calls;
}
#endif
} // namespace sycl

#include "mom_env_flag.inc" // the production on/off switch parser (sycl/lib-internal.h)
#include "cleanup.inc"
#if defined(MOM_ZHASH_USM_FIXTURE)
#include "usm.inc"
#endif

#if !defined(MOM_MATRIX_FIXTURE) && !defined(MOM_NESTED_FIXTURE) && !defined(MOM_ZHASH_USM_FIXTURE)
static unsigned premature_retirements, retirements;
struct HostOwner {
  std::unique_ptr<uint8_t[]> storage = std::make_unique<uint8_t[]>(64);
  HostOwner() { std::memset(storage.get(), 0xa5, 64); }
  ~HostOwner() {
    if (pending_copies.touches_source(storage.get(), 64)) ++premature_retirements;
    ++retirements;
  }
};

struct BufferedInput {
  void write(sycl::queue& queue, const uint8_t* source, size_t bytes) { queue.memcpy(storage, source, bytes); }
  uint8_t storage[64]{};
};
struct Result {
  uint8_t contents[8];
};
using EtchashResult = Result;
using KawpowResult = Result;
using FishResult = Result;
static constexpr unsigned HASH_LEN = 32;
struct State {
  sycl::queue queue;
  bool shared_io = false;
  BufferedInput buffered_inputs;
  uint8_t input[64]{}, target[32]{};
  uint8_t* header = input;
  uint8_t extranonce[8]{};
  Result result_storage;
  Result* result = &result_storage;
#if defined(MOM_ENTRY_FIXTURE) && MOM_ENTRY_OCTOPUS
  bool points_ready = true, target_ready = true;
  std::array<uint8_t, HASH_LEN> points_header{}, target_copy{};
  bool ensure_points(const uint8_t next_header[HASH_LEN]) {
#include "points-cache-hit.inc"
    ++preparations;
#include "points-cache-commit.inc"
    return true;
  }
#endif
};

// Faults are injected at first submit, second submit, query or second upload (stage 0 is healthy).
// Nexa first submits its result memset before the query. The other entries query before either submit.
#if defined(MOM_ENTRY_FIXTURE) && !MOM_ENTRY_OCTOPUS
constexpr std::array<unsigned, 4> submits_by_stage{3, 1, 2, 1};
#else
constexpr std::array<unsigned, 5> submits_by_stage{2, 1, 2, 0, 0};
#endif

// Retire both host owners before inspecting the pending copies, even when submission failed.
template <typename Dispatch> static std::exception_ptr upload_with_owners(State& state, Dispatch dispatch) {
  HostOwner input, target;
  return capture_exception([&] { dispatch(state, input.storage.get(), target.storage.get()); });
}

#if defined(MOM_ENTRY_FIXTURE)
#if !MOM_ENTRY_OCTOPUS
#include "search-result.inc"
#endif
static void dispatch_entry(State& state, const uint8_t* input, const uint8_t* target) {
  sycl::queue& queue = state.queue;
#if !MOM_ENTRY_OCTOPUS
  (void)input;
  uint8_t* target_ = state.target;
  SearchResult result_storage{};
  SearchResult* result_ = &result_storage;
#endif
#include "entry.inc"
  queue.finish_dispatch();
#if MOM_ENTRY_OCTOPUS
#include "entry-catch.inc"
#endif
}
#else

template <bool Portable> static void dispatch(State& state, const uint8_t* input, const uint8_t* target) {
  [[maybe_unused]] constexpr bool mom_sycl_portable_opencl = Portable;
  [[maybe_unused]] sycl::queue& q = state.queue;
  [[maybe_unused]] const uint8_t* const inputs = input;
  [[maybe_unused]] uint8_t* const d_inputs = state.input;
  [[maybe_unused]] const size_t input_bytes = 40;
  [[maybe_unused]] const unsigned input_size = 40;
  [[maybe_unused]] constexpr unsigned extra_bytes = 8;
  [[maybe_unused]] constexpr bool is_test = false;
  (void)target;
#if MOM_HOST_TRANSFER_WITH_GUARD
#include "upload.after.inc"
#else
#include "upload.before.inc"
#endif
  q.finish_dispatch();
}
#endif
#elif defined(MOM_MATRIX_FIXTURE)
static constexpr size_t PHASED_TABLE = 4096 + 16;
struct MatrixState {
  sycl::queue queue;
  sycl::device device;
  bool matrix_ready = true;
  uint8_t matrix_seed[32]{};
#if MOM_MATRIX_HOO
  double canonical_matrix[4096]{}, matrix[4096]{};
  uint32_t scaled[PHASED_TABLE]{};
#else
  uint8_t matrix[4096]{};
#endif
};
// native/consts.h: the prefix of a device function's job refusal.
inline constexpr char JOB_REFUSED[] = "Job refused: ";
template <typename T>
#if MOM_MATRIX_HOO
static bool mom_hoohash_make_matrix(const uint8_t* input, T* matrix) {
#else
static bool make_matrix(const uint8_t* input, T* matrix) {
#endif
  ++preparations;
  std::fill_n(matrix, 4096, static_cast<T>(input[0]));
  if (stage == 1) std::rethrow_exception(injected);
  return true;
}
#if MOM_MATRIX_HOO
static uint32_t phased_coefficient(double entry) { return uint32_t(entry); }
#endif
static void sycl_wait_and_throw(sycl::event event, sycl::device) {
  event.owner->wait_and_throw();
  if (stage == 3) std::rethrow_exception(injected);
}
static void update_matrix(MatrixState& state, const uint8_t* input) {
#include "matrix.inc"
}
#else
#if defined(MOM_ZHASH_USM_FIXTURE)
constexpr unsigned initial_root_count = 0, max_roots = 4;
#else
constexpr unsigned initial_root_count = 3, max_roots = 512;
#endif
enum class SessionStatus { complete, device_error };
struct RunReport {
  SessionStatus status = SessionStatus::complete;
  std::string error;
  std::array<uint32_t, 5> overflow_counts{};
  std::array<uint32_t, 5> flat_counts{};
  uint32_t zero_root_count = initial_root_count, parent_misses = 0;
};
static unsigned converted;
struct Lifecycle {
  void device_error() { ++converted; }
};
struct ZHashSpec {
  static constexpr size_t header_length = 140;
  static constexpr unsigned proof_indices = 2;
};
struct ZHashLayout {
  static constexpr size_t max_candidate_roots = max_roots;
  static constexpr bool parent_bin_records = false;
  static constexpr unsigned result_counts = 6;
};
static void sycl_wait_and_throw(sycl::event event, sycl::device) { event.owner->wait_and_throw(); }
struct ReadbackSession {
  using Spec = ZHashSpec;
  using Layout = ZHashLayout;
  static constexpr unsigned fast_candidate_roots =
      Layout::max_candidate_roots < 256 ? Layout::max_candidate_roots : 256;
#if defined(MOM_ZHASH_USM_FIXTURE)
#include "zhash-fast-readback.inc"
#else
#include "nested-fast-readback.inc"
#endif
  sycl::queue queue_;
  Lifecycle lifecycle_;
  // Model the device layout independently of the extracted host packet.
  struct DevicePacket {
    std::array<uint32_t, 6> counts;
    std::array<uint8_t, max_roots> valid;
    std::array<uint32_t, fast_candidate_roots * Spec::proof_indices> leaves;
  } device_packet_{};
  static_assert(sizeof(DevicePacket) == sizeof(FastReadback));
  const void* result_counts_storage_ = &device_packet_;
  uint32_t flat_counts_[5]{};
};

#if defined(MOM_ZHASH_USM_FIXTURE)
namespace mom_equihash {
template <typename Spec>
static void hash_header_midstate(const uint8_t (&header)[Spec::header_length], uint64_t (&midstate)[8]) {
  for (unsigned word = 0; word < 8; ++word) midstate[word] = 0x1234567800000000ull | (uint64_t(header[0]) << 8) | word;
}
} // namespace mom_equihash
struct ZHashUsmSession : ReadbackSession {
  static constexpr size_t midstate_offset = (Spec::header_length + 7u) & ~size_t{7};
  static constexpr size_t input_storage_bytes = midstate_offset + 8u * sizeof(uint64_t);

  struct Options {
    bool collect_round_counts = false, collect_stage_times = false;
  } options_;
#include "zhash-host-fields.inc"
  uint8_t input_storage_[input_storage_bytes]{};
#include "zhash-destructor.inc"

  // Production allocate() runs in the constructor, so a throw here unwinds like the members do
  // when this fixture leaves scope.
  void allocate_host(bool host_usm_available = true) {
    const sycl::device device{host_usm_available};
#include "zhash-host-alloc.inc"
  }

  void seed_packet(const uint32_t seed) {
    std::memset(&device_packet_, 0x5a, sizeof(device_packet_));
    auto& [counts, valid, leaves] = device_packet_;
    std::iota(counts.begin(), counts.end(), seed);
    std::iota(valid.begin(), valid.end(), seed + 0x20u);
    std::iota(leaves.begin(), leaves.end(), seed + 0x40u);
  }

  RunReport run(const uint8_t (&header)[Spec::header_length]);
#include "zhash-error-report.inc"
};
#else
struct NestedSession : ReadbackSession {
  struct Options {
    bool collect_round_counts = true;
  } options_;
  FastReadback* fast_readback_ = nullptr;
  // The extracted tail copy addresses these sources after the complete fast window.
  uint32_t recovered_leaves_[max_roots * Spec::proof_indices]{};
  uint8_t recovered_valid_[max_roots]{};
  uint32_t* parent_misses_ = nullptr;
  bool admit_parents(RunReport&) const { return true; }
  NestedSession() { device_packet_.counts[5] = MOM_NESTED_TAIL ? fast_candidate_roots + 1 : 2; }
  RunReport run();
#include "error-report.inc"
};
#endif
#endif

#if defined(MOM_ZHASH_USM_FIXTURE)
static void run_success(ZHashUsmSession& session, const uint8_t seed, const unsigned expected_waits) {
  uint8_t header[ZHashSpec::header_length];
  std::memset(header, seed, sizeof(header));
  session.seed_packet(seed);
  if (session.host_input_ != nullptr) std::memset(session.host_input_, 0xa5, ZHashUsmSession::input_storage_bytes);
  if (session.fast_readback_ != nullptr) std::memset(session.fast_readback_, 0xa5, sizeof(*session.fast_readback_));
  const unsigned copy_start = copies, complete_start = completed, wait_start = waits;
  const RunReport report = session.run(header);
  require(report.status == SessionStatus::complete, "healthy host-USM session failed");
  require(report.overflow_counts[0] == seed && report.zero_root_count == seed + 5u,
          "readback counters differ from the current device packet");
  require(copies - copy_start == 2 && completed - complete_start == 2 && pending_copies.empty(),
          "session did not complete its ordered input and full-packet copies");
  TEST_REQUIRE(waits - wait_start == expected_waits);
}
#endif

int main(int argc, char** argv) {
#if defined(MOM_ZHASH_USM_FIXTURE)
  if (argc != 2) return 2;
  const std::string mode = argv[1];
#elif defined(MOM_MATRIX_FIXTURE) || defined(MOM_NESTED_FIXTURE)
  if (argc != 4) return 2;
#else
  if (argc != 5) return 2;
  const int mode = std::atoi(argv[4]);
#endif
#if !defined(MOM_ZHASH_USM_FIXTURE)
  stage = std::atoi(argv[1]);
  kind = transfer_fault_kind(argv[2]);
  cleanup_error = std::atoi(argv[3]) != 0;
#endif
  injected = transfer_fault(kind, "original host-transfer fault");
  return run_checked_main([&] {
#if defined(MOM_MATRIX_FIXTURE)
    MatrixState state;
    uint8_t old_header[32]{}, changed_header[32];
    std::memset(changed_header, 7, sizeof(changed_header));
    const auto caught = capture_exception([&] { update_matrix(state, changed_header); });
    require(stage ? caught == injected : !caught, "matrix error was swallowed/replaced");
    require(pending_copies.empty(), "matrix failure left a local-owner upload pending");
    require(state.matrix_ready == !stage, stage ? "failed changed header kept the previous matrix ready"
                                                : "completed changed header did not commit readiness");
    require(!std::memcmp(state.matrix_seed, stage ? old_header : changed_header, 32),
            stage ? "failed changed header committed its seed" : "completed changed header did not commit its seed");
    if (!stage) require(waits == 1, "completed matrix added a queue wait");
    const unsigned before_preparations = preparations, before_copies = copies;
    stage = 0;
    update_matrix(state, old_header);
    require(preparations == before_preparations + 1 && copies == before_copies + (MOM_MATRIX_HOO ? 2u : 1u),
            "old-header retry reused a matrix invalidated by the failed changed header");
    TEST_REQUIRE(state.matrix_ready && std::memcmp(state.matrix_seed, old_header, 32) == 0 && state.matrix[0] == 0);
    const unsigned cached_preparations = preparations, cached_copies = copies, cached_waits = waits;
    update_matrix(state, old_header);
    require(preparations == cached_preparations && copies == cached_copies && waits == cached_waits,
            "successful matrix cache hit added preparation, copies or waits");
    std::puts("PASS actual-source matrix readiness and retry");
#elif defined(MOM_ZHASH_USM_FIXTURE)
    const auto freed = [](unsigned expected) {
      require(host_free_calls == expected && live_host_allocations.empty(), "wrong host-USM release count or leak");
    };
    const bool both = mode == "fallback-both";
    if (mode == "buffers") {
      {
        ZHashUsmSession first, second;
        first.allocate_host();
        second.allocate_host();
        require(first.host_input_ && first.fast_readback_ && second.host_input_ && second.fast_readback_,
                "supported device did not allocate both per-session buffers");
        TEST_REQUIRE(first.host_input_ != second.host_input_ && first.fast_readback_ != second.fast_readback_);
        run_success(first, 0x11, 1);
        run_success(second, 0x31, 1);
        run_success(first, 0x51, 1);
      }
      freed(4);
    } else if (mode == "fallback-readback" || mode == "fallback-input" || both) {
      if (mode == "fallback-readback") host_null_call = 1;
      if (mode == "fallback-input") host_null_call = 2;
      {
        ZHashUsmSession session;
        session.allocate_host(!both);
        require((session.fast_readback_ == nullptr) == (mode == "fallback-readback" || both),
                "readback null allocation did not select its independent fallback");
        require((session.host_input_ == nullptr) == (mode == "fallback-input" || both),
                "input null allocation did not select its independent fallback");
        run_success(session, 0x29, session.fast_readback_ == nullptr ? 2 : 1);
      }
      freed(both ? 0 : 1);
    } else if (mode == "partial-free") {
      host_throw_call = 2;
      {
        ZHashUsmSession session;
        const bool failed = test::throws<std::bad_alloc>([&] { session.allocate_host(); });
        require(failed && host_free_calls == 0 && live_host_allocations.size() == 1 &&
                    session.fast_readback_ != nullptr && session.host_input_ == nullptr,
                "partial host allocation lost or freed its first buffer early");
      }
      freed(1);
    } else if (mode == "input-fault" || mode == "readback-fault") {
      const bool readback = mode == "readback-fault";
      if (readback) {
        host_null_call = 1;
        cleanup_error = true;
      }
      ZHashUsmSession session;
      session.allocate_host(readback);
      stage = readback ? 2 : 1;
      if (readback) fail_wait_call = 2;
      uint8_t header[ZHashSpec::header_length]{};
      const RunReport failed = session.run(header);
      TEST_REQUIRE(failed.status == SessionStatus::device_error && failed.error == "original host-transfer fault");
      require(pending_copies.empty() && completed == (readback ? 2u : 1u) && waits == (readback ? 4u : 1u),
              readback ? "readback guard did not retire the fallback packet before unwinding"
                       : "input guard did not retire its fallback source before returning");
      stage = 0;
      cleanup_error = false;
      run_success(session, readback ? 0x54 : 0x44, 2);
    } else {
      throw std::logic_error("unknown ZHash host-USM fixture mode");
    }
    std::puts("PASS actual-source ZHash host-USM lifetime, fallback and retirement");
#elif defined(MOM_NESTED_FIXTURE)
    NestedSession state;
    RunReport report;
    const auto caught = capture_exception([&] { report = state.run(); });
    require(pending_copies.empty(), "nested readback left its try-local destination pending");
    if (stage && kind == 0) {
      TEST_REQUIRE(!caught && converted == 1 && report.status == SessionStatus::device_error &&
                   report.error == "original host-transfer fault");
    } else {
      require(stage ? caught == injected : !caught, "nested primary exception was swallowed/replaced");
      require(converted == 0, "session converted a non-standard exception or healthy result");
    }
    TEST_REQUIRE(copies == (stage ? MOM_NESTED_FAIL_COPY : MOM_NESTED_COPIES));
    TEST_REQUIRE(waits == (MOM_NESTED_TAIL ? (stage ? 4u : 3u) : 2u));
    require(completed == (MOM_NESTED_TAIL ? 4u : 2u) - bool(stage),
            "nested failure retired the wrong accepted readbacks");
    std::puts("PASS actual-source nested readback and converted status");
#else
    State state;
#if defined(MOM_ENTRY_FIXTURE)
    const bool requested_shared = mode != 0;
    const auto dispatch_upload = dispatch_entry;
    constexpr auto lifetime_error = "accepted entry transfer outlived its host owner";
#else
    const bool requested_shared = mode == 1;
    const auto dispatch_upload = mode == 2 ? dispatch<true> : dispatch<false>;
    constexpr auto lifetime_error = "accepted transfer outlived its host owner";
#endif
    state.shared_io = requested_shared;
    const auto caught = upload_with_owners(state, dispatch_upload);
    require(stage ? caught == injected : !caught, "original exception was swallowed/replaced");
    require(!premature_retirements, lifetime_error);
    require(retirements == 2, "input or target owner retirement missing");
    require(pending_copies.empty() && waits == 1, "upload retirement or queue wait count changed");
    require(submits == submits_by_stage.at(stage), "fault retried a kernel or selected fallback");
#if defined(MOM_ENTRY_FIXTURE) && !MOM_ENTRY_OCTOPUS
    require(copies == 1 && completed == 1 && queries == (stage != 1), "Nexa staged entry retried a copy or query");
#else
    require(queries == (stage != 4), "dispatch retried after query failure");
#if defined(MOM_ENTRY_FIXTURE)
    constexpr unsigned uploads = 2;
#else
    const unsigned uploads = stage == 4 ? 2u : MOM_HOST_TRANSFER_UPLOADS;
#endif
    const unsigned expected_copies = requested_shared ? 0u : uploads;
    TEST_REQUIRE(copies == expected_copies && completed == expected_copies - (!requested_shared && stage == 4));
#endif
#if defined(MOM_ENTRY_FIXTURE)
#if MOM_ENTRY_OCTOPUS
    require(state.points_ready == !stage && state.target_ready == !stage,
            stage ? "Octopus fault kept header or target cache ready" : "Octopus success did not commit caches");
    const unsigned before_copies = copies, before_preparations = preparations;
    stage = 0;
    cleanup_error = false;
    HostOwner input, target;
    const auto retry = [&] { dispatch_entry(state, input.storage.get(), target.storage.get()); };
    retry();
    require(copies == before_copies + (caught ? expected_copies : 0u) &&
                preparations == before_preparations + bool(caught),
            "Octopus retry skipped invalidated uploads or preparation");
    require(state.points_ready && state.target_ready && state.header[0] == 0xa5 && state.target[0] == 0xa5,
            "Octopus retry did not commit the original header and target");
    const unsigned cached_copies = copies, cached_preparations = preparations;
    retry();
    TEST_REQUIRE(copies == cached_copies && preparations == cached_preparations && waits == 3);
#endif
    std::puts("PASS actual-source entry transfers and cache readiness");
#else
    std::puts("PASS actual-source host-transfer lifetime");
#endif
#endif
    return 0;
  }, "FAIL ");
}

// Each extracted catch also closes its run() method.
#if defined(MOM_ZHASH_USM_FIXTURE)
RunReport ZHashUsmSession::run(const uint8_t (&header)[Spec::header_length]) {
  RunReport report;
  try {
#include "zhash-input.inc"
    (void)stages;
    queue_.submit();
    const sycl::event verified{&queue_};
#include "zhash-readback.inc"
    if (std::memcmp(fast_readback, &device_packet_, sizeof(*fast_readback)) != 0)
      throw std::runtime_error("fast readback packet was not completely overwritten");
    if (std::memcmp(input_storage_, header, Spec::header_length) != 0)
      throw std::runtime_error("host input header differs after queue completion");
    for (size_t i = Spec::header_length; i < midstate_offset; ++i)
      if (input_storage_[i] != 0) throw std::runtime_error("host input padding retained bytes from a prior attempt");
    for (unsigned word = 0; word < 8; ++word) {
      const uint64_t expected = 0x1234567800000000ull | (uint64_t(header[0]) << 8) | word;
      if (std::memcmp(input_storage_ + midstate_offset + word * sizeof(expected), &expected, sizeof(expected)) != 0)
        throw std::runtime_error("host input midstate differs after queue completion");
    }
    return report;
#include "zhash-catch.inc"
#elif defined(MOM_NESTED_FIXTURE)
RunReport NestedSession::run() {
  RunReport report;
  const sycl::event verified{&queue_};
  try {
#include "nested.inc"
    return report;
#include "converted-catch.inc"
#endif
