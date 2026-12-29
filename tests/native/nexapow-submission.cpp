// Host-only source-derived check for the NexaPoW monolithic submission boundary.
// The compiler-policy test supplies the production Result and entry scope below; this file only
// provides a tiny in-order queue that records command order and retires accepted host transfers.

#include "pow-target.h"

#define MOM_TEST_CUSTOM_EVENT
#define MOM_TEST_CUSTOM_QUEUE
#include "fault-harness.h"

enum EventKind { clear_event, search_event, copy_event };

enum Fault { healthy, submit_fault, search_wait_fault, readback_wait_fault };

struct Control {
  Fault fault = healthy;
  std::string order;
  unsigned copies = 0, submits = 0, waits = 0;
  unsigned premature_retirements = 0;
  unsigned chunk = 1u << 20;         // what nexapow_monolithic_chunk returns
  std::vector<std::size_t> launches; // each search launch's range
};

static Control control;
static PendingCopyQueue pending_copies;
static std::exception_ptr primary_error;

static void event_wait(const int kind) {
  ++control.waits;
  control.order.push_back('W');
  if ((kind == search_event && control.fault == search_wait_fault) ||
      (kind == copy_event && control.fault == readback_wait_fault))
    std::rethrow_exception(primary_error);
  pending_copies.drain();
}

namespace sycl {
struct event {
  int kind;
  void wait_and_throw() const { event_wait(kind); }
};

struct handler {
  template <typename Kernel, typename Function> void parallel_for(const range<1> launch, Function function) {
    control.launches.push_back(launch.size);
    for (std::size_t item = 0; item < launch.size; ++item) function(id<1>{item});
  }
};

struct queue {
  device get_device() const { return {}; }

  event memcpy(void* const destination, const void* const source, const std::size_t bytes) {
    ++control.copies;
    control.order.push_back('C');
    pending_copies.enqueue(destination, source, bytes);
    return {copy_event};
  }

  event memset(void* const destination, const int value, const std::size_t bytes) {
    control.order.push_back('M');
    std::memset(destination, value, bytes);
    return {clear_event};
  }

  template <typename Function> event submit(Function function) {
    ++control.submits;
    control.order.push_back('S');
    if (control.fault == submit_fault) std::rethrow_exception(primary_error);
    // Successful in-order execution sees every upload. A failed submission or wait leaves
    // pending transfers for the caller's guard to retire.
    if (control.fault != search_wait_fault) {
      pending_copies.drain();
      handler h;
      function(h);
    }
    return {search_event};
  }

  void wait_and_throw() { event_wait(clear_event); }
};
} // namespace sycl

#include "mom_env_flag.inc" // the production on/off switch parser (sycl/lib-internal.h)
#include "cleanup.inc"

static void sycl_wait_and_throw(const sycl::event event, const sycl::device&) { event.wait_and_throw(); }

#include "result.inc"

class SearchKernel;

#ifndef MOM_SYCL_KERNEL_ARGS_RESTRICT
#define MOM_SYCL_KERNEL_ARGS_RESTRICT
#endif

static unsigned nexapow_monolithic_chunk(const sycl::device&) { return control.chunk; }

static bool np_hash_one(const uint8_t*, const uint8_t*, const uint64_t, uint8_t hash[32], const unsigned, const void*) {
  for (unsigned i = 0; i < 32; ++i) hash[i] = static_cast<uint8_t>(0x5a + i);
  return true;
}

struct State {
  sycl::device device;
  sycl::queue queue;
  uint8_t header[32]{}, extranonce[8]{}, target[32]{};
  Result result_storage{};
  Result* result = &result_storage;
  struct {
    const void* get() const { return nullptr; }
  } generator;

  void init_portable() {}
};

static int run_entry(State& state, const uint8_t* const input, uint8_t* const output, uint64_t* const pnonce,
                     const uint8_t* const target, const unsigned count) {
  const uint64_t first = *pnonce;
  constexpr unsigned extra_bytes = 8;
  constexpr bool is_test = false;
#include "entry.inc"
}

template <std::size_t Size> struct HostOwner {
  std::array<uint8_t, Size> bytes{};

  ~HostOwner() {
    if (pending_copies.touches_source(bytes.data(), Size)) ++control.premature_retirements;
  }
};

static void reset(const Fault fault) {
  control = {};
  control.fault = fault;
  pending_copies.clear();
  primary_error = std::make_exception_ptr(std::runtime_error("NexaPoW submission fault"));
}

static void run_case(const Fault fault, const char* const expected_order, const unsigned expected_waits) {
  reset(fault);
  State state;
  uint8_t output[Result::kCapacity * 32]{};
  uint64_t nonce = 7;
  std::exception_ptr caught;
  int result = -1;
  {
    HostOwner<40> input;
    HostOwner<32> target;
    input.bytes.fill(0x11);
    target.bytes.fill(0xff);
    caught = capture_exception(
        [&] { result = run_entry(state, input.bytes.data(), output, &nonce, target.bytes.data(), 1); });
    require(pending_copies.empty(), "host-transfer guard left an accepted copy pending");
  }
  require(control.premature_retirements == 0, "host-transfer guard retired a caller-owned buffer too late");
  require(control.order == expected_order, "NexaPoW command order changed");
  require(control.waits == expected_waits, "NexaPoW added or skipped a required wait");
  require((fault == healthy) == !caught, "NexaPoW fault was swallowed or invented");
  if (fault == healthy) {
    require(result == 1 && nonce == 7, "healthy NexaPoW result changed");
    for (unsigned i = 0; i < 32; ++i)
      require(output[i] == static_cast<uint8_t>(0x5a + i), "healthy NexaPoW readback changed");
    require(control.copies == 4 && control.submits == 1, "healthy NexaPoW submission/readback count changed");
  } else {
    require(caught == primary_error, "NexaPoW replaced the original submission fault");
    require(control.submits == 1, "NexaPoW retried a failed submission");
  }
}

// A batch larger than one launch: consecutive launches of at most `chunk` nonces cover it exactly once, and only the
// last one is waited for. Every nonce meets the target, so the nonces read back show the coverage.
static void run_chunked(const unsigned count, const unsigned chunk, const std::vector<std::size_t>& expected) {
  reset(healthy);
  control.chunk = chunk;
  State state;
  uint8_t output[Result::kCapacity * 32]{};
  uint64_t nonces[Result::kCapacity] = {7};
  HostOwner<40> input;
  HostOwner<32> target;
  target.bytes.fill(0xff);
  const int hits = run_entry(state, input.bytes.data(), output, nonces, target.bytes.data(), count);
  require(control.launches == expected, "NexaPoW monolithic launches do not split the batch at the chunk");
  require(control.order == "CCCM" + std::string(expected.size(), 'S') + "WCW", "NexaPoW chunked command order changed");
  require(hits == static_cast<int>(std::min<unsigned>(count, Result::kCapacity)), "NexaPoW chunked hit count changed");
  for (int i = 0; i < hits; ++i) require(nonces[i] == 7u + static_cast<unsigned>(i), "NexaPoW chunk nonces overlap");
}

int main() {
  return run_checked_test("PASS actual-source NexaPoW monolithic submission order", [] {
    // Three uploads, memset, search, search completion, result readback, readback completion.
    run_case(healthy, "CCCMSWCW", 2);
    // A failed search submission is retired by the production host-transfer guard only.
    run_case(submit_fault, "CCCMSW", 1);
    // A post-submit device fault is preserved while the guard drains accepted uploads.
    run_case(search_wait_fault, "CCCMSWW", 2);
    // The final result-copy wait remains part of the production readback contract.
    run_case(readback_wait_fault, "CCCMSWCWW", 3);
    run_chunked(10, 4, {4, 4, 2});
    run_chunked(8, 4, {4, 4});
    run_chunked(3, 4, {3});
  }, "FAIL ");
}
