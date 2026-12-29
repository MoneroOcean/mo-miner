#include <future>
#include <map>
#include <unordered_map>
#include "graph-owner.h"
#include "mom_env_flag.inc" // the production on/off switch parser (sycl/lib-internal.h)

static int mode, proof_size, owner, route, run_ahead;
static int seeds, trims, waits, copies, thread_attempts;
static int trims_at_first_graph_wait = -1;
static const void* original_exception;
static bool recovery_ready;
static unsigned recovery_reads, graph_copies;
// In-order device model: submitted kernels run on the host when a wait or a queued copy retires them. With run_ahead
// a wait retires every queued kernel, so a graph read after its own wait can already see the next graph's writes.
static std::vector<std::function<void()>> device_ops;
static size_t device_ran;
static void run_device(const size_t limit) {
  while (device_ran < limit && device_ran < device_ops.size()) device_ops[device_ran++]();
}
namespace sycl {
struct event {
  size_t op = 0; // device ops that are complete once this event is
};
template <int D> struct nd_item {
  uint32_t get_global_id(int) const { return 0; }
  uint32_t get_local_id(int) const { return 0; }
  void barrier(access::fence_space) const {}
};
struct handler {
  std::function<void()> op;
  // Flat kernels (the host-slot publish) run when retired; the nd-range recovery kernel is not modeled.
  template <typename F> void parallel_for(range<1> r, F f) {
    op = [r, f] {
      for (size_t i = 0; i != r.size; ++i) f(id<1>{i});
    };
  }
  template <typename R, typename F> void parallel_for(R, F) {}
};
template <typename T, int D> struct local_accessor {
  mutable T data[64]{};
  local_accessor(range<D>, handler&) {}
  T& operator[](size_t i) const { return data[i]; }
};
struct queue {
  device get_device() const;
  event memcpy(void* destination, const void* source, size_t bytes, event = {});
  template <typename T> event fill(T*, T, size_t, event = {}) { return {device_ops.size()}; }
  template <typename F> event submit(F f) {
    handler h;
    f(h);
    device_ops.push_back(h.op ? h.op : [] {});
    return {device_ops.size()};
  }
  void wait_and_throw() { run_device(device_ops.size()); }
};
}
#include "cleanup.inc"
// Host-slot memory is empty on the buffer route (no host USM).
template <typename T> using UsmPtr = std::unique_ptr<T[]>;
struct GraphEdges : std::vector<sycl::uint2> {
  using std::vector<sycl::uint2>::vector;
  GraphEdges(const GraphEdges& other) : std::vector<sycl::uint2>(other) { ++graph_copies; }
  GraphEdges(GraphEdges&&) = default;
};
static void inject() {
  original_exception = nullptr;
  throw_fault_kind(3, "C29 submitted graph fault", &original_exception);
}
sycl::device sycl::queue::get_device() const {
  if (mode == 1 || mode == 10) inject();
  return {};
}
constexpr uint32_t EDGE_BITS = 29, NUM_EDGES = 1u << EDGE_BITS, EDGE_BLOCK_SIZE = 64, EDGE_BLOCK_MASK = 63;
constexpr uint64_t EDGE_MASK = NUM_EDGES - 1;
constexpr uint32_t MAX_TRIMMED_EDGE_COUNT = 64;
static uint32_t c29_max_trimmed_edges(const sycl::device&) { return MAX_TRIMMED_EDGE_COUNT; }
#define MOM_SYCL_KERNEL_ARGS_RESTRICT
static void siphash_fill_block(std::array<uint64_t, 4>, uint64_t, uint64_t* out) {
  std::fill_n(out, EDGE_BLOCK_SIZE, 0);
}
struct C29Buffers {
  UsmPtr<uint32_t> buffer_trimmed_edge_count{std::make_unique<uint32_t[]>(1)};
  UsmPtr<sycl::uint2> buffer_trimmed_edges_u2{std::make_unique<sycl::uint2[]>(MAX_TRIMMED_EDGE_COUNT)};
  UsmPtr<uint64_t> recovery_edges{std::make_unique<uint64_t[]>(42)};
  UsmPtr<uint32_t> recovery_nonces{std::make_unique<uint32_t[]>(42)};
};
using C29GlobalAtomicRef = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                            sycl::access::address_space::global_space>;
struct C29Profile {
  C29Profile(unsigned, uint64_t, unsigned, sycl::device, uint32_t) {}
  void mark(const char*) {}
  void add_event(const char*, sycl::event) {}
  void print_events() {}
  void finish(const std::vector<sycl::uint2>&) {}
};
// Graph g's trimmed edges are one cycle on vertex ids g * 1000 + i, so a read of another graph's edges is visible.
static void write_ring(sycl::uint2* out, const uint32_t graph) {
  const uint32_t base = graph * 1000, n = static_cast<uint32_t>(proof_size) / 2;
  for (uint32_t i = 0; i != n; ++i) {
    out[i * 2] = {base + i, base + i};
    out[i * 2 + 1] = {base + (i + 1) % n, base + i};
  }
}
// The trimming tail: when retired, graph `trims` leaves its edges in the shared device buffers.
static sycl::event queue_fixture_tail(C29Buffers& buffers) {
  const uint32_t graph = static_cast<uint32_t>(trims);
  device_ops.push_back([&buffers, graph] {
    buffers.buffer_trimmed_edge_count.get()[0] = static_cast<uint32_t>(proof_size);
    write_ring(buffers.buffer_trimmed_edges_u2.get(), graph);
  });
  return {device_ops.size()};
}
#include "cycle.inc"
#include "result-state.inc"
#include "job-boundary.inc"
#include "pipeline-state.inc"
struct C29State {
  sycl::device device;
  sycl::queue queue;
  C29Buffers buffers;
  C29HostOutput outputs[2];
  std::shared_ptr<C29ResultState> result_state = std::make_shared<C29ResultState>();
  std::vector<std::future<void>> search_futures;
  std::optional<C29PendingGraph> pending;
  std::optional<sycl::queue> publish_queue;
  unsigned next_slot = 0;
  std::mutex mutex;
};
#include "activate.inc"
static int c29_portable_test(const uint8_t*, unsigned, uint8_t*, const std::string&) {
  throw std::logic_error("hardware/portable guard unexpectedly selected");
}
static void rx_blake2b(void* output, size_t n, const void*, size_t) { std::memset(output, 31, n); }
sycl::event sycl::queue::memcpy(void* destination, const void* source, size_t bytes, event) {
  const auto active = active_state<C29State>;
  if (active && source == active->buffers.recovery_nonces.get()) {
    require(recovery_ready, "recovery readback bypassed the low-CPU completion boundary");
    ++recovery_reads;
  }
  device_ops.push_back([destination, source, bytes] { std::memcpy(destination, source, bytes); });
  return {device_ops.size()};
}
static void sycl_wait_and_throw(sycl::event event, sycl::device) {
  ++waits;
  if (event.op && trims_at_first_graph_wait < 0) trims_at_first_graph_wait = trims;
  if (mode == 4 || (mode == 9 && waits == 1)) inject();
  if (mode == 8 || mode == 10) recovery_ready = true;
  run_device(run_ahead ? device_ops.size() : event.op);
}
// A queued copy retires everything queued before it, so it reads the newest graph's edges.
template <typename T> static void c29_read_buffer(sycl::queue&, const T* buffer, T* out, size_t n) {
  ++copies;
  if (mode == (std::is_same_v<T, uint32_t> ? 5 : 6)) inject();
  run_device(device_ops.size());
  std::copy_n(buffer, n, out);
}
// Deterministic host-task boundary; the actual moved completion guard and cycle body are retained.
static std::vector<std::packaged_task<void()>> tasks;
template <typename F> static std::future<void> TestAsync(std::launch, F&& fn) {
  ++thread_attempts;
  if (mode == 7) throw std::runtime_error("thread unavailable");
  tasks.emplace_back(std::move(fn));
  return tasks.back().get_future();
}
#include "search.inc"
static int call(unsigned job, unsigned proof, const uint8_t* input, unsigned n, uint8_t* output, uint32_t* edges,
                uint64_t* nonce, const std::string& dev) {
  ++calls;
  return c29(job, proof, input, n, output, edges, nonce, dev);
}
static const std::string m_job_token = "fixture-token";
static uint8_t input[4] = {0, 0, 0, 71};
static uint8_t* nonce_address() { return input; }

// Two graphs, then a poll: through the real Core dispatch (owner) or the entry. With host slots (route 0, or route 2
// where a publish queue copies into them) a graph is read only after the next one is queued; without them (route 1)
// each graph is read before the next is queued.
struct C29Fixture : GraphFixture<C29State> {
  C29Fixture() : GraphFixture(mode >= 8 ? 73u : 0u) {}

  bool submit(decltype(&call) entry, int expected) {
    int result = -9;
    try {
      result = entry(9, proof_size, input, sizeof(input), output, edges, &nonce, "fixture");
    } catch (const sycl::exception& error) {
      require(&error == original_exception && result == -9, "submitted exception identity or result changed");
      return false;
    }
    require(result == expected, "graph entry return changed");
    return true;
  }

  void run() {
    if (route == 2) state.publish_queue.emplace();
    if (route != 1)
      for (C29HostOutput& slot : state.outputs) {
        slot.count = std::make_unique<uint32_t[]>(1);
        slot.edges = std::make_unique<sycl::uint2[]>(MAX_TRIMMED_EDGE_COUNT);
      }
    const bool submit_fault = mode >= 1 && mode <= 3, finish_fault = mode >= 4 && mode <= 6;
    const bool fault = submit_fault || finish_fault;
    // A submission fault ends the first call. A graph's wait or readback fault ends the call that reads it: the first
    // call without host slots, the second with them (after its own graph was queued and is then dropped).
    const int faulted_call = submit_fault || (finish_fault && route == 1) ? 1 : finish_fault ? 2 : 0;
    if (owner) {
      GraphOwner{DEV::C29_GPU, "c29"}.compute(output, edges);
      GraphOwner::check_dispatch(faulted_call, "C29 submitted graph fault");
    } else {
      const bool first = submit(call, 0);
      if (first) require(waits == (route == 1), "the first graph was not left queued (host slots) or read (buffers)");
      const bool completed = first && submit(call, 0);
      require(completed != fault && calls == (fault ? faulted_call : 2), "submitted graph fault was swallowed");
    }
    // Hand over the queued graph as the loop does once it has no more graphs to give.
    const int poll = c29(9, proof_size, input, 0, output, edges, &nonce, "fixture");
    require(!state.pending, "a queued graph outlived the poll");
    require(poll == (fault || mode == 7 ? -1 : 0), "poll did not report the running searches");
    require(nonce == 71 && output[0] == 23, "failed/pending graph committed nonce/output");
    if (!fault)
      require(trims_at_first_graph_wait == (route != 1 ? 2 : 1),
              route != 1 ? "a graph was read before the next graph was queued" : "a graph was read late");
    const int finished = fault ? 0 : 2;
    const size_t searches = mode == 7 ? 0u : static_cast<size_t>(finished);
    require(thread_attempts == finished, "fault started a CPU cycle thread");
    require(tasks.size() == searches, "thread-start boundary changed");
    require(graph_copies == 0, "cycle thread copied the retired graph");
    for (auto& task : tasks) task();
    tasks.clear();
    require(state.result_state->running_searches.empty(), "completion guard left a stale running graph");
    require(state.result_state->solutions.size() == searches, "valid cycle/legacy thread-start result changed");
    uint32_t graph = 0;
    for (const auto& solution : state.result_state->solutions) {
      ++graph;
      TEST_REQUIRE(solution.edges.size() == static_cast<unsigned>(proof_size) && solution.job_ref == 9 &&
                   solution.nonce == 71);
      for (const auto& edge : solution.edges)
        require(edge.x() / 1000 == graph && edge.y() / 1000 == graph,
                "a graph was searched with another graph's edges");
      for (const auto word : solution.seed) require(word == 0x1f1f1f1f1f1f1f1fULL, "valid graph seed changed");
    }
  }

  void run_recovery() {
    state.result_state->active_job_ref = 9;
    C29QueuedSolution solution{};
    solution.job_ref = 9;
    solution.nonce = 72;
    solution.edges.resize(proof_size);
    state.result_state->solutions.push_back(std::move(solution));
    const bool success = mode != 9;
    require(submit(c29, 1) == success, "recovery fault was swallowed or proof was lost");
    require(waits == (success ? 2 : 1) && recovery_reads == (success ? 1u : 0u),
            "recovery did not retire before readback");
    require(nonce == (success ? 72u : 71u) && output[0] == (success ? 31 : 23) && edges[0] == (success ? 0u : 73u),
            "recovery committed partial output");
  }
};

int main(int argc, char** argv) {
  if (!read_fault_args(argc, argv, {&mode, &proof_size, &owner, &route, &run_ahead})) return 2;
  unsetenv("MOM_C29_TEST_EDGE");
  unsetenv("MOM_C29_PIPELINE");
  return run_checked_test("PASS actual-source C29 submitted fault boundary", [] {
    C29Fixture fixture;
    if (mode >= 8) fixture.run_recovery();
    else fixture.run();
  });
}

void GraphOwner::compute(uint8_t* m_output, void* m_gpu_aux) {
  const auto m_input = input;
  const uint64_t m_nonce64 = 0;
  const Shape m_shape{4, static_cast<unsigned>(proof_size), sizeof(input)};
  struct {
    unsigned graphs = 0;
    void record_c29(unsigned length, int) {
      require(length == sizeof(input), "C29 telemetry input length changed");
      ++graphs;
    }
  } ls;
  for (int tick = 0; tick != 2; ++tick) {
#include "active-guard.inc"
    int dev_sols = 0;
    uint64_t dev_nonce = 0, dev_hashes = 0; // accounting.inc reads dev_hashes for Autolykos2
    try {
      switch (m_dev) {
#include "dispatch.inc"
      default: throw std::logic_error("unexpected device");
      }
#include "compute-catch.inc"
#include "accounting.inc"
    }
    require(ls.graphs == m_hash_count, "C29 telemetry did not follow completed dispatches");
  }
