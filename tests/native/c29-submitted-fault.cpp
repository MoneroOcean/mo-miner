#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>
#include "mom_env_flag.inc" // the production on/off switch parser (sycl/lib-internal.h)

static int mode, proof_size, owner, route, run_ahead;
static int calls, seeds, trims, waits, copies, thread_attempts, threads, errors, clears;
static int trims_at_first_graph_wait = -1;
static const void* original_exception;
static bool m_has_fn = true;
static bool recovery_ready;
static unsigned recovery_reads;
static unsigned graph_copies;
static std::string last_error;
static bool last_device_failed;
static void require(bool ok, const char* message) {
  if (!ok) throw std::logic_error(message);
}
// In-order device model: submitted kernels run on the host when a wait or a queued copy retires them. With run_ahead
// a wait retires every queued kernel, so a graph read after its own wait can already see the next graph's writes.
static std::vector<std::function<void()>> device_ops;
static size_t device_ran;
static void run_device(const size_t limit) {
  while (device_ran < limit && device_ran < device_ops.size()) device_ops[device_ran++]();
}
namespace sycl {
struct exception : std::runtime_error {
  using std::runtime_error::runtime_error;
};
struct device {};
struct event {
  size_t op = 0; // device ops that are complete once this event is
};
struct uint2 {
  uint32_t a = 0, b = 0;
  uint2() = default;
  uint2(uint32_t x, uint32_t y) : a(x), b(y) {}
  uint32_t x() const { return a; }
  uint32_t y() const { return b; }
};
struct ulong4 {
  template <typename... T> explicit ulong4(T...) {}
};
enum { read_only, write_only, read_write, no_init };
namespace access {
enum class fence_space { local_space };
enum class address_space { local_space };
}
enum class memory_order { relaxed };
enum class memory_scope { work_group };
template <int D> struct range {
  size_t size;
  explicit range(size_t n) : size(n) {}
};
template <int D> struct id {
  size_t value;
  size_t operator[](int) const { return value; }
};
template <int D> struct nd_range {
  nd_range(range<D>, range<D>) {}
};
template <int D> struct nd_item {
  uint32_t get_global_id(int) const { return 0; }
  uint32_t get_local_id(int) const { return 0; }
  void barrier(access::fence_space) const {}
};
struct handler {
  std::function<void()> op;
  template <typename A, typename T> void fill(A, T) {}
  // A copy of a whole accessor into host memory (the publish queue's host-slot copies).
  template <typename A, typename T> void copy(A source, T* destination) {
    op = [source, destination] { std::copy(source.value.data.begin(), source.value.data.end(), destination); };
  }
  // Flat kernels (the host-slot publish) run when retired; the nd-range recovery kernel is not modeled.
  template <typename F> void parallel_for(range<1> r, F f) {
    op = [r, f] {
      for (size_t i = 0; i != r.size; ++i) f(id<1>{i});
    };
  }
  template <typename R, typename F> void parallel_for(R, F) {}
};
template <typename T, int D> struct buffer {
  std::vector<T> data;
  explicit buffer(range<D> r) : data(r.size) {}
  buffer(T* input, range<D>) : data(input, input + proof_size) {}
};
template <typename T, int D> struct accessor {
  buffer<T, D>& value;
  accessor(buffer<T, D>& b, handler&, int, int = 0) : value(b) {}
  T& operator[](size_t i) const { return value.data[i]; }
};
template <typename T, int D> accessor(buffer<T, D>&, handler&, int) -> accessor<T, D>;
template <typename T, int D> accessor(buffer<T, D>&, handler&, int, int) -> accessor<T, D>;
template <typename T, int D> struct host_accessor {
  buffer<T, D>& value;
  host_accessor(buffer<T, D>& b, int) : value(b) {
    require(recovery_ready, "recovery readback bypassed the low-CPU completion boundary");
    ++recovery_reads;
  }
  T* get_pointer() const { return value.data.data(); }
};
template <typename T, int D> host_accessor(buffer<T, D>&, int) -> host_accessor<T, D>;
template <typename T, int D> struct local_accessor {
  mutable T data[64]{};
  local_accessor(range<D>, handler&) {}
  T& operator[](size_t i) const { return data[i]; }
};
template <typename T, memory_order, memory_scope, access::address_space> struct atomic_ref {
  T& value;
  explicit atomic_ref(T& v) : value(v) {}
  T fetch_min(T other) {
    const T before = value;
    value = std::min(value, other);
    return before;
  }
};
struct queue {
  device get_device() const;
  template <typename F> event submit(F f) {
    handler h;
    f(h);
    device_ops.push_back(h.op ? h.op : [] {});
    return {device_ops.size()};
  }
};
template <typename T> T min(T a, T b) { return std::min(a, b); }
}
template <typename T> struct UsmPtr { // host-slot memory; empty on the buffer route (no host USM)
  std::unique_ptr<T[]> data;
  T* get() const { return data.get(); }
  explicit operator bool() const { return static_cast<bool>(data); }
};
struct GraphEdges : std::vector<sycl::uint2> {
  using std::vector<sycl::uint2>::vector;
  GraphEdges(const GraphEdges& other) : std::vector<sycl::uint2>(other) { ++graph_copies; }
  GraphEdges(GraphEdges&&) = default;
};
static void inject() {
  try {
    throw sycl::exception("C29 submitted graph fault");
  } catch (const sycl::exception& error) {
    original_exception = &error;
    throw;
  }
}
sycl::device sycl::queue::get_device() const {
  if (mode == 1 || mode == 10) inject();
  return {};
}
constexpr uint32_t EDGE_BITS = 29, NUM_EDGES = 1u << EDGE_BITS, EDGE_BLOCK_SIZE = 64, EDGE_BLOCK_MASK = 63;
constexpr uint64_t EDGE_MASK = NUM_EDGES - 1;
constexpr uint32_t MAX_TRIMMED_EDGE_COUNT = 64;
static uint32_t c29_max_trimmed_edges(const sycl::device&) { return MAX_TRIMMED_EDGE_COUNT; }
static uint32_t c29_trim_rounds(const sycl::device&, size_t) { return 1; }
#define MOM_SYCL_KERNEL_ARGS_RESTRICT
static void siphash_fill_block(std::array<uint64_t, 4>, uint64_t, uint64_t* out) {
  std::fill_n(out, EDGE_BLOCK_SIZE, 0);
}
struct C29Buffers {
  sycl::buffer<uint32_t, 1> buffer_trimmed_edge_count{sycl::range<1>{1}};
  sycl::buffer<sycl::uint2, 1> buffer_trimmed_edges_u2{sycl::range<1>{MAX_TRIMMED_EDGE_COUNT}};
};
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
    buffers.buffer_trimmed_edge_count.data[0] = static_cast<uint32_t>(proof_size);
    write_ring(buffers.buffer_trimmed_edges_u2.data.data(), graph);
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
static C29State* active;
template <typename State> static State& persistentDeviceState(const std::string& dev) {
  require(dev == "fixture", "device binding changed");
  return *active;
}
#include "activate.inc"
static int c29_portable_test(const uint8_t*, unsigned, uint8_t*, const std::string&) {
  throw std::logic_error("hardware/portable guard unexpectedly selected");
}
static void rx_blake2b(void* output, size_t n, const void*, size_t) { std::memset(output, 31, n); }
struct Atomic {
  uint32_t fetch_min(uint32_t n) { return n; }
};
template <typename A> static Atomic c29_global_atomic(const A&, size_t) { return {}; }
static void sycl_wait_and_throw(sycl::event event, sycl::device) {
  ++waits;
  if (event.op && trims_at_first_graph_wait < 0) trims_at_first_graph_wait = trims;
  if (mode == 4 || mode == 9) inject();
  if (mode == 8 || mode == 10) recovery_ready = true;
  run_device(run_ahead ? device_ops.size() : event.op);
}
// A queued copy retires everything queued before it, so it reads the newest graph's edges.
template <typename T> static void c29_read_buffer(sycl::queue&, sycl::buffer<T, 1>& buffer, T* out, unsigned n) {
  ++copies;
  if (mode == (std::is_same<T, uint32_t>::value ? 5 : 6)) inject();
  run_device(device_ops.size());
  std::copy_n(buffer.data.data(), n, out);
}
// Deterministic host-task boundary; the actual moved completion guard and cycle body are retained.
struct Task {
  virtual ~Task() = default;
  virtual void run() = 0;
};
static std::vector<std::unique_ptr<Task>> tasks;
template <typename F> struct AsyncTask : Task {
  F fn;
  std::promise<void> promise;
  explicit AsyncTask(F&& value) : fn(std::move(value)) {}
  std::future<void> get_future() { return promise.get_future(); }
  void run() override {
    try {
      fn();
      promise.set_value();
    } catch (...) { promise.set_exception(std::current_exception()); }
  }
};
template <typename F> static std::future<void> TestAsync(std::launch, F&& fn) {
  ++thread_attempts;
  if (mode == 7) throw std::runtime_error("thread unavailable");
  auto task = std::make_unique<AsyncTask<F>>(std::move(fn));
  std::future<void> result = task->get_future();
  ++threads;
  tasks.push_back(std::move(task));
  return result;
}
#include "search.inc"
static int call(unsigned job, unsigned proof, const uint8_t* input, unsigned n, uint8_t* output, uint32_t* edges,
                uint64_t* nonce, const std::string& dev) {
  ++calls;
  return c29(job, proof, input, n, output, edges, nonce, dev);
}
#include "describe-exception.inc"
static void send_error(const std::string& value, bool device_failed) {
  ++errors;
  last_error = value;
  last_device_failed = device_failed;
}
static void clear_fn() {
  ++clears;
  m_has_fn = false;
}
enum class DEV { C29_GPU, C30_GPU, PEARLHASH_GPU, ZCASH_EQUIHASH_GPU, BEAMHASH3_GPU };
static uint64_t pearlhash_attempt_hashes(unsigned, unsigned, unsigned, unsigned) { return 0; }
static uint8_t input[4] = {0, 0, 0, 71};
static uint8_t* nonce_address() { return input; }
static std::atomic<uint64_t> m_hash_count{0};
static void compute_owner(uint8_t* output, uint32_t* edges) {
  const DEV m_dev = DEV::C29_GPU;
  const bool is_test = false, is_gpu = true;
  const unsigned dispatch_job_ref = 9;
  const uint64_t m_nonce64 = 0;
  const struct {
    unsigned nonce_bytes, cuckaroo_proof_size, input_len;
    unsigned pearlhash_n = 1, pearlhash_k = 1, pearlhash_rank = 1;
    uint64_t nicehash_mask = 0;
  } m_shape{4, static_cast<unsigned>(proof_size), sizeof(input)};
  const bool loop_stats = true;
  struct {
    unsigned graphs = 0;
    void record_c29(unsigned length, int) {
      require(length == sizeof(input), "C29 telemetry input length changed");
      ++graphs;
    }
  } ls;
  const auto m_input = input;
  const unsigned m_batch = 1;
  const auto m_output = output;
  void* m_gpu_aux = edges;
  const std::string m_dev_str = "fixture", m_algo_str = "c29";
  struct {
    decltype(&call) gpu_cuckaroo = call;
  } m_fn;
  for (int tick = 0; tick != 2; ++tick) {
#include "active-guard.inc"
    int dev_sols = 0;
    uint64_t dev_nonce = 0;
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

  // Two graphs, then a poll: through the real Core dispatch (owner) or the entry. With host slots (route 0, or route 2
  // where a publish queue copies into them) a graph is read only after the next one is queued; without them (route 1)
  // each graph is read before the next is queued.
  static void run() {
    C29State state;
    active = &state;
    if (route == 2) state.publish_queue.emplace();
    if (route != 1)
      for (C29HostOutput& output : state.outputs) {
        output.count.data.reset(new uint32_t[1]());
        output.edges.data.reset(new sycl::uint2[MAX_TRIMMED_EDGE_COUNT]());
      }
    uint8_t output[32];
    std::memset(output, 23, sizeof(output));
    uint32_t edges[42]{};
    uint64_t nonce = 71;
    const bool submit_fault = mode >= 1 && mode <= 3, finish_fault = mode >= 4 && mode <= 6;
    const bool fault = submit_fault || finish_fault;
    // A submission fault ends the first call. A graph's wait or readback fault ends the call that reads it: the first
    // call without host slots, the second with them (after its own graph was queued and is then dropped).
    const int faulted_call = submit_fault || (finish_fault && route == 1) ? 1 : finish_fault ? 2 : 0;
    if (owner) {
      compute_owner(output, edges);
      require(calls == (fault ? faulted_call : 2), "compute continued dispatching a faulted graph");
      require(errors == (fault ? 1 : 0) && clears == (fault ? 1 : 0) && m_has_fn != fault,
              "real Core catch did not report and clear the submitted fault");
      // Graphs count when queued: a faulted call commits nothing, but an earlier call already counted its graph.
      require(m_hash_count == static_cast<uint64_t>(fault ? faulted_call - 1 : 2),
              "a faulted call committed hash accounting");
      if (fault)
        require(last_error == "Compute function exception: C29 submitted graph fault" && last_device_failed,
                "compute error lost the original SYCL detail or its device failure");
    } else {
      bool caught = false;
      for (int graph = 1; graph <= 2 && !caught; ++graph) {
        int result = -9;
        try {
          result = call(9, proof_size, input, sizeof(input), output, edges, &nonce, "fixture");
        } catch (const sycl::exception& error) {
          caught = true;
          require(&error == original_exception, "submitted exception identity changed");
        }
        require(result == (caught ? -9 : 0), "graph entry return changed");
        if (graph == 1 && !caught)
          require(waits == (route != 1 ? 0 : 1), "the first graph was not left queued (host slots) or read (buffers)");
      }
      require(caught == fault && calls == (fault ? faulted_call : 2), "submitted graph fault was swallowed by the entry");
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
    require(thread_attempts == finished, "fault started a CPU cycle thread");
    require(threads == (mode == 7 ? 0 : finished), "thread-start boundary changed");
    require(graph_copies == 0, "cycle thread copied the retired graph");
    for (auto& task : tasks) task->run();
    tasks.clear();
    require(state.result_state->running_searches.empty(), "completion guard left a stale running graph");
    require(state.result_state->solutions.size() == (mode == 7 ? 0u : static_cast<size_t>(finished)),
            "valid cycle/legacy thread-start result changed");
    uint32_t graph = 0;
    for (const auto& solution : state.result_state->solutions) {
      ++graph;
      require(solution.edges.size() == static_cast<unsigned>(proof_size) && solution.job_ref == 9 &&
                  solution.nonce == 71,
              "valid graph metadata changed");
      for (const auto& edge : solution.edges)
        require(edge.x() / 1000 == graph && edge.y() / 1000 == graph, "a graph was searched with another graph's edges");
      for (const auto word : solution.seed) require(word == 0x1f1f1f1f1f1f1f1fULL, "valid graph seed changed");
    }
  }

  static void run_recovery() {
    C29State state;
    active = &state;
    state.result_state->active_job_ref = 9;
    C29QueuedSolution solution{};
    solution.job_ref = 9;
    solution.nonce = 72;
    solution.edges.resize(proof_size);
    state.result_state->solutions.push_back(std::move(solution));
    uint8_t output[32];
    std::memset(output, 23, sizeof(output));
    uint32_t edges[42];
    std::fill_n(edges, 42, 73u);
    uint64_t nonce = 71;
    bool caught = false;
    try {
      require(c29(9, proof_size, input, sizeof(input), output, edges, &nonce, "fixture") == 1,
              "completed recovery did not return a proof");
    } catch (const sycl::exception& error) {
      caught = true;
      require(&error == original_exception, "recovery exception identity changed");
    }
    require(caught == (mode == 9), "recovery fault was swallowed");
    const bool success = mode != 9;
    require(waits == 1 && recovery_reads == (success ? 1u : 0u), "recovery did not retire before readback");
    require(nonce == (success ? 72u : 71u) && output[0] == (success ? 31 : 23) && edges[0] == (success ? 0u : 73u),
            "recovery committed partial output");
  }

  int main(int argc, char** argv) {
    if (argc != 6) return 2;
    mode = std::atoi(argv[1]);
    proof_size = std::atoi(argv[2]);
    owner = std::atoi(argv[3]);
    route = std::atoi(argv[4]);
    run_ahead = std::atoi(argv[5]);
    unsetenv("MOM_C29_TEST_EDGE");
    unsetenv("MOM_C29_PIPELINE");
    try {
      if (mode >= 8) run_recovery();
      else run();
      std::puts("PASS actual-source C29 submitted fault boundary");
      return 0;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "%s\n", error.what());
      return 1;
    }
  }
