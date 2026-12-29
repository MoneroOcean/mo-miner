#include <numeric>
#define MOM_TEST_CUSTOM_DEVICE
#include "graph-owner.h"
#include "mom_env_flag.inc" // the production on/off switch parser (sycl/lib-internal.h)

static int kind, fault_wait, layout, owner;
static int waits, kernels, copies, cycles, results;
static int copy_fault, copy_error_kind, cleanup_waits;
static bool copy_throw_after_enqueue, graph_handoff_ok, cleanup_error;
static uint32_t seed_overflow;             // edges the seed kernel reports as dropped from full buckets
static bool seed_complete;                 // what a status query finds of the seed behind a graph's readback
static uint64_t graph_nonce, seeded_nonce; // the called graph's nonce and the last seed's key word k0
static int seeds, trims;
static std::exception_ptr original_error;
namespace sycl {
struct device {
  template <typename T> std::string get_info() const { return "Intel"; }
};
struct queue;
static PendingCopyQueue pending_copies;
struct event {
  queue* value = nullptr;
  void wait_and_throw() const;
  template <typename T> info::event_command_status get_info() const {
    return seed_complete ? info::event_command_status::complete : info::event_command_status::submitted;
  }
};
struct queue {
  async_handler handler;
  queue(device, async_handler h, property_list) : handler(std::move(h)) {}
  event memcpy(void* out, const void* in, size_t n) {
    const bool fail = ++copies == copy_fault;
    if (!fail || copy_throw_after_enqueue) pending_copies.enqueue(out, in, n);
    if (fail) throw_fault_kind(copy_error_kind, "C30 copy submission fault", nullptr, &original_error);
    return {this};
  }
  template <typename T> event fill(T* out, T value, size_t n) {
    std::fill_n(out, n, value);
    return {this};
  }
  void wait_and_throw() {
    ++cleanup_waits;
    pending_copies.drain();
    if (cleanup_error) throw std::string("secondary C30 cleanup fault");
  }
};
void event::wait_and_throw() const {
  ++waits;
  pending_copies.drain();
  exception_list pending;
  if (kind && waits == fault_wait) {
    if (kind == 3) original_error = std::make_exception_ptr(std::logic_error("C30 non-SYCL completion fault"));
    else original_error = std::make_exception_ptr(exception("C30 submitted completion fault"));
    pending.push_back(original_error);
    if (kind == 2) pending.push_back(std::make_exception_ptr(exception("C30 second completion fault")));
  }
  value->handler(pending);
}
}
static sycl::device get_dev(const std::string& dev) {
  require(dev == "fixture", "device binding changed");
  return {};
}
static void sycl_wait_and_throw(sycl::event event, sycl::device) { event.wait_and_throw(); }
#include "cleanup.inc"
struct C30PackedEdge {};
constexpr unsigned C30_BUCKET_COUNT = 2;
#include "c30-types.inc"
namespace mom_c30::host {
struct SipKey {
  uint64_t k0, k1, k2, k3;
};
struct Endpoints {
  uint32_t u = 0, v = 0;
};
static SipKey graph_key(const std::array<uint8_t, 32>&, uint64_t nonce) { return {nonce, 2, 3, 4}; }
static std::optional<std::array<Endpoints, kProofSize>> find_cycle(const std::vector<Endpoints>& edges) {
  require(edges.size() == kProofSize, "graph handoff changed endpoint count");
  for (unsigned i = 0; i != kProofSize; ++i)
    require(edges[i].u == 100 + i && edges[i].v == 200 + i, "graph handoff changed endpoint values or representation");
  graph_handoff_ok = true;
  ++cycles;
  return std::array<Endpoints, kProofSize>{};
}
static std::array<uint8_t, 32> solution_hash(const std::array<uint32_t, kProofSize>&) {
  std::array<uint8_t, 32> hash{};
  hash.fill(42);
  return hash;
}
static bool verify(SipKey, const std::array<uint32_t, kProofSize>& edges) {
  for (unsigned i = 0; i != kProofSize; ++i)
    if (edges[i] != i) return false;
  return true;
}
}
namespace mom_c30 {
constexpr unsigned kDenseTrimRounds = 64, kMaxSparseTrimRounds = 320, kSparseTrimStep = 16, kFoldTrimRound = 16;
constexpr unsigned kMaxHostEdges = 64;
// The production 2^30-edge, 2^13-bucket strides: the seed slack is 2,048 edges.
constexpr uint32_t kBucketBaseStride = 1u << 17, kSeedBucketStride = kBucketBaseStride * 65u / 64u;
template <typename T> struct EdgeBuffer {
  std::array<T, kProofSize> storage{};
  T* get() { return storage.data(); }
  operator T*() { return get(); }
};
struct DeviceMemory {
  std::array<EdgeBuffer<sycl::uint2>, 2> edges{};
  std::array<EdgeBuffer<C30PackedEdge>, 2> packed_edges{};
  EdgeBuffer<sycl::uint2> host_edges{};
  // The trim dispatcher forwards these handles by const reference. Their storage remains writable.
  uint32_t count_storage[2][C30_BUCKET_COUNT]{}, overflow_value = 0;
  uint32_t* bucket_counts[2]{count_storage[0], count_storage[1]};
  uint32_t* overflow = &overflow_value;
  uint32_t target_u[kProofSize]{}, target_v[kProofSize]{}, recovered[kProofSize]{}, cursors[1]{};
  bool low_memory = layout != 0, wide_seed = false, split_edges = false, grouped_seed = false;
  std::array<uint32_t, 2> wide_strides{1, 1};
  uint32_t seed_tile = 0, trim_tile = 0, seed_stride = 1, count_stride = 1;
  std::array<uint32_t, 2> trim_strides{1, 1};
  explicit DeviceMemory(sycl::queue&) {}
  void allocate_edges(unsigned, uint64_t) {}
};
static uint32_t count_edges(const std::vector<uint32_t>& values) {
  return std::accumulate(values.begin(), values.end(), uint32_t{});
}
template <typename T>
static sycl::event c30_seed(sycl::queue& q, mom_c30::host::SipKey key, uint32_t* counts, unsigned, T*,
                            uint32_t* overflow, unsigned = 0, unsigned = 1) {
  ++kernels;
  ++seeds;
  seeded_nonce = key.k0;
  counts[0] = kProofSize;
  *overflow += seed_overflow;
  return {&q};
}
template <typename T>
static sycl::event c30_trim(sycl::queue& q, T*, uint32_t*, unsigned, uint32_t* out_counts, unsigned, T*, uint32_t*,
                            unsigned = 0, unsigned = 0, unsigned = 1, unsigned = 0) {
  ++kernels;
  ++trims;
  require(seeded_nonce == graph_nonce, "the graph trimmed is not the called job's");
  out_counts[0] = kProofSize;
  return {&q};
}
#define c30_trim_sparse c30_trim
template <typename T>
static sycl::event c30_compact(sycl::queue& q, T*, uint32_t*, unsigned, sycl::uint2* output, uint32_t* cursor,
                               unsigned = 1) {
  ++kernels;
  *cursor = kProofSize;
  for (unsigned i = 0; i != kProofSize; ++i) output[i] = sycl::uint2{100 + i, 200 + i};
  return {&q};
}
static sycl::event c30_recover(sycl::queue& q, mom_c30::host::SipKey, uint32_t*, uint32_t*, uint32_t* out, bool) {
  ++kernels;
  std::iota(out, out + kProofSize, 0u);
  return {&q};
}
#include "solver.inc"
}
struct C30State {
  mom_c30::Solver solver{"fixture"};
  std::mutex mutex;
};
static int c30_portable_test(const mom_c30::Job&, uint8_t*, const std::string&) {
  throw std::logic_error("hardware opt-in unexpectedly selected");
}
#include "entry.inc"
#include "job-boundary.inc"
static int call(unsigned job, unsigned proof, const uint8_t* input, unsigned n, uint8_t* output, uint32_t* edges,
                uint64_t* nonce, const std::string& dev) {
  ++calls;
  graph_nonce = *nonce;
  return c30(job, proof, input, n, output, edges, nonce, dev);
}
static uint64_t reported_last_nonce = 0;
static void send_last_nonce(uint64_t nonce, unsigned, int, int, int) { reported_last_nonce = nonce; }
static uint64_t m_nonce64 = 71;

struct C30Fixture : GraphFixture<C30State> {
  uint8_t input[32]{};
  C30Fixture() : GraphFixture(99) {}
  void compute() { GraphOwner{DEV::C30_GPU, "c30"}.compute(output, edges); }

  int submit(uint64_t& nonce, unsigned job = 9) {
    return call(job, 42, input, sizeof(input), output, edges, &nonce, "fixture");
  }

  void run() {
    graph_handoff_ok = false;
    if (owner) {
      compute();
      GraphOwner::check_dispatch(kind ? 1 : 0,
                                 kind == 3 ? "C30 non-SYCL completion fault" : "C30 submitted completion fault");
      require(results == (kind ? 0 : 2) && m_nonce64 == (kind ? 71 : 73), "fault committed Core results/nonce");
    } else {
      int result = -9;
      const auto caught = capture_exception([&] { result = submit(nonce); });
      if (caught) require(caught == original_error, "completion exception identity changed");
      require(bool(caught) == (kind != 0) && result == (kind ? -9 : 1), "completion error was swallowed");
    }
    if (kind) {
      require(waits == fault_wait, "solver passed a faulted wait into another stage");
      require(output[0] == 23 && edges[0] == 99 && nonce == 71, "fault committed entry output/nonce");
      constexpr std::array<int, 9> kernels_before{0, 1, 65, 65, 66, 66, 66, 67, 67};
      constexpr std::array<int, 9> copies_before{0, 0, 0, 2, 2, 3, 4, 6, 7};
      require(kernels == kernels_before.at(fault_wait) && copies == copies_before.at(fault_wait),
              "solver continued submitting kernels/readbacks after failed completion");
      require(cycles == (fault_wait >= 7 ? 1 : 0), "fault advanced CPU cycle search");
    } else {
      require(output[0] == 42 && edges[41] == 41 && cycles == calls && graph_handoff_ok, "successful graph changed");
    }
    if (owner && !kind) {
      m_nonce64 = UINT64_MAX;
      compute();
      require(!m_has_fn && m_nonce64 == UINT64_MAX && reported_last_nonce == m_nonce64,
              "exhausted C30 worker lost its last valid nonce before close/job replacement");
      m_nonce64 = 71;
    }
    // Only an explicit later job reactivates the owner; reuse is not claimed as real GPU recovery.
    kind = 0;
    m_has_fn = true;
    const int before = calls;
    if (owner) compute();
    else require(submit(nonce, 10) == 1, "later explicit graph failed");
    require(calls == before + (owner ? 2 : 1) && output[0] == 42 && edges[41] == 41,
            "later explicit job did not resume the normal success path");
  }

  void run_copy_fault() {
    const auto caught = capture_exception([&] { submit(nonce); });
    require(caught && caught == original_error, "copy submission changed the original exception");
    require(sycl::pending_copies.empty(), "copy submission unwound host locals before drain");
    require(cleanup_waits == 1, "copy failure did not retire exactly once before solver destruction");
    require(copies == copy_fault && calls == 1, "copy submission retried another graph or transfer");
    require(cycles == (copy_fault >= 5 ? 1 : 0), "copy failure advanced the cycle search");
    require(output[0] == 23 && edges[0] == 99 && nonce == 71, "copy failure committed output/nonce");
  }

  // A seed bucket overflows by chance about once in 14,700 graphs: a few dropped edges are a normal graph, many are not.
  void run_overflow() {
    bool thrown = false;
    try {
      require(submit(nonce) == 1, "overflowed graph lost its cycle");
    } catch (const std::runtime_error& error) {
      thrown = std::string(error.what()) == "c30 fixed bucket overflow";
      if (!thrown) throw;
    }
    require(thrown == (seed_overflow > 2048), "seed-bucket overflow handling changed");
  }

  // MOM_C30_PROFILE waits for each of four trim stages as well and reports once per 64 graphs.
  void run_profile() {
    for (uint64_t graph = 0; graph != 64; ++graph) {
      uint64_t nonce = graph;
      require(submit(nonce) == 1, "profiled graph changed");
    }
    require(waits == 64 * 12, "profile stage waits changed");
  }

  // Each graph's readback is followed by the seed of the next nonce at the step between the last two calls, which the
  // call for that nonce and header takes over (every trim checks that it trims the called graph). A host search that
  // ends after that seed adds 16 sparse rounds, up to 320; any other takes two away.
  void run_pipeline() {
    const auto graph = [&](uint64_t nonce, const bool complete, const int seeded, const int trimmed) {
      seed_complete = complete;
      seeds = trims = 0;
      require(submit(nonce) == 1, "pipelined graph changed");
      require(seeds == seeded && trims == trimmed, "pipelined seeds or trim rounds changed");
    };
    graph(0, true, 1, 64);  // no step yet: no next seed and no adaptation
    graph(1, true, 2, 64);  // its own seed and the next one; the host was late: +16
    graph(2, true, 1, 80);  // seeded by the last call
    graph(3, false, 1, 96); // in time: -2
    graph(5, false, 2, 94); // not the predicted nonce 4: seeds its own; the step is now 2
    graph(7, false, 1, 92);
    input[0] = 1; // a new job
    graph(9, false, 2, 90);
    graph(11, false, 1, 88);
    for (int late = 0; late != 30; ++late) graph(13 + 2 * late, true, 1, late < 19 ? 86 + 16 * late : 384);
  }
};

int main(int argc, char** argv) {
  constexpr auto success = "PASS actual-source C30 asynchronous completion boundary";
  if (argc == 3 && std::strcmp(argv[1], "pipeline") == 0) {
    layout = std::atoi(argv[2]);
    C30Fixture{}.run_pipeline();
  } else if (argc == 2 && std::strcmp(argv[1], "profile") == 0) {
    setenv("MOM_C30_PROFILE", "1", 1);
    C30Fixture{}.run_profile();
  } else if (argc == 4 && std::strcmp(argv[1], "overflow") == 0) {
    seed_overflow = uint32_t(std::atoi(argv[2]));
    layout = std::atoi(argv[3]);
    C30Fixture{}.run_overflow();
  } else {
    const bool copy_case = (argc == 6 || argc == 7) && std::strcmp(argv[1], "copies") == 0;
    if (copy_case) {
      copy_fault = std::atoi(argv[2]);
      copy_error_kind = transfer_fault_kind(argv[3]);
      cleanup_error = std::atoi(argv[4]) != 0;
      layout = std::atoi(argv[5]);
      if (argc == 7 && std::strcmp(argv[6], "after-enqueue") != 0) return 2;
      copy_throw_after_enqueue = argc == 7;
    } else {
      if (!read_fault_args(argc, argv, {&kind, &fault_wait, &layout, &owner})) return 2;
    }
    unsetenv("MOM_C30_TEST_EDGE");
    return run_checked_test(success, [&] {
      C30Fixture fixture;
      if (copy_case) fixture.run_copy_fault();
      else fixture.run();
    });
  }
  std::puts(success);
}

void GraphOwner::compute(uint8_t* m_output, void* m_gpu_aux) {
  const auto nonce_address = []() -> uint8_t* { throw std::logic_error("C30 read an embedded nonce"); };
  uint8_t m_input[32]{};
  const Shape m_shape{8, 42, sizeof(m_input)};
  struct {
    void record_c29(unsigned, int) { throw std::logic_error("C30 recorded C29 statistics"); }
  } ls;
  const auto send_cycle_result = [&](uint64_t nonce) {
    require(nonce >= 71 && m_output[0] == 42 && static_cast<uint32_t*>(m_gpu_aux)[41] == 41 &&
                m_shape.cuckaroo_proof_size == 42,
            "successful Core result changed");
    ++results;
  };
  const uint64_t m_target = 1, m_nonce_step = 1;
  const int m_pool_id = 1, m_job_id = 2, m_job_token = 3;
  uint8_t m_target_bin[32];
  std::memset(m_target_bin, 255, sizeof(m_target_bin));
  for (unsigned tick = 0; tick != 2; ++tick) {
#include "active-guard.inc"
    int dev_sols = 0;
    uint64_t dev_nonce = 0, dev_hashes = 0; // accounting.inc reads dev_hashes for Autolykos2
    try {
      switch (m_dev) {
#include "dispatch.inc"
      default: throw std::logic_error("unexpected Core route");
      }
#include "compute-catch.inc"
#include "accounting.inc"
#include "nonce-commit.inc"
    }
  }
