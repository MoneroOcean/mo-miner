#define MOM_TEST_CUSTOM_EVENT
#define MOM_TEST_CUSTOM_QUEUE
#include "fault-harness.h"

constexpr uint32_t HASH_LEN = 32, ETHASH_MIX_WORDS = 32, GPU_MAX_HITS = 15;
#include "result.inc"
struct FastModData {};
static FastModData make_fast_mod_data(uint32_t) { return {}; }

struct Counters {
  int allocations = 0, frees = 0, copies = 0, copy_waits = 0, drains = 0;
  int inline_probes = 0, reference_probes = 0, inline_searches = 0, reference_searches = 0;
} counts;
static int scenario, stage, kind;
static std::array<void*, 5> resources{};
static const void* exception_address;
static PendingCopyQueue pending_copies;

static void inject() { throw_fault_kind(kind, "probe fault", &exception_address, nullptr, 61); }

namespace sycl {
struct event {
  int probe = 0;
};
struct queue {
  event memcpy(void* destination, const void* source, size_t bytes) {
    const int copy = ++counts.copies;
    for (void* pointer : resources)
      if (!pointer) throw std::runtime_error("null allocation");
    if (scenario == 6 && copy == stage) inject();
    pending_copies.enqueue(destination, source, bytes);
    return {};
  }
  void wait() { ++counts.copy_waits; }
  void wait_and_throw() {
    ++counts.copy_waits;
    pending_copies.drain();
    if (scenario == 7) inject();
    if (scenario >= 6) ++counts.drains;
  }
};
template <typename T> static T* malloc_device(size_t count, queue&) {
  const int allocation = ++counts.allocations;
  require(allocation <= 5, "probe allocations repeated unexpectedly");
  if (scenario == 5 && allocation == stage) inject();
  if (scenario == 4 && allocation == stage) return nullptr;
  void* pointer = std::calloc(count, sizeof(T));
  require(pointer != nullptr, "host fixture allocation failed");
  resources[allocation - 1] = pointer;
  return static_cast<T*>(pointer);
}
template <typename T> static T* malloc_shared(size_t count, queue& queue) { return malloc_device<T>(count, queue); }
static void free(void* pointer, queue&) {
  require(pending_copies.empty(), "probe resource released before accepted copies completed");
  const auto owned = std::find(resources.begin(), resources.end(), pointer);
  require(pointer && owned != resources.end(), "probe resource released twice or was not owned");
  *owned = nullptr;
  std::free(pointer);
  ++counts.frees;
  if (scenario == 12 && counts.frees == 1) throw std::string("cleanup failure");
  if (scenario == 15 && counts.frees == 1) inject();
}
} // namespace sycl

// Declared before cleanup.inc, whose MOM_SYCL_CLEANUP_DEBUG check reads it.
static std::optional<bool> mom_env_flag(const char* name) {
  if ((scenario == 13 && std::strcmp(name, "MOM_ETCHASH_FORCE_NOINLINE") == 0) ||
      (scenario == 14 && std::strcmp(name, "MOM_ETCHASH_FORCE_INLINE") == 0))
    return true;
  return std::nullopt;
}
#include "cleanup.inc"
static void sycl_wait_and_throw(sycl::event event, sycl::device) {
  if ((scenario == 7 && event.probe) || (scenario == 9 && event.probe == 1) ||
      ((scenario == 11 || scenario == 12) && event.probe == 2))
    inject();
}
template <bool Inline>
static sycl::event submit_etchash_search_gpu(sycl::queue&, const uint8_t*, uint64_t, const uint32_t*, FastModData,
                                             uint32_t intensity, const uint8_t*, EtchashResult* result, bool is_test) {
  if (is_test) {
    require(intensity == 256, "probe nonce count changed");
    ++(Inline ? counts.inline_probes : counts.reference_probes);
    if ((scenario == 8 && Inline) || (scenario == 10 && !Inline)) inject();
    result->count = scenario == 3 && Inline ? 0 : 1;
    std::memset(result->hash[0], scenario == 1 && Inline ? 29 : 17, HASH_LEN);
    std::memset(result->mix_hash[0], scenario == 2 && Inline ? 29 : 17, HASH_LEN);
    return {Inline ? 1 : 2};
  }
  require(intensity == 17, "production caller intensity changed");
  ++(Inline ? counts.inline_searches : counts.reference_searches);
  result->count = 1;
  result->nonce[0] = 99;
  std::memset(result->hash[0], 17, HASH_LEN);
  std::memset(result->mix_hash[0], 19, HASH_LEN);
  return {};
}

class State {
public:
  int inline_pair_ok = -1;
  sycl::device device;
  sycl::queue queue;
  EtchashResult* result = nullptr;
#include "probe.inc"
};

static int caller(State& state, uint8_t* output, uint8_t* mix_hash, uint64_t* pnonce) {
  sycl::queue& q = state.queue;
  const uint8_t d_input[40]{}, d_target[HASH_LEN]{};
  const uint32_t d_dag[1]{};
  EtchashResult result{};
  state.result = &result;
  EtchashResult* d_result = &result;
  const FastModData dag_mod{};
  const uint64_t start_nonce = 0;
  const uint32_t intensity = 17;
  const bool is_test = false;
#include "selection.inc"
#include "commit.inc"
}

static void run() {
  State state;
  uint8_t output[HASH_LEN], mix[HASH_LEN];
  std::memset(output, 23, sizeof(output));
  std::memset(mix, 23, sizeof(mix));
  uint64_t nonce = 71;
  int returned = -1;
  const auto [caught, same_exception] =
      catch_search_fault(kind, exception_address, [&] { returned = caller(state, output, mix, &nonce); });
  const bool fault = (scenario >= 6 && scenario <= 12) || scenario == 15;
  require(caught == fault, "submitted probe fault was swallowed before the real search caller");
  if (fault) {
    require(same_exception, "probe cleanup changed the original fault type/identity");
    TEST_REQUIRE(returned == -1 && nonce == 71 && output[0] == 23 && mix[0] == 23 && counts.inline_searches == 0 &&
                 counts.reference_searches == 0 && state.inline_pair_ok == -1);
    require(counts.frees == 5, "probe fault did not attempt all resource releases once");
    if (scenario <= 7) TEST_REQUIRE(counts.inline_probes == 0 && counts.reference_probes == 0);
    const int failed_scenario = std::exchange(scenario, 0);
    counts = {};
    exception_address = nullptr;
    require(caller(state, output, mix, &nonce) == 1 && state.inline_pair_ok == 1 && counts.inline_probes == 1 &&
                counts.reference_probes == 1 && counts.inline_searches == 1,
            "later explicit job skipped a new probe after failure");
    scenario = failed_scenario;
  } else {
    const bool inline_expected = scenario == 0 || scenario == 14;
    TEST_REQUIRE(returned == 1 && nonce == 99 && output[0] == 17 && mix[0] == 19 &&
                 state.inline_pair_ok == (inline_expected ? 1 : 0));
    TEST_REQUIRE(counts.inline_searches == (inline_expected ? 1 : 0) &&
                 counts.reference_searches == (inline_expected ? 0 : 1));
    if (scenario == 4 || scenario == 5) {
      require(counts.copies == 0 && counts.inline_probes == 0 && counts.reference_probes == 0,
              "allocation absence submitted probe work");
      require(counts.frees == (scenario == 4 ? 4 : stage - 1), "partial allocation cleanup changed");
    } else if (scenario <= 3) {
      require(counts.inline_probes == 1 && counts.reference_probes == 1 && counts.frees == 5,
              "successful numeric probe did not run/retire both variants");
    }
    const int allocations = counts.allocations;
    TEST_REQUIRE(caller(state, output, mix, &nonce) == 1 && counts.allocations == allocations);
  }
  for (void* pointer : resources) require(!pointer, "probe leaked a resource");
  require(pending_copies.empty(), "probe left an accepted copy pending");
}

int main(int argc, char** argv) {
  if (!read_fault_args(argc, argv, {&scenario, &stage, &kind})) return 2;
  unsetenv("MOM_ETCHASH_SELFTEST_LOG");
  unsetenv("MOM_SYCL_CLEANUP_DEBUG");
  return run_checked_test("PASS actual-source Etchash probe fault boundary", run);
}
