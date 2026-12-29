#define MOM_TEST_CUSTOM_QUEUE
#include "portable-device.h"
#include "../../sycl/etchash/ethash.h"

namespace sycl {
inline bool fail_buffer_allocation = false;

template <typename T, int Dimensions> class buffer {
public:
  explicit buffer(range<Dimensions>) {
    if (fail_buffer_allocation) throw std::bad_alloc();
  }
};
enum class access_mode { write };
enum class target { device };
template <typename, int, access_mode, target> class accessor;
struct handler {
  template <typename... Args> void copy(Args&&...);
  template <typename... Args> void fill(Args&&...);
};
struct queue {
  template <typename Function> event submit(Function&&);
  void wait_and_throw() {}
};
enum { read_only };
template <typename T, int Dimensions> class host_accessor {
public:
  host_accessor(buffer<T, Dimensions>&, decltype(read_only));
  T* begin();
};

} // namespace sycl

// The Node fixture extracts these definitions from the production entry/state files into this
// include. Compiling and executing the extracted functions keeps the policy assertion tied to the
// actual runtime guard instead of merely checking source text.
#include "portable_dag_generated.inc"

namespace {

using portable_fixture::FastModData;
using namespace portable_fixture;

void check_portable_result_growth() {
  PortableResultState state;
  state.ensure_portable_results(16);
  sycl::fail_buffer_allocation = true;
  require(test::throws<std::bad_alloc>([&] { state.ensure_portable_results(32); }), "expected allocation failure");
  require(state.portable_results.capacity() == 0, "failed growth retained capacity");
  sycl::fail_buffer_allocation = false;
  state.ensure_portable_results(8);
  require(state.portable_results.capacity() == 8, "smaller retry did not allocate results");
}

// KawPow and Etchash both admit their bounded fixtures through this production predicate.
void check_admission() {
  const sycl::device cpu{true}, gpu{}, integrated{false, true};
  const auto check = [](const sycl::device& device, bool test, bool benchmark, bool expected, unsigned queries) {
    const auto before = sycl::host_unified_memory_queries;
    TEST_REQUIRE(mom_compact_correctness_test(test, benchmark, device) == expected);
    require(sycl::host_unified_memory_queries == before + queries, "unexpected unified memory query count");
  };
  for (const char* flag : std::array<const char*, 3>{nullptr, "0", "false"}) {
    set_portable_flag(flag);
    check(cpu, true, false, false, 0);
    check(integrated, true, false, false, 0);
  }
  set_portable_flag("1");
  for (const auto& device : {cpu, gpu, integrated}) {
    check(device, true, false, device.cpu || device.integrated, !device.cpu);
    check(device, false, false, false, 0);
    check(device, true, true, false, 0);
  }
}

void check_fast_mod(const uint32_t divisor) {
  const FastModData mod = portable_fixture::make_fast_mod_data(divisor);
  const uint32_t samples[] = {0, 1, divisor - 1, divisor, divisor + 1, UINT32_MAX};
  for (const uint32_t value : samples)
    require(portable_fixture::fast_mod_dev(value, mod) == value % divisor, "portable DAG modulus mismatch");
}

void check_geometry() {
  constexpr uint64_t WORD_BYTES = sizeof(uint32_t);
  constexpr uint64_t KAWPOW_DAG_LOAD_BYTES = KAWPOW_DAG_LOADS * WORD_BYTES;
  constexpr uint64_t KAWPOW_DAG_ELEMENTS = KAWPOW_PORTABLE_TEST_DAG_BYTES / 256;
  constexpr uint64_t KAWPOW_DAG_LOADS_TOTAL = KAWPOW_PORTABLE_TEST_DAG_BYTES / KAWPOW_DAG_LOAD_BYTES;
  constexpr uint64_t KAWPOW_LAST_LOAD = (KAWPOW_DAG_ELEMENTS - 1) * KAWPOW_LANES + (KAWPOW_LANES - 1);

  TEST_REQUIRE(KAWPOW_PORTABLE_TEST_CACHE_BYTES >= KAWPOW_CACHE_WORDS * WORD_BYTES);
  require(KAWPOW_PORTABLE_TEST_CACHE_BYTES >= 16u * 1024u, "ProgPoW fixture cache is below 16 KiB");
  TEST_REQUIRE(KAWPOW_PORTABLE_TEST_DAG_BYTES % 256 == 0 && KAWPOW_DAG_ELEMENTS != 0);
  TEST_REQUIRE(KAWPOW_LAST_LOAD < KAWPOW_DAG_LOADS_TOTAL);

  constexpr uint64_t ETCHASH_PAGES = ETCHASH_PORTABLE_TEST_DAG_BYTES / ETHASH_MIX_BYTES;
  constexpr uint64_t ETCHASH_WORDS = ETCHASH_PORTABLE_TEST_DAG_BYTES / WORD_BYTES;
  require(ETCHASH_PORTABLE_TEST_CACHE_BYTES % ETHASH_HASH_BYTES == 0, "Etchash fixture cache is not node aligned");
  TEST_REQUIRE(ETCHASH_PORTABLE_TEST_DAG_BYTES % ETHASH_MIX_BYTES == 0 && ETCHASH_PAGES != 0);
  TEST_REQUIRE(ETCHASH_PAGES * (ETHASH_MIX_BYTES / WORD_BYTES) == ETCHASH_WORDS);

  check_fast_mod(static_cast<uint32_t>(KAWPOW_DAG_ELEMENTS));
  check_fast_mod(static_cast<uint32_t>(ETCHASH_PAGES));
}

template <typename State>
void check_cache_key(uint64_t cache_bytes, uint64_t dag_bytes, uint32_t variant, uint32_t other_variant) {
  struct Size {
    uint64_t cache, dag;
  };
  constexpr uint32_t epoch = 200;
  const Size compact{cache_bytes, dag_bytes};
  const Size full{ethash_calculate_cachesize(epoch), ethash_calculate_datasize(epoch)};
  require(compact.cache != full.cache && compact.dag != full.dag, "compact and full dimensions must differ");
  for (const Size stored : {compact, full}) {
    const Size other = stored.cache == compact.cache ? full : compact;
    State state{epoch,         variant,    stored.cache / sizeof(uint32_t), stored.dag / sizeof(uint32_t),
                &stored.cache, &stored.dag};
    require(state.ready(epoch, variant, stored.cache, stored.dag), "unchanged DAG was not reused");
    require(!state.ready(epoch + 1, variant, stored.cache, stored.dag), "reused a different epoch");
    require(!state.ready(epoch, other_variant, stored.cache, stored.dag), "reused a different seed or parent count");
    require(!state.ready(epoch, variant, other.cache, stored.dag), "reused a different light cache size");
    require(!state.ready(epoch, variant, stored.cache, other.dag), "reused a different DAG size");
    require(!state.ready(epoch, variant, other.cache, other.dag), "reused compact/full allocations interchangeably");
    state.light_cache = nullptr;
    require(!state.ready(epoch, variant, stored.cache, stored.dag), "reused a missing light cache");
    state.light_cache = &stored.cache;
    state.dag = nullptr;
    require(!state.ready(epoch, variant, stored.cache, stored.dag), "reused a missing DAG");
  }
}

} // namespace

int main() {
  return run_checked_test("portable DAG fixture PASS", [&] {
    check_portable_result_growth();
    check_admission();
    check_geometry();
    check_cache_key<EtchashState>(ETCHASH_PORTABLE_TEST_CACHE_BYTES, ETCHASH_PORTABLE_TEST_DAG_BYTES, 400, 401);
    // KawPoW and ProgPowZ share epochs and sizes. Only the dataset parent count tells their DAGs apart.
    check_cache_key<KawpowState>(KAWPOW_PORTABLE_TEST_CACHE_BYTES, KAWPOW_PORTABLE_TEST_DAG_BYTES, 512, 256);
    set_portable_flag(nullptr);
  }, "portable DAG fixture FAIL: ");
}
