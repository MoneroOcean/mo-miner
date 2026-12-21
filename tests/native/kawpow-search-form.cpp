// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

// The AdaptiveCpp CUDA worker's ProgPoW search form, built from the production sources without a SYCL runtime:
// - the gate (state.inc kawpow_overlap_search) admits the 32/11/18 program of KawPoW, FiroPoW and EvrProgPoW on a
//   CUDA device of SM 6.1 or SM 7.0 and newer; MeowPoW's 16/6/9 program, an unknown SM, a HIP device and
//   MOM_KAWPOW_ACPP_OVERLAP=0 keep the stock form; within it, SM 7.0 alone loads the DAG evict-first
//   (kawpow_stream_dag_load) and SM 7.0 and newer keep the seed and digest words cold (kawpow_cold_words);
// - MeowPoW's 16/6/9 program alone searches in 256-wide work-groups, on CUDA SM 7.0 (kawpow_meowpow_workgroup_256);
// - the overlapped kawpow_search_dev (device.inc OVERLAP, with or without volatile seed and digest words as kawpow.cpp
//   passes them) gives the stock form's digests with and without stream_dag, and its two guards per round run only when
//   `never` is true. The evict-first load itself is device-only (target reflection); here it is the plain load.
// Each work-item is its own team here (the sub-group mocks return the caller's value). That is not ProgPoW's 16-lane
// exchange, but both forms see the same one, so equal digests show that the form changes no value; the hash vectors
// on the board cover the real exchange.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <random>
#include <string>
#include <vector>

static unsigned fences = 0;

namespace sycl {
enum class memory_order { relaxed, acq_rel };
enum class memory_scope { work_group, device };
inline void atomic_fence(memory_order, memory_scope) { ++fences; }
namespace access {
enum class fence_space { local_space };
enum class address_space { global_space };
} // namespace access
struct sub_group {};
template <int Dimensions> struct nd_item {
  void barrier(access::fence_space) const {}
};
template <typename T, memory_order, memory_scope, access::address_space> struct atomic_ref {
  T& value;
  explicit atomic_ref(T& target) : value(target) {}
  T fetch_add(const T operand) const {
    const T old = value;
    value += operand;
    return old;
  }
};
inline uint32_t clz(const uint32_t x) { return x ? static_cast<uint32_t>(__builtin_clz(x)) : 32U; }
inline uint32_t popcount(const uint32_t x) { return static_cast<uint32_t>(__builtin_popcount(x)); }
inline uint32_t min(const uint32_t a, const uint32_t b) { return a < b ? a : b; }
struct device {
  bool cuda;
  int sm; // what mom::nvidia::compute_capability reports; 0 = unknown
};
} // namespace sycl

inline uint32_t mom_select_from_group(const sycl::sub_group&, const uint32_t value, uint32_t) { return value; }
inline uint32_t mom_shift_group_left(const sycl::sub_group&, const uint32_t value, uint32_t) { return value; }
inline bool mom_is_cuda(const sycl::device& device) { return device.cuda; }
namespace mom::nvidia {
inline int compute_capability(const sycl::device& device) { return device.sm; }
#include "stream_dag.inc"
} // namespace mom::nvidia

#include "fast_mod.inc"
#include "env_flag.inc"
#include "../../sycl/kawpow/epoch.h"

namespace mom_kawpow {
#include "../../sycl/kawpow/program.inc"
#include "overlap_gate.inc"
} // namespace mom_kawpow
using namespace mom_kawpow;

static void test_gate() {
  const sycl::device cuda{true, 70}, turing{true, 75}, pascal{true, 61}, unknown{true, 0}, hip{false, 75};
  unsetenv("MOM_KAWPOW_ACPP_OVERLAP");
  assert(kawpow_overlap_search(cuda, KAWPOW_VARIANT.regs));
  assert(kawpow_overlap_search(cuda, FIROPOW_VARIANT.regs));
  assert(kawpow_overlap_search(cuda, EVRPROGPOW_VARIANT.regs));
  assert(kawpow_overlap_search(turing, KAWPOW_VARIANT.regs));
  assert(!kawpow_overlap_search(cuda, MEOWPOW_VARIANT.regs));
  assert(kawpow_overlap_search(pascal, KAWPOW_VARIANT.regs));
  assert(kawpow_overlap_search(pascal, FIROPOW_VARIANT.regs));
  assert(kawpow_overlap_search(pascal, EVRPROGPOW_VARIANT.regs));
  assert(!kawpow_overlap_search(pascal, MEOWPOW_VARIANT.regs));
  assert(!kawpow_overlap_search({true, 60}, KAWPOW_VARIANT.regs));
  assert(!kawpow_overlap_search({true, 52}, KAWPOW_VARIANT.regs));
  assert(!kawpow_overlap_search(unknown, KAWPOW_VARIANT.regs));
  assert(!kawpow_overlap_search(hip, KAWPOW_VARIANT.regs));
  // Evict-first DAG loads: the overlapped form on SM 7.0 (Tesla V100) alone.
  assert(kawpow_stream_dag_load(cuda, KAWPOW_VARIANT.regs));
  assert(kawpow_stream_dag_load(cuda, FIROPOW_VARIANT.regs));
  assert(kawpow_stream_dag_load(cuda, EVRPROGPOW_VARIANT.regs));
  assert(!kawpow_stream_dag_load(cuda, MEOWPOW_VARIANT.regs));
  assert(!kawpow_stream_dag_load(turing, KAWPOW_VARIANT.regs));
  assert(!kawpow_stream_dag_load(pascal, KAWPOW_VARIANT.regs));
  assert(!kawpow_stream_dag_load(unknown, KAWPOW_VARIANT.regs));
  assert(!kawpow_stream_dag_load(hip, KAWPOW_VARIANT.regs));
  // Cold seed and digest words: SM 7.x (GTX 1080 Ti with them: -6.4%); never outside the overlapped form.
  assert(kawpow_cold_words(cuda, KAWPOW_VARIANT.regs));
  assert(kawpow_cold_words(turing, FIROPOW_VARIANT.regs));
  assert(!kawpow_cold_words(pascal, KAWPOW_VARIANT.regs));
  assert(!kawpow_cold_words(cuda, MEOWPOW_VARIANT.regs));
  assert(!kawpow_cold_words(unknown, KAWPOW_VARIANT.regs));
  assert(!kawpow_cold_words(hip, KAWPOW_VARIANT.regs));
  // 256-wide MeowPoW work-groups: SM 7.0 (Tesla V100, +1.00%) alone; the 32/11/18 programs keep 128 (KawPoW -0.08%).
  assert(kawpow_meowpow_workgroup_256(cuda, MEOWPOW_VARIANT.regs));
  assert(!kawpow_meowpow_workgroup_256(cuda, KAWPOW_VARIANT.regs));
  assert(!kawpow_meowpow_workgroup_256(cuda, FIROPOW_VARIANT.regs));
  assert(!kawpow_meowpow_workgroup_256(cuda, EVRPROGPOW_VARIANT.regs));
  assert(!kawpow_meowpow_workgroup_256(turing, MEOWPOW_VARIANT.regs));
  assert(!kawpow_meowpow_workgroup_256(pascal, MEOWPOW_VARIANT.regs));
  assert(!kawpow_meowpow_workgroup_256(unknown, MEOWPOW_VARIANT.regs));
  assert(!kawpow_meowpow_workgroup_256(hip, MEOWPOW_VARIANT.regs));
  setenv("MOM_KAWPOW_ACPP_OVERLAP", "0", 1);
  assert(!kawpow_overlap_search(cuda, KAWPOW_VARIANT.regs));
  assert(!kawpow_stream_dag_load(cuda, KAWPOW_VARIANT.regs));
  assert(!kawpow_cold_words(cuda, KAWPOW_VARIANT.regs));
  assert(!kawpow_overlap_search(pascal, KAWPOW_VARIANT.regs));
  setenv("MOM_KAWPOW_ACPP_OVERLAP", "1", 1);
  assert(kawpow_overlap_search(cuda, KAWPOW_VARIANT.regs));
  assert(!kawpow_overlap_search(cuda, MEOWPOW_VARIANT.regs));
  assert(kawpow_stream_dag_load(cuda, KAWPOW_VARIANT.regs));
  unsetenv("MOM_KAWPOW_ACPP_OVERLAP");
}

// Digests of all 16 lanes of one team for each seed, in the stock form or the overlapped one.
template <bool OVERLAP>
static std::vector<uint32_t> search(const KawpowProgram& program, const FastModData modulus,
                                    std::vector<uint32_t>& cache, const std::vector<DagLoad>& dag,
                                    const std::vector<uint32_t>& seeds, const bool never,
                                    const bool stream_dag = false, const bool cold = true) {
  std::vector<uint32_t> digests;
  const KawpowSgExchange exchange{sycl::sub_group{}, 0};
  uint32_t* const c_dag = cache.data();
  for (size_t seed = 0; seed < seeds.size(); seed += 8) {
    for (uint32_t lane = 0; lane < KAWPOW_LANES; ++lane) {
      uint32_t digest[8] = {};
      if (OVERLAP && !cold) {
        kawpow_search_dev<KawpowSgExchange, uint32_t*, KAWPOW_REGS, KAWPOW_CNT_CACHE, KAWPOW_CNT_MATH, true>(
            exchange, lane, &seeds[seed], c_dag, dag.data(), program, modulus, digest,
            KawpowOverlap{true, stream_dag, never, cold});
      } else if constexpr (OVERLAP) {
        volatile uint32_t cold_state2[8], cold_digest[8];
        for (unsigned i = 0; i < 8; ++i) cold_state2[i] = seeds[seed + i];
        kawpow_search_dev<KawpowSgExchange, uint32_t*, KAWPOW_REGS, KAWPOW_CNT_CACHE, KAWPOW_CNT_MATH, true>(
            exchange, lane, cold_state2, c_dag, dag.data(), program, modulus, cold_digest,
            KawpowOverlap{true, stream_dag, never, cold});
        for (unsigned i = 0; i < 8; ++i) digest[i] = cold_digest[i];
      } else {
        kawpow_search_dev(exchange, lane, &seeds[seed], c_dag, dag.data(), program, modulus, digest);
      }
      digests.insert(digests.end(), digest, digest + 8);
    }
  }
  return digests;
}

static void test_search() {
  std::mt19937 rng(20261210);
  for (const uint64_t period : {uint64_t{1445000}, uint64_t{rng()}, uint64_t{rng()}}) {
    const uint32_t items = 1009 + rng() % 4000; // 256-byte DAG items
    std::vector<uint32_t> cache(KAWPOW_CACHE_WORDS), seeds(8 * 4);
    std::vector<DagLoad> dag(items * KAWPOW_LANES);
    for (auto& word : cache) word = rng();
    for (auto& load : dag)
      for (auto& word : load.s) word = rng();
    for (auto& word : seeds) word = rng();
    const KawpowProgram program = make_program(period);
    const FastModData modulus = make_fast_mod_data(items);

    fences = 0;
    const auto stock = search<false>(program, modulus, cache, dag, seeds, true);
    assert(fences == 0);
    assert(search<true>(program, modulus, cache, dag, seeds, false) == stock);
    assert(search<true>(program, modulus, cache, dag, seeds, false, true) == stock);
    assert(search<true>(program, modulus, cache, dag, seeds, false, false, false) == stock);
    assert(fences == 0);
    // Forced on, each guard runs once per round (the second one re-reads the same entry) and nothing changes.
    assert(search<true>(program, modulus, cache, dag, seeds, true) == stock);
    assert(fences == seeds.size() / 8 * KAWPOW_LANES * KAWPOW_LANES * KAWPOW_CNT_DAG * 2);
  }
}

int main() {
  test_gate();
  test_search();
  std::printf("KawPow search form: the overlapped form is gated to the 32/11/18 program on CUDA SM 6.1 and 7.0+ "
              "(evict-first DAG loads on SM 7.0, cold words on SM 7.0+) and matches the stock digests with and without "
              "cold words; MeowPoW alone searches in 256-wide work-groups on SM 7.0\n");
}
