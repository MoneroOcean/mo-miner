// Etchash's AdaptiveCpp CUDA search kernels (sycl/etchash/search.inc and team-search.inc) on host work-groups over a
// synthetic DAG: both team kernels and the stock kernel must report what a scalar Ethash reference reports, hit
// for hit, for batches that end inside a team, a walk, a warp and a work-group, across a 32-bit nonce carry and the
// 64-bit wrap, for the test-mode hit, both hashes of one walk, and a hit list past its capacity; and
// submit_etchash_search_gpu must pick the team kernel of the shape mom::nvidia::etchash_team_search gives the SM.
#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "../../sycl/nvidia-features.h" // the SM gates only: the device query below stands in for the driver's

// Host stand-in for the SYCL subset the search kernels use. Every work-item of a work-group runs on its own thread, so
// the work-group barrier and the 32-lane sub-group shuffles of NVIDIA hardware synchronize for real. A work-item that
// returns leaves its barriers, so the lanes still running complete a shuffle without it; a shuffle that reads a lane
// which took no part (undefined on the device) fails the test, as does a local index past its range.
namespace host {
constexpr unsigned warp = 32;

[[noreturn]] inline void fail(const char* const message) {
  std::fprintf(stderr, "FAIL: %s\n", message);
  std::abort();
}

struct Slot {
  std::uint32_t value, collective; // collective: the writer's shuffle count, plus one
};
struct SubGroup {
  explicit SubGroup(const unsigned lanes) : sync(lanes) {}
  std::barrier<> sync;
  std::array<std::array<Slot, warp>, 2> slots{};
};
struct WorkGroup {
  WorkGroup(const unsigned size, const std::size_t local_words) : barrier(size), local(local_words, 0xa5a5a5a5u) {
    for (unsigned first = 0; first < size; first += warp) sub_groups.emplace_back(std::min(size - first, warp));
  }
  std::barrier<> barrier;
  std::deque<SubGroup> sub_groups; // barriers cannot move
  std::vector<std::uint32_t> local;
};
inline thread_local WorkGroup* work_group = nullptr;
inline thread_local std::uint32_t collectives = 0;

// The kernel name of the last launch, as the address of kernel_tag<Name>.
template <typename Name> inline char kernel_tag;
inline const char* last_kernel = nullptr;
} // namespace host

namespace sycl {
enum class memory_order { relaxed };
enum class memory_scope { device };
namespace access {
enum class address_space { global_space };
enum class fence_space { local_space };
} // namespace access

template <int Dimensions = 1> struct range {
  range(const std::size_t value) : size(value) {}
  std::size_t size;
};
template <int Dimensions = 1> struct nd_range {
  nd_range(const range<1> global_range, const range<1> local_range)
      : global(global_range.size), local(local_range.size) {}
  std::size_t global, local;
};
struct event {};
struct device {
  int sm; // the compute capability the stand-in device query reports
};
template <typename T, int N> struct vec {
  T values[N];
  T& operator[](const int index) { return values[index]; }
  const T& operator[](const int index) const { return values[index]; }
};

struct sub_group {
  unsigned index, lane, size;
  std::array<unsigned, 1> get_local_id() const { return {lane}; }
};
// Every running lane publishes its value; each reads its source once all of them have.
inline std::uint32_t select_from_group(const sub_group sg, const std::uint32_t value, const std::uint32_t source) {
  host::SubGroup& lanes = host::work_group->sub_groups[sg.index];
  const std::uint32_t collective = ++host::collectives;
  auto& slots = lanes.slots[collective % 2];
  slots[sg.lane] = {value, collective};
  lanes.sync.arrive_and_wait();
  if (source >= sg.size || slots[source].collective != collective) host::fail("shuffle from a lane that took no part");
  return slots[source].value;
}

template <int Dimensions = 1> struct nd_item {
  std::size_t group_id;
  unsigned local_id, local_range;
  std::size_t get_group(int) const { return group_id; }
  std::size_t get_local_id(int) const { return local_id; }
  sub_group get_sub_group() const {
    const unsigned first = local_id / host::warp * host::warp;
    return {local_id / host::warp, local_id - first, std::min(local_range - first, host::warp)};
  }
  void barrier(access::fence_space) const { host::work_group->barrier.arrive_and_wait(); }
};

template <typename T, memory_order, memory_scope, access::address_space> class atomic_ref {
public:
  explicit atomic_ref(T& value) : value_(value) {}
  T fetch_add(const T operand) const { return value_.fetch_add(operand, std::memory_order_relaxed); }

private:
  std::atomic_ref<T> value_;
};

class handler {
public:
  std::size_t reserve(const std::size_t words) {
    const std::size_t offset = words_;
    words_ += words;
    return offset;
  }
  template <typename Name, typename Kernel> void parallel_for(const nd_range<1> launch, const Kernel kernel) {
    host::last_kernel = &host::kernel_tag<Name>;
    if (launch.local == 0 || launch.global % launch.local) host::fail("work-groups do not tile the range");
    const auto size = static_cast<unsigned>(launch.local);
    for (std::size_t group_id = 0; group_id < launch.global / launch.local; ++group_id) {
      host::WorkGroup group(size, words_);
      std::vector<std::thread> items;
      for (unsigned item = 0; item < size; ++item)
        items.emplace_back([&, item] {
          host::work_group = &group;
          host::collectives = 0;
          kernel(nd_item<1>{group_id, item, size});
          group.sub_groups[item / host::warp].sync.arrive_and_drop();
          group.barrier.arrive_and_drop();
        });
      for (std::thread& item : items) item.join();
    }
  }

private:
  std::size_t words_ = 0;
};

template <typename T, int Dimensions = 1> class local_accessor {
  static_assert(sizeof(T) == sizeof(std::uint32_t));

public:
  local_accessor(const range<1> size, handler& h) : offset_(h.reserve(size.size)), size_(size.size) {}
  T& operator[](const std::size_t index) const {
    if (index >= size_) host::fail("local accessor index past its range");
    return reinterpret_cast<T&>(host::work_group->local[offset_ + index]);
  }

private:
  std::size_t offset_, size_;
};

class queue {
public:
  explicit queue(const int sm) : device_{sm} {}
  device get_device() const { return device_; }
  template <typename CommandGroup> event submit(const CommandGroup command_group) {
    handler h;
    command_group(h);
    return {};
  }

private:
  device device_;
};
} // namespace sycl

namespace mom::nvidia {
inline int compute_capability(const sycl::device& device) { return device.sm; }
} // namespace mom::nvidia

// The production build's view of this file: the Linux AdaptiveCpp CUDA worker, whose JIT-only branches the host
// compiler does not see (so every DAG load takes its portable form, as on SM levels without the inline loads).
#define MOM_SYCL_ADAPTIVECPP_CUDA 1
#define __acpp_if_target_sscp(...)
#define MOM_SYCL_KERNEL_ARGS_RESTRICT
#define MOM_REQD_SG(width)
#include "opencl_policy.inc" // mom_sycl_portable_opencl from sycl/lib-internal.h
#include "fast_mod_data.inc" // FastModData from sycl/lib-internal.h
#include "fast_mod.inc"      // its helpers, mom_round_up_size and mom_select_from_group from the same file

#include "../../sycl/pow-hits.h"
#include "../../sycl/pow-target.h"
#include "../../xmrig/3rdparty/libethash/ethash.h"

// device.inc's pool-seed lookup, which the search never calls.
ethash_h256_t ethash_get_seedhash(const uint64_t) { return {}; }

namespace mom_etchash {
#include "../../sycl/etchash/device.inc"
#include "../../sycl/etchash/search.inc"
} // namespace mom_etchash
using namespace mom_etchash;

namespace {
using Search = sycl::event (*)(sycl::queue&, const uint8_t*, uint64_t, const uint32_t*, FastModData, uint32_t,
                               const uint8_t*, EtchashResult*, bool);
struct Kernel {
  const char* name;
  Search search;
};
const Kernel kernels[] = {
    {"team8x2 inlined", etchash_team_search_kernel<true, 8, 2>},
    {"team8x2 out-of-line", etchash_team_search_kernel<false, 8, 2>},
    {"team4x1 inlined", etchash_team_search_kernel<true, 4, 1>},
    {"team4x1 out-of-line", etchash_team_search_kernel<false, 4, 1>},
    {"stock inlined", etchash_search_kernel<true, 16>},
};

struct Hit {
  uint64_t nonce;
  uint8_t hash[HASH_LEN], mix[HASH_LEN];
  bool operator<(const Hit& other) const { return nonce < other.nonce; }
  bool operator==(const Hit& other) const {
    return nonce == other.nonce && !std::memcmp(hash, other.hash, HASH_LEN) && !std::memcmp(mix, other.mix, HASH_LEN);
  }
};

// A DAG of 4099 pages: not a power of two, so the fast modulus takes its reciprocal form.
struct Dag {
  static constexpr uint32_t pages = 4099;
  std::vector<uint32_t> words;
  Dag() : words(size_t{pages} * ETHASH_MIX_WORDS) {
    std::mt19937 random(61);
    for (uint32_t& word : words) word = random();
  }
};

// Scalar Ethash over the DAG words with the CPU path's Keccak (sycl/ethash-keccak.inc), not the kernels' pair Keccak.
Hit reference(const Dag& dag, const uint8_t header[32], const uint64_t nonce) {
  uint32_t seed[16], mix[ETHASH_MIX_WORDS], compressed[8];
  keccak512Header(header, nonce, seed);
  for (unsigned w = 0; w < ETHASH_MIX_WORDS; ++w) mix[w] = seed[w % 16];
  for (uint32_t i = 0; i < ETHASH_ACCESSES; ++i) {
    const uint32_t page = fnv_dev(i ^ seed[0], mix[i % ETHASH_MIX_WORDS]) % Dag::pages;
    for (unsigned w = 0; w < ETHASH_MIX_WORDS; ++w)
      mix[w] = fnv_dev(mix[w], dag.words[size_t{page} * ETHASH_MIX_WORDS + w]);
  }
  for (unsigned c = 0; c < 8; ++c) compressed[c] = fnv_fold4_dev(mix + c * 4);
  Hit hit{nonce, {}, {}};
  keccak256SeedMix(seed, compressed, hit.hash);
  for (unsigned c = 0; c < 8; ++c) store32_le_dev(hit.mix + c * 4, compressed[c]);
  return hit;
}

unsigned failures = 0;
void expect(const bool ok, const std::string& what) {
  if (ok) return;
  if (++failures <= 20) std::fprintf(stderr, "MISMATCH %s\n", what.c_str());
}

struct Run {
  uint32_t count;
  std::vector<Hit> hits; // sorted by nonce
};
Run launch(const Search search, sycl::queue& q, const Dag& dag, const uint8_t header[32], const uint64_t start,
           const uint32_t intensity, const uint8_t target[HASH_LEN], const bool is_test) {
  auto result = std::make_unique<EtchashResult>();
  std::memset(result.get(), 0, sizeof(EtchashResult));
  uint8_t input[40];
  std::memcpy(input, header, 32);
  std::memcpy(input + 32, &start, 8);
  search(q, input, start, dag.words.data(), make_fast_mod_data(Dag::pages), intensity, target, result.get(), is_test);
  Run run{result->count, {}};
  for (uint32_t i = 0; i < std::min<uint32_t>(result->count, GPU_MAX_HITS); ++i) {
    Hit hit{result->nonce[i], {}, {}};
    std::memcpy(hit.hash, result->hash[i], HASH_LEN);
    std::memcpy(hit.mix, result->mix_hash[i], HASH_LEN);
    run.hits.push_back(hit);
  }
  std::sort(run.hits.begin(), run.hits.end());
  return run;
}

// One launch against the reference: every hash that meets the target, plus hash 0 in test mode. Past the capacity the
// count must still be exact, and each stored hit a true one, stored once.
void check(const Kernel& kernel, const Dag& dag, const uint8_t header[32], const uint64_t start,
           const std::vector<Hit>& all, const uint8_t target[HASH_LEN], const bool is_test, const char* what) {
  const uint32_t intensity = static_cast<uint32_t>(all.size());
  std::vector<Hit> want;
  for (uint32_t i = 0; i < intensity; ++i)
    if ((is_test && i == 0) || mom_meets_target_be(all[i].hash, target)) want.push_back(all[i]);
  std::sort(want.begin(), want.end());
  sycl::queue q(0);
  const Run got = launch(kernel.search, q, dag, header, start, intensity, target, is_test);
  const std::string at = std::string(kernel.name) + " " + what + ", start " + std::to_string(start) + ", intensity " +
                         std::to_string(intensity);
  expect(got.count == want.size(), at + ": count " + std::to_string(got.count) + ", want " + std::to_string(want.size()));
  if (want.size() <= GPU_MAX_HITS) {
    expect(got.hits == want, at + ": hits differ");
  } else {
    expect(got.hits.size() == GPU_MAX_HITS, at + ": stored hits");
    for (size_t i = 0; i < got.hits.size(); ++i) {
      const auto found = std::lower_bound(want.begin(), want.end(), got.hits[i]);
      expect(found != want.end() && *found == got.hits[i] && (i == 0 || got.hits[i - 1].nonce != got.hits[i].nonce),
             at + ": bad stored hit");
    }
  }
}
} // namespace

int main() {
  const Dag dag;
  std::mt19937_64 random(20261210);
  uint8_t zero[HASH_LEN] = {}, ones[HASH_LEN];
  std::memset(ones, 0xff, HASH_LEN);

  // Batch ends inside a walk (odd), a team (not a multiple of 8), a warp, a work-group and later work-groups.
  const uint32_t shapes[] = {1, 2, 3, 7, 8, 9, 15, 17, 31, 32, 33, 63, 64, 65, 127, 129, 257};
  for (const uint32_t intensity : shapes) {
    uint8_t header[32];
    for (uint8_t& byte : header) byte = static_cast<uint8_t>(random());
    // One batch carries from the low nonce word into the high one; one wraps the 64-bit nonce.
    const uint64_t start = intensity == 129 ? 0xfffffff0ULL : intensity == 257 ? ~uint64_t{0} - 100 : random();
    std::vector<Hit> all(intensity);
    for (uint32_t i = 0; i < intensity; ++i) all[i] = reference(dag, header, start + i);

    // Targets: the k smallest hashes (k up to the capacity, compared whole), the median (count only past the
    // capacity), and two hashes of one walk, the team's hashes 2m and 2m+1 with the lowest larger hash.
    std::vector<Hit> by_hash(all);
    std::sort(by_hash.begin(), by_hash.end(), [](const Hit& a, const Hit& b) {
      return std::memcmp(a.hash, b.hash, HASH_LEN) < 0;
    });
    const uint8_t* const smallest = by_hash[std::min<uint32_t>(intensity, GPU_MAX_HITS) - 1].hash;
    const uint8_t* const median = by_hash[(intensity - 1) / 2].hash;
    const uint8_t* pair = ones;
    for (uint32_t m = 0; m + 1 < intensity; m += 2) {
      const uint8_t* const larger = mom_meets_target_be(all[m].hash, all[m + 1].hash) ? all[m + 1].hash : all[m].hash;
      if (pair == ones || mom_meets_target_be(larger, pair)) pair = larger;
    }
    for (const Kernel& kernel : kernels) {
      check(kernel, dag, header, start, all, smallest, false, "smallest");
      check(kernel, dag, header, start, all, median, false, "median");
      check(kernel, dag, header, start, all, pair, false, "one walk's pair");
      check(kernel, dag, header, start, all, zero, true, "test mode");
      if (intensity == 64 || intensity == 257) check(kernel, dag, header, start, all, ones, false, "every hash");
    }
  }

  // The batch limit holds before any launch.
  for (const Kernel& kernel : kernels) {
    sycl::queue q(61);
    bool thrown = false;
    try {
      kernel.search(q, nullptr, 0, nullptr, {}, std::numeric_limits<uint32_t>::max(), nullptr, nullptr, false);
    } catch (const std::string& error) {
      thrown = error == "Etchash intensity is too large";
    }
    expect(thrown, std::string(kernel.name) + ": batch limit");
  }

  // Dispatch follows the gate's shape for both pair Keccaks: SM 6.1 takes eight-lane teams with two hashes per walk,
  // SM 7.0 four-lane teams with one; unknown devices (0) and every other SM keep the stock kernel.
  for (const int sm : {0, 50, 52, 60, 61, 62, 70, 72, 75, 80, 86, 89, 120}) {
    sycl::queue q(sm);
    uint8_t header[32] = {};
    const auto picked = [&](const auto search) {
      launch(search, q, dag, header, 0, 1, zero, true);
      return host::last_kernel;
    };
    const char* const inlined = picked(submit_etchash_search_gpu<true>);
    const char* const reference = picked(submit_etchash_search_gpu<false>);
    const auto teams = mom::nvidia::etchash_team_search(sm);
    const bool team8 = teams.lanes == 8 && teams.hashes == 2, team4 = teams.lanes == 4 && teams.hashes == 1;
    const bool stock = !teams.lanes;
    expect((sm != 61 || team8) && (sm != 70 || team4) && (team8 || team4 || stock) &&
               (inlined == &host::kernel_tag<EtchashTeamSearchKernel<true, 8, 2>>) == team8 &&
               (reference == &host::kernel_tag<EtchashTeamSearchKernel<false, 8, 2>>) == team8 &&
               (inlined == &host::kernel_tag<EtchashTeamSearchKernel<true, 4, 1>>) == team4 &&
               (reference == &host::kernel_tag<EtchashTeamSearchKernel<false, 4, 1>>) == team4 &&
               (inlined == &host::kernel_tag<EtchashSearchKernel<true, 16>>) == stock &&
               (reference == &host::kernel_tag<EtchashSearchKernel<false, 16>>) == stock,
           "dispatch at SM " + std::to_string(sm));
  }

  if (failures) {
    std::fprintf(stderr, "Etchash search: %u mismatches\n", failures);
    return 1;
  }
  std::printf("Etchash search kernels match the scalar reference over %zu batch shapes\n", std::size(shapes));
  return 0;
}
