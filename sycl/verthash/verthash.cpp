// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
// Verthash GPU search, ported from the GPLv2+ reference miner (github.com/CryptoGraphics/VerthashMiner).
//
// Performance/portability notes:
// - Each nonce performs 4096 dependent dataset rounds through four cooperating lanes. This makes
//   random-memory latency and cross-lane mapping more important than arithmetic throughput.
// - B580 throughput reaches its practical batch knee near 524288 nonces. Its production kernel is
//   spill-free SIMD32/128-GRF; forced SIMD16 spills, and tested workgroup/unroll changes were neutral.
// - A one-work-item split layout was materially slower, so the four-lane portable mapping is retained.
//   These measurements localize the current code-generation gap but do not prove a hardware ceiling.

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <vector>

#include "../lib-internal.h"
#include "../pow-hits.h"
#include "data-file.h"

#if !defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_HAS_HIP) && !defined(__NVPTX__) && \
    !defined(__AMDGCN__) && !defined(MOM_SYCL_ADAPTIVECPP) && !defined(MOM_SYCL_PORTABLE_OPENCL) && \
    __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define MOM_VERTHASH_INTEL_LARGE_GRF 1
#endif

namespace mom_verthash {

struct Uint2 {
  uint32_t x, y;
};
constexpr size_t DATA_BYTES = data_file::expected_bytes;
static_assert(sizeof(Uint2) == 8 && DATA_BYTES % sizeof(Uint2) == 0);
constexpr uint32_t MDIV = 80216063;
// The bounded fixture is deliberately separate from the official dataset. It is selected only for
// an explicit CPU or integrated-GPU correctness test; production and benchmark calls keep MDIV and
// the verified 1.20-GiB file below.
constexpr uint32_t TEST_MDIV = 4093;
constexpr size_t TEST_DATA_BYTES = (static_cast<size_t>(TEST_MDIV) * 2 + 2) * sizeof(Uint2);
constexpr size_t TEST_DATA_ELEMENTS = TEST_DATA_BYTES / sizeof(Uint2);
constexpr unsigned WG = 64;

// Derive deterministic bounded-fixture words; these are never production dataset values.
inline uint32_t test_data_word(uint64_t index, uint64_t seed) {
  uint64_t value = index + seed;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  value ^= value >> 31;
  return static_cast<uint32_t>(value ^ (value >> 32));
}

inline Uint2 test_data_item(const size_t index) {
  return {test_data_word(index, 0x243f6a8885a308d3ULL),
          test_data_word(index, 0x13198a2e03707344ULL)};
}

// Precompute a seed state with a low-byte header increment before per-nonce work.
inline void make_state(const uint32_t* header, unsigned first, uint64_t state[25]) {
  for (unsigned i = 0; i < 25; ++i)
    state[i] = 0;
  const uint32_t word0 = (header[0] & 0xffffff00u) | ((header[0] + first) & 0xffu);
  state[0] = static_cast<uint64_t>(word0) | (static_cast<uint64_t>(header[1]) << 32);
  for (unsigned i = 1; i < 9; ++i)
    state[i] =
        static_cast<uint64_t>(header[i * 2]) | (static_cast<uint64_t>(header[i * 2 + 1]) << 32);
  data_file::keccakF1600(state);
}

inline uint32_t fnv1a(uint32_t a, uint32_t b) {
  return (a ^ b) * 0x01000193u;
}

template <bool Compact> class SeedKernel;
template <bool Compact> class SearchKernel;
template <bool Compact> class SeedLargeGrfKernel;
template <bool Compact> class SearchLargeGrfKernel;

class State {
public:
  sycl::device device;
  sycl::queue queue;
  bool compact_test_data = false;
  UsmPtr<Uint2> data;
  UsmPtr<uint32_t> header;
  UsmPtr<uint64_t> states;
  UsmPtr<Uint2> hashes;
  UsmPtr<uint32_t> target;
  UsmPtr<PowHits<uint32_t>> result;
  unsigned hash_capacity = 0;
  std::mutex mutex;

  // Bind official or explicitly gated compact-fixture data to one persistent device state.
  explicit State(const std::string& dev_str, const bool use_compact_test_data)
      : device(get_dev(dev_str)),
        queue(device, sycl::property_list{sycl::property::queue::in_order{}}),
        compact_test_data(use_compact_test_data &&
                          (device.is_cpu() || is_integrated_gpu(device))) {
    if (!mom_has_usm_device(device) || !mom_has_usm_shared(device))
      throw std::string("verthash requires SYCL device and shared USM");
    load_data();
    const char* const failure = "Can't allocate verthash buffers";
    header = mom_usm_alloc<uint32_t>(queue, 20, false, failure);
    states = mom_usm_alloc<uint64_t>(queue, 8 * 25, false, failure);
    target = mom_usm_alloc<uint32_t>(queue, 8, false, failure);
    result = mom_usm_alloc<PowHits<uint32_t>>(queue, 1, true, failure);
  }

  // Drain accepted kernels before the members release their allocations.
  ~State() {
    sycl_cleanup_noexcept("verthash wait", [&] { queue.wait_and_throw(); });
  }

  // Grow per-nonce scratch storage only after queued consumers finish.
  void ensure_hashes(unsigned count) {
    if (hashes && count <= hash_capacity)
      return;
    queue.wait_and_throw();
    hashes.reset();
    hash_capacity = 0;
    hashes = mom_usm_alloc<Uint2>(queue, static_cast<size_t>(count) * 4, false,
                                  "Can't allocate verthash hash buffer");
    hash_capacity = count;
  }

private:
  // Validate official dataset bytes before upload; only gated compact tests use synthetic data.
  void load_data() {
    std::vector<Uint2> host;
    if (compact_test_data) {
      host.resize(TEST_DATA_ELEMENTS);
      for (size_t i = 0; i < host.size(); ++i)
        host[i] = test_data_item(i);
    } else {
      const std::filesystem::path selected = data_file::selection();
      std::error_code error;
      const bool exists = std::filesystem::exists(selected, error) && !error;
      if (error)
        throw std::string("Cannot access Verthash data file: ") + selected.string();
      if (!data_file::has_expected_size(selected)) {
        if (exists)
          throw std::string("Invalid Verthash data file; remove it to regenerate: ") +
                selected.string();
        std::fprintf(stderr,
                     "Verthash data is missing; generating 1.20 GiB at %s. "
                     "This one-time step usually takes a few minutes.\n",
                     selected.string().c_str());
        data_file::generate(selected);
        std::fprintf(stderr, "Verthash data generated and verified.\n");
      }

      {
        std::ifstream file(selected, std::ios::binary | std::ios::ate);
        if (!file || file.tellg() != static_cast<std::streamoff>(DATA_BYTES))
          throw std::string("Invalid Verthash data file: ") + selected.string();
        file.seekg(0);
        host.resize(DATA_BYTES / sizeof(Uint2));
        if (!file.read(reinterpret_cast<char*>(host.data()), DATA_BYTES))
          throw std::string("Cannot read Verthash data file: ") + selected.string();
        const int trailing = file.peek();
        if (trailing != std::char_traits<char>::eof() || !file.eof())
          throw std::string("Invalid Verthash data file: ") + selected.string();
      }
      if (data_file::sha256(reinterpret_cast<const std::uint8_t*>(host.data()), DATA_BYTES) !=
          data_file::expected_sha256)
        throw std::string("Invalid Verthash data file; remove it to regenerate: ") +
              selected.string();
    }
    const size_t data_bytes = host.size() * sizeof(Uint2);
    // Intel's Windows CPU OpenCL runtime can fault while copying the 1.20 GiB dataset into device
    // USM. Shared USM is native host memory on a CPU and avoids that runtime path; GPU builds retain
    // device USM and its measured random-read performance.
    const bool cpu_data = device.is_cpu();
    data = mom_usm_alloc<Uint2>(queue, host.size(), cpu_data,
                                compact_test_data ? "Can't allocate bounded Verthash test dataset"
                                                  : "Can't allocate verthash dataset (1.20 GiB)");
    MomSyclHostTransferGuard host_data_transfers(queue, "verthash data upload");
    if (cpu_data)
      std::memcpy(data, host.data(), data_bytes);
    else
      sycl_wait_and_throw(queue.memcpy(data, host.data(), data_bytes), device);
  }
};

// Keep compact correctness fixtures separate from the official dataset registry key.
static State& state_for(const std::string& dev_str, const bool is_test,
                        const bool is_benchmark) {
  // Resolve the device only for an explicitly requested correctness fixture.
  const bool compact = is_test && !is_benchmark && mom_portable_test_requested() &&
                       mom_compact_correctness_test(is_test, is_benchmark, get_dev(dev_str));
  const std::string key = dev_str + (compact ? "\x1f" "compact-test" : "\x1f" "full");
  return persistentDeviceStates<State>().get(key,
      [&] { return std::make_unique<State>(dev_str, compact); });
}

// Release device state before the compiler runtime unloads without escaping exceptions.
void verthash_cleanup_states() noexcept {
  clearPersistentDeviceStates<State>("verthash");
}

// Sequence seed generation and four-lane dependent dataset mixing for the nonce range.
template <bool Compact>
static sycl::event submit_search(State& s, uint32_t start_nonce, unsigned count, bool is_test) {
  uint32_t* const header = s.header;
  uint64_t* const states = s.states;
  Uint2* const data = s.data;
  Uint2* const hashes = s.hashes;
  uint32_t* const target = s.target;
  PowHits<uint32_t>* const result = s.result;
  constexpr uint32_t data_mdiv = Compact ? TEST_MDIV : MDIV;
  // One padding word spreads the four-lane teams' simultaneous seed reads across BMG SLM banks.
  const bool bmg_g21 = mom_is_bmg_g21(s.device);
  const unsigned seed_stride = bmg_g21 ? 129 : 128;
  [[maybe_unused]] const bool large_grf = bmg_g21;
  s.queue.submit([&](sycl::handler& h) {
    const auto seed = [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const size_t hash = id[0];
      const uint32_t nonce = start_nonce + static_cast<uint32_t>(hash);
      uint64_t st[25]{};
      for (unsigned i = 0; i < 9; ++i)
        st[i] =
            static_cast<uint64_t>(header[i * 2]) | (static_cast<uint64_t>(header[i * 2 + 1]) << 32);
      st[9] = static_cast<uint64_t>(header[18]) | (static_cast<uint64_t>(nonce) << 32);
      st[10] ^= 0x06u;
      st[16] ^= 0x8000000000000000ULL;
      data_file::keccakF1600(st);
      for (unsigned i = 0; i < 4; ++i)
        hashes[hash * 4 + i] = {static_cast<uint32_t>(st[i]), static_cast<uint32_t>(st[i] >> 32)};
    };
#if defined(MOM_VERTHASH_INTEL_LARGE_GRF)
    if (large_grf)
      return h.parallel_for<SeedLargeGrfKernel<Compact>>(
          sycl::range<1>(count),
          sycl::ext::oneapi::experimental::properties{
              sycl::ext::intel::experimental::grf_size<256>},
          seed);
#endif
    h.parallel_for<SeedKernel<Compact>>(sycl::range<1>(count), seed);
  });
  return s.queue.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> sha3(WG / 4 * seed_stride, h);
#if defined(MOM_SYCL_PORTABLE_OPENCL)
    // Standards-only OpenCL lacks the required subgroup shuffle extension.
    // Exchange each hash's four lanes through local memory instead.
    sycl::local_accessor<uint32_t, 1> exchange(WG * 2, h);
#endif
    const sycl::nd_range<1> search_range{sycl::range<1>(static_cast<size_t>(count) * 4),
                                         sycl::range<1>(WG)};
    const auto search = [=](sycl::nd_item<1> it) MOM_SYCL_KERNEL_ARGS_RESTRICT {
          const size_t gid = it.get_global_id(0);
          const unsigned lid = static_cast<unsigned>(it.get_local_id(0)), lane = lid & 3u;
#if defined(MOM_SYCL_PORTABLE_OPENCL)
          const unsigned group_base = lid & ~3u;
#else
          const sycl::sub_group subgroup = it.get_sub_group();
          const unsigned subgroup_base = subgroup.get_local_linear_id() & ~3u;
#endif
          const size_t hash = gid >> 2;
          const uint32_t nonce = start_nonce + static_cast<uint32_t>(hash);
          uint32_t* combined = &sha3[(lid >> 2) * seed_stride];

          for (unsigned pass = 0; pass < 2; ++pass) {
            uint64_t st[25];
            const uint64_t* base = states + (lane * 2 + pass) * 25;
            for (unsigned i = 0; i < 25; ++i)
              st[i] = base[i];
            st[0] ^= static_cast<uint64_t>(header[18]) | (static_cast<uint64_t>(nonce) << 32);
            st[1] ^= 0x06u;
            st[8] ^= 0x8000000000000000ULL;
            data_file::keccakF1600(st);
            for (unsigned i = 0; i < 8; ++i) {
              const unsigned at = (lane * 16 + pass * 8 + i) * 2;
              combined[at] = static_cast<uint32_t>(st[i]);
              combined[at + 1] = static_cast<uint32_t>(st[i] >> 32);
            }
          }
          sycl::group_barrier(it.get_group());

          Uint2 value = hashes[hash * 4 + lane];
          uint32_t accumulator = 0x811c9dc5u;
          for (unsigned i = 0; i < 4096; ++i) {
            const uint32_t word = combined[i & 127u];
            const unsigned shift = i >> 7;
            const uint32_t seek = shift ? mom_rotate(word, shift) : word;
            const Uint2 item = data[((fnv1a(seek, accumulator) % data_mdiv) << 1) + lane];
            value.x = fnv1a(value.x, item.x);
            value.y = fnv1a(value.y, item.y);
#if defined(MOM_SYCL_PORTABLE_OPENCL)
            exchange[lid * 2] = item.x;
            exchange[lid * 2 + 1] = item.y;
            it.barrier(sycl::access::fence_space::local_space);
            for (unsigned l = 0; l < 4; ++l) {
              accumulator = fnv1a(accumulator, exchange[(group_base + l) * 2]);
              accumulator = fnv1a(accumulator, exchange[(group_base + l) * 2 + 1]);
            }
            it.barrier(sycl::access::fence_space::local_space);
#else
            for (unsigned l = 0; l < 4; ++l) {
              accumulator =
                  fnv1a(accumulator, sycl::select_from_group(subgroup, item.x, subgroup_base + l));
              accumulator =
                  fnv1a(accumulator, sycl::select_from_group(subgroup, item.y, subgroup_base + l));
            }
#endif
          }
          uint32_t words[8];
#if defined(MOM_SYCL_PORTABLE_OPENCL)
          exchange[lid * 2] = value.x;
          exchange[lid * 2 + 1] = value.y;
          it.barrier(sycl::access::fence_space::local_space);
          for (unsigned l = 0; l < 4; ++l) {
            words[l * 2] = exchange[(group_base + l) * 2];
            words[l * 2 + 1] = exchange[(group_base + l) * 2 + 1];
          }
          it.barrier(sycl::access::fence_space::local_space);
#else
          for (unsigned l = 0; l < 4; ++l) {
            words[l * 2] = sycl::select_from_group(subgroup, value.x, subgroup_base + l);
            words[l * 2 + 1] = sycl::select_from_group(subgroup, value.y, subgroup_base + l);
          }
#endif
          if (lane != 3)
            return;
          bool hit = true;
          for (int i = 7; i >= 0; --i)
            if (words[i] != target[i]) {
              hit = words[i] < target[i];
              break;
            }
          if ((is_test && hash == 0) || hit)
            mom_store_pow_hit(result, nonce, words);
        };
#if defined(MOM_VERTHASH_INTEL_LARGE_GRF)
    // BMG-G21 runs the seed Keccak and the 4096 dependent rounds faster with the 256-entry
    // register file, at half the EU threads: 309.4 -> 323.6 KH/s on Arc B580.
    if (large_grf)
      return h.parallel_for<SearchLargeGrfKernel<Compact>>(
          search_range,
          sycl::ext::oneapi::experimental::properties{
              sycl::ext::intel::experimental::grf_size<256>},
          search);
#endif
    h.parallel_for<SearchKernel<Compact>>(search_range, search);
  });
}

} // namespace mom_verthash

using namespace mom_verthash;
// Validate the header and dispatch against official data or the gated compact correctness fixture.
int verthash(unsigned, uint32_t, const uint8_t* input, unsigned input_size, uint8_t* output,
             uint8_t*, uint64_t* pnonce, const uint8_t* target, const uint8_t*, unsigned intensity,
             bool is_test, bool is_benchmark, const std::string& dev_str) {
  if (!input || !output || !pnonce || !target)
    throw std::string("verthash received incomplete job buffers");
  if (input_size != 80)
    throw std::string("verthash requires an 80-byte header");
  if (intensity == 0 || intensity % 16)
    throw std::string("verthash intensity must be positive and divisible by 16");
  // Bounded data is a correctness fixture only; benchmarks and all mining use the official state.
  State& state = state_for(dev_str, is_test, is_benchmark);
  std::lock_guard<std::mutex> lock(state.mutex);
  state.ensure_hashes(intensity);
  uint32_t header[20];
  std::memcpy(header, input, sizeof(header));
  uint64_t states[8][25];
  for (unsigned i = 0; i < 8; ++i)
    make_state(header, i + 1, states[i]);
  uint32_t start_nonce = static_cast<uint32_t>(*pnonce);
  MomSyclHostTransferGuard host_transfers(state.queue, "verthash host transfers");
  state.queue.memcpy(state.header, header, sizeof(header));
  state.queue.memcpy(state.states, states, sizeof(states));
  state.queue.memcpy(state.target, target, HASH_LEN);
  std::memset(state.result, 0, sizeof(PowHits<uint32_t>));
  const sycl::event search = state.compact_test_data
                                 ? submit_search<true>(state, start_nonce, intensity, is_test)
                                 : submit_search<false>(state, start_nonce, intensity, is_test);
  sycl_wait_and_throw(search, state.device);
  return mom_take_pow_hits(*state.result, output, pnonce);
}
