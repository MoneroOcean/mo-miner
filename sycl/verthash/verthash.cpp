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
#include <type_traits>
#include <utility>
#include <vector>

#include "../lib-internal.h"
#include "../nvidia-features.h"
#include "../pow-hits.h"
#include "data-file.h"

#if !defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_HAS_HIP) && !defined(__NVPTX__) && !defined(__AMDGCN__) && \
    !defined(MOM_SYCL_ADAPTIVECPP) && !defined(MOM_SYCL_PORTABLE_OPENCL) &&                                     \
    __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define MOM_VERTHASH_INTEL_LARGE_GRF 1
#endif
#if defined(__linux__) && defined(MOM_SYCL_ADAPTIVECPP_CUDA)
#define MOM_VERTHASH_REGISTER_SEEK 1
#endif
#if defined(MOM_VERTHASH_REGISTER_SEEK) && defined(__acpp_if_target_sscp)
#include "../nvidia-matrix.h" // ptx_target_sm
#endif

namespace mom_verthash {

struct Uint2 {
  uint32_t x, y;
};
constexpr size_t DATA_BYTES = data_file::expected_bytes;
static_assert(sizeof(Uint2) == 8 && DATA_BYTES % sizeof(Uint2) == 0);
constexpr uint32_t MDIV = 80216063;
// The bounded fixture is deliberately separate from the official dataset. It is selected only for an explicit CPU or
// integrated-GPU correctness test; production and benchmark calls keep MDIV and the verified 1.20-GiB file below.
constexpr uint32_t TEST_MDIV = 4093;
constexpr size_t TEST_DATA_BYTES = (static_cast<size_t>(TEST_MDIV) * 2 + 2) * sizeof(Uint2);
constexpr size_t TEST_DATA_ELEMENTS = TEST_DATA_BYTES / sizeof(Uint2);
constexpr unsigned WG = 64;

// Line layout. An item is 32 bytes at a 16-byte-aligned offset, so in the file's own layout a quarter of the items
// span two 64-byte lines. The line layout's device copy gives every line four 16-byte units, the last one repeating
// the next line's first: item i then starts at unit i + i / 3 and never leaves its line. The copy is 4/3 of the file
// (1.59 GiB).
static_assert(DATA_BYTES == (static_cast<size_t>(MDIV) + 1) * 16); // items 0 .. MDIV - 1 read units 0 .. MDIV
constexpr size_t LINE_COUNT = (MDIV - 1) / 3 + 1;
constexpr size_t LINE_ELEMENTS = 64 / sizeof(Uint2);
static_assert(LINE_COUNT * LINE_ELEMENTS <= UINT32_MAX); // the kernel indexes the copy with 32 bits
// A card that cannot hold the larger copy beside its scratch buffers keeps the file's layout.
constexpr uint64_t LINE_MIN_DEVICE_BYTES = 3ULL << 30;

// Derive deterministic bounded-fixture words; these are never production dataset values.
inline uint32_t test_data_word(uint64_t index, uint64_t seed) {
  uint64_t value = index + seed;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  value ^= value >> 31;
  return static_cast<uint32_t>(value ^ (value >> 32));
}

inline Uint2 test_data_item(const size_t index) {
  return {test_data_word(index, 0x243f6a8885a308d3ULL), test_data_word(index, 0x13198a2e03707344ULL)};
}

// Precompute a seed state with a low-byte header increment before per-nonce work.
inline void make_state(const uint32_t* header, unsigned first, uint64_t state[25]) {
  for (unsigned i = 0; i < 25; ++i) state[i] = 0;
  const uint32_t word0 = (header[0] & 0xffffff00u) | ((header[0] + first) & 0xffu);
  state[0] = static_cast<uint64_t>(word0) | (static_cast<uint64_t>(header[1]) << 32);
  for (unsigned i = 1; i < 9; ++i)
    state[i] = static_cast<uint64_t>(header[i * 2]) | (static_cast<uint64_t>(header[i * 2 + 1]) << 32);
  data_file::keccakF1600(state);
}

inline uint32_t fnv1a(uint32_t a, uint32_t b) { return (a ^ b) * 0x01000193u; }

// Both words of a dataset item in one 64-bit load: every item sits at an even word, but Uint2's 4-byte alignment makes
// the NVIDIA back ends split the load in two. Other targets keep the plain load, which was not measured with it.
inline Uint2 load_item(const Uint2* const item) {
#if defined(__NVPTX__) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  return *static_cast<const Uint2*>(__builtin_assume_aligned(item, 8));
#else
  return *item;
#endif
}

#if defined(MOM_VERTHASH_REGISTER_SEEK)
#include "register-seek.inc"
class SeekSeedKernel;
class SeekKernel;
template <bool Lines> class SeekSearchKernel;
#endif

template <bool Compact> class SeedKernel;
template <bool Compact> class SearchKernel;
template <bool Compact> class SeedLargeGrfKernel;
template <bool Compact> class SearchLargeGrfKernel;
// The line layout searches in kernels of its own, so the file layout's kernels are the same on every device.
class SearchLinesKernel;
class SearchLinesLargeGrfKernel;

// The line layout is the default where a card of the class measured it faster (Linux, file -> line layout): AMD
// through HIP (RX 9060 XT 293.4 -> 309.6 KH/s), Battlemage G21 (B580 410.2 -> 434.1), Alchemist (A770 961.6 -> 1070,
// Linux only), NVIDIA SM 12.0 (RTX 5060 Ti 907.7 -> 952.9), NVIDIA SM 8.6 (RTX 3060 12 GB 770.0 -> 817.4 KH/s,
// +6.17% / +6.15%, drift 0.00% / -0.01%), and NVIDIA SM 7.0 and 6.1 with the register-seek search (V100 SXM2 1.33 ->
// 1.35 MH/s, V100S PCIe 1.27 -> 1.29; GTX 1080 Ti 475.6 -> 478.7 KH/s at 1873 MHz and, on a second card held at
// 1088 MHz, 617.2 -> 633.1); mom::nvidia::verthash_line_layout holds the NVIDIA list. Other classes keep
// the file's layout until one of their cards is measured. The GTX 1080 Ti keeps the line layout after its register-seek
// walk fell to 55 registers in the file layout (36 resident warps against 32): 478.73 -> 470.75 KH/s (-1.66% in both
// halves). One 32-byte record per item (2.39 GiB, 55 registers, one sector per item) read 478.49 KH/s (-0.05%).
inline bool line_layout_measured(const sycl::device& device) {
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  if (mom::nvidia::verthash_line_layout(mom::nvidia::compute_capability(device))) return true;
#endif
  return mom_is_hip(device) || mom_is_bmg_g21(device) || mom_is_linux_alchemist(device);
}

class State {
public:
  sycl::device device;
  sycl::queue queue;
  bool compact_test_data = false;
  bool lines = false; // the dataset is stored in the line layout
  UsmPtr<Uint2> data;
  UsmPtr<uint32_t> header;
  UsmPtr<uint64_t> states;
  UsmPtr<Uint2> hashes;
#if defined(MOM_VERTHASH_REGISTER_SEEK)
  bool register_seek = false;
  UsmPtr<SeekQuad> seeks; // 512 B per nonce, for the register-seek search
#endif
  UsmPtr<uint32_t> target;
  UsmPtr<PowHits<uint32_t>> result;
  unsigned hash_capacity = 0;
  std::mutex mutex;

  // Bind official or explicitly gated compact-fixture data to one persistent device state.
  explicit State(const std::string& dev_str, const bool use_compact_test_data)
      : device(get_dev(dev_str)), queue(device, sycl::property_list{sycl::property::queue::in_order{}}),
        compact_test_data(use_compact_test_data && (device.is_cpu() || is_integrated_gpu(device))) {
    if (!mom_has_usm_device(device) || !mom_has_usm_shared(device))
      throw std::string("verthash requires SYCL device and shared USM");
    // MOM_VERTHASH_LINES=0/1 replaces the class default, so any GPU with the memory can compare the two layouts in
    // one binary.
    lines = !compact_test_data && device.is_gpu() &&
            device.get_info<sycl::info::device::global_mem_size>() >= LINE_MIN_DEVICE_BYTES &&
            mom_env_flag("MOM_VERTHASH_LINES").value_or(line_layout_measured(device));
#if defined(MOM_VERTHASH_REGISTER_SEEK)
    register_seek = !compact_test_data && mom_is_cuda(device) &&
                    mom::nvidia::verthash_register_seek(mom::nvidia::compute_capability(device));
#endif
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
    if (hashes && count <= hash_capacity) return;
    queue.wait_and_throw();
    hashes.reset();
    hash_capacity = 0;
    hashes = mom_usm_alloc<Uint2>(queue, static_cast<size_t>(count) * 4, false, "Can't allocate verthash hash buffer");
#if defined(MOM_VERTHASH_REGISTER_SEEK)
    seeks.reset();
    if (register_seek)
      seeks =
          mom_usm_alloc<SeekQuad>(queue, static_cast<size_t>(count) * 32, false, "Can't allocate verthash seek buffer");
#endif
    hash_capacity = count;
  }

private:
  // Fill the allocated line layout from the verified file, 64 MiB at a time so that the host never holds a second
  // full copy. Line j holds the file's units 3 j .. 3 j + 3; the file ends before the last line does, in units that
  // no item reads.
  void upload_lines(const std::vector<Uint2>& host) {
    constexpr size_t UNIT = 16 / sizeof(Uint2), SLICE_LINES = size_t{1} << 20;
    const size_t units = host.size() / UNIT;
    Uint2* const lined = data;
    std::vector<Uint2> slice(SLICE_LINES * LINE_ELEMENTS);
    MomSyclHostTransferGuard line_transfers(queue, "verthash line upload");
    for (size_t first = 0; first < LINE_COUNT; first += SLICE_LINES) {
      const size_t count = std::min(SLICE_LINES, LINE_COUNT - first);
      for (size_t line = 0; line < count; ++line) {
        const size_t unit = (first + line) * 3, have = std::min<size_t>(4, units - unit);
        Uint2* const to = &slice[line * LINE_ELEMENTS];
        std::memcpy(to, &host[unit * UNIT], have * 16);
        std::memset(to + have * UNIT, 0, (4 - have) * 16);
      }
      sycl_wait_and_throw(
          queue.memcpy(lined + first * LINE_ELEMENTS, slice.data(), count * LINE_ELEMENTS * sizeof(Uint2)), device);
    }
  }

  // Validate official dataset bytes before upload; only gated compact tests use synthetic data.
  void load_data() {
    std::vector<Uint2> host;
    if (compact_test_data) {
      host.resize(TEST_DATA_ELEMENTS);
      for (size_t i = 0; i < host.size(); ++i) host[i] = test_data_item(i);
    } else {
      const std::filesystem::path selected = data_file::selection();
      std::error_code error;
      const bool exists = std::filesystem::exists(selected, error) && !error;
      if (error) throw std::string("Cannot access Verthash data file: ") + selected.string();
      if (!data_file::has_expected_size(selected)) {
        if (exists) throw std::string("Invalid Verthash data file; remove it to regenerate: ") + selected.string();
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
        throw std::string("Invalid Verthash data file; remove it to regenerate: ") + selected.string();
    }
    if (lines) {
      data = mom_usm_try_alloc<Uint2>(queue, LINE_COUNT * LINE_ELEMENTS, false);
      if (!data) {
        lines = false;
        std::fprintf(stderr, "Verthash: too little free GPU memory for the 1.59 GiB table; using the 1.20 GiB one.\n");
      }
    }
    if (lines) return upload_lines(host);
    const size_t data_bytes = host.size() * sizeof(Uint2);
    // Intel's Windows CPU OpenCL runtime can fault while copying the 1.20 GiB dataset into device
    // USM. Shared USM is native host memory on a CPU and avoids that runtime path; GPU builds retain
    // device USM and its measured random-read performance.
    const bool cpu_data = device.is_cpu();
    data = mom_usm_alloc<Uint2>(queue, host.size(), cpu_data,
                                compact_test_data ? "Can't allocate bounded Verthash test dataset"
                                                  : "Can't allocate verthash dataset (1.20 GiB)");
    MomSyclHostTransferGuard host_data_transfers(queue, "verthash data upload");
    if (cpu_data) std::memcpy(data, host.data(), data_bytes);
    else sycl_wait_and_throw(queue.memcpy(data, host.data(), data_bytes), device);
  }
};

// Keep compact correctness fixtures separate from the official dataset registry key.
static State& state_for(const std::string& dev_str, const bool is_test, const bool is_benchmark) {
  // Resolve the device only for an explicitly requested correctness fixture.
  const bool compact = is_test && !is_benchmark && mom_portable_test_requested() &&
                       mom_compact_correctness_test(is_test, is_benchmark, get_dev(dev_str));
  const std::string key = dev_str + (compact ? "\x1f"
                                               "compact-test"
                                             : "\x1f"
                                               "full");
  return persistentDeviceStates<State>().get(key, [&] { return std::make_unique<State>(dev_str, compact); });
}

// Release device state before the compiler runtime unloads without escaping exceptions.
void verthash_cleanup_states() noexcept { clearPersistentDeviceStates<State>("verthash"); }

#if defined(MOM_VERTHASH_REGISTER_SEEK)
// The register-seek search: two kernels write every nonce's seed hash and seek words, then the walk runs without
// work-group memory.
template <bool Lines>
static sycl::event submit_register_seek(State& s, uint32_t start_nonce, unsigned count, bool is_test) {
  uint32_t* const header = s.header;
  uint64_t* const states = s.states;
  Uint2* const data = s.data;
  Uint2* const hashes = s.hashes;
  SeekQuad* const seeks = s.seeks;
  uint32_t* const target = s.target;
  PowHits<uint32_t>* const result = s.result;
  s.queue.submit([&](sycl::handler& h) {
    h.parallel_for<SeekSeedKernel>(sycl::range<1>(count),
                                   [=](sycl::id<1> id) { seed_item(id[0], start_nonce, header, hashes); });
  });
  s.queue.submit([&](sycl::handler& h) {
    h.parallel_for<SeekKernel>(sycl::range<1>(static_cast<size_t>(count) * 8),
                               [=](sycl::id<1> id) { seek_item(id[0], start_nonce, header, states, seeks); });
  });
  return s.queue.submit([&](sycl::handler& h) {
    const sycl::nd_range<1> search_range{sycl::range<1>(static_cast<size_t>(count) * 4), sycl::range<1>(WG)};
    h.parallel_for<SeekSearchKernel<Lines>>(search_range, [=](sycl::nd_item<1> it) {
      search_item<MDIV, Lines>(it, start_nonce, data, hashes, seeks, target, result, is_test);
    });
  });
}
#endif

// Queue every nonce's seed hash for the search kernel that follows.
template <bool Compact>
static void submit_seed(State& s, uint32_t start_nonce, unsigned count, [[maybe_unused]] bool large_grf) {
  uint32_t* const header = s.header;
  Uint2* const hashes = s.hashes;
  s.queue.submit([&](sycl::handler& h) {
    const auto seed = [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const size_t hash = id[0];
      const uint32_t nonce = start_nonce + static_cast<uint32_t>(hash);
      uint64_t st[25]{};
      for (unsigned i = 0; i < 9; ++i)
        st[i] = static_cast<uint64_t>(header[i * 2]) | (static_cast<uint64_t>(header[i * 2 + 1]) << 32);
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
          sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>}, seed);
#endif
    h.parallel_for<SeedKernel<Compact>>(sycl::range<1>(count), seed);
  });
}

// Sequence seed generation and four-lane dependent dataset mixing for the nonce range. Lines selects the line layout's
// item index at compile time: with it off, the kernel is the file layout's own.
template <bool Compact, bool Lines>
static sycl::event submit_search(State& s, uint32_t start_nonce, unsigned count, bool is_test) {
  static_assert(!(Compact && Lines));
#if defined(MOM_VERTHASH_REGISTER_SEEK)
  if constexpr (!Compact)
    if (s.register_seek) return submit_register_seek<Lines>(s, start_nonce, count, is_test);
#endif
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
  submit_seed<Compact>(s, start_nonce, count, large_grf);
  return s.queue.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> sha3(WG / 4 * seed_stride, h);
#if defined(MOM_SYCL_PORTABLE_OPENCL)
    // Standards-only OpenCL lacks the required subgroup shuffle extension.
    // Exchange each hash's four lanes through local memory instead.
    sycl::local_accessor<uint32_t, 1> exchange(WG * 2, h);
#endif
    const sycl::nd_range<1> search_range{sycl::range<1>(static_cast<size_t>(count) * 4), sycl::range<1>(WG)};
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
        for (unsigned i = 0; i < 25; ++i) st[i] = base[i];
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
        const uint32_t at = fnv1a(seek, accumulator) % data_mdiv;
        const Uint2 item = load_item(&data[((Lines ? at + at / 3u : at) << 1) + lane]); // line layout: unit at + at / 3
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
          accumulator = fnv1a(accumulator, sycl::select_from_group(subgroup, item.x, subgroup_base + l));
          accumulator = fnv1a(accumulator, sycl::select_from_group(subgroup, item.y, subgroup_base + l));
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
      if (lane != 3) return;
      bool hit = true;
      for (int i = 7; i >= 0; --i)
        if (words[i] != target[i]) {
          hit = words[i] < target[i];
          break;
        }
      if ((is_test && hash == 0) || hit) mom_store_pow_hit(result, nonce, words);
    };
#if defined(MOM_VERTHASH_INTEL_LARGE_GRF)
    // BMG-G21 runs the seed Keccak and the 4096 dependent rounds faster with the 256-entry
    // register file, at half the EU threads: 309.4 -> 323.6 KH/s on Arc B580.
    if (large_grf)
      return h.parallel_for<std::conditional_t<Lines, SearchLinesLargeGrfKernel, SearchLargeGrfKernel<Compact>>>(
          search_range, sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
          search);
#endif
    h.parallel_for<std::conditional_t<Lines, SearchLinesKernel, SearchKernel<Compact>>>(search_range, search);
  });
}

} // namespace mom_verthash

using namespace mom_verthash;
// Validate the header and dispatch against official data or the gated compact correctness fixture.
int verthash(unsigned, uint32_t, const uint8_t* input, unsigned input_size, uint8_t* output, uint8_t*, uint64_t* pnonce,
             const uint8_t* target, const uint8_t*, unsigned intensity, bool is_test, bool is_benchmark,
             const std::string& dev_str) {
  if (!input || !output || !pnonce || !target) throw std::string("verthash received incomplete job buffers");
  if (input_size != 80) throw std::string("verthash requires an 80-byte header");
  if (intensity == 0 || intensity % 16) throw std::string("verthash intensity must be positive and divisible by 16");
  // Bounded data is a correctness fixture only; benchmarks and all mining use the official state.
  State& state = state_for(dev_str, is_test, is_benchmark);
  std::lock_guard<std::mutex> lock(state.mutex);
  state.ensure_hashes(intensity);
  uint32_t header[20];
  std::memcpy(header, input, sizeof(header));
  uint64_t states[8][25];
  for (unsigned i = 0; i < 8; ++i) make_state(header, i + 1, states[i]);
  uint32_t start_nonce = static_cast<uint32_t>(*pnonce);
  MomSyclHostTransferGuard host_transfers(state.queue, "verthash host transfers");
  state.queue.memcpy(state.header, header, sizeof(header));
  state.queue.memcpy(state.states, states, sizeof(states));
  state.queue.memcpy(state.target, target, HASH_LEN);
  std::memset(state.result, 0, sizeof(PowHits<uint32_t>));
  const sycl::event search = state.compact_test_data
                                 ? submit_search<true, false>(state, start_nonce, intensity, is_test)
                             : state.lines ? submit_search<false, true>(state, start_nonce, intensity, is_test)
                                           : submit_search<false, false>(state, start_nonce, intensity, is_test);
  sycl_wait_and_throw(search, state.device);
  return mom_take_pow_hits(*state.result, output, pnonce);
}
