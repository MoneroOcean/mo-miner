// Cortex c30 GPU miner.
//
// The existing C29 entry point is intentionally not reused here: its ABI assumes a pre-derived
// graph key and its endpoint buffers would make C30 exceed a safe 16-GiB memory budget.
//
// Memory/performance notes:
// - Twelve-GiB devices use the packed 48-bit graph representation. Larger GPUs may use the wider
//   layout, but comparisons must force the same layout before attributing a speed difference.
//   Native width-8 Intel EUs also prefer packed: matched A770 tests gained about 76%, mainly in
//   trimming. Width-16 and unknown geometry keep the memory-based default; this is not a ceiling.
// - The packed path is bit-exact and includes the portable device-SipHash guard; it is not a reduced
//   correctness mode. Current B580 results exceed the local NVIDIA/AMD packed-layout peers.
// - Published NVIDIA/AMD C30 figures from different GPU generations remain context only. On the local
//   RTX 5060 Ti, lolMiner rejects the GPU, GMiner 3.44 has no compatible Blackwell kernel image on
//   Linux or Windows, and the unchanged official Cortex PoolMiner crashes during CUDA Cuckoo
//   initialization before producing a rate.
// - Each long kernel chain completes through the shared low-CPU wait before a result transfer; the
//   in-order queue still carries dependencies within seed, trim, compact, and recovery chains.
// - Cycle search and final proof validation intentionally run on the host after GPU graph trimming,
//   so C30 process CPU usage is not a reliable signal of runtime busy-waiting.
#include "types.h"
#include "host.h"

#include "../lib-internal.h"

#if !defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_HAS_HIP) && !defined(__NVPTX__) && !defined(__AMDGCN__) && \
    !defined(MOM_SYCL_ADAPTIVECPP) && !defined(MOM_SYCL_PORTABLE_OPENCL) &&                                     \
    __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define MOM_C30_INTEL_LARGE_GRF 1
#endif

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "device.inc"

namespace mom_c30 {
namespace {

constexpr std::uint64_t kEdgeCount = 1ull << kEdgeBits;
constexpr std::uint32_t kBucketBaseStride = 1u << (kEdgeBits - C30_BUCKET_BITS);
constexpr std::uint32_t kSeedBucketStride = kBucketBaseStride * 65u / 64u;
constexpr std::uint32_t kTrimBucketStride = kBucketBaseStride * 11u / 16u;
constexpr std::uint32_t kLowMemoryTrimBucketStride = kBucketBaseStride * 21u / 32u;
constexpr std::uint64_t kSeedCapacity = static_cast<std::uint64_t>(C30_BUCKET_COUNT) * kSeedBucketStride;
constexpr std::uint64_t kTrimCapacity = static_cast<std::uint64_t>(C30_BUCKET_COUNT) * kTrimBucketStride;
constexpr std::uint64_t kLowMemoryTrimCapacity =
    static_cast<std::uint64_t>(C30_BUCKET_COUNT) * kLowMemoryTrimBucketStride;
constexpr std::uint64_t kMaxEdgeArrayBytes = kSeedCapacity * sizeof(sycl::uint2);
constexpr std::uint64_t kSafetyReserve = 512ull * 1024ull * 1024ull;
constexpr std::uint64_t kCounterBytes = 2ull * C30_BUCKET_COUNT * sizeof(std::uint32_t);
constexpr std::uint64_t kRequiredDeviceBytes = (kSeedCapacity + kTrimCapacity) * sizeof(sycl::uint2) + kCounterBytes;
constexpr std::uint64_t kLowMemoryRequiredDeviceBytes =
    (kSeedCapacity + kLowMemoryTrimCapacity) * sizeof(C30PackedEdge) + kCounterBytes;
constexpr std::uint64_t kLowMemoryReserve = 128ull * 1024ull * 1024ull;
constexpr std::uint32_t kMaxHostEdges = 1u << 22;
constexpr unsigned kDefaultTrimRounds = 384, kDefaultSparseTrimStart = 64;
// Battlemage on Windows stops after 256 trim rounds: its sparse rounds cost more there than on Linux (26 against 21 ms
// per graph for the 320 of them), so 128 fewer gain 0.45 % (Arc B580 Windows 1.557 -> 1.564 g/s). On Linux the cut
// measured +0.2 % and -0.2 % in two sessions, within resolution, so Linux keeps 384. The 63,720 survivors at 256 rounds
// against 29,050 at 384 cost the host cycle search well under a millisecond.
#if defined(_WIN32)
constexpr unsigned kBattlemageTrimRounds = 256;
#else
constexpr unsigned kBattlemageTrimRounds = kDefaultTrimRounds;
#endif
// Alchemist on Linux stops after 256 too: its trims take 318 instead of 329 ms per graph and the host cycle search of
// the larger survivor set (about 70 k edges instead of 37 k) about 6 ms more (Arc A770, with the SIMD16 recovery below).
constexpr unsigned kAlchemistTrimRounds = 256;
// Alchemist on Linux appends the seed and the dense trim rounds in tiles (c30_arena_index) of 2^kAlchemistSeedTile and
// 2^kAlchemistTrimTile slots: bucket-major appends to all 8,192 buckets of a 4-7 GiB arena keep the card walking page
// tables. Arc A770 per graph: seed 257 -> 174 ms, the 256 trim rounds 318 -> 294 ms. Smaller tiles slow the reads of
// the next round (the seed alone tiled in 2^7-2^10 slots: trims 383-353 ms), larger ones the appends (seed 2^12 / 2^13
// slots 178 / 189 ms, trims 2^12 315 ms).
constexpr unsigned kAlchemistSeedTile = 10, kAlchemistTrimTile = 10;
static_assert(kSeedBucketStride % (1u << kAlchemistSeedTile) == 0 &&
                  kLowMemoryTrimBucketStride % (1u << kAlchemistTrimTile) == 0,
              "tiles must divide the bucket strides");

static_assert(sizeof(std::size_t) >= 8, "c30 requires a 64-bit host");
static_assert(kEdgeCount == (1ull << 30), "Cortex c30 must use edge_bits=30");
static_assert(kProofSize == 42, "Cortex c30 must use proof_size=42");

// Sum bucket counts in a wider type and reject impossible totals before narrowing kernel counters.
std::uint32_t count_edges(const std::vector<std::uint32_t>& counts) {
  std::uint64_t total = 0;
  for (const std::uint32_t count : counts) total += count;
  if (total > kEdgeCount) throw std::runtime_error("c30 trim count overflow");
  return static_cast<std::uint32_t>(total);
}

struct DeviceMemory {
  sycl::queue& queue;
  // The graph arenas are 3 to 8 GiB each. mom_usm_alloc() backs the ones of 4 GiB and more with
  // smaller allocations where a single one is slower (Windows HIP, see hip-split-table.inc).
  std::array<UsmPtr<sycl::uint2>, 2> edges;
  std::array<std::uint64_t, 2> edge_capacity{0, 0};
  std::array<UsmPtr<C30PackedEdge>, 2> packed_edges;
  std::array<std::uint64_t, 2> packed_capacity{0, 0};
  std::array<UsmPtr<std::uint32_t>, 2> bucket_counts;
  UsmPtr<std::uint32_t> cursors, seed_tails, overflow, target_u, target_v, recovered;
  bool low_memory = false;
  // Tile shifts of the seed arena and of the dense trim rounds' outputs (0: bucket-major).
  std::uint32_t seed_tile = 0, trim_tile = 0;

  // Select a device-safe edge layout; members own their allocations, so a failed construction frees
  // whatever it already allocated.
  explicit DeviceMemory(sycl::queue& q) : queue(q) {
    const sycl::device device = queue.get_device();
    const std::uint64_t global_bytes = device.get_info<sycl::info::device::global_mem_size>();
    const std::uint64_t max_alloc = device.get_info<sycl::info::device::max_mem_alloc_size>();
    if (!mom_has_usm_device(device)) throw std::runtime_error("c30 requires device USM");
    // Diagnostic: exercise the low-memory graph layout on a device that could hold the full one.
    low_memory = mom_env_flag("MOM_C30_FORCE_LOW_MEMORY").value_or(false) || max_alloc < kMaxEdgeArrayBytes ||
                 global_bytes < kRequiredDeviceBytes + kSafetyReserve || mom_intel_eu_simd_width(device) == 8;
    if (low_memory && global_bytes < kLowMemoryRequiredDeviceBytes + kLowMemoryReserve)
      throw std::runtime_error("c30 needs 10.2-GiB low-memory graph storage plus reserve");

    // MOM_C30_TILED=0 keeps Linux Alchemist's arenas bucket-major.
    if (low_memory && mom_is_linux_alchemist(device) && mom_env_flag("MOM_C30_TILED").value_or(true)) {
      seed_tile = kAlchemistSeedTile;
      trim_tile = kAlchemistTrimTile;
    }
    if (low_memory) {
      allocate_packed(0, kSeedCapacity);
      allocate_packed(1, kLowMemoryTrimCapacity);
    } else {
      allocate_edges(0, kSeedCapacity);
      allocate_edges(1, kTrimCapacity);
    }
    const auto words = [&](const std::size_t count) {
      return mom_usm_alloc<std::uint32_t>(queue, count, false, "c30 graph buffer allocation failed");
    };
    for (auto& count_array : bucket_counts) count_array = words(C30_BUCKET_COUNT);
    cursors = words(C30_BUCKET_COUNT);
    seed_tails = words(C30_BUCKET_COUNT);
    overflow = words(1);
    target_u = words(kProofSize);
    target_v = words(kProofSize);
    recovered = words(kProofSize);
  }

  DeviceMemory(const DeviceMemory&) = delete;
  DeviceMemory& operator=(const DeviceMemory&) = delete;

  // Grow one graph arena after its prior work has completed; failed growth leaves no live capacity.
  void allocate_edges(const unsigned index, const std::uint64_t count) {
    if (edge_capacity[index] >= count) return;
    edges[index].reset();
    edge_capacity[index] = 0;
    edges[index] = mom_usm_alloc<sycl::uint2>(queue, count, false, "c30 graph arena allocation failed");
    edge_capacity[index] = count;
  }

  // Grow the packed graph arena, clearing its old capacity before allocation can fail.
  void allocate_packed(const unsigned index, const std::uint64_t count) {
    if (packed_capacity[index] >= count) return;
    packed_edges[index].reset();
    packed_capacity[index] = 0;
    packed_edges[index] = mom_usm_alloc<C30PackedEdge>(queue, count, false, "c30 graph arena allocation failed");
    packed_capacity[index] = count;
  }
};

} // namespace

struct Solver {
  sycl::device device;
  sycl::queue queue;
  DeviceMemory memory;

  // Create an in-order pipeline so seed, trim, compact, and recovery submissions share dependencies.
  explicit Solver(const std::string& dev_str)
      : device(get_dev(dev_str)),
        queue(device, mom_sycl_async_rethrow("c30"), sycl::property_list{sycl::property::queue::in_order{}}),
        memory(queue) {}

  ~Solver() {
    sycl_cleanup_noexcept("c30", [&] { queue.wait_and_throw(); });
  }

  // Trim one graph, find a host cycle, then recover and verify exact sorted nonces before hashing.
  std::optional<Solution> solve(const Job& job) {
    using Clock = std::chrono::steady_clock;
    // Diagnostic: report per-stage solve timings.
    const bool profile = mom_env_flag("MOM_C30_PROFILE").value_or(false);
    auto stage = Clock::now();
    const auto report = [&](const char* label) {
      if (profile)
        std::fprintf(stderr, "c30 profile %-18s %.3f s\n", label,
                     std::chrono::duration<double>(Clock::now() - stage).count());
      stage = Clock::now();
    };
    report("allocation");
    const host::SipKey key = host::graph_key(job.header, job.nonce);
    // Tuning overrides: the trim round count (64..512) and the first round of sparse trimming.
    unsigned trim_rounds = mom_is_bmg_g21(device)           ? kBattlemageTrimRounds
                           : mom_is_linux_alchemist(device) ? kAlchemistTrimRounds
                                                            : kDefaultTrimRounds;
    unsigned long requested = 0;
    if (mom_parse_env_ulong("MOM_C30_TRIM_ROUNDS", requested)) {
      if (requested >= 64 && requested <= 512) trim_rounds = static_cast<unsigned>(requested);
    }
    unsigned sparse_trim_start = kDefaultSparseTrimStart;
    if (mom_parse_env_ulong("MOM_C30_SPARSE_TRIM_START", requested) &&
        requested <= std::numeric_limits<unsigned>::max()) {
      sparse_trim_start =
          requested <= trim_rounds ? static_cast<unsigned>(requested) : std::numeric_limits<unsigned>::max();
    }
    std::vector<std::uint32_t> counts(C30_BUCKET_COUNT);
    // Each trim round zeroes its input counts for the next round (see c30_trim); only the first output needs a fill.
    queue.fill(memory.bucket_counts[0], 0u, C30_BUCKET_COUNT);
    queue.fill(memory.bucket_counts[1], 0u, C30_BUCKET_COUNT);
    queue.fill(memory.overflow, 0u, 1);
    const bool pair32 = device.get_info<sycl::info::device::vendor>().find("Intel") != std::string::npos;
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    // NVIDIA pairs seed edges in local memory (c30_seed_paired, built only where CUDA is a target). Diagnostic:
    // MOM_C30_SEED_PAIRED=0 restores the unpaired seed.
    static const bool paired_enabled = mom_env_flag("MOM_C30_SEED_PAIRED").value_or(true);
    const bool paired_seed = paired_enabled && !memory.low_memory && mom_is_cuda(device);
    if (paired_seed) queue.fill(memory.seed_tails, 0u, C30_BUCKET_COUNT);
#else
    constexpr bool paired_seed = false;
#endif
    // Tiles: the seed's when the dense round 0 reads it, the trims' for the outputs of all dense rounds but the last,
    // which the sparse rounds read bucket-major.
    std::uint32_t seed_tile = sparse_trim_start > 0 ? memory.seed_tile : 0u;
    const std::uint32_t trim_tile = sparse_trim_start > 1 ? memory.trim_tile : 0u;
    const auto seed_into = [&](auto* edges) {
#if defined(MOM_C30_INTEL_LARGE_GRF)
      // Linux Battlemage keeps a block's hashes in registers (see c30_seed_registers); MOM_C30_SEED_REGISTERS
      // overrides.
      if (mom_env_flag("MOM_C30_SEED_REGISTERS").value_or(c30_linux_bmg(device))) {
        seed_tile = 0;
        return c30_seed_registers(queue, key, memory.bucket_counts[0], kSeedBucketStride, edges, memory.overflow);
      }
#endif
      return c30_seed(queue, key, memory.bucket_counts[0], kSeedBucketStride, edges, memory.overflow, seed_tile);
    };
    const sycl::event seed = [&] {
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
      if (paired_seed)
        return c30_seed_paired(queue, key, memory.bucket_counts[0], memory.seed_tails, kSeedBucketStride,
                               memory.edges[0].get(), memory.overflow);
#endif
      return memory.low_memory ? seed_into(memory.packed_edges[0].get()) : seed_into(memory.edges[0].get());
    }();
    sycl_wait_and_throw(seed, device);
    report("initial seed");

    unsigned input_index = 0, output_index = 1;
    sycl::event trim_event;
    constexpr std::array<std::uint32_t, 2> fixed_strides = {kSeedBucketStride, kTrimBucketStride};
    for (unsigned round = 0; round < trim_rounds; ++round) {
      const bool sparse = round >= sparse_trim_start;
      const auto trim = [&](auto* input_edges, const std::uint32_t input_stride, auto* output_edges,
                            const std::uint32_t output_stride) {
        if (sparse)
          return c30_trim_sparse(queue, input_edges, memory.bucket_counts[input_index], input_stride,
                                 memory.bucket_counts[output_index], output_stride, output_edges, memory.overflow);
        if constexpr (std::is_same_v<std::remove_pointer_t<decltype(input_edges)>, sycl::uint2>) {
          if (paired_seed && round == 0)
            return c30_trim<sycl::uint2, true>(queue, input_edges, memory.bucket_counts[input_index], input_stride,
                                               memory.bucket_counts[output_index], output_stride, output_edges,
                                               memory.overflow, memory.seed_tails);
        }
        return c30_trim(queue, input_edges, memory.bucket_counts[input_index], input_stride,
                        memory.bucket_counts[output_index], output_stride, output_edges, memory.overflow, nullptr,
                        round ? trim_tile : seed_tile, round + 1 < sparse_trim_start ? trim_tile : 0u);
      };
      if (memory.low_memory) {
        const std::uint32_t input_stride = round ? kLowMemoryTrimBucketStride : kSeedBucketStride;
        trim_event = trim(memory.packed_edges[input_index].get(), input_stride, memory.packed_edges[output_index].get(),
                          kLowMemoryTrimBucketStride);
      } else {
        trim_event = trim(memory.edges[input_index].get(), fixed_strides[input_index], memory.edges[output_index].get(),
                          fixed_strides[output_index]);
      }
      std::swap(input_index, output_index);
    }
    // Finish the trim chain before submitting D2H copies; otherwise some runtimes busy-spin while
    // the copy submission waits for hundreds of queued kernels.
    sycl_wait_and_throw(trim_event, device);
    std::uint32_t overflow = 0;
    {
      MomSyclHostTransferGuard host_transfers(queue, "c30 count readback");
      queue.memcpy(counts.data(), memory.bucket_counts[input_index], C30_BUCKET_COUNT * sizeof(std::uint32_t));
      sycl_wait_and_throw(queue.memcpy(&overflow, memory.overflow, sizeof(overflow)), device);
    }
    if (overflow) throw std::runtime_error("c30 fixed bucket overflow");
    const std::uint32_t survivor_count = count_edges(counts);
    if (survivor_count == 0) return std::nullopt;

    queue.fill(memory.cursors, 0u, 1);
    sycl::event compact_event;
    if (memory.low_memory) {
      memory.allocate_edges(0, survivor_count);
      compact_event = c30_compact(queue, memory.packed_edges[input_index].get(), memory.bucket_counts[input_index],
                                  kLowMemoryTrimBucketStride, memory.edges[0].get(), memory.cursors);
    } else {
      compact_event = c30_compact(queue, memory.edges[input_index].get(), memory.bucket_counts[input_index],
                                  fixed_strides[input_index], memory.edges[output_index].get(), memory.cursors);
    }
    sycl_wait_and_throw(compact_event, device);
    std::uint32_t compacted = 0;
    {
      MomSyclHostTransferGuard host_transfers(queue, "c30 compact count readback");
      sycl_wait_and_throw(queue.memcpy(&compacted, memory.cursors, sizeof(compacted)), device);
    }
    if (compacted != survivor_count) throw std::runtime_error("c30 compact count mismatch");
    input_index = memory.low_memory ? 0 : output_index;
    report("trim rounds");
    if (profile) std::fprintf(stderr, "c30 profile rounds             %u\n", trim_rounds);
    if (profile) std::fprintf(stderr, "c30 profile survivors          %u\n", survivor_count);

    if (survivor_count > kMaxHostEdges)
      throw std::runtime_error("c30 trimmed graph is too large for the host cycle search");
    std::vector<sycl::uint2> trimmed_edges(survivor_count);
    {
      MomSyclHostTransferGuard host_transfers(queue, "c30 graph readback");
      sycl_wait_and_throw(queue.memcpy(trimmed_edges.data(), memory.edges[input_index],
                                       static_cast<std::size_t>(survivor_count) * sizeof(sycl::uint2)),
                          device);
    }
    std::vector<host::Endpoints> trimmed(survivor_count);
    for (std::size_t i = 0; i < trimmed.size(); ++i) trimmed[i] = {trimmed_edges[i].x(), trimmed_edges[i].y()};
    const auto cycle = host::find_cycle(trimmed);
    report("copy/cycle search");
    if (!cycle) return std::nullopt;

    std::array<std::uint32_t, kProofSize> target_u{}, target_v{};
    for (unsigned i = 0; i < kProofSize; ++i) {
      target_u[i] = (*cycle)[i].u;
      target_v[i] = (*cycle)[i].v;
    }
    {
      MomSyclHostTransferGuard host_transfers(queue, "c30 recovery uploads");
      queue.memcpy(memory.target_u, target_u.data(), sizeof(target_u));
      queue.memcpy(memory.target_v, target_v.data(), sizeof(target_v));
      queue.fill(memory.recovered, std::numeric_limits<std::uint32_t>::max(), kProofSize);
      const sycl::event recover_event =
          c30_recover(queue, key, memory.target_u, memory.target_v, memory.recovered, pair32);
      sycl_wait_and_throw(recover_event, device);
    }

    Solution solution;
    solution.nonce = job.nonce;
    {
      MomSyclHostTransferGuard host_transfers(queue, "c30 nonce readback");
      sycl_wait_and_throw(queue.memcpy(solution.edges.data(), memory.recovered, sizeof(solution.edges)), device);
    }
    report("nonce recovery");
    if (std::find(solution.edges.begin(), solution.edges.end(), std::numeric_limits<std::uint32_t>::max()) !=
        solution.edges.end())
      throw std::runtime_error("c30 nonce recovery failed");
    std::sort(solution.edges.begin(), solution.edges.end());
    solution.hash = host::solution_hash(solution.edges);
    if (!host::verify(key, solution.edges)) throw std::runtime_error("c30 host proof revalidation failed");
    return solution;
  }
};

} // namespace mom_c30

namespace {

struct C30State {
  mom_c30::Solver solver;
  std::mutex mutex;
  explicit C30State(const std::string& dev_str) : solver(dev_str) {}
};

// Check four block-boundary endpoints on device without allocating the full C30 graph.
int c30_portable_test(const mom_c30::Job& job, std::uint8_t* output, const std::string& dev_str) {
  sycl::queue queue(get_dev(dev_str), sycl::property::queue::in_order{});
  const sycl::device device = queue.get_device();
  const mom_c30::host::SipKey key = mom_c30::host::graph_key(job.header, job.nonce);
  const UsmPtr<sycl::uint2> owner = mom_usm_alloc<sycl::uint2>(queue, 4, true, "c30 edge test allocation failed");
  sycl::uint2* const endpoints = owner;
  const sycl::event event = queue.submit([&](sycl::handler& handler) {
    handler.parallel_for(sycl::range<1>{4}, [=](sycl::id<1> item) {
      const std::uint32_t edge = item[0] == 3 ? 63u : item[0] == 2 ? 62u : item[0];
      std::uint64_t block[C30_EDGE_BLOCK_SIZE];
      c30_sip_block(key, 0, block);
      const auto last = block[C30_EDGE_BLOCK_MASK];
      const auto hash = edge == C30_EDGE_BLOCK_MASK ? last : block[edge] ^ last;
      endpoints[item] = sycl::uint2{c30_u(hash), c30_v(hash)};
    });
  });
  sycl_wait_and_throw(event, device);
  for (unsigned i = 0; i < 4; ++i) {
    const std::uint32_t pair[2] = {endpoints[i].x(), endpoints[i].y()};
    std::memcpy(output + i * sizeof(pair), pair, sizeof(pair));
  }
  return 1;
}

} // namespace

// Release cached solvers at ordered shutdown; errors must not escape the cleanup ABI.
void c30_cleanup_states() noexcept { clearPersistentDeviceStates<C30State>("c30"); }

// Solve one Cortex header/nonce synchronously; the 40-byte test form supplies its own nonce.
int c30(unsigned, const unsigned proof_size, const std::uint8_t* input, const unsigned input_size, std::uint8_t* output,
        std::uint32_t* output_edges, std::uint64_t* nonce, const std::string& dev_str) {
  if (!input || !output || !output_edges || !nonce)
    throw std::string("c30 requires input, output, edge, and nonce pointers");
  if (input_size != 32 && input_size != 40)
    throw std::string("c30 requires a 32-byte search header or 40-byte test vector; got ") +
        std::to_string(input_size) + " bytes";
  if (proof_size != mom_c30::kProofSize)
    throw std::string("c30 requires proof size 42; got ") + std::to_string(proof_size);
  // Search uses the canonical 32-byte header with an external nonce. The 40-byte header-plus-nonce
  // form remains for test vectors, whose embedded nonce is extracted below.
  mom_c30::Job job;
  std::copy_n(input, job.header.size(), job.header.begin());
  if (input_size == 40) {
    job.nonce = 0;
    for (unsigned i = 0; i < 8; ++i) job.nonce |= static_cast<std::uint64_t>(input[32 + i]) << (8 * i);
  } else job.nonce = *nonce;
  // MOM_C30_TEST_EDGE selects the bounded edge-endpoint test instead of a full solve.
  if (mom_env_flag("MOM_C30_TEST_EDGE").value_or(false)) return c30_portable_test(job, output, dev_str);
  C30State& state = persistentDeviceState<C30State>(dev_str);
  std::lock_guard<std::mutex> lock(state.mutex);
  const std::optional<mom_c30::Solution> solution = state.solver.solve(job);
  if (!solution) return 0;
  *nonce = solution->nonce;
  std::copy(solution->hash.begin(), solution->hash.end(), output);
  std::copy(solution->edges.begin(), solution->edges.end(), output_edges);
  return 1;
}
