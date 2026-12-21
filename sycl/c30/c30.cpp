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
//   RTX 5060 Ti, one reference miner rejects the GPU, another has no compatible Blackwell kernel image on
//   Linux or Windows, and the unchanged official pool miner crashes during CUDA Cuckoo
//   initialization before producing a rate.
// - Each long kernel chain completes through the shared low-CPU wait before a result transfer; the
//   in-order queue still carries dependencies within seed, trim, compact, and recovery chains.
// - Cycle search and final proof validation intentionally run on the host after GPU graph trimming,
//   so C30 process CPU usage is not a reliable signal of runtime busy-waiting.
#include "types.h"
#include "host.h"

#include "../lib-internal.h"
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
#include "../hiprtc-api.h"
#endif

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

// The NVIDIA C30 worker (GPU-CONFIG.md) also builds the low-memory kernels for C30SplitEdge
// (DeviceMemory::split_edges); the other workers' kernels stay as they were.
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
#define MOM_C30_SPLIT_EDGES 1
// (The host trim test's 4-bit buckets never take this layout.)
static_assert(30u - C30_SPLIT_V_LOW_BITS <= 16u, "the split half holds the high V bits");
#endif
// The grouped layout (DeviceMemory::grouped_seed) is the staggered seed's.
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) && !defined(MOM_SYCL_HAS_HIP)
#define MOM_C30_GROUPED_SEED 1
#endif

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
// The low-memory layout with a seed arena of 8-byte records (DeviceMemory::wide_seed).
constexpr std::uint64_t kWideSeedRequiredDeviceBytes =
    kMaxEdgeArrayBytes + kLowMemoryTrimCapacity * sizeof(C30PackedEdge) + kCounterBytes;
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
// slots 178 / 189 ms, trims 2^12 315 ms). Its bucket-major outputs (the last dense round's and the sparse rounds')
// take the odd pitch and its bucket counters sit kAlchemistCountStride words apart, as on Battlemage below: the 256
// trim rounds 294 -> 289 ms (the pitch alone 0.4 % of the graph rate, the spacing alone 0.7 %, both 1.2 %). With
// both, tiles of 2^8 slots give the gain back (trims 5 ms slower again) and a bucket-major seed takes 255 ms. Where
// the card holds it (16 GB), the seed writes 8-byte records and round 0 packs them (DeviceMemory::wide_seed): the
// card stores a 6-byte record with two messages and an 8-byte one with a single one. Seed 120 -> 84 ms, the 256 trim
// rounds 288 -> 310 ms (round 0 reads 2.0 GiB more), 2.37 -> 2.47 graphs/s.
constexpr unsigned kAlchemistSeedTile = 10, kAlchemistTrimTile = 10, kAlchemistCountStride = 4;
// AMD (HIP) tiles them as well, in 2^kHipTile slots, and gives its bucket-major outputs (the last dense round's and
// the sparse rounds') an odd bucket pitch (DeviceMemory::trim_strides). Its bucket pitches are 2^13 to 2^17 bytes
// times an odd number, so the next slots of all 4,096 buckets sat on the same cache sets and the appends evicted each
// other's partly filled lines, most of all in the hundreds of nearly empty rounds, whose every bucket is at its start.
// RX 9060 XT per graph with 8-byte edges: seed 0.172 -> 0.083 s, trims 0.440 -> 0.221 s, of which round 0 takes 0.076 s
// for 22.6 GB, the card's stream rate. Odd pitches alone leave the seed at 0.163 s, tiles alone the trims at 0.269 s.
// The tiled trims are bound by traffic, which makes the 6-byte layout the faster one (3.32 -> 3.62 graphs/s, trims
// 0.193 s; untiled it was the slower one, 1.31 against 1.63), so AMD takes it where its memory bandwidth is below
// mom::amd::prefers_c30_wide_edges's crossover, and 8-byte records above it, where the 6-byte records' second store
// request binds (W6800 2.57 -> 3.33 graphs/s). Its tiles of 2^7 and 2^8 slots measure the same, 2^6 and 2^9 2 % slower
// and 2^5 7 %; the 8-byte layout is best at 2^5 and 2^6 on the RX 9060 XT (2^7 3 % slower, 2^8 4 %), and within 1 %
// from 2^6 to 2^8 on the W6800 (2^5 3 % slower, 2^4 13 %).
constexpr unsigned kHipTile = 8;
// NVIDIA tiles them in 2^kCudaTile slots, with either edge size. Its pitches make no difference, but bucket-major
// appends cost it as well. RTX 5060 Ti per graph with 8-byte edges: seed 0.131 -> 0.094 s, trims 0.199 -> 0.165 s, of
// which round 0 takes 0.086 -> 0.062 s. The seed measures the same in tiles of 2^5 to 2^10 slots (2^4 0.097 s), the
// trims in 2^5 to 2^7 (2^4 and 2^8 0.169 s). With 6-byte edges, which cards under 16 GB take, that card goes from 1.22
// to 1.88 graphs/s (seed 0.380 -> 0.209 s, trims 0.436 -> 0.318 s).
constexpr unsigned kCudaTile = 6;
// Battlemage keeps the seed bucket-major and tiles the dense rounds' outputs in 2^kBattlemageTrimTile slots, with an
// odd pitch for everything bucket-major, as on AMD, and its bucket counters kBattlemageCountStride words apart: side by
// side, the atomic slot reservations of neighbouring buckets share cache lines. Arc B580 on Linux per graph: seed
// 0.203 -> 0.120 s (the odd pitch alone 0.166 s, the spacing alone 0.189 s; 2 words apart 0.126 s, 8 and 16 as 4;
// tiled as well it measures the same), trims 0.387 -> 0.238 s (bucket-major with the odd pitch and the spacing
// 0.250 s; tiles of 2^7 slots 0.240 s, 2^6 and 2^9 0.247 s, 2^10 0.256 s, 2^5 0.267 s).
constexpr unsigned kBattlemageTrimTile = 8, kBattlemageCountStride = 4;
constexpr unsigned kMaxTile = 10; // also the largest MOM_C30_TILE_SHIFT
static_assert(kAlchemistSeedTile <= kMaxTile && kAlchemistTrimTile <= kMaxTile && kHipTile <= kMaxTile &&
                  kCudaTile <= kMaxTile && kBattlemageTrimTile <= kMaxTile &&
                  kSeedBucketStride % (1u << kMaxTile) == 0 && kTrimBucketStride % (1u << kMaxTile) == 0 &&
                  kLowMemoryTrimBucketStride % (1u << kMaxTile) == 0,
              "tiles must divide the bucket strides");
// The split layout's 8-byte records from round 1's output on (DeviceMemory::split_edges), in the bytes of the seed and
// trim arenas, as whole tiles of any shift: with 13-bit buckets 99328 and 64512 slots, where rounds 1 and 2 leave about
// 38800 and 23000.
constexpr std::uint32_t kWideSeedArenaStride =
    static_cast<std::uint32_t>(kSeedBucketStride * sizeof(C30PackedEdge) / sizeof(sycl::uint2)) >> kMaxTile << kMaxTile;
constexpr std::uint32_t kWideTrimArenaStride =
    static_cast<std::uint32_t>(kLowMemoryTrimBucketStride * sizeof(C30PackedEdge) / sizeof(sycl::uint2)) >>
    kMaxTile << kMaxTile;
// NVIDIA's grouped low-memory layout (DeviceMemory::grouped_seed): 8-byte records throughout in 10.33 GiB. The seed's
// low group of buckets fills arena 0 and its high group the end of arena 1, which takes round 0's output at the
// low-memory trim stride. Round 0 drains the high group first, into slots below the group's own records, then the low
// group, continuing the same output counts; arena 0 takes round 1's output at whole tiles below its bytes.
constexpr std::uint32_t kLowGroupBuckets = C30_BUCKET_COUNT / 8u * 5u;
constexpr std::uint32_t kHighGroupBuckets = C30_BUCKET_COUNT - kLowGroupBuckets;
using C30LowGroupEdge = C30GroupEdge<0, kLowGroupBuckets>;
using C30HighGroupEdge = C30GroupEdge<kLowGroupBuckets, kHighGroupBuckets>;
constexpr std::array<std::uint64_t, 2> kGroupedArenaEdges{
    std::uint64_t{kLowGroupBuckets} * kSeedBucketStride, kLowMemoryTrimCapacity};
constexpr std::uint64_t kHighGroupOffset = kGroupedArenaEdges[1] - std::uint64_t{kHighGroupBuckets} * kSeedBucketStride;
// Round 0's limit while the high group's records are live: 35840 slots with 13-bit buckets, where it leaves about
// 31100.
constexpr std::uint32_t kHighDrainStride =
    static_cast<std::uint32_t>(kHighGroupOffset / C30_BUCKET_COUNT) >> kMaxTile << kMaxTile;
constexpr std::uint32_t kGroupedArenaStride =
    static_cast<std::uint32_t>(kGroupedArenaEdges[0] / C30_BUCKET_COUNT) >> kMaxTile << kMaxTile;
constexpr std::uint64_t kGroupedRequiredDeviceBytes =
    (kGroupedArenaEdges[0] + kGroupedArenaEdges[1]) * sizeof(sycl::uint2) + kCounterBytes;
static_assert(sizeof(C30LowGroupEdge) == sizeof(sycl::uint2) && kHighDrainStride % (1u << kMaxTile) == 0 &&
                  kGroupedArenaStride % (1u << kMaxTile) == 0,
              "grouped arenas hold whole tiles of 8-byte records");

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
  UsmPtr<std::uint32_t> cursors, overflow, target_u, target_v, recovered;
  bool low_memory = false;
  // The low-memory layout's seed writes 8-byte records, which round 0 reads (C30WideEdge); see Shape.
  bool wide_seed = false;
  // NVIDIA stores the low-memory layout's records as C30SplitEdge in the same arenas, two aligned accesses per record
  // where C30PackedEdge takes three, and from round 1's output on as 8-byte records at kWideSeedArenaStride and
  // kWideTrimArenaStride. RTX 5060 Ti with the layout forced: 1.91 -> 3.19 g/s split, 3.39 with the 8-byte rounds
  // (seed 0.202 -> 0.116 s, trims 0.392 -> 0.175 s; the full layout runs 4.15). MOM_C30_SPLIT_EDGES=0 keeps
  // C30PackedEdge. The split words are aligned as the USM arena start is.
  bool split_edges = false;
  // Where the card holds it (the 11 GB GTX 1080 Ti does, the RTX 2080 Ti does not), NVIDIA's split layout takes the
  // grouped arenas instead (see kGroupedArenaEdges) and stores 8-byte records from the seed on. RTX 5060 Ti with the
  // low-memory layout forced: 3.39 -> 4.13 g/s, the full layout's rate (seed 0.116 -> 0.073 s, trims 0.175 ->
  // 0.165 s). It needs tiled arenas: round 0's two launches share their output counts. MOM_C30_GROUPED_SEED=0 keeps
  // the split layout's arenas.
  bool grouped_seed = false;
  // Slot limits of the split and grouped layouts' 8-byte records in each arena.
  std::array<std::uint32_t, 2> wide_strides{kWideSeedArenaStride, kWideTrimArenaStride};
  // Tile shifts of the seed arena and of the dense trim rounds' outputs (0: bucket-major).
  std::uint32_t seed_tile = 0, trim_tile = 0;
  // Slot limits of a seed bucket and of the trim outputs written to each arena, which are the bucket pitches of what
  // is bucket-major.
  std::uint32_t seed_stride = kSeedBucketStride;
  std::array<std::uint32_t, 2> trim_strides{kSeedBucketStride, kTrimBucketStride};
  // Words from one bucket's counter to the next (c30_counter).
  std::uint32_t count_stride = 1;

  // The arena layout of a device class: the tile shifts, an odd bucket pitch for what stays bucket-major, the counter
  // spacing, 6-byte edges whatever the memory, and a wide seed for the low-memory layout where it fits. The default
  // is the plain layout, which MOM_C30_TILED=0 gives every device: bucket-major arenas at the bucket strides above,
  // with the edge size the memory allows.
  struct Shape {
    std::uint32_t seed_tile = 0, trim_tile = 0;
    bool odd_pitch = false;
    std::uint32_t count_stride = 1;
    bool packed = false, wide_seed = false;
  };
  static Shape shape_of(sycl::queue& queue) {
    const sycl::device device = queue.get_device();
    if (!mom_env_flag("MOM_C30_TILED").value_or(true)) return {};
    if (mom_is_hip(device)) return {kHipTile, kHipTile, true, 1, !hip_wide_edges(queue)};
    if (mom_is_cuda(device)) return {kCudaTile, kCudaTile};
    if (mom_is_bmg(device)) return {0, kBattlemageTrimTile, true, kBattlemageCountStride};
    if (mom_is_linux_alchemist(device))
      return {kAlchemistSeedTile, kAlchemistTrimTile, true, kAlchemistCountStride, false, true};
    return {};
  }

  // Whether an AMD card's memory bandwidth favours 8-byte records (mom::amd::prefers_c30_wide_edges); unknown
  // properties keep the 6-byte ones.
  static bool hip_wide_edges(sycl::queue& queue) {
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
    try {
      hipDevice_t device = -1;
      hipStream_t stream = nullptr;
      hipDeviceProp_t properties{};
      mom::hip_queue_identity(queue, device, stream);
      return hipGetDeviceProperties(&properties, device) == hipSuccess &&
             mom::amd::prefers_c30_wide_edges(properties.memoryBusWidth, properties.memoryClockRate);
    } catch (...) {
      // Optional performance information must not make an otherwise usable device fail.
    }
#else
    (void)queue;
#endif
    return false;
  }

  // Select a device-safe edge layout; members own their allocations, so a failed construction frees
  // whatever it already allocated.
  explicit DeviceMemory(sycl::queue& q) : queue(q) {
    const sycl::device device = queue.get_device();
    const std::uint64_t global_bytes = device.get_info<sycl::info::device::global_mem_size>();
    const std::uint64_t max_alloc = device.get_info<sycl::info::device::max_mem_alloc_size>();
    if (!mom_has_usm_device(device)) throw std::runtime_error("c30 requires device USM");
    const Shape shape = shape_of(queue);
    // Diagnostic: MOM_C30_FORCE_LOW_MEMORY=1 exercises the low-memory graph layout on a device that could hold the
    // full one; =0 gives AMD's tiled arenas, which take the low-memory layout below the bandwidth crossover (see
    // kHipTile), the full one.
    low_memory = mom_env_flag("MOM_C30_FORCE_LOW_MEMORY").value_or(shape.packed) || max_alloc < kMaxEdgeArrayBytes ||
                 global_bytes < kRequiredDeviceBytes + kSafetyReserve || mom_intel_eu_simd_width(device) == 8;
    if (low_memory && global_bytes < kLowMemoryRequiredDeviceBytes + kLowMemoryReserve)
      throw std::runtime_error("c30 needs 10.2-GiB low-memory graph storage plus reserve");
#if defined(MOM_C30_INTEL_LARGE_GRF)
    // Only the Intel worker builds the round that reads the wide records (Solver::solve). MOM_C30_WIDE_SEED overrides
    // the class, not the fit.
    wide_seed = low_memory && mom_env_flag("MOM_C30_WIDE_SEED").value_or(shape.wide_seed) &&
                max_alloc >= kMaxEdgeArrayBytes && global_bytes >= kWideSeedRequiredDeviceBytes + kSafetyReserve;
#endif

    seed_tile = shape.seed_tile;
    trim_tile = shape.trim_tile;
    count_stride = shape.count_stride;
    if (low_memory) trim_strides.fill(kLowMemoryTrimBucketStride);
#if defined(MOM_C30_SPLIT_EDGES)
    split_edges = low_memory && !wide_seed && mom_is_cuda(device) && mom_env_flag("MOM_C30_SPLIT_EDGES").value_or(true);
#endif
#if defined(MOM_C30_GROUPED_SEED)
    grouped_seed = split_edges && seed_tile && trim_tile && mom_env_flag("MOM_C30_GROUPED_SEED").value_or(true) &&
                   max_alloc >= kGroupedArenaEdges[1] * sizeof(sycl::uint2) &&
                   global_bytes >= kGroupedRequiredDeviceBytes + kSafetyReserve;
#endif
    if (shape.odd_pitch) {
      // One odd pitch for both trim arenas (see kHipTile): every round's survivors fit the smaller trim stride, and a
      // tiled output stays inside its arena because the limit is below a whole number of tiles. A bucket-major seed
      // gives up one slot per bucket for its odd pitch.
      trim_strides.fill(trim_strides[1] - 1u);
      if (!seed_tile) --seed_stride;
    }
    if (low_memory) {
      // A wide seed's arena holds its 8-byte records first and the trim rounds' 6-byte ones after round 0.
      const auto allocate_arenas = [&] {
        // The arenas are counted in 6-byte records.
        const auto grouped = [](const std::uint64_t edges) {
          return (edges * sizeof(sycl::uint2) + sizeof(C30PackedEdge) - 1u) / sizeof(C30PackedEdge);
        };
        allocate_arena(packed_edges[0], packed_capacity[0],
                       grouped_seed ? grouped(kGroupedArenaEdges[0])
                       : wide_seed  ? kMaxEdgeArrayBytes / sizeof(C30PackedEdge) + 1u
                                    : kSeedCapacity);
        allocate_arena(packed_edges[1], packed_capacity[1],
                       grouped_seed ? grouped(kGroupedArenaEdges[1]) : kLowMemoryTrimCapacity);
        if (grouped_seed) wide_strides = {kGroupedArenaStride, kLowMemoryTrimBucketStride};
      };
      const auto retry_narrow_seed = [&] {
        // The gates above read total memory, and other programs can hold part of the card: when either arena of the
        // wide or grouped layout fails, release both and take the 6-byte seed after draining any AdaptiveCpp error.
        wide_seed = grouped_seed = false;
        for (unsigned index = 0; index < 2; ++index) {
          packed_edges[index].reset();
          packed_capacity[index] = 0;
        }
#if defined(MOM_SYCL_ADAPTIVECPP) && (defined(__ACPP__) || defined(__HIPSYCL__) || defined(MOM_TEST_HIPSYCL))
        hipsycl::rt::application::errors().pop_each_error([](const auto&) {});
#endif
        std::fprintf(stderr, "c30: too little free GPU memory for 8-byte seed records; using 6-byte ones.\n");
        allocate_arenas();
      };
      try {
        allocate_arenas();
      } catch (const std::string&) {
        if (!wide_seed && !grouped_seed) throw;
        retry_narrow_seed();
      } catch (const sycl::exception&) {
        if (!wide_seed && !grouped_seed) throw;
        retry_narrow_seed();
      }
    } else {
      allocate_edges(0, kSeedCapacity);
      allocate_edges(1, kTrimCapacity);
    }
    const auto words = [&](const std::size_t count) {
      return mom_usm_alloc<std::uint32_t>(queue, count, false, "c30 graph buffer allocation failed");
    };
    for (auto& count_array : bucket_counts) count_array = words(std::size_t{C30_BUCKET_COUNT} * count_stride);
    cursors = words(C30_BUCKET_COUNT);
    overflow = words(1);
    target_u = words(kProofSize);
    target_v = words(kProofSize);
    recovered = words(kProofSize);
  }

  template <typename Edge> Edge* packed_arena(const unsigned index) const {
    return reinterpret_cast<Edge*>(packed_edges[index].get());
  }

  DeviceMemory(const DeviceMemory&) = delete;
  DeviceMemory& operator=(const DeviceMemory&) = delete;

  // Grow one graph arena after its prior work has completed; failed growth clears old capacity first.
  template <typename T> void allocate_arena(UsmPtr<T>& arena, std::uint64_t& capacity, const std::uint64_t count) {
    if (capacity >= count) return;
    arena.reset();
    capacity = 0;
    arena = mom_usm_alloc<T>(queue, count, false, "c30 graph arena allocation failed");
    capacity = count;
  }

  void allocate_edges(const unsigned index, const std::uint64_t count) {
    allocate_arena(edges[index], edge_capacity[index], count);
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
    // Diagnostic: MOM_C30_PROFILE_COUNTS=1 with MOM_C30_PROFILE waits for every trim round and reports its survivors,
    // so seed or trim changes can be checked round by round against the same graphs.
    const bool profile_counts = profile && mom_env_flag("MOM_C30_PROFILE_COUNTS").value_or(false);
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
    // The grouped layout's rounds 0 and 1 stay dense: only tiles give round 0's two launches one output layout.
    if (memory.grouped_seed) sparse_trim_start = std::max(sparse_trim_start, 2u);
    // Spaced counters (DeviceMemory::count_stride) leave the words between them zero, so sums take every word.
    const std::size_t count_words = std::size_t{C30_BUCKET_COUNT} * memory.count_stride;
    std::vector<std::uint32_t> counts(count_words);
    // Each trim round zeroes its input counts for the next round (see c30_trim); only the first output needs a fill.
    queue.fill(memory.bucket_counts[0], 0u, count_words);
    queue.fill(memory.bucket_counts[1], 0u, count_words);
    queue.fill(memory.overflow, 0u, 1);
    const bool pair32 = device.get_info<sycl::info::device::vendor>().find("Intel") != std::string::npos;
    // Tiles: the seed's when the dense round 0 reads it, the trims' for the outputs of all dense rounds but the last,
    // which the sparse rounds and the compaction read bucket-major. Tuning override: MOM_C30_TILE_SHIFT sets the size
    // (2^1..2^kMaxTile slots) of the tiles a device has.
    const std::uint32_t tile_override =
        mom_parse_env_ulong("MOM_C30_TILE_SHIFT", requested) && requested >= 1 && requested <= kMaxTile
            ? static_cast<std::uint32_t>(requested)
            : 0u;
    const auto tile = [&](const std::uint32_t shift) { return shift && tile_override ? tile_override : shift; };
    const unsigned dense_rounds = std::min(sparse_trim_start, trim_rounds);
    const std::uint32_t seed_tile = dense_rounds == 0 ? 0u : tile(memory.seed_tile);
    const std::uint32_t trim_tile = dense_rounds <= 1 ? 0u : tile(memory.trim_tile);
    const auto seed_into = [&](auto* edges) {
#if defined(MOM_C30_INTEL_LARGE_GRF)
      // Linux Battlemage and Alchemist keep a block's hashes in registers (see c30_seed_registers);
      // MOM_C30_SEED_REGISTERS overrides.
      if (mom_env_flag("MOM_C30_SEED_REGISTERS").value_or(c30_register_seed(device)))
        return c30_seed_registers(queue, key, memory.bucket_counts[0], memory.seed_stride, edges, memory.overflow,
                                  seed_tile, memory.count_stride);
#endif
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) && !defined(MOM_SYCL_HAS_HIP)
      // NVIDIA staggers 32 chains per warp (see c30_seed_staggered); MOM_C30_SEED_STAGGERED=0 runs the shared seed.
      if (mom_is_cuda(device) && mom_env_flag("MOM_C30_SEED_STAGGERED").value_or(true))
        return c30_seed_staggered(queue, key, memory.bucket_counts[0], memory.seed_stride, edges, memory.overflow,
                                  seed_tile, memory.count_stride);
#endif
      return c30_seed(queue, key, memory.bucket_counts[0], memory.seed_stride, edges, memory.overflow, seed_tile,
                      memory.count_stride);
    };
    const auto seed_arena = [&] {
#if defined(MOM_C30_GROUPED_SEED)
      if (memory.grouped_seed)
        return c30_seed_staggered(queue, key, memory.bucket_counts[0], memory.seed_stride,
                                  memory.packed_arena<C30LowGroupEdge>(0), memory.overflow, seed_tile,
                                  memory.count_stride, memory.packed_arena<C30HighGroupEdge>(1) + kHighGroupOffset);
#endif
#if defined(MOM_C30_SPLIT_EDGES)
      if (memory.split_edges) return seed_into(memory.packed_arena<C30SplitEdge>(0));
#endif
      if (memory.wide_seed) return seed_into(reinterpret_cast<sycl::uint2*>(memory.packed_edges[0].get()));
      return memory.low_memory ? seed_into(memory.packed_edges[0].get()) : seed_into(memory.edges[0].get());
    };
    const sycl::event seed = seed_arena();
    sycl_wait_and_throw(seed, device);
    report("initial seed");

    unsigned input_index = 0, output_index = 1;
    sycl::event trim_event;
    for (unsigned round = 0; round < trim_rounds; ++round) {
      const bool sparse = round >= sparse_trim_start;
      const auto trim = [&](auto* input_edges, const std::uint32_t input_stride, auto* output_edges,
                            const std::uint32_t output_stride) {
        if (sparse)
          return c30_trim_sparse(queue, input_edges, memory.bucket_counts[input_index], input_stride,
                                 memory.bucket_counts[output_index], output_stride, output_edges, memory.overflow,
                                 memory.count_stride);
        return c30_trim(queue, input_edges, memory.bucket_counts[input_index], input_stride,
                        memory.bucket_counts[output_index], output_stride, output_edges, memory.overflow,
                        round ? trim_tile : seed_tile, round + 1 < dense_rounds ? trim_tile : 0u, memory.count_stride);
      };
      // The split layout writes 8-byte records from round 1 on, the grouped one throughout.
      const unsigned first_wide = memory.grouped_seed ? 0u : 1u;
      const bool wide_input = memory.split_edges && round > first_wide;
      const bool wide_output = memory.split_edges && round >= first_wide;
      const std::uint32_t input_stride = wide_input ? memory.wide_strides[input_index]
                                         : round    ? memory.trim_strides[input_index]
                                                    : memory.seed_stride;
      const std::uint32_t output_stride =
          wide_output ? memory.wide_strides[output_index] : memory.trim_strides[output_index];
      if (!memory.low_memory)
        trim_event =
            trim(memory.edges[input_index].get(), input_stride, memory.edges[output_index].get(), output_stride);
#if defined(MOM_C30_GROUPED_SEED)
      else if (memory.grouped_seed && round == 0) {
        // The high group's launch stays below its own records; the low group's continues the same output counts.
        const auto drain = [&](auto* input_edges, auto* output_edges, const std::uint32_t limit) {
          return c30_trim(queue, input_edges, memory.bucket_counts[input_index], input_stride,
                          memory.bucket_counts[output_index], limit,
                          output_edges, memory.overflow, seed_tile, trim_tile, memory.count_stride);
        };
        drain(memory.packed_arena<C30HighGroupEdge>(1) + kHighGroupOffset, memory.packed_arena<C30HighGroupEdge>(1),
              kHighDrainStride);
        trim_event =
            drain(memory.packed_arena<C30LowGroupEdge>(0), memory.packed_arena<C30LowGroupEdge>(1), output_stride);
      }
#endif
#if defined(MOM_C30_SPLIT_EDGES)
      else if (wide_input)
        trim_event = trim(memory.packed_arena<sycl::uint2>(input_index), input_stride,
                          memory.packed_arena<sycl::uint2>(output_index), output_stride);
      else if (wide_output)
        trim_event = trim(memory.packed_arena<C30SplitToWideEdge>(input_index), input_stride,
                          memory.packed_arena<C30SplitToWideEdge>(output_index), output_stride);
      else if (memory.split_edges)
        trim_event = trim(memory.packed_arena<C30SplitEdge>(input_index), input_stride,
                          memory.packed_arena<C30SplitEdge>(output_index), output_stride);
#endif
#if defined(MOM_C30_INTEL_LARGE_GRF)
      // A wide seed's records are read and packed by round 0 (C30WideEdge).
      else if (memory.wide_seed && round == 0)
        trim_event = trim(reinterpret_cast<const C30WideEdge*>(memory.packed_edges[0].get()), input_stride,
                          reinterpret_cast<C30WideEdge*>(memory.packed_edges[1].get()), output_stride);
#endif
      else
        trim_event = trim(memory.packed_edges[input_index].get(), input_stride, memory.packed_edges[output_index].get(),
                          output_stride);
      if (profile_counts) {
        MomSyclHostTransferGuard host_transfers(queue, "c30 round counts");
        sycl_wait_and_throw(
            queue.memcpy(counts.data(), memory.bucket_counts[output_index], count_words * sizeof(std::uint32_t)),
            device);
        std::fprintf(stderr, "c30 profile round %-12u %.4f s %u\n", round,
                     std::chrono::duration<double>(Clock::now() - stage).count(), count_edges(counts));
      }
      std::swap(input_index, output_index);
    }
    // Finish the trim chain before submitting D2H copies; otherwise some runtimes busy-spin while
    // the copy submission waits for hundreds of queued kernels.
    sycl_wait_and_throw(trim_event, device);
    std::uint32_t overflow = 0;
    {
      MomSyclHostTransferGuard host_transfers(queue, "c30 count readback");
      queue.memcpy(counts.data(), memory.bucket_counts[input_index], count_words * sizeof(std::uint32_t));
      sycl_wait_and_throw(queue.memcpy(&overflow, memory.overflow, sizeof(overflow)), device);
    }
    if (overflow) throw std::runtime_error("c30 fixed bucket overflow");
    const std::uint32_t survivor_count = count_edges(counts);
    if (survivor_count == 0) return std::nullopt;

    queue.fill(memory.cursors, 0u, 1);
    sycl::event compact_event;
    if (memory.low_memory) {
      memory.allocate_edges(0, survivor_count);
      const auto compact = [&](const auto* input_edges, const std::uint32_t input_stride) {
        return c30_compact(queue, input_edges, memory.bucket_counts[input_index], input_stride, memory.edges[0].get(),
                           memory.cursors, memory.count_stride);
      };
#if defined(MOM_C30_SPLIT_EDGES)
      if (memory.split_edges && trim_rounds >= 2)
        compact_event = compact(memory.packed_arena<sycl::uint2>(input_index), memory.wide_strides[input_index]);
      else if (memory.split_edges)
        compact_event = compact(memory.packed_arena<C30SplitEdge>(input_index), memory.trim_strides[input_index]);
      else
#endif
        compact_event = compact(memory.packed_edges[input_index].get(), memory.trim_strides[input_index]);
    } else {
      compact_event = c30_compact(queue, memory.edges[input_index].get(), memory.bucket_counts[input_index],
                                  memory.trim_strides[input_index], memory.edges[output_index].get(), memory.cursors,
                                  memory.count_stride);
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
  const mom_c30::host::SipKey key = mom_c30::host::graph_key(job.header, job.nonce);
  return mom_cuckaroo_edge_test(dev_str, output, "c30 edge test allocation failed", [=](const std::uint32_t edge) {
    std::uint64_t block[C30_EDGE_BLOCK_SIZE];
    c30_sip_block(key, 0, block);
    const auto last = block[C30_EDGE_BLOCK_MASK];
    const auto hash = edge == C30_EDGE_BLOCK_MASK ? last : block[edge] ^ last;
    return sycl::uint2{c30_u(hash), c30_v(hash)};
  });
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
