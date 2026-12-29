// Cortex c30 GPU miner.
//
// The existing C29 entry point is intentionally not reused here: its ABI assumes a pre-derived
// graph key and its endpoint buffers would make C30 exceed a safe 16-GiB memory budget.
//
// Memory/performance notes:
// - Discovery admits 11-GiB cards. The low-memory path needs about 10.2 GiB plus reserve. NVIDIA can
//   use grouped 8-byte records in 10.33 GiB or split records. Compare like layouts when timing a change.
//   Width-8 Intel EUs prefer packed edges. AMD also considers memory bandwidth when choosing edge width.
// - The packed path is bit-exact and includes the portable device-SipHash guard.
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
#if defined(__linux__) && defined(MOM_SYCL_ADAPTIVECPP_CUDA) && !defined(MOM_SYCL_HAS_HIP)
#include "../nvidia-features.h"
#endif
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
#include "../hiprtc-api.h"
#endif

#if !defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_HAS_HIP) && !defined(__NVPTX__) && !defined(__AMDGCN__) && \
    !defined(MOM_SYCL_ADAPTIVECPP) && !defined(MOM_SYCL_PORTABLE_OPENCL) &&                                     \
    __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define MOM_C30_INTEL_LARGE_GRF 1
#endif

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
// The first kDenseTrimRounds trim rounds count degrees in a bit table per bucket, and up to kMaxSparseTrimRounds more
// in a small hash table (Solver::sparse_rounds) before the host takes the graph: about 1.8 M edges after 46 rounds,
// 965 k after 64.
constexpr unsigned kMaxSparseTrimRounds = 320, kSparseTrimStep = 16;
// The dense rounds end once a bucket holds about half the sparse table's edge capacity: a sparse round costs a fraction
// of a late dense one (RTX 5060 Ti: 0.03 ms against 0.68 on average over rounds 3-63). After r rounds about 4N / r^2
// edges remain (the mean-field trimming model, x' = 1 - e^-x), so r = sqrt(8N / (buckets x capacity)), rounded up to
// even: 46 rounds with 13-bit buckets, 64 with 12-bit ones.
constexpr unsigned dense_trim_rounds() {
  unsigned rounds = 2;
  while (std::uint64_t{rounds} * rounds * C30_BUCKET_COUNT * C30_SPARSE_EDGE_CAPACITY < 8 * kEdgeCount) rounds += 2;
  return rounds;
}
constexpr unsigned kDenseTrimRounds = dense_trim_rounds();
// From this round on a 13-bit bucket holds about 1.6 k edges for its 2^17 endpoints, and the dense rounds count them in
// folded tables (c30_trim).
constexpr unsigned kFoldTrimRound = 16;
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
// trims in 2^5 to 2^7 (2^4 and 2^8 0.169 s). In a separate 6-byte edge comparison that card went from 1.22
// to 1.88 graphs/s (seed 0.380 -> 0.209 s, trims 0.436 -> 0.318 s).
constexpr unsigned kCudaTile = 6;
// Battlemage keeps the seed bucket-major and tiles the dense rounds' outputs in 2^kBattlemageTrimTile slots, with an
// odd pitch for everything bucket-major, as on AMD, and its bucket counters kBattlemageCountStride words apart: side by
// side, the atomic slot reservations of neighbouring buckets share cache lines. Arc B580 on Linux per graph: seed
// 0.203 -> 0.120 s (the odd pitch alone 0.166 s, the spacing alone 0.189 s; 2 words apart 0.126 s, 8 and 16 as 4;
// tiled as well it measures the same), trims 0.387 -> 0.238 s (bucket-major with the odd pitch and the spacing
// 0.250 s; tiles of 2^7 slots 0.240 s, 2^6 and 2^9 0.247 s, 2^10 0.256 s, 2^5 0.267 s).
constexpr unsigned kBattlemageTrimTile = 8, kBattlemageCountStride = 4;
constexpr unsigned kMaxTile = 10;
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
  // Page-locked memory for the edges handed to the host, which the next seed waits for: it cut the RTX 5060 Ti's
  // readback of about 1.5 M edges from 1.2-1.3 to 0.9-1.0 ms; the RX 9060 XT reads back at about 1.6 GB/s either way.
  UsmPtr<sycl::uint2> host_edges;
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
  // Linux G21 also groups the seed, with split_edges false and packed output from round 0 on.
  bool grouped_seed = false;
  bool large_trims = false;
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
#elif defined(MOM_C30_INTEL_LARGE_GRF) && defined(__linux__)
    // G21 can fit a wide seed by draining the high buckets first. Keep the odd bucket-major seed pitch
    // and the packed trim layout. Both drains append in tiles, so raising the limit keeps earlier slots in place.
    grouped_seed = low_memory && !wide_seed && trim_tile && !seed_tile && mom_is_bmg_g21(device) &&
                   mom_env_flag("MOM_C30_SEED_REGISTERS").value_or(true) &&
                   mom_env_flag("MOM_C30_GROUPED_SEED").value_or(true) &&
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
        mom_clear_async_errors();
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
    // Select the measured layout after allocation, since the grouped seed can fall back to narrower records.
#if defined(__linux__) && defined(MOM_C30_GROUPED_SEED)
    large_trims = !low_memory && trim_tile && mom::nvidia::compute_capability(device) == 120;
#elif defined(__linux__) && defined(MOM_C30_INTEL_LARGE_GRF)
    large_trims = grouped_seed; // G21 only
#elif defined(__linux__) && defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP) && \
    !defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    large_trims = low_memory && trim_tile && mom::hip_tuning_enabled(queue, [&] {
      return mom_is_hip(device);
    }, [](const auto& arch) { return mom::amd::base_architecture(arch) == "gfx1200"; });
#endif
    if (large_trims) {
      try {
        large_trims = sycl_workgroup_fits(device, 1024, 2 * C30_COUNTER_WORDS * sizeof(std::uint32_t));
      } catch (const sycl::exception&) { large_trims = false; }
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
    host_edges = UsmPtr<sycl::uint2>(sycl::malloc_host<sycl::uint2>(kMaxHostEdges, queue), queue);
    if (!host_edges) throw std::string("c30 host edge allocation failed");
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
  // MOM_C30_PROFILE=1 prints, every 64 graphs, the mean wall time of each stage of solve() and the graph period; the
  // rest of the period is spent outside solve(). Each stage ends with a wait for its device work, which costs the
  // profiled rate a few polls per graph.
  struct Profile {
    enum Stage : unsigned {
      seed, round0, round1, round2, dense, sparse, counts, compact, edges, search, recovery, stages
    };
    static constexpr unsigned kGraphs = 64;
    using Clock = std::chrono::steady_clock;
    const bool enabled = mom_env_flag("MOM_C30_PROFILE").value_or(false);
    std::array<double, stages> ms{};
    unsigned graphs = 0, recoveries = 0;
    double rounds = 0, handed = 0;
    Clock::time_point period_start = Clock::now(), last = period_start;

    // Close `stage` at the completion of `event`, or now.
    void mark(const Stage stage, const sycl::device& device, const sycl::event* event = nullptr) {
      if (!enabled) return;
      if (event) sycl_wait_and_throw(*event, device);
      const Clock::time_point now = Clock::now();
      ms[stage] += std::chrono::duration<double, std::milli>(now - last).count();
      last = now;
    }
    void end_graph() {
      if (!enabled || ++graphs < kGraphs) return;
      static constexpr std::array<const char*, stages> names{"seed", "round 0", "round 1", "round 2", "rounds 3+",
                                                             "sparse", "counts", "compact", "edges", "search",
                                                             "recovery"};
      const Clock::time_point now = Clock::now();
      double sum = 0;
      std::string line;
      for (unsigned i = 0; i < stages; ++i) {
        sum += ms[i];
        char part[48];
        std::snprintf(part, sizeof(part), " %s %.2f", names[i], ms[i] / graphs);
        line += part;
      }
      const double period = std::chrono::duration<double, std::milli>(now - period_start).count() / graphs;
      std::fprintf(stderr,
                   "[c30-profile] %u graphs, %u recoveries, %.1f trim rounds, %.0f k edges to the host, ms per graph: "
                   "period %.2f, outside solve %.2f;%s\n",
                   graphs, recoveries, rounds / graphs, handed / graphs / 1e3, period, period - sum / graphs,
                   line.c_str());
      ms.fill(0);
      graphs = recoveries = 0;
      rounds = handed = 0;
      period_start = now;
    }
  };

  sycl::device device;
  sycl::queue queue;
  DeviceMemory memory;
  Profile profile;
  // The graph seeded behind the last one's edge readback, so that the device hashed it while the host searched that
  // one: the next call's job as solve() predicts it from the nonce step between its calls.
  std::optional<Job> seeded, last_job;
  sycl::event seeded_event;
  std::uint64_t nonce_step = 0;
  // Sparse rounds before the host handoff, in pairs (which keep the handoff's records in (u, v) order): as few as let
  // the host search a graph within the next seed. A host search that ends after that seed left the device waiting
  // and adds kSparseTrimStep rounds; each other one takes two away.
  unsigned sparse_rounds = 0;
  // The edges handed to the host search, kept for their pages.
  std::vector<host::Endpoints> handoff;
  static_assert(kDenseTrimRounds % 2 == 0 && kSparseTrimStep % 2 == 0 && kMaxSparseTrimRounds % kSparseTrimStep == 0);

  // Create an in-order pipeline so seed, trim, compact, and recovery submissions share dependencies.
  explicit Solver(const std::string& dev_str)
      : device(get_dev(dev_str)),
        queue(device, mom_sycl_async_rethrow("c30"), sycl::property_list{sycl::property::queue::in_order{}}),
        memory(queue) {
    if (profile.enabled)
      std::fprintf(stderr, "[c30-profile] low_memory=%d wide_seed=%d split_edges=%d grouped_seed=%d tiles %u/%u\n",
                   memory.low_memory, memory.wide_seed, memory.split_edges, memory.grouped_seed, memory.seed_tile,
                   memory.trim_tile);
  }

  ~Solver() {
    sycl_cleanup_noexcept("c30", [&] { queue.wait_and_throw(); });
  }

  // Seed the graph of `key` into the first arena, behind whatever the queue holds.
  sycl::event seed(const host::SipKey& key) {
    const std::size_t count_words = std::size_t{C30_BUCKET_COUNT} * memory.count_stride;
    const std::uint32_t seed_tile = memory.seed_tile;
    // Each trim round zeroes its input counts for the next round (see c30_trim); only the first output needs a fill.
    queue.fill(memory.bucket_counts[0], 0u, count_words);
    queue.fill(memory.bucket_counts[1], 0u, count_words);
    queue.fill(memory.overflow, 0u, 1);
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
#if defined(MOM_C30_INTEL_LARGE_GRF) && defined(__linux__)
      if (memory.grouped_seed)
        return c30_seed_registers(queue, key, memory.bucket_counts[0], memory.seed_stride,
                                  memory.packed_arena<C30LowGroupEdge>(0), memory.overflow, seed_tile,
                                  memory.count_stride, memory.packed_arena<sycl::uint2>(1) + kHighGroupOffset);
#elif defined(MOM_C30_GROUPED_SEED)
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
    return seed_arena();
  }

  // Trim one graph, find a host cycle, then recover and verify exact sorted nonces before hashing.
  std::optional<Solution> solve(const Job& job) {
    profile.last = Profile::Clock::now();
    const struct GraphEnd {
      Profile& profile;
      ~GraphEnd() { profile.end_graph(); }
    } graph_end{profile};
    const host::SipKey key = host::graph_key(job.header, job.nonce);
    if (last_job && last_job->header == job.header && job.nonce > last_job->nonce)
      nonce_step = job.nonce - last_job->nonce;
    last_job = job;
    const bool seeded_here = seeded && seeded->header == job.header && seeded->nonce == job.nonce;
    seeded.reset();
    // The first two dense rounds finish every seed layout conversion before sparse trimming or compaction.
    static_assert(kDenseTrimRounds >= 2);
    const unsigned dense_rounds = kDenseTrimRounds, trim_rounds = dense_rounds + sparse_rounds;
    // Spaced counters (DeviceMemory::count_stride) leave the words between them zero, so sums take every word.
    const std::size_t count_words = std::size_t{C30_BUCKET_COUNT} * memory.count_stride;
    std::vector<std::uint32_t> counts(count_words);
    const bool pair32 = device.get_info<sycl::info::device::vendor>().find("Intel") != std::string::npos;
    // The last dense round writes bucket-major records for sparse trimming and compaction.
    const std::uint32_t seed_tile = memory.seed_tile, trim_tile = memory.trim_tile;
    sycl_wait_and_throw(seeded_here ? seeded_event : seed(key), device);
    profile.mark(Profile::seed, device);

    const auto trim_dense = [&](const auto&... args) {
#if defined(__linux__) &&                                                 \
    (defined(MOM_C30_INTEL_LARGE_GRF) || defined(MOM_C30_GROUPED_SEED) || \
     (defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP) && !defined(MOM_SYCL_ADAPTIVECPP_CUDA)))
      if (memory.large_trims) return c30_trim<1024>(queue, args...);
#endif
      return c30_trim(queue, args...);
    };
    unsigned input_index = 0, output_index = 1;
    sycl::event trim_event;
    for (unsigned round = 0; round < trim_rounds; ++round) {
      // Odd, and different for every folded round (see c30_trim).
      const std::uint32_t fold = round >= kFoldTrimRound ? 0x9e3779b1u + 4u * round * 0x7feb352du : 0u;
      const auto trim = [&](auto* input_edges, const std::uint32_t input_stride, auto* output_edges,
                            const std::uint32_t output_stride) {
        // Only these two record types survive the first two rounds.
        using Edge = std::remove_pointer_t<decltype(output_edges)>;
        if constexpr (std::is_same_v<Edge, sycl::uint2> || std::is_same_v<Edge, C30PackedEdge>) {
          if (round >= dense_rounds)
            return c30_trim_sparse(queue, input_edges, memory.bucket_counts[input_index], input_stride,
                                   memory.bucket_counts[output_index], output_stride, output_edges, memory.overflow,
                                   memory.count_stride);
        }
        return trim_dense(input_edges, memory.bucket_counts[input_index], input_stride,
                          memory.bucket_counts[output_index], output_stride, output_edges, memory.overflow,
                          round ? trim_tile : seed_tile, round + 1 < dense_rounds ? trim_tile : 0u, memory.count_stride,
                          fold);
      };
      // On CUDA the split layout writes 8-byte records from round 1 on, the grouped one throughout.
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
#if defined(MOM_C30_GROUPED_SEED) || (defined(MOM_C30_INTEL_LARGE_GRF) && defined(__linux__))
      else if (memory.grouped_seed && round == 0) {
        // The high group's launch stays below its own records; the low group's continues the same output counts.
        const auto drain = [&](auto* input_edges, auto* output_edges, const std::uint32_t limit) {
          return trim_dense(input_edges, memory.bucket_counts[input_index], input_stride,
                            memory.bucket_counts[output_index], limit, output_edges, memory.overflow, seed_tile,
                            trim_tile, memory.count_stride);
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
      std::swap(input_index, output_index);
      if (round < 3 || round + 1 == dense_rounds)
        profile.mark(round < 3 ? static_cast<Profile::Stage>(Profile::round0 + round) : Profile::dense, device,
                     &trim_event);
    }
    // Finish the trim chain before submitting D2H copies; otherwise some runtimes busy-spin while
    // the copy submission waits for hundreds of queued kernels.
    sycl_wait_and_throw(trim_event, device);
    profile.mark(Profile::sparse, device);
    std::uint32_t overflow = 0;
    {
      MomSyclHostTransferGuard host_transfers(queue, "c30 count readback");
      queue.memcpy(counts.data(), memory.bucket_counts[input_index], count_words * sizeof(std::uint32_t));
      sycl_wait_and_throw(queue.memcpy(&overflow, memory.overflow, sizeof(overflow)), device);
    }
    profile.mark(Profile::counts, device);
    // A seed bucket holds its mean plus 5.7 standard deviations (kSeedBucketStride), so about one graph in 14,700 drops
    // a few dozen edges there; the kernels count and skip them, readers clamp, and proofs are re-verified below. That
    // graph only loses 42 x dropped / 2^30 of its cycles. A trim round's spill (C30_TRIM_SPILL) or an overflow past the
    // seed slack means broken trimming.
    if (overflow > kSeedBucketStride - kBucketBaseStride) throw std::runtime_error("c30 fixed bucket overflow");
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
      if (memory.split_edges)
        compact_event = compact(memory.packed_arena<sycl::uint2>(input_index), memory.wide_strides[input_index]);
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
    profile.mark(Profile::compact, device);
    if (compacted != survivor_count) throw std::runtime_error("c30 compact count mismatch");
    input_index = memory.low_memory ? 0 : output_index;

    if (survivor_count > kMaxHostEdges)
      throw std::runtime_error("c30 trimmed graph is too large for the host cycle search");
    // The compacted records are (u, v) pairs of 32-bit words, as Endpoints are.
    static_assert(sizeof(host::Endpoints) == sizeof(sycl::uint2) && offsetof(host::Endpoints, v) == 4);
    const std::size_t handoff_bytes = static_cast<std::size_t>(survivor_count) * sizeof(sycl::uint2);
    profile.rounds += trim_rounds;
    profile.handed += survivor_count;
    {
      MomSyclHostTransferGuard host_transfers(queue, "c30 graph readback");
      sycl_wait_and_throw(queue.memcpy(memory.host_edges.get(), memory.edges[input_index], handoff_bytes), device);
    }
    profile.mark(Profile::edges, device);
    // The device hashes the next graph while the host searches this one; a later recovery queues behind it.
    if (nonce_step) {
      Job next = job;
      next.nonce += nonce_step;
      seeded_event = seed(host::graph_key(next.header, next.nonce));
      seeded = next;
    }
    handoff.resize(survivor_count);
    std::memcpy(static_cast<void*>(handoff.data()), memory.host_edges.get(), handoff_bytes);
    const auto cycle = host::find_cycle(handoff);
    profile.mark(Profile::search, device);
    if (seeded) {
      const bool device_waited = seeded_event.get_info<sycl::info::event::command_execution_status>() ==
                                 sycl::info::event_command_status::complete;
      sparse_rounds = device_waited ? std::min(sparse_rounds + kSparseTrimStep, kMaxSparseTrimRounds)
                                    : sparse_rounds - std::min(sparse_rounds, 2u);
    }
    if (!cycle) return std::nullopt;
    ++profile.recoveries;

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
    if (std::find(solution.edges.begin(), solution.edges.end(), std::numeric_limits<std::uint32_t>::max()) !=
        solution.edges.end())
      throw std::runtime_error("c30 nonce recovery failed");
    std::sort(solution.edges.begin(), solution.edges.end());
    solution.hash = host::solution_hash(solution.edges);
    if (!host::verify(key, solution.edges)) throw std::runtime_error("c30 host proof revalidation failed");
    profile.mark(Profile::recovery, device);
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
