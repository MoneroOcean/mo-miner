// Device-side c30 primitives and exact-bucket kernels. Included only by c30.cpp.

namespace {

constexpr std::uint32_t C30_EDGE_MASK = (1u << mom_c30::kEdgeBits) - 1u, C30_EDGE_BLOCK_MASK = 63u;
constexpr std::uint32_t C30_EDGE_BLOCK_SIZE = C30_EDGE_BLOCK_MASK + 1u;
#ifndef MOM_C30_BUCKET_BITS
#ifdef MOM_SYCL_HAS_HIP
#define MOM_C30_BUCKET_BITS 12
#else
#define MOM_C30_BUCKET_BITS 13
#endif
#endif
#ifndef MOM_C30_TRIM_LOCAL_SIZE
#define MOM_C30_TRIM_LOCAL_SIZE 512
#endif
constexpr std::uint32_t C30_SEED_LOCAL_SIZE = 128u;
// DPC++ Intel benefits from maximum independent SipHash chains; keep the established
// coarser launch for AdaptiveCpp's CUDA/HIP lanes.
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
constexpr std::uint32_t C30_SEED_BLOCKS_PER_ITEM = 4u;
#elif defined(MOM_SYCL_ADAPTIVECPP)
constexpr std::uint32_t C30_SEED_BLOCKS_PER_ITEM = 16u;
#else
constexpr std::uint32_t C30_SEED_BLOCKS_PER_ITEM = 1u;
#endif
// The HIP seed hashes on split 32-bit words: 64-bit rotates cost AMD more than the half-word shifts, and with the
// arenas tiled the seed is bound by hashing (RX 9060 XT seed 0.083 -> 0.074 s per graph).
#if defined(MOM_SYCL_HAS_HIP)
using C30SeedWord = mom::SplitWord64;
#else
using C30SeedWord = std::uint64_t;
#endif
constexpr std::uint32_t C30_BUCKET_BITS = MOM_C30_BUCKET_BITS, C30_BUCKET_COUNT = 1u << C30_BUCKET_BITS;
constexpr std::uint32_t C30_COUNTER_WORDS = 1u << (mom_c30::kEdgeBits - C30_BUCKET_BITS - 5u);
constexpr std::uint32_t C30_SPARSE_EDGE_CAPACITY = 512u;
constexpr std::uint32_t C30_SPARSE_TABLE_SIZE = 1024u, C30_SPARSE_TABLE_MASK = C30_SPARSE_TABLE_SIZE - 1u;
constexpr std::uint32_t C30_SPARSE_KEY_MASK = (1u << 19u) - 1u, C30_SPARSE_DUPLICATE = 1u << 31u;
// Trim rounds set this bit of the overflow word for a spill instead of counting it as the seed does, so that the
// solver's tolerance of a few seed spills cannot hide one; the seed counts at most 2^30 edges below it.
constexpr std::uint32_t C30_TRIM_SPILL = 1u << 31u;
#if defined(MOM_SYCL_ADAPTIVECPP) && !defined(MOM_SYCL_HAS_HIP)
constexpr std::size_t C30_SPARSE_LOCAL_SIZE = 64u;
#else
constexpr std::size_t C30_SPARSE_LOCAL_SIZE = 256u;
#endif
constexpr std::uint32_t C30_RECOVER_TABLE_SIZE = 128u, C30_RECOVER_TABLE_MASK = C30_RECOVER_TABLE_SIZE - 1u;

#include "edge-layout.inc"

inline std::uint32_t c30_u(std::uint64_t hash) { return static_cast<std::uint32_t>(hash) & C30_EDGE_MASK; }

inline std::uint32_t c30_v(std::uint64_t hash) { return static_cast<std::uint32_t>(hash >> 32) & C30_EDGE_MASK; }

inline std::uint32_t c30_u(const mom::SplitWord64 hash) { return hash.lo & C30_EDGE_MASK; }

inline std::uint32_t c30_v(const mom::SplitWord64 hash) { return hash.hi & C30_EDGE_MASK; }

using C30GlobalAtomic = sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                         sycl::access::address_space::global_space>;
using C30LocalAtomic = sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                        sycl::access::address_space::local_space>;

#if defined(MOM_C30_INTEL_LARGE_GRF)
// The register seed (c30_seed_registers) is Linux Battlemage's and Linux Alchemist's. Windows keeps the shared seed:
// the register seed's first form, two fully unrolled loops, ran slower there (Arc B580 1.48 -> 1.45 graphs/s), and
// this form is not measured on Windows.
inline bool c30_register_seed(const sycl::device& device) {
#if defined(__linux__)
  return mom_is_bmg_g21(device) || mom_is_linux_alchemist(device);
#else
  (void)device;
  return false;
#endif
}

// Battlemage runs the compaction and the recovery at SIMD16 (the compiler picks SIMD32, which measures like forced
// SIMD32): Arc B580 Linux nonce recovery 111 -> 91 ms. The trim rounds keep the compiler's width. SIMD16 makes the 320
// sparse launches slower (Linux 21 -> 34 ms, Windows 26 -> 40 ms per graph). The 64 dense rounds gained from it while
// the bucket-major appends bound them (389 -> 366 ms per graph on Linux, 404 -> 383 ms on Windows) and lose with the
// arenas of DeviceMemory::Shape (Linux 238 -> 259 ms). MOM_C30_SIMD16 forces SIMD16 for every kernel (1) or none (0).
template <typename Kernel> struct C30Simd16 {
  Kernel kernel;
  [[sycl::reqd_sub_group_size(16)]] MOM_SYCL_KERNEL_ARGS_RESTRICT void operator()(sycl::nd_item<1> item) const {
    kernel(item);
  }
};
#endif

// Every device but Battlemage (above) launches the kernel as written, and so does Battlemage when `battlemage_simd16`
// is false. Linux Alchemist takes SIMD16 for the recovery alone (AlchemistSimd16): Arc A770 nonce recovery 80 -> 66 ms
// per graph, while its dense trim rounds measure 296 ms at the compiler's width and 299 ms at SIMD16.
template <bool AlchemistSimd16 = false, typename Kernel>
void c30_parallel_for(const sycl::queue& queue, sycl::handler& handler, const sycl::nd_range<1>& range,
                      const Kernel& kernel, const bool battlemage_simd16 = true) {
#if defined(MOM_C30_INTEL_LARGE_GRF)
  const sycl::device device = queue.get_device();
  if (mom_env_flag("MOM_C30_SIMD16")
          .value_or((battlemage_simd16 && mom_is_bmg_g21(device)) || (AlchemistSimd16 && mom_is_linux_alchemist(device))))
    return handler.parallel_for(range, C30Simd16<Kernel>{kernel});
#else
  (void)queue;
  (void)battlemage_simd16;
#endif
  handler.parallel_for(range, kernel);
}

// Atomically saturate packed local degree bits of a counter slot, in two bit planes of `words` words; only degree one
// versus at least two matters.
inline void c30_degree_add(sycl::local_accessor<std::uint32_t, 1> counters, const std::uint32_t slot,
                           const std::uint32_t words) {
  const std::uint32_t bit = 1u << (slot & 31u);
  const std::uint32_t word = slot >> 5;
  const std::uint32_t old = C30LocalAtomic(counters[word]).fetch_or(bit);
  if (old & bit) C30LocalAtomic(counters[word + words]).fetch_or(bit);
}

// Test whether the local saturating counter retained a slot with degree at least two.
inline bool c30_degree_two(const sycl::local_accessor<std::uint32_t, 1>& counters, const std::uint32_t slot,
                           const std::uint32_t words) {
  return (counters[(slot >> 5) + words] & (1u << (slot & 31u))) != 0;
}

inline std::uint32_t c30_bucket(const std::uint32_t endpoint) { return endpoint & (C30_BUCKET_COUNT - 1u); }

inline std::uint32_t c30_sparse_key(const std::uint32_t endpoint) { return (endpoint >> C30_BUCKET_BITS) + 1u; }

inline std::uint32_t c30_sparse_slot(const std::uint32_t key) { return (key * 0x9e3779b1u) & C30_SPARSE_TABLE_MASK; }

// Insert or mark a repeated endpoint in the bounded local sparse degree table.
inline void c30_sparse_add(sycl::local_accessor<std::uint32_t, 1> table, const std::uint32_t key) {
  std::uint32_t slot = c30_sparse_slot(key);
  for (std::uint32_t probe = 0; probe < C30_SPARSE_TABLE_SIZE; ++probe) {
    C30LocalAtomic cell(table[slot]);
    std::uint32_t value = cell.load();
    if ((value & C30_SPARSE_KEY_MASK) == key) {
      cell.fetch_or(C30_SPARSE_DUPLICATE);
      return;
    }
    if (value == 0) {
      if (cell.compare_exchange_strong(value, key)) return;
      if ((value & C30_SPARSE_KEY_MASK) == key) {
        cell.fetch_or(C30_SPARSE_DUPLICATE);
        return;
      }
    }
    slot = (slot + 1u) & C30_SPARSE_TABLE_MASK;
  }
}

// Probe the sparse degree table for an endpoint seen at least twice.
inline bool c30_sparse_degree_two(const sycl::local_accessor<std::uint32_t, 1>& table, const std::uint32_t key) {
  std::uint32_t slot = c30_sparse_slot(key);
  for (std::uint32_t probe = 0; probe < C30_SPARSE_TABLE_SIZE; ++probe) {
    const std::uint32_t value = table[slot];
    if ((value & C30_SPARSE_KEY_MASK) == key) return (value & C30_SPARSE_DUPLICATE) != 0;
    if (value == 0) return false;
    slot = (slot + 1u) & C30_SPARSE_TABLE_MASK;
  }
  return false;
}

inline std::uint32_t c30_recover_slot(const std::uint32_t u, const std::uint32_t v) {
  std::uint32_t hash = u * 0x9e3779b1u;
  hash ^= v + 0x85ebca6bu + (hash << 6u) + (hash >> 2u);
  return hash & C30_RECOVER_TABLE_MASK;
}

// Index target edge pairs in the local recovery hash table for nonce matching.
inline void c30_recover_insert(sycl::local_accessor<std::uint32_t, 1> table, const std::uint32_t* target_u,
                               const std::uint32_t* target_v, const std::uint32_t index) {
  std::uint32_t slot = c30_recover_slot(target_u[index], target_v[index]);
  for (std::uint32_t probe = 0; probe < C30_RECOVER_TABLE_SIZE; ++probe) {
    C30LocalAtomic cell(table[slot]);
    std::uint32_t empty = 0;
    if (cell.compare_exchange_strong(empty, index + 1u)) return;
    slot = (slot + 1u) & C30_RECOVER_TABLE_MASK;
  }
}

// Match regenerated endpoints to target pairs and atomically retain their smallest nonce.
inline void c30_recover_matches(const sycl::local_accessor<std::uint32_t, 1>& table, const std::uint32_t* target_u,
                                const std::uint32_t* target_v, std::uint32_t* recovered, const std::uint32_t u,
                                const std::uint32_t v, const std::uint32_t nonce) {
  std::uint32_t slot = c30_recover_slot(u, v);
  for (std::uint32_t probe = 0; probe < C30_RECOVER_TABLE_SIZE; ++probe) {
    const std::uint32_t entry = table[slot];
    if (entry == 0) return;
    const std::uint32_t index = entry - 1u;
    if (u == target_u[index] && v == target_v[index]) C30GlobalAtomic(recovered[index]).store(nonce);
    slot = (slot + 1u) & C30_RECOVER_TABLE_MASK;
  }
}

// Cortex derives all 64 edges in a block from one stateful SipHash-4/8 chain.  Keep this sequential dependency in one
// work-item, but publish the complete block to the other 63 lanes. The old per-nonce kernel called this chain once for
// every nonce, repeating the same 64-state walk roughly 64 times.
template <typename Word>
inline void c30_sip_block(const mom_c30::host::SipKey key, const std::uint32_t first, Word* values) {
  using State = std::conditional_t<std::is_same_v<Word, std::uint64_t>, DeviceSipHash, mom::SplitSipHash>;
  State state{Word{key.k0}, Word{key.k1}, Word{key.k2}, Word{key.k3}};
  for (std::uint32_t i = 0; i < C30_EDGE_BLOCK_SIZE; ++i) values[i] = state.template hash<4, 8>(Word{first + i});
}

// Arena index of a bucket's slot: bucket-major, or with tile_shift > 0 in tiles of 2^tile_shift slots that interleave
// the buckets (each bucket's next tile follows every bucket's current one), so concurrent appends to all buckets
// stay within a few MiB of the arena.
inline std::uint32_t c30_arena_index(const std::uint32_t bucket, const std::uint32_t slot, const std::uint32_t stride,
                                     const std::uint32_t tile_shift) {
  if (!tile_shift) return bucket * stride + slot;
  return ((slot >> tile_shift) << (C30_BUCKET_BITS + tile_shift)) + (bucket << tile_shift) +
         (slot & ((1u << tile_shift) - 1u));
}

// The same in the arena of one bucket group (C30Group), whose tiles interleave only its `buckets` buckets, numbered
// from 0.
inline std::uint32_t c30_group_index(const std::uint32_t bucket, const std::uint32_t slot, const std::uint32_t stride,
                                     const std::uint32_t tile_shift, const std::uint32_t buckets) {
  if (!tile_shift) return bucket * stride + slot;
  return (((slot >> tile_shift) * buckets + bucket) << tile_shift) + (slot & ((1u << tile_shift) - 1u));
}

// The buckets an input arena holds: all of them, or C30GroupEdge's group.
template <typename Edge> struct C30Group {
  static constexpr std::uint32_t first = 0u, count = C30_BUCKET_COUNT;
};
template <std::uint32_t First, std::uint32_t Count> struct C30Group<C30GroupEdge<First, Count>> {
  static constexpr std::uint32_t first = First, count = Count;
};

// Word of a bucket's counter. Battlemage and Alchemist on Linux keep the counters `stride` words apart
// (DeviceMemory::Shape::count_stride); only the Intel worker's kernels compute with the spacing, every other worker's
// index their counters as before.
inline std::uint32_t c30_counter(const std::uint32_t bucket, [[maybe_unused]] const std::uint32_t stride) {
#if defined(MOM_C30_INTEL_LARGE_GRF)
  return bucket * stride;
#else
  return bucket;
#endif
}

// Generate edge blocks into bounded buckets and flag every output-capacity overflow.
template <typename Edge>
sycl::event c30_seed(sycl::queue& queue, const mom_c30::host::SipKey key, std::uint32_t* counts,
                     const std::uint32_t output_stride, Edge* output_edges, std::uint32_t* overflow,
                     const std::uint32_t tile_shift = 0, const std::uint32_t count_stride = 1) {
  constexpr std::size_t local_size = C30_SEED_LOCAL_SIZE;
  constexpr std::size_t work_items = (1ull << mom_c30::kEdgeBits) / (C30_EDGE_BLOCK_SIZE * C30_SEED_BLOCKS_PER_ITEM);
  return queue.submit([&](sycl::handler& handler) {
    handler.parallel_for(sycl::nd_range<1>{sycl::range<1>{work_items}, sycl::range<1>{local_size}},
                         [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const std::uint32_t work_item = item.get_global_id(0);
      for (std::uint32_t block = 0; block < C30_SEED_BLOCKS_PER_ITEM; ++block) {
        const std::uint32_t first = (work_item * C30_SEED_BLOCKS_PER_ITEM + block) * C30_EDGE_BLOCK_SIZE;
        C30SeedWord values[C30_EDGE_BLOCK_SIZE];
        c30_sip_block(key, first, values);
        const C30SeedWord last = values[C30_EDGE_BLOCK_MASK];
        for (std::uint32_t i = 0; i < C30_EDGE_BLOCK_SIZE; ++i) {
          const C30SeedWord hash = i == C30_EDGE_BLOCK_MASK ? last : values[i] ^ last;
          const std::uint32_t u = c30_u(hash);
          const std::uint32_t bucket = c30_bucket(u);
          const std::uint32_t slot = C30GlobalAtomic(counts[c30_counter(bucket, count_stride)]).fetch_add(1u);
          if (slot >= output_stride) {
            C30GlobalAtomic(*overflow).fetch_add(1u);
            continue;
          }
          c30_edge_write(output_edges, c30_arena_index(bucket, slot, output_stride, tile_shift), u, c30_v(hash));
        }
      }
    });
  });
}

#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) && !defined(MOM_SYCL_HAS_HIP)
// A staggered-seed edge's store at its bucket's slot.
template <typename Edge>
inline void c30_seed_write(Edge* edges, Edge*, const std::uint32_t bucket, const std::uint32_t slot,
                           const std::uint32_t stride, const std::uint32_t tile_shift, const std::uint32_t u,
                           const std::uint32_t v) {
  c30_edge_write(edges, c30_arena_index(bucket, slot, stride, tile_shift), u, v);
}

// The grouped layout's seed (DeviceMemory::grouped_seed) stores buckets from Low on in a second arena. It selects the
// arena and its group's tile width rather than branching, so a warp stores with one instruction.
template <std::uint32_t Low, std::uint32_t High>
inline void c30_seed_write(C30GroupEdge<0, Low>* low, C30GroupEdge<Low, High>* high, const std::uint32_t bucket,
                           const std::uint32_t slot, const std::uint32_t stride, const std::uint32_t tile_shift,
                           const std::uint32_t u, const std::uint32_t v) {
  const bool upper = bucket >= Low;
  c30_edge_write(upper ? reinterpret_cast<C30GroupEdge<0, Low>*>(high) : low,
                 c30_group_index(upper ? bucket - Low : bucket, slot, stride, tile_shift, upper ? High : Low), u, v);
}

// NVIDIA seed: c30_seed's work-items each hold a whole block of 64 hashes before the first append, and no other place
// for them gained much (RTX 5060 Ti, against 94 ms on the stack: 63 hashes per lane in local memory 89 ms, registers
// or a one-block pipeline 101-139 ms). Here the 32 lanes of a warp (the CUDA sub-group) run 32 chains staggered by
// one tick, so the warp completes one block per tick and each lane holds just 31 hashes for the others.
// - Tick t: lane l is at phase p = (t + l) mod 32 of its current block and hashes its nonces 2p and 2p + 1.
// - Lane j takes the even hash of phase j (index 2j of its block, due in 31 - j ticks) and the odd one of phase 31 - j
//   (index 63 - 2j, due in j ticks) through two FIFOs that share 31 local-memory slots, so the 64 hashes that come
//   due together all belong to the block that finishes at that tick, lane j holding indices 2j and 63 - 2j.
// - Lane 0's undelayed odd hash is that block's last (index 63); every lane appends its two edges against it.
// - Lane l starts its first block at tick (32 - l) mod 32 and runs C30_SEED_BLOCKS_PER_ITEM blocks. The first 31
//   ticks fill the warp and finish no block; from tick 31 on one block finishes per tick, each exactly once.
// A combined CUDA and HIP build (the ROCm CI profile) keeps c30_seed: at its 4 blocks per lane the 31 fill ticks would
// be a fifth of 159, and it is not measured.
// RTX 5060 Ti: seed 94 -> 73 ms per graph. Local memory: 31 slots x 8 bytes per lane, 31 KiB per work-group.
template <typename Edge, typename HighEdge = Edge>
sycl::event c30_seed_staggered(sycl::queue& queue, const mom_c30::host::SipKey key, std::uint32_t* counts,
                               const std::uint32_t output_stride, Edge* output_edges, std::uint32_t* overflow,
                               const std::uint32_t tile_shift, const std::uint32_t count_stride,
                               HighEdge* high_edges = nullptr) {
  constexpr std::uint32_t warp = 32u, slots = warp - 1u, blocks = C30_SEED_BLOCKS_PER_ITEM;
  constexpr std::uint32_t ticks = warp * blocks + slots, plane = slots * C30_SEED_LOCAL_SIZE;
  static_assert(C30_SEED_LOCAL_SIZE % warp == 0 && C30_EDGE_BLOCK_SIZE == 2u * warp);
  constexpr std::size_t work_items = (1ull << mom_c30::kEdgeBits) / (C30_EDGE_BLOCK_SIZE * blocks);
  static_assert(work_items % C30_SEED_LOCAL_SIZE == 0 &&
                work_items * C30_EDGE_BLOCK_SIZE * blocks == 1ull << mom_c30::kEdgeBits);
  return queue.submit([&](sycl::handler& handler) {
    // Two 32-bit planes: AdaptiveCpp's dynamic local memory is only 4-byte aligned.
    sycl::local_accessor<std::uint32_t, 1> ring{sycl::range<1>{2u * plane}, handler};
    handler.parallel_for(sycl::nd_range<1>{sycl::range<1>{work_items}, sycl::range<1>{C30_SEED_LOCAL_SIZE}},
                         [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const sycl::sub_group group = item.get_sub_group();
      // j is the lane in the warp: AdaptiveCpp CUDA's sub-group is the warp, local ids 32k to 32k + 31.
      const std::uint32_t local = item.get_local_id(0), j = local & (warp - 1u);
      // Slot s of lane j lies in its warp's region at [s][j], so a warp's access touches each bank once.
      const std::uint32_t base = (local - j) * slots + j;
      const std::uint32_t even_len = slots - j, odd_len = j;
      std::uint32_t even_at = 0, odd_at = even_len;
      // Delay a value by `len` ticks through the FIFO in slots [begin, begin + len); length 0 passes it through.
      const auto delay = [&](std::uint32_t& at, const std::uint32_t begin, const std::uint32_t len,
                             const std::uint64_t value) {
        if (!len) return value;
        const std::uint32_t cell = base + at * warp;
        const std::uint64_t old = (std::uint64_t{ring[plane + cell]} << 32) | ring[cell];
        ring[cell] = static_cast<std::uint32_t>(value);
        ring[plane + cell] = static_cast<std::uint32_t>(value >> 32);
        at = at + 1u == begin + len ? begin : at + 1u;
        return old;
      };
      const std::uint32_t first = item.get_global_id(0) * blocks * C30_EDGE_BLOCK_SIZE;
      const std::uint32_t start = (warp - j) & (warp - 1u);
      const DeviceSipHash keyed{std::uint64_t{key.k0}, std::uint64_t{key.k1}, std::uint64_t{key.k2},
                                std::uint64_t{key.k3}};
      DeviceSipHash state = keyed;
      for (std::uint32_t t = 0; t < ticks; ++t) {
        // Before its start and after its last block a lane hashes nonces that no finishing block reads.
        const std::uint32_t step = t - start;
        if ((step & (warp - 1u)) == 0) state = keyed;
        const std::uint64_t even = state.template hash<4, 8>(std::uint64_t{first + 2u * step});
        const std::uint64_t odd = state.template hash<4, 8>(std::uint64_t{first + 2u * step + 1u});
        const std::uint64_t due_even =
            delay(even_at, 0u, even_len, mom_select_from_group(group, even, (j - t) & (warp - 1u)));
        const std::uint64_t due_odd =
            delay(odd_at, even_len, odd_len, mom_select_from_group(group, odd, (slots - j - t) & (warp - 1u)));
        const std::uint64_t last = mom_select_from_group(group, due_odd, 0u);
        // The finishing lane (31 - t) mod 32 completes a real block once its start plus 31 ticks have passed, and
        // until its blocks run out; unsigned wrap-around rejects the ticks before.
        const std::uint32_t finished = t - slots - ((warp - ((slots - t) & (warp - 1u))) & (warp - 1u));
        if (finished >= warp * blocks) continue;
        for (std::uint32_t k = 0; k < 2u; ++k) {
          const std::uint64_t hash = k ? (j ? due_odd ^ last : last) : due_even ^ last;
          const std::uint32_t u = c30_u(hash);
          const std::uint32_t bucket = c30_bucket(u);
          const std::uint32_t slot = C30GlobalAtomic(counts[c30_counter(bucket, count_stride)]).fetch_add(1u);
          if (slot >= output_stride) {
            C30GlobalAtomic(*overflow).fetch_add(1u);
            continue;
          }
          c30_seed_write(output_edges, high_edges, bucket, slot, output_stride, tile_shift, u, c30_v(hash));
        }
      }
    });
  });
}
#endif

#if defined(MOM_C30_INTEL_LARGE_GRF)
// Linux Battlemage and Alchemist seed: a block's hashes wait for its last one as two arrays of 32-bit halves, which
// the compiler keeps in registers (it needs the 256-entry register file, and takes SIMD8 on Alchemist). The shared
// seed's array of 64-bit values is thread-private memory that is written and read back, 16 KiB per SIMD32 thread on
// Alchemist. Arc A770 per graph: seed 174 -> 120 ms, which a probe that stores each edge right after its hash does
// not beat (129-134 ms); one array of 128 halves stays in memory (180 ms in a probe) and so does either form at
// SIMD16 (172-209 ms). Arc B580: seed 119 -> 112 ms against two fully unrolled 64-step loops, which also keep the
// block in registers (146 ms on the A770). A separate kernel on purpose: the shared seed above stays byte-identical
// for every other device.
template <typename Edge>
sycl::event c30_seed_registers(sycl::queue& queue, const mom_c30::host::SipKey key, std::uint32_t* counts,
                               const std::uint32_t output_stride, Edge* output_edges, std::uint32_t* overflow,
                               const std::uint32_t tile_shift, const std::uint32_t count_stride,
                               sycl::uint2* high_edges = nullptr) {
  constexpr std::size_t local_size = C30_SEED_LOCAL_SIZE;
  constexpr std::size_t work_items = (1ull << mom_c30::kEdgeBits) / (C30_EDGE_BLOCK_SIZE * C30_SEED_BLOCKS_PER_ITEM);
  return queue.submit([&](sycl::handler& handler) {
    handler.parallel_for(sycl::nd_range<1>{sycl::range<1>{work_items}, sycl::range<1>{local_size}},
                         sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                         [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const std::uint32_t work_item = item.get_global_id(0);
      for (std::uint32_t block = 0; block < C30_SEED_BLOCKS_PER_ITEM; ++block) {
        const std::uint32_t first = (work_item * C30_SEED_BLOCKS_PER_ITEM + block) * C30_EDGE_BLOCK_SIZE;
        std::uint32_t low[C30_EDGE_BLOCK_SIZE], high[C30_EDGE_BLOCK_SIZE];
        DeviceSipHash state{std::uint64_t{key.k0}, std::uint64_t{key.k1}, std::uint64_t{key.k2}, std::uint64_t{key.k3}};
        for (std::uint32_t i = 0; i < C30_EDGE_BLOCK_SIZE; ++i) {
          const std::uint64_t hash = state.template hash<4, 8>(std::uint64_t{first + i});
          low[i] = static_cast<std::uint32_t>(hash);
          high[i] = static_cast<std::uint32_t>(hash >> 32);
        }
        const std::uint32_t last_low = low[C30_EDGE_BLOCK_MASK], last_high = high[C30_EDGE_BLOCK_MASK];
        for (std::uint32_t i = 0; i < C30_EDGE_BLOCK_SIZE; ++i) {
          const bool last = i == C30_EDGE_BLOCK_MASK;
          const std::uint32_t u = (last ? last_low : low[i] ^ last_low) & C30_EDGE_MASK;
          const std::uint32_t bucket = c30_bucket(u);
          const std::uint32_t slot = C30GlobalAtomic(counts[c30_counter(bucket, count_stride)]).fetch_add(1u);
          if (slot >= output_stride) {
            C30GlobalAtomic(*overflow).fetch_add(1u);
            continue;
          }
          if constexpr (C30Group<Edge>::count == C30_BUCKET_COUNT) {
            c30_edge_write(output_edges, c30_arena_index(bucket, slot, output_stride, tile_shift), u,
                           (last ? last_high : high[i] ^ last_high) & C30_EDGE_MASK);
          } else {
            // Two disjoint bucket-major ranges. Select the base before the single aligned store.
            constexpr std::uint32_t low = C30Group<Edge>::count;
            const bool upper = bucket >= low;
            auto* edges = upper ? high_edges : reinterpret_cast<sycl::uint2*>(output_edges);
            c30_edge_write(edges, (upper ? bucket - low : bucket) * output_stride + slot, u,
                           (last ? last_high : high[i] ^ last_high) & C30_EDGE_MASK);
          }
        }
      }
    });
  });
}
#endif

// Remove degree-one endpoints and rebucket survivors using the input and output record layout. A nonzero odd `fold`
// counts degrees in a table an eighth of the size, indexed by a multiplicative hash of the endpoint: clearing the table
// is the fixed cost of a nearly empty round. Endpoints that share a slot keep each other's edges for that round, so
// folding only trims less, never wrongly; the multiplier differs from round to round, so that two colliding leaves do
// not keep each other alive for ever.
template <std::uint32_t local_size = MOM_C30_TRIM_LOCAL_SIZE, typename Edge>
sycl::event c30_trim(sycl::queue& queue, const Edge* input_edges, std::uint32_t* input_counts,
                     const std::uint32_t input_stride, std::uint32_t* output_counts, const std::uint32_t output_stride,
                     Edge* output_edges, std::uint32_t* overflow, const std::uint32_t input_tile_shift = 0,
                     const std::uint32_t output_tile_shift = 0, const std::uint32_t count_stride = 1,
                     const std::uint32_t fold = 0) {
#if defined(MOM_C30_INTEL_LARGE_GRF) && defined(__linux__)
  // Specialize the G21 seed drains and matching unfolded tiles. Keep runtime geometry for other launches.
  const auto launch = [&](auto input_tile_shift, auto output_tile_shift, auto count_stride, auto fold) {
#endif
  const std::uint32_t words = fold ? C30_COUNTER_WORDS / 8u : C30_COUNTER_WORDS;
  constexpr std::uint32_t fold_shift = 32u - (mom_c30::kEdgeBits - C30_BUCKET_BITS - 3u);
  // A bucket group's arena (C30GroupEdge) holds its buckets from Group::first on as its buckets 0 to Group::count - 1.
  using Group = C30Group<Edge>;
  return queue.submit([&](sycl::handler& handler) {
    sycl::local_accessor<std::uint32_t, 1> counters{sycl::range<1>{2u * words}, handler};
    c30_parallel_for(queue, handler,
                     sycl::nd_range<1>{sycl::range<1>{static_cast<std::size_t>(Group::count) * local_size},
                                       sycl::range<1>{local_size}},
                     [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const std::uint32_t group = item.get_group(0), bucket = Group::first + group, lane = item.get_local_id(0);
      for (std::uint32_t i = lane; i < 2u * words; i += local_size) counters[i] = 0;
      sycl::group_barrier(item.get_group());
      const std::uint32_t begin = group * input_stride;
      const std::uint32_t end = begin + sycl::min(input_counts[c30_counter(bucket, count_stride)], input_stride);
      // A tiled input is addressed through the bucket's slot.
      const auto at = [=](const std::uint32_t i) {
        if constexpr (Group::count != C30_BUCKET_COUNT)
          return c30_group_index(group, i - begin, input_stride, input_tile_shift, Group::count);
        return input_tile_shift ? c30_arena_index(bucket, i - begin, input_stride, input_tile_shift) : i;
      };
      const auto slot = [=](const std::uint32_t endpoint) {
        const std::uint32_t high = endpoint >> C30_BUCKET_BITS;
        return fold ? (high * fold) >> fold_shift : high;
      };
#if defined(MOM_C30_BLOCKED_EDGES) && !defined(_WIN32)
      // G21 reads the first rows last on the reverse pass. Keep 48 dwords per lane across the barrier, enough for
      // 24 wide seed edges or 48 blocked U words at SIMD32 without scratch. Both passes assign each row to the same
      // lanes. A partial row reads only the entries those lanes wrote.
      constexpr bool cache_rows =
          local_size == 1024 && std::is_same_v<decltype(output_tile_shift), std::integral_constant<unsigned, 8>>;
      constexpr bool grouped = Group::count != C30_BUCKET_COUNT;
      constexpr unsigned saved_words = 48, rows = grouped ? saved_words / 2 : saved_words;
      std::uint32_t saved[cache_rows ? saved_words : 1];
      const auto read = [&](const std::uint32_t i, const std::uint32_t row, const bool counting) {
        if constexpr (cache_rows && grouped) {
          if (!counting && row < rows) return Edge{saved[row], saved[rows + row]};
          const auto edge = c30_edge_at(input_edges, at(i));
          if (counting && row < rows) {
            saved[row] = edge.u;
            saved[rows + row] = edge.v;
          }
          return edge;
        } else if constexpr (cache_rows && std::is_same_v<Edge, C30PackedEdge>) {
          const auto k = at(i);
          const auto word = !counting && row < rows ? saved[row] : c30_block_load_word(input_edges, k);
          if (counting && row < rows) saved[row] = word;
          return C30SplitRecord{word, counting ? 0u : c30_block_load_half(input_edges, k)};
        } else {
          return c30_edge_at(input_edges, at(i));
        }
      };
      for (std::uint32_t i = begin + lane, row = 0; i < end; i += local_size, ++row)
        c30_degree_add(counters, slot(c30_edge_u(read(i, row, true), bucket)), words);
#else
      for (std::uint32_t i = begin + lane; i < end; i += local_size)
        c30_degree_add(counters, slot(c30_edge_u_at(input_edges, at(i), bucket)), words);
#endif
      sycl::group_barrier(item.get_group());
      // Every lane has read this bucket's count: zero it, as these counts are the next round's output counts.
      if (lane == 0) input_counts[c30_counter(bucket, count_stride)] = 0;
      // Second pass, from the bucket's end. The work groups in flight together read more than the last-level cache
      // holds, so a pass in the first one's order finds its lines evicted; backwards it starts on the lines the first
      // pass read last. All lanes step through the same rows, so lanes stay adjacent within each tile.
      for (std::uint32_t row = (end - begin + local_size - 1u) / local_size; row-- > 0;) {
        const std::uint32_t i = begin + row * local_size + lane;
        if (i >= end) continue;
#if defined(MOM_C30_BLOCKED_EDGES) && !defined(_WIN32)
        const auto edge = read(i, row, false);
#else
        const auto edge = c30_edge_at(input_edges, at(i));
#endif
        const std::uint32_t u = c30_edge_u(edge, bucket);
        if (!c30_degree_two(counters, slot(u), words)) continue;
        const std::uint32_t v = c30_edge_v(edge);
        const std::uint32_t next_bucket = c30_bucket(v);
        const std::uint32_t slot =
            C30GlobalAtomic(output_counts[c30_counter(next_bucket, count_stride)]).fetch_add(1u);
        if (slot >= output_stride) {
          C30GlobalAtomic(*overflow).fetch_or(C30_TRIM_SPILL);
          continue;
        }
        c30_edge_write(output_edges, c30_arena_index(next_bucket, slot, output_stride, output_tile_shift), v, u);
      }
    }, false);
  });
#if defined(MOM_C30_INTEL_LARGE_GRF) && defined(__linux__)
  };
#if defined(MOM_C30_BLOCKED_EDGES) && !defined(_WIN32)
  // Only the two bucket-major seed drains use this geometry. Make the fold and tile calculations constant.
  if constexpr (local_size == 1024 && C30Group<Edge>::count != C30_BUCKET_COUNT) {
    if (!input_tile_shift && output_tile_shift == 8 && count_stride == 4 && !fold) {
      constexpr std::integral_constant<unsigned, 0> zero{};
      return launch(zero, std::integral_constant<unsigned, 8>{}, std::integral_constant<unsigned, 4>{}, zero);
    }
  }
#endif
  if constexpr (std::is_same_v<Edge, C30PackedEdge>) {
    if (!fold && count_stride == 4 && input_tile_shift == output_tile_shift) {
      const auto tiled = [&](auto shift) {
        return launch(shift, shift, std::integral_constant<unsigned, 4>{}, std::integral_constant<unsigned, 0>{});
      };
      if (input_tile_shift == 8) return tiled(std::integral_constant<unsigned, 8>{});
      if (input_tile_shift == 10) return tiled(std::integral_constant<unsigned, 10>{});
    }
  }
  return launch(input_tile_shift, output_tile_shift, count_stride, fold);
#endif
}

// Trim sparse buckets with a bounded local hash table and a quadratic fallback for dense buckets.
template <typename Edge>
sycl::event c30_trim_sparse(sycl::queue& queue, const Edge* input_edges, std::uint32_t* input_counts,
                            const std::uint32_t input_stride, std::uint32_t* output_counts,
                            const std::uint32_t output_stride, Edge* output_edges, std::uint32_t* overflow,
                            const std::uint32_t count_stride = 1) {
  constexpr std::size_t local_size = C30_SPARSE_LOCAL_SIZE;
  return queue.submit([&](sycl::handler& handler) {
    sycl::local_accessor<std::uint32_t, 1> table{sycl::range<1>{C30_SPARSE_TABLE_SIZE}, handler};
    c30_parallel_for(queue, handler,
                     sycl::nd_range<1>{sycl::range<1>{static_cast<std::size_t>(C30_BUCKET_COUNT) * local_size},
                                       sycl::range<1>{local_size}},
                     [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const std::uint32_t bucket = item.get_group(0), lane = item.get_local_id(0);
      const std::uint32_t begin = bucket * input_stride;
      const std::uint32_t count = sycl::min(input_counts[c30_counter(bucket, count_stride)], input_stride);
      const bool use_table = count <= C30_SPARSE_EDGE_CAPACITY;
      if (use_table) {
        for (std::uint32_t slot = lane; slot < C30_SPARSE_TABLE_SIZE; slot += local_size) table[slot] = 0;
      }
      sycl::group_barrier(item.get_group());
      if (use_table)
        for (std::uint32_t slot = lane; slot < count; slot += local_size)
          c30_sparse_add(table, c30_sparse_key(c30_edge_u_at(input_edges, begin + slot, bucket)));
      sycl::group_barrier(item.get_group());
      if (lane == 0) input_counts[c30_counter(bucket, count_stride)] = 0;
      for (std::uint32_t slot = lane; slot < count; slot += local_size) {
        const auto edge = c30_edge_at(input_edges, begin + slot);
        const std::uint32_t u = c30_edge_u(edge, bucket);
        bool degree_two = use_table && c30_sparse_degree_two(table, c30_sparse_key(u));
        if (!use_table) {
          for (std::uint32_t other = 0; other < count; ++other) {
            if (other == slot) continue;
            if (c30_edge_u_at(input_edges, begin + other, bucket) == u) {
              degree_two = true;
              break;
            }
          }
        }
        if (!degree_two) continue;
        const std::uint32_t v = c30_edge_v(edge);
        const std::uint32_t next_bucket = c30_bucket(v);
        const std::uint32_t output_slot =
            C30GlobalAtomic(output_counts[c30_counter(next_bucket, count_stride)]).fetch_add(1u);
        if (output_slot >= output_stride) {
          C30GlobalAtomic(*overflow).fetch_or(C30_TRIM_SPILL);
          continue;
        }
        c30_edge_write(output_edges, next_bucket * output_stride + output_slot, v, u);
      }
    }, false);
  });
}

// Flatten bounded survivors into the wide edge stream consumed by host cycle search.
template <typename Edge>
sycl::event c30_compact(sycl::queue& queue, const Edge* input_edges, const std::uint32_t* input_counts,
                        const std::uint32_t input_stride, sycl::uint2* output_edges, std::uint32_t* output_count,
                        const std::uint32_t count_stride = 1) {
  constexpr std::size_t local_size = 256;
  return queue.submit([&](sycl::handler& handler) {
    c30_parallel_for(queue, handler,
                     sycl::nd_range<1>{sycl::range<1>{static_cast<std::size_t>(C30_BUCKET_COUNT) * local_size},
                                       sycl::range<1>{local_size}},
                     [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const std::uint32_t bucket = item.get_group(0);
      const std::uint32_t begin = bucket * input_stride;
      const std::uint32_t count = sycl::min(input_counts[c30_counter(bucket, count_stride)], input_stride);
      for (std::uint32_t slot = item.get_local_id(0); slot < count; slot += item.get_local_range(0)) {
        const auto edge = c30_edge_at(input_edges, begin + slot);
        const std::uint32_t output = C30GlobalAtomic(*output_count).fetch_add(1u);
        output_edges[output] = sycl::uint2{c30_edge_u(edge, bucket), c30_edge_v(edge)};
      }
    });
  });
}

// Regenerate graph blocks and recover exact nonces with either native or split-word SipHash.
template <typename Hash>
sycl::event c30_recover_impl(sycl::queue& queue, const mom_c30::host::SipKey key, const std::uint32_t* target_u,
                             const std::uint32_t* target_v, std::uint32_t* recovered) {
  constexpr std::size_t local_size = C30_SEED_LOCAL_SIZE;
  constexpr std::size_t block_count = 1ull << (mom_c30::kEdgeBits - 6u);
  return queue.submit([&](sycl::handler& handler) {
    sycl::local_accessor<std::uint32_t, 1> table{sycl::range<1>{C30_RECOVER_TABLE_SIZE}, handler};
    c30_parallel_for<true>(queue, handler, sycl::nd_range<1>{sycl::range<1>{block_count}, sycl::range<1>{local_size}},
                     [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const std::uint32_t lane = item.get_local_id(0);
      for (std::uint32_t slot = lane; slot < C30_RECOVER_TABLE_SIZE; slot += local_size) table[slot] = 0;
      sycl::group_barrier(item.get_group());
      for (std::uint32_t index = lane; index < mom_c30::kProofSize; index += local_size)
        c30_recover_insert(table, target_u, target_v, index);
      sycl::group_barrier(item.get_group());
      const std::uint32_t block = item.get_global_id(0);
      Hash values[C30_EDGE_BLOCK_SIZE];
      c30_sip_block(key, block * C30_EDGE_BLOCK_SIZE, values);
      const Hash last = values[C30_EDGE_BLOCK_MASK];
      for (std::uint32_t edge = 0; edge < C30_EDGE_BLOCK_SIZE; ++edge) {
        const Hash hash = edge == C30_EDGE_BLOCK_MASK ? last : values[edge] ^ last;
        const std::uint32_t u = c30_u(hash);
        const std::uint32_t v = c30_v(hash);
        c30_recover_matches(table, target_u, target_v, recovered, u, v, block * C30_EDGE_BLOCK_SIZE + edge);
      }
    });
  });
}

sycl::event c30_recover(sycl::queue& queue, const mom_c30::host::SipKey key, const std::uint32_t* target_u,
                        const std::uint32_t* target_v, std::uint32_t* recovered, const bool split_words) {
  if (split_words) return c30_recover_impl<mom::SplitWord64>(queue, key, target_u, target_v, recovered);
  return c30_recover_impl<std::uint64_t>(queue, key, target_u, target_v, recovered);
}

} // namespace
