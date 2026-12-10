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
constexpr std::uint32_t C30_BUCKET_BITS = MOM_C30_BUCKET_BITS, C30_BUCKET_COUNT = 1u << C30_BUCKET_BITS;
constexpr std::uint32_t C30_COUNTER_WORDS = 1u << (mom_c30::kEdgeBits - C30_BUCKET_BITS - 5u);
constexpr std::uint32_t C30_COUNTER_WORDS_2 = C30_COUNTER_WORDS * 2u, C30_SPARSE_EDGE_CAPACITY = 512u;
constexpr std::uint32_t C30_SPARSE_TABLE_SIZE = 1024u, C30_SPARSE_TABLE_MASK = C30_SPARSE_TABLE_SIZE - 1u;
constexpr std::uint32_t C30_SPARSE_KEY_MASK = (1u << 19u) - 1u, C30_SPARSE_DUPLICATE = 1u << 31u;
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
// The register seed (c30_seed_registers) is Linux Battlemage's alone: Windows ran it slower (Arc B580 1.48 -> 1.45
// graphs/s) and keeps the shared seed.
inline bool c30_linux_bmg(const sycl::device& device) {
#if defined(__linux__)
  return mom_is_bmg_g21(device);
#else
  (void)device;
  return false;
#endif
}

// Battlemage runs the dense trim rounds, the compaction and the recovery at SIMD16 (the compiler picks SIMD32, which
// measures like forced SIMD32): Arc B580 Linux nonce recovery 111 -> 91 ms; the 64 dense rounds 389 -> 366 ms per
// graph on Linux and 404 -> 383 ms on Windows. The sparse rounds keep the compiler's width, as SIMD16 makes their 320
// launches slower (Linux 21 -> 34 ms, Windows 26 -> 40 ms per graph). MOM_C30_SIMD16 forces SIMD16 for every kernel
// (1) or none (0).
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

// Atomically saturate packed local degree bits; only degree one versus at least two matters.
inline void c30_degree_add(sycl::local_accessor<std::uint32_t, 1> counters, const std::uint32_t endpoint) {
  const std::uint32_t high = endpoint >> C30_BUCKET_BITS;
  const std::uint32_t bit = 1u << (high & 31u);
  const std::uint32_t word = high >> 5;
  const std::uint32_t old = C30LocalAtomic(counters[word]).fetch_or(bit);
  if (old & bit) C30LocalAtomic(counters[word + C30_COUNTER_WORDS]).fetch_or(bit);
}

// Test whether the local saturating counter retained an endpoint with degree at least two.
inline bool c30_degree_two(const sycl::local_accessor<std::uint32_t, 1>& counters, const std::uint32_t endpoint) {
  const std::uint32_t high = endpoint >> C30_BUCKET_BITS;
  return (counters[(high >> 5) + C30_COUNTER_WORDS] & (1u << (high & 31u))) != 0;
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

// Generate edge blocks into bounded buckets and flag every output-capacity overflow.
template <typename Edge>
sycl::event c30_seed(sycl::queue& queue, const mom_c30::host::SipKey key, std::uint32_t* counts,
                     const std::uint32_t output_stride, Edge* output_edges, std::uint32_t* overflow,
                     const std::uint32_t tile_shift = 0) {
  constexpr std::size_t local_size = C30_SEED_LOCAL_SIZE;
  constexpr std::size_t work_items = (1ull << mom_c30::kEdgeBits) / (C30_EDGE_BLOCK_SIZE * C30_SEED_BLOCKS_PER_ITEM);
  return queue.submit([&](sycl::handler& handler) {
    handler.parallel_for(sycl::nd_range<1>{sycl::range<1>{work_items}, sycl::range<1>{local_size}},
                         [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const std::uint32_t work_item = item.get_global_id(0);
      for (std::uint32_t block = 0; block < C30_SEED_BLOCKS_PER_ITEM; ++block) {
        const std::uint32_t first = (work_item * C30_SEED_BLOCKS_PER_ITEM + block) * C30_EDGE_BLOCK_SIZE;
        std::uint64_t values[C30_EDGE_BLOCK_SIZE];
        c30_sip_block(key, first, values);
        const std::uint64_t last = values[C30_EDGE_BLOCK_MASK];
        for (std::uint32_t i = 0; i < C30_EDGE_BLOCK_SIZE; ++i) {
          const std::uint64_t hash = i == C30_EDGE_BLOCK_MASK ? last : values[i] ^ last;
          const std::uint32_t u = c30_u(hash);
          const std::uint32_t bucket = c30_bucket(u);
          const std::uint32_t slot = C30GlobalAtomic(counts[bucket]).fetch_add(1u);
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

#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
// NVIDIA seed: a scattered global store costs the same for 8 and 16 bytes, and with one atomic slot reservation per
// edge the seed is bound by those stores and the reservations' latency, not by hashing. A work group therefore pairs
// edges bound for the same bucket in local memory (the scheme of the C29 seed) and writes each pair with one aligned
// 16-byte store from the front of the bucket (`counts`, advanced by 2). An edge that finds its bucket's slot held, or
// is still parked when the group ends, is written alone from the back of the bucket (`tails`), so the bucket holds no
// padding and keeps the unpaired seed's capacity; the first trim round reads both ranges. Each block's 64 hashes are
// walked twice (first for the last hash) instead of kept in thread-private memory. A parked edge takes 6 bytes, so the
// 8192 buckets fit the 48 KiB a work group gets without an opt-in. u's low bits are the bucket, so per bucket:
//   tag word: 0 = empty, ~0 = held by a thread, otherwise (v + 1) | (bit 16 of u >> C30_BUCKET_BITS) << 31;
//   data half-word: the low 16 bits of u >> C30_BUCKET_BITS.
// The first walk also keeps its first 16 hashes in registers and saves the SipHash state after them, so the second walk
// recomputes only the remaining 48 (RTX 5060 Ti seed 113 -> 104 ms; keeping 32 costs registers and took 110 ms).
// Work groups of 512 (256 and 1024 measured 3.00 against 3.03 graphs/s on the RTX 5060 Ti).
sycl::event c30_seed_paired(sycl::queue& queue, const mom_c30::host::SipKey key, std::uint32_t* counts,
                            std::uint32_t* tails, const std::uint32_t stride, sycl::uint2* output_edges,
                            std::uint32_t* overflow) {
  constexpr unsigned Keep = 16;
  constexpr std::size_t local_size = 512;
  constexpr std::size_t work_items = (1ull << mom_c30::kEdgeBits) / (C30_EDGE_BLOCK_SIZE * C30_SEED_BLOCKS_PER_ITEM);
  return queue.submit([&](sycl::handler& handler) {
    sycl::local_accessor<std::uint32_t, 1> tags{sycl::range<1>{C30_BUCKET_COUNT}, handler};
    sycl::local_accessor<std::uint16_t, 1> parked{sycl::range<1>{C30_BUCKET_COUNT}, handler};
    static_assert(mom_c30::kEdgeBits - C30_BUCKET_BITS <= 17u && mom_c30::kEdgeBits <= 30u, "parked edge packing");
    handler.parallel_for(sycl::nd_range<1>{sycl::range<1>{work_items}, sycl::range<1>{local_size}},
                         [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const std::uint32_t lid = item.get_local_id(0), size = item.get_local_range(0);
      for (std::uint32_t bucket = lid; bucket < C30_BUCKET_COUNT; bucket += size) tags[bucket] = 0;
      sycl::group_barrier(item.get_group());
      const auto store_single = [&](const std::uint32_t bucket, const std::uint32_t u, const std::uint32_t v) {
        const std::uint32_t slot = C30GlobalAtomic(tails[bucket]).fetch_add(1u);
        if (slot >= stride) {
          C30GlobalAtomic(*overflow).fetch_add(1u);
          return;
        }
        output_edges[static_cast<std::size_t>(bucket) * stride + (stride - 1u - slot)] = sycl::uint2{u, v};
      };
      const auto place = [&](const std::uint64_t hash) {
        const std::uint32_t u = c30_u(hash), v = c30_v(hash), bucket = c30_bucket(u);
        auto tag_slot = C30LocalAtomic(tags[bucket]);
        const std::uint32_t tag = tag_slot.exchange(0xffffffffu, sycl::memory_order::acquire);
        if (tag == 0u) { // empty: park this edge
          const std::uint32_t high = u >> C30_BUCKET_BITS;
          parked[bucket] = static_cast<std::uint16_t>(high);
          tag_slot.exchange((v + 1u) | ((high >> 16u) << 31u), sycl::memory_order::release);
        } else if (tag == 0xffffffffu) { // held by another thread: never wait
          store_single(bucket, u, v);
        } else { // take the parked edge and write the pair
          const std::uint32_t parked_u = (((tag >> 31u) << 16u | parked[bucket]) << C30_BUCKET_BITS) | bucket;
          tag_slot.exchange(0u, sycl::memory_order::release);
          const std::uint32_t slot = C30GlobalAtomic(counts[bucket]).fetch_add(2u);
          if (slot + 2u > stride) {
            C30GlobalAtomic(*overflow).fetch_add(1u);
            return;
          }
          *reinterpret_cast<sycl::uint4*>(output_edges + static_cast<std::size_t>(bucket) * stride + slot) =
              sycl::uint4{u, v, parked_u, (tag & 0x7fffffffu) - 1u};
        }
      };
      const std::uint32_t work_item = item.get_global_id(0);
      for (std::uint32_t block = 0; block < C30_SEED_BLOCKS_PER_ITEM; ++block) {
        const std::uint32_t first = (work_item * C30_SEED_BLOCKS_PER_ITEM + block) * C30_EDGE_BLOCK_SIZE;
        DeviceSipHash probe{std::uint64_t{key.k0}, std::uint64_t{key.k1}, std::uint64_t{key.k2}, std::uint64_t{key.k3}};
        std::uint64_t kept[Keep];
#pragma unroll
        for (std::uint32_t i = 0; i < Keep; ++i) kept[i] = probe.template hash<4, 8>(std::uint64_t{first + i});
        DeviceSipHash state = probe;
        std::uint64_t last = 0;
        for (std::uint32_t i = Keep; i < C30_EDGE_BLOCK_SIZE; ++i)
          last = probe.template hash<4, 8>(std::uint64_t{first + i});
#pragma unroll
        for (std::uint32_t i = 0; i < Keep; ++i) place(kept[i] ^ last);
        for (std::uint32_t i = Keep; i < C30_EDGE_BLOCK_SIZE; ++i) {
          const std::uint64_t value = state.template hash<4, 8>(std::uint64_t{first + i});
          place(i == C30_EDGE_BLOCK_MASK ? last : value ^ last);
        }
      }
      // Edges left without a partner; the barrier makes every slot quiescent.
      sycl::group_barrier(item.get_group());
      for (std::uint32_t bucket = lid; bucket < C30_BUCKET_COUNT; bucket += size) {
        const std::uint32_t tag = tags[bucket];
        if (tag != 0u)
          store_single(bucket, (((tag >> 31u) << 16u | parked[bucket]) << C30_BUCKET_BITS) | bucket,
                       (tag & 0x7fffffffu) - 1u);
      }
    });
  });
}
#endif

#if defined(MOM_C30_INTEL_LARGE_GRF)
// Linux Battlemage seed: both 64-step loops are fully unrolled, so the block's hashes are values the compiler keeps in
// registers (it needs the 256-entry register file) instead of a thread-private array that is written and read back.
// Arc B580: seed 0.228 -> 0.203 s per graph, 1.54 -> 1.60 graphs/s, identical survivor counts on the same graphs.
// A separate kernel on purpose: the shared seed above stays byte-identical for every other device.
template <typename Edge>
sycl::event c30_seed_registers(sycl::queue& queue, const mom_c30::host::SipKey key, std::uint32_t* counts,
                               const std::uint32_t output_stride, Edge* output_edges, std::uint32_t* overflow) {
  constexpr std::size_t local_size = C30_SEED_LOCAL_SIZE;
  constexpr std::size_t work_items = (1ull << mom_c30::kEdgeBits) / (C30_EDGE_BLOCK_SIZE * C30_SEED_BLOCKS_PER_ITEM);
  return queue.submit([&](sycl::handler& handler) {
    handler.parallel_for(sycl::nd_range<1>{sycl::range<1>{work_items}, sycl::range<1>{local_size}},
                         sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                         [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const std::uint32_t work_item = item.get_global_id(0);
      for (std::uint32_t block = 0; block < C30_SEED_BLOCKS_PER_ITEM; ++block) {
        const std::uint32_t first = (work_item * C30_SEED_BLOCKS_PER_ITEM + block) * C30_EDGE_BLOCK_SIZE;
        std::uint64_t values[C30_EDGE_BLOCK_SIZE];
        DeviceSipHash state{std::uint64_t{key.k0}, std::uint64_t{key.k1}, std::uint64_t{key.k2}, std::uint64_t{key.k3}};
#pragma unroll
        for (std::uint32_t i = 0; i < C30_EDGE_BLOCK_SIZE; ++i)
          values[i] = state.template hash<4, 8>(std::uint64_t{first + i});
        const std::uint64_t last = values[C30_EDGE_BLOCK_MASK];
#pragma unroll
        for (std::uint32_t i = 0; i < C30_EDGE_BLOCK_SIZE; ++i) {
          const std::uint64_t hash = i == C30_EDGE_BLOCK_MASK ? last : values[i] ^ last;
          const std::uint32_t u = c30_u(hash);
          const std::uint32_t bucket = c30_bucket(u);
          const std::uint32_t slot = C30GlobalAtomic(counts[bucket]).fetch_add(1u);
          if (slot >= output_stride) {
            C30GlobalAtomic(*overflow).fetch_add(1u);
            continue;
          }
          const std::uint32_t output = bucket * output_stride + slot;
          c30_edge_write(output_edges, output, u, c30_v(hash));
        }
      }
    });
  });
}
#endif

// Remove degree-one endpoints and rebucket survivors using the input and output record layout. With TailRange the
// input is the paired seed's: a bucket holds input_counts edges from its front and input_tails from its back.
template <typename Edge, bool TailRange = false>
sycl::event c30_trim(sycl::queue& queue, const Edge* input_edges, std::uint32_t* input_counts,
                     const std::uint32_t input_stride, std::uint32_t* output_counts, const std::uint32_t output_stride,
                     Edge* output_edges, std::uint32_t* overflow, const std::uint32_t* input_tails = nullptr,
                     const std::uint32_t input_tile_shift = 0, const std::uint32_t output_tile_shift = 0) {
  const std::size_t local_size = MOM_C30_TRIM_LOCAL_SIZE;
  return queue.submit([&](sycl::handler& handler) {
    sycl::local_accessor<std::uint32_t, 1> counters{sycl::range<1>{C30_COUNTER_WORDS_2}, handler};
    c30_parallel_for(queue, handler,
                     sycl::nd_range<1>{sycl::range<1>{static_cast<std::size_t>(C30_BUCKET_COUNT) * local_size},
                                       sycl::range<1>{local_size}},
                     [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const std::uint32_t bucket = item.get_group(0), lane = item.get_local_id(0);
      for (std::uint32_t i = lane; i < C30_COUNTER_WORDS_2; i += local_size) counters[i] = 0;
      sycl::group_barrier(item.get_group());
      const std::uint32_t begin = bucket * input_stride;
      std::uint32_t end = begin + sycl::min(input_counts[bucket], input_stride);
      const std::uint32_t front_end = end;
      std::uint32_t tail_start = end;
      if constexpr (TailRange) {
        // Front edges [begin, front_end), back edges [tail_start, begin + stride); a bucket whose two ranges met was
        // written over and is reported as overflow.
        const std::uint32_t tail = sycl::min(input_tails[bucket], input_stride);
        if (input_counts[bucket] + tail > input_stride && lane == 0) C30GlobalAtomic(*overflow).fetch_add(1u);
        tail_start = begin + input_stride - tail;
        end = begin + input_stride;
      }
      // An index past the front range continues in the back range (identity without TailRange).
      const auto wrap = [=](const std::uint32_t i) {
        return TailRange && i >= front_end && i < tail_start ? tail_start + (i - front_end) : i;
      };
      // A tiled input is addressed through the bucket's slot.
      const auto at = [=](const std::uint32_t i) {
        return input_tile_shift ? c30_arena_index(bucket, i - begin, input_stride, input_tile_shift) : i;
      };
      for (std::uint32_t i = wrap(begin + lane); i < end; i = wrap(i + local_size))
        c30_degree_add(counters, c30_edge_u(input_edges[at(i)], bucket));
      sycl::group_barrier(item.get_group());
      // Every lane has read this bucket's count: zero it, as these counts are the next round's output counts.
      if (lane == 0) input_counts[bucket] = 0;
      for (std::uint32_t i = wrap(begin + lane); i < end; i = wrap(i + local_size)) {
        const Edge edge = input_edges[at(i)];
        const std::uint32_t u = c30_edge_u(edge, bucket);
        if (!c30_degree_two(counters, u)) continue;
        const std::uint32_t v = c30_edge_v(edge);
        const std::uint32_t next_bucket = c30_bucket(v);
        const std::uint32_t slot = C30GlobalAtomic(output_counts[next_bucket]).fetch_add(1u);
        if (slot >= output_stride) {
          C30GlobalAtomic(*overflow).fetch_add(1u);
          continue;
        }
        c30_edge_write(output_edges, c30_arena_index(next_bucket, slot, output_stride, output_tile_shift), v, u);
      }
    });
  });
}

// Trim sparse buckets with a bounded local hash table and a quadratic fallback for dense buckets.
template <typename Edge>
sycl::event c30_trim_sparse(sycl::queue& queue, const Edge* input_edges, std::uint32_t* input_counts,
                            const std::uint32_t input_stride, std::uint32_t* output_counts,
                            const std::uint32_t output_stride, Edge* output_edges, std::uint32_t* overflow) {
  constexpr std::size_t local_size = C30_SPARSE_LOCAL_SIZE;
  return queue.submit([&](sycl::handler& handler) {
    sycl::local_accessor<std::uint32_t, 1> table{sycl::range<1>{C30_SPARSE_TABLE_SIZE}, handler};
    c30_parallel_for(queue, handler,
                     sycl::nd_range<1>{sycl::range<1>{static_cast<std::size_t>(C30_BUCKET_COUNT) * local_size},
                                       sycl::range<1>{local_size}},
                     [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const std::uint32_t bucket = item.get_group(0), lane = item.get_local_id(0);
      const std::uint32_t begin = bucket * input_stride;
      const std::uint32_t count = sycl::min(input_counts[bucket], input_stride);
      const bool use_table = count <= C30_SPARSE_EDGE_CAPACITY;
      if (use_table) {
        for (std::uint32_t slot = lane; slot < C30_SPARSE_TABLE_SIZE; slot += local_size) table[slot] = 0;
      }
      sycl::group_barrier(item.get_group());
      if (use_table)
        for (std::uint32_t slot = lane; slot < count; slot += local_size)
          c30_sparse_add(table, c30_sparse_key(c30_edge_u(input_edges[begin + slot], bucket)));
      sycl::group_barrier(item.get_group());
      if (lane == 0) input_counts[bucket] = 0;
      for (std::uint32_t slot = lane; slot < count; slot += local_size) {
        const Edge edge = input_edges[begin + slot];
        const std::uint32_t u = c30_edge_u(edge, bucket);
        bool degree_two = use_table && c30_sparse_degree_two(table, c30_sparse_key(u));
        if (!use_table) {
          for (std::uint32_t other = 0; other < count; ++other) {
            if (other == slot) continue;
            if (c30_edge_u(input_edges[begin + other], bucket) == u) {
              degree_two = true;
              break;
            }
          }
        }
        if (!degree_two) continue;
        const std::uint32_t v = c30_edge_v(edge);
        const std::uint32_t next_bucket = c30_bucket(v);
        const std::uint32_t output_slot = C30GlobalAtomic(output_counts[next_bucket]).fetch_add(1u);
        if (output_slot >= output_stride) {
          C30GlobalAtomic(*overflow).fetch_add(1u);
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
                        const std::uint32_t input_stride, sycl::uint2* output_edges, std::uint32_t* output_count) {
  constexpr std::size_t local_size = 256;
  return queue.submit([&](sycl::handler& handler) {
    c30_parallel_for(queue, handler,
                     sycl::nd_range<1>{sycl::range<1>{static_cast<std::size_t>(C30_BUCKET_COUNT) * local_size},
                                       sycl::range<1>{local_size}},
                     [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const std::uint32_t bucket = item.get_group(0);
      const std::uint32_t begin = bucket * input_stride;
      const std::uint32_t count = sycl::min(input_counts[bucket], input_stride);
      for (std::uint32_t slot = item.get_local_id(0); slot < count; slot += item.get_local_range(0)) {
        const Edge edge = input_edges[begin + slot];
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
