// C30's seed and dense trim rounds (sycl/c30/device.inc: c30_seed, c30_trim, c30_arena_index, c30_counter) on host
// work-groups, at 2^18 edges in 16 buckets and the production trim work-group of 512. Round 0 trims the seeded graph
// and round 1 trims round 0's output; each must match a host reference edge for edge: an edge survives a round iff
// another edge of its input shares its first endpoint, and moves reversed into the bucket of its second. So every edge
// of a bucket is read exactly once, however little room is left past its last edge (none, one slot, a work group less
// one, or plenty), in bucket-major, odd-pitched and tiled arenas, with 8- and 6-byte edges and with the wide seed's
// 8-byte seed arena ahead of 6-byte trims (round 0 on C30WideEdge); no kernel writes outside
// its buckets' slots, a trim round zeroes its input counts, and no word between spaced bucket counters changes. A seed
// with less room than its fullest bucket must count each dropped edge as overflow, a trim round tag its spill in
// C30_TRIM_SPILL instead. Built with MOM_C30_INTEL_LARGE_GRF,
// the Intel worker's kernels space their counters for real, and Battlemage's and Alchemist's shapes run end to end
// from c30_seed_registers; other builds must ignore the spacing. Built with MOM_SYCL_ADAPTIVECPP_CUDA, the NVIDIA seed
// c30_seed_staggered runs on host warps of 32 threads that meet for every sub-group shuffle.
#include <unistd.h>
#include <bit>
#include <optional>

#include "host-sycl.h"

// lib-internal.h's 64-bit shuffle: every lane of the warp must call it, as on the device.
inline uint64_t mom_select_from_group(const sycl::sub_group& group, const uint64_t value, const uint32_t lane) {
  return sycl::select_from_group(group, value, lane);
}
inline bool mom_is_cuda(const sycl::device&) { return true; }

// The Intel worker's device tests (lib-internal.h) for the device modelled here, a Linux Battlemage, and the
// production mom_env_flag: MOM_C30_SIMD16 picks the kernel wrapper, whose sub-group size attribute the host ignores.
inline bool mom_is_bmg_g21(const sycl::device&) { return true; }
inline bool mom_is_linux_alchemist(const sycl::device&) { return false; }
#include "c30_env_flag.inc"
#if (defined(MOM_C30_INTEL_LARGE_GRF) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)) && defined(__clang__)
#pragma clang diagnostic ignored "-Wunknown-attributes"
#elif defined(MOM_C30_INTEL_LARGE_GRF) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
#pragma GCC diagnostic ignored_attributes "sycl::reqd_sub_group_size"
#endif

#define MOM_SYCL_KERNEL_ARGS_RESTRICT
#include "../../sycl/siphash.h"

// lib-internal.h's DeviceSipHash with a host rotate in place of the device builtin.
inline uint64_t device_rotate(const uint64_t x, const uint64_t n) { return std::rotl(x, static_cast<int>(n)); }
using DeviceSipHash = mom::SipHash<device_rotate>;

// types.h's graph size reduced to 2^18 edges, so that every work-item of a launch runs on a host thread.
namespace mom_c30 {
inline constexpr unsigned kEdgeBits = 18, kProofSize = 42;
namespace host {
// Production SipKey and Endpoints from host.h.
#include "c30_sip_key.inc"
#include "c30_endpoints.inc"
namespace {
constexpr uint32_t kEdgeMask = (1u << kEdgeBits) - 1u, kEdgeBlockMask = 63u;
// Production rotate_left and edge() from host.cpp: the reference graph.
#include "c30_host_edge.inc"
} // namespace
} // namespace host
} // namespace mom_c30

#define MOM_C30_BUCKET_BITS 4
// Production sycl/c30/device.inc from its start through c30_trim.
#include "c30_device.inc"

namespace {
constexpr uint32_t kEdges = 1u << mom_c30::kEdgeBits, kBucketMask = C30_BUCKET_COUNT - 1u;
static_assert(C30_BUCKET_COUNT == 16 && MOM_C30_TRIM_LOCAL_SIZE == 512);

const mom_c30::host::SipKey key{0x0123456789abcdefull, 0xfedcba9876543210ull, 0x0f1e2d3c4b5a6978ull,
                                0x8796a5b4c3d2e1f0ull};

// A round's edges per bucket of their first endpoint, each as first << 32 | second, sorted.
using Graph = std::vector<std::vector<uint64_t>>;

uint64_t pack(const uint32_t first, const uint32_t second) { return uint64_t(first) << 32 | second; }

// The seeded graph from blocks of 64 nonces, spot-checked against host.cpp's per-nonce edge().
Graph reference_seed() {
  Graph graph(C30_BUCKET_COUNT);
  for (uint32_t first = 0; first < kEdges; first += C30_EDGE_BLOCK_SIZE) {
    mom::SipHash<mom_c30::host::rotate_left> state{key.k0, key.k1, key.k2, key.k3};
    uint64_t values[C30_EDGE_BLOCK_SIZE];
    for (uint32_t i = 0; i < C30_EDGE_BLOCK_SIZE; ++i) values[i] = state.hash<4, 8>(first + i);
    for (uint32_t i = 0; i < C30_EDGE_BLOCK_SIZE; ++i) {
      const uint64_t value = i == C30_EDGE_BLOCK_MASK ? values[i] : values[i] ^ values[C30_EDGE_BLOCK_MASK];
      const uint32_t u = uint32_t(value) & C30_EDGE_MASK;
      const uint32_t v = uint32_t(value >> 32) & C30_EDGE_MASK;
      if ((first / C30_EDGE_BLOCK_SIZE) % 257 == 0) {
        const mom_c30::host::Endpoints expected = mom_c30::host::edge(key, first + i);
        if (expected.u != u || expected.v != v) host::fail("the reference graph disagrees with host.cpp's edge()");
      }
      graph[u & kBucketMask].push_back(pack(u, v));
    }
  }
  for (auto& bucket : graph) std::sort(bucket.begin(), bucket.end());
  return graph;
}

// Count endpoint degrees directly. A folded round counts all endpoints sharing a folded slot as one vertex.
// Surviving edges move, reversed, to the bucket of their second endpoint.
Graph reference_trim(const Graph& input, const uint32_t fold = 0) {
  constexpr unsigned bits = mom_c30::kEdgeBits - C30_BUCKET_BITS;
  const auto slot = [=](uint64_t edge) {
    const auto first = uint32_t(edge >> 32) >> C30_BUCKET_BITS;
    return fold ? (first * fold) >> (32 - bits + 3) : first;
  };
  Graph output(C30_BUCKET_COUNT);
  for (const auto& bucket : input) {
    std::vector<unsigned> degree(1u << bits);
    for (auto edge : bucket) ++degree[slot(edge)];
    for (auto edge : bucket) {
      if (degree[slot(edge)] < 2) continue;
      const uint32_t first = uint32_t(edge >> 32), second = uint32_t(edge);
      output[second & kBucketMask].push_back(pack(second, first));
    }
  }
  for (auto& bucket : output) std::sort(bucket.begin(), bucket.end());
  return output;
}

uint32_t max_fill(const Graph& graph) {
  size_t fill = 0;
  for (const auto& bucket : graph) fill = std::max(fill, bucket.size());
  return uint32_t(fill);
}

// Room past the fullest bucket of an arena: `free` slots, rounded up to whole tiles of 2^tile_shift slots. With `odd`,
// a bucket-major pitch is made odd, and a tiled arena passes the kernels a slot limit one below its whole tiles.
struct Room {
  uint32_t free, tile_shift;
  bool odd;
};

constexpr Room full{0, 0, false}, odd{0, 0, true}, tiles8{0, 8, false}, tiles10{0, 10, false};
constexpr Room odd_tiles8{0, 8, true}, odd_tiles10{0, 10, true}, one_free{1, 0, false}, roomy{4096, 0, false};
constexpr Room tiles6{0, 6, false};
constexpr Room group_less_one{MOM_C30_TRIM_LOCAL_SIZE - 1u, 0, false};

// An arena as the kernels see it: their stride argument (the slot limit), the tile shift and its size in edges.
struct Layout {
  uint32_t limit, tile_shift;
  size_t slots;
};

Layout layout(const uint32_t fill, const Room room) {
  if (!room.tile_shift) {
    const uint32_t pitch = (fill + room.free) | (room.odd ? 1u : 0u);
    return {pitch, 0, size_t{C30_BUCKET_COUNT} * pitch};
  }
  const uint32_t tile = 1u << room.tile_shift, below = room.odd ? 1u : 0u;
  const uint32_t pitch = (fill + room.free + below + tile - 1u) / tile * tile;
  return {pitch - below, room.tile_shift, size_t{C30_BUCKET_COUNT} * pitch};
}

// The slot's arena index, written from the layout c30_arena_index documents: tiles of all buckets in turn.
size_t slot_index(const Layout& layout, const uint32_t bucket, const uint32_t slot) {
  if (!layout.tile_shift) return size_t{bucket} * layout.limit + slot;
  const uint32_t tile_mask = (1u << layout.tile_shift) - 1u;
  return ((size_t{slot >> layout.tile_shift} * C30_BUCKET_COUNT + bucket) << layout.tile_shift) + (slot & tile_mask);
}

// An arena with guard slots past its end; every slot starts as a byte pattern no kernel writes.
template <typename Edge> struct Arena {
  static constexpr size_t guard = 1024;
  explicit Arena(const Layout& arena_layout) : layout(arena_layout), edges(arena_layout.slots + guard) {
    std::memset(static_cast<void*>(edges.data()), 0xa5, edges.size() * sizeof(Edge));
  }
  Layout layout;
  std::vector<Edge> edges;
};

// The edges below each bucket's count, as stored; no slot outside them may have changed.
template <typename Edge>
Graph read(const std::string& stage, const Arena<Edge>& arena, const std::vector<uint32_t>& counts) {
  Graph graph(C30_BUCKET_COUNT);
  std::vector<bool> written(arena.edges.size());
  for (uint32_t bucket = 0; bucket < C30_BUCKET_COUNT; ++bucket) {
    for (uint32_t slot = 0; slot < std::min(counts[bucket], arena.layout.limit); ++slot) {
      const size_t index = slot_index(arena.layout, bucket, slot);
      if (index >= arena.layout.slots) host::fail(stage + ": a bucket slot lies past its arena");
      written[index] = true;
      const Edge edge = arena.edges[index];
      graph[bucket].push_back(pack(c30_edge_u(edge, bucket), c30_edge_v(edge)));
    }
    std::sort(graph[bucket].begin(), graph[bucket].end());
  }
  Edge pattern;
  std::memset(static_cast<void*>(&pattern), 0xa5, sizeof(Edge));
  for (size_t index = 0; index < arena.edges.size(); ++index)
    if (!written[index] && std::memcmp(&arena.edges[index], &pattern, sizeof(Edge)) != 0)
      host::fail(stage + ": a kernel wrote outside its buckets' slots");
  return graph;
}

// The bucket counts of a count array whose counters lie `stride` words apart, found through c30_counter; every other
// word must still be zero, as the solver sums them all.
std::vector<uint32_t> bucket_counts(const std::string& stage, const std::vector<uint32_t>& words,
                                    const uint32_t stride) {
  std::vector<uint32_t> counts(C30_BUCKET_COUNT);
  std::vector<bool> counter(words.size());
  for (uint32_t bucket = 0; bucket < C30_BUCKET_COUNT; ++bucket) {
    const uint32_t index = c30_counter(bucket, stride);
    if (index >= words.size()) host::fail(stage + ": a bucket counter lies past its count array");
    counter[index] = true;
    counts[bucket] = words[index];
  }
  for (size_t index = 0; index < words.size(); ++index)
    if (!counter[index] && words[index]) host::fail(stage + ": a word between the bucket counters changed");
  return counts;
}

// A kernel's buckets must hold exactly the reference's edges, and their counts its sizes.
template <typename Edge>
void check(const std::string& stage, const Arena<Edge>& arena, const std::vector<uint32_t>& words,
           const uint32_t count_stride, const Graph& expected) {
  const std::vector<uint32_t> counts = bucket_counts(stage, words, count_stride);
  for (uint32_t bucket = 0; bucket < C30_BUCKET_COUNT; ++bucket)
    if (counts[bucket] != expected[bucket].size()) host::fail(stage + ": a bucket count differs from the reference");
  if (read(stage, arena, counts) != expected) host::fail(stage + ": a bucket's edges differ from the reference");
}

// A trim round zeroes its input counts, which the solver hands to the next round as its output counts.
void check_zeroed(const std::string& stage, const std::vector<uint32_t>& words) {
  if (std::any_of(words.begin(), words.end(), [](const uint32_t word) { return word != 0; }))
    host::fail(stage + ": an input count was not zeroed");
}

// Arenas of the seed and of the two trim rounds' outputs (round 1 reads round 0's output in its layout), the words
// from one bucket counter to the next, and the seed kernel: c30_seed_registers is the Intel worker's alone,
// c30_seed_staggered the AdaptiveCpp CUDA worker's.
enum class Seed { shared, registers, staggered };
struct Case {
  const char* name;
  Room seed, round0, round1;
  uint32_t count_stride;
  Seed kernel;
};

// The seed kernel a case names, into an arena of `limit` slots per bucket.
template <typename Edge>
void seed(const Seed kernel, const std::string& name, uint32_t* counts, const uint32_t limit, Edge* edges,
          uint32_t* overflow, const uint32_t tile_shift, const uint32_t count_stride) {
  sycl::queue queue;
  if (kernel == Seed::registers) {
#if defined(MOM_C30_INTEL_LARGE_GRF)
    c30_seed_registers(queue, key, counts, limit, edges, overflow, tile_shift, count_stride);
#else
    host::fail(name + ": c30_seed_registers is the Intel worker's");
#endif
  } else if (kernel == Seed::staggered) {
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    c30_seed_staggered(queue, key, counts, limit, edges, overflow, tile_shift, count_stride);
#else
    host::fail(name + ": c30_seed_staggered is the AdaptiveCpp CUDA worker's");
#endif
  } else {
    c30_seed(queue, key, counts, limit, edges, overflow, tile_shift, count_stride);
  }
}

struct Reference {
  Graph rounds[3]; // seeded, after round 0, after round 1
};

// A seed of another edge size than the trims' is the wide seed: round 0 reads it and writes its output as C30WideEdge.
template <typename SeedEdge, typename Edge = SeedEdge>
void run(const Case& test, const Reference& reference, const std::string& edge_name, uint32_t fold = 0) {
  const std::string name = std::string(test.name) + ", " + edge_name;
  Graph folded;
  if (fold) {
    folded = reference_trim(reference.rounds[1], fold);
    if (folded == reference.rounds[2] || (fold == 1u && max_fill(folded) <= max_fill(reference.rounds[2])))
      host::fail(name + ": the reference does not tell folded from plain counting");
  }
  const Graph& expected = fold ? folded : reference.rounds[2];
  Arena<SeedEdge> seeded(layout(max_fill(reference.rounds[0]), test.seed));
  Arena<Edge> first(layout(max_fill(reference.rounds[1]), test.round0));
  Arena<Edge> second(layout(max_fill(expected), test.round1));
  // The trim rounds swap the two count arrays as the solver does.
  const size_t count_words = size_t{C30_BUCKET_COUNT} * test.count_stride;
  std::vector<uint32_t> counts[2]{std::vector<uint32_t>(count_words), std::vector<uint32_t>(count_words)};
  uint32_t overflow = 0;
  sycl::queue queue;
  seed(test.kernel, name, counts[0].data(), seeded.layout.limit, seeded.edges.data(), &overflow,
       seeded.layout.tile_shift, test.count_stride);
  check(name + ", seed", seeded, counts[0], test.count_stride, reference.rounds[0]);
  const auto round0 = [&](const auto* const input, auto* const output) {
    c30_trim(queue, input, counts[0].data(), seeded.layout.limit, counts[1].data(), first.layout.limit, output,
             &overflow, seeded.layout.tile_shift, first.layout.tile_shift, test.count_stride);
  };
  if constexpr (std::is_same_v<SeedEdge, Edge>) round0(seeded.edges.data(), first.edges.data());
  else
    round0(reinterpret_cast<const C30WideEdge*>(seeded.edges.data()),
           reinterpret_cast<C30WideEdge*>(first.edges.data()));
  check_zeroed(name + ", round 0", counts[0]);
  check(name + ", round 0", first, counts[1], test.count_stride, reference.rounds[1]);
  c30_trim(queue, first.edges.data(), counts[1].data(), first.layout.limit, counts[0].data(), second.layout.limit,
           second.edges.data(), &overflow, first.layout.tile_shift, second.layout.tile_shift, test.count_stride, fold);
  check_zeroed(name + ", round 1", counts[1]);
  check(name + ", round 1", second, counts[0], test.count_stride, expected);
  if (overflow) host::fail(name + ": overflow flagged");
}

// A seed one slot short of its fullest bucket counts each dropped edge and keeps the rest within the buckets' slots.
void check_seed_overflow(const Graph& seeded, const Seed kernel) {
  Arena<sycl::uint2> arena(layout(max_fill(seeded) - 1u, Room{0, 0, false}));
  std::vector<uint32_t> counts(C30_BUCKET_COUNT);
  uint32_t overflow = 0, dropped = 0;
  seed(kernel, "seed overflow", counts.data(), arena.layout.limit, arena.edges.data(), &overflow, 0, 1);
  const Graph kept = read("seed overflow", arena, counts);
  for (uint32_t bucket = 0; bucket < C30_BUCKET_COUNT; ++bucket) {
    const auto fill = uint32_t(seeded[bucket].size());
    if (counts[bucket] != fill) host::fail("seed overflow: a bucket count differs from the reference");
    dropped += fill - std::min(fill, arena.layout.limit);
    if (kept[bucket].size() != std::min(fill, arena.layout.limit) ||
        !std::includes(seeded[bucket].begin(), seeded[bucket].end(), kept[bucket].begin(), kept[bucket].end()))
      host::fail("seed overflow: a bucket holds other edges than the reference's");
  }
  if (dropped == 0 || overflow != dropped) host::fail("seed overflow: the dropped edges were not counted");
}

// A trim round tags its spill instead of counting the dropped edges.
void check_trim_spill() {
  // Two edges of bucket 0 share their first endpoint, so both survive into bucket 0, which has room for one.
  Arena<sycl::uint2> input({2, 0, 2u * C30_BUCKET_COUNT}), output({1, 0, C30_BUCKET_COUNT});
  c30_edge_write(input.edges.data(), 0, 0, 0);
  c30_edge_write(input.edges.data(), 1, 0, C30_BUCKET_COUNT);
  uint32_t input_counts[C30_BUCKET_COUNT]{2}, output_counts[C30_BUCKET_COUNT]{}, overflow = 0;
  sycl::queue queue;
  c30_trim(queue, input.edges.data(), input_counts, 2, output_counts, 1, output.edges.data(), &overflow);
  if (overflow != 0x80000000u) host::fail("trim spill: the spill was not tagged");
}

#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
// NVIDIA's grouped layout (c30.cpp, DeviceMemory::grouped_seed): the staggered seed writes the low group's buckets to
// one arena and the high group's to the end of the other, each in tiles of only its own buckets. Round 0 drains the
// high group into that second arena below the group's records, then the low group with the same output counts, and
// round 1 trims the result. The drain's limit is as tight as its fullest bucket, with the high group right after it.
void check_grouped(const Reference& reference, const uint32_t tile_shift) {
  constexpr uint32_t low = C30_BUCKET_COUNT / 8u * 5u, high = C30_BUCKET_COUNT - low;
  const std::string name = "grouped, tiles of 2^" + std::to_string(tile_shift);
  const uint32_t tile = 1u << tile_shift;
  const auto whole = [&](const size_t slots) { return uint32_t((slots + tile - 1u) / tile * tile); };
  Graph high_seed(C30_BUCKET_COUNT);
  for (uint32_t bucket = low; bucket < C30_BUCKET_COUNT; ++bucket) high_seed[bucket] = reference.rounds[0][bucket];
  const uint32_t seed_limit = whole(max_fill(reference.rounds[0]));
  const uint32_t drain_limit = whole(max_fill(reference_trim(high_seed)));
  const uint32_t output_limit = whole(max_fill(reference.rounds[1]));
  const size_t offset = size_t{C30_BUCKET_COUNT} * drain_limit;
  std::vector<sycl::uint2> seeded(size_t{low} * seed_limit);
  Arena<sycl::uint2> first({output_limit, tile_shift,
                            std::max(size_t{C30_BUCKET_COUNT} * output_limit, offset + size_t{high} * seed_limit)});
  Arena<sycl::uint2> second(layout(max_fill(reference.rounds[2]), Room{0, tile_shift, false}));
  std::vector<uint32_t> counts[2]{std::vector<uint32_t>(C30_BUCKET_COUNT), std::vector<uint32_t>(C30_BUCKET_COUNT)};
  uint32_t overflow = 0;
  sycl::queue queue;
  using LowEdge = C30GroupEdge<0, low>;
  using HighEdge = C30GroupEdge<low, high>;
  auto* const low_edges = reinterpret_cast<LowEdge*>(seeded.data());
  auto* const high_edges = reinterpret_cast<HighEdge*>(first.edges.data() + offset);
  c30_seed_staggered(queue, key, counts[0].data(), seed_limit, low_edges, &overflow, tile_shift, 1, high_edges);
  Graph graph(C30_BUCKET_COUNT);
  for (uint32_t bucket = 0; bucket < C30_BUCKET_COUNT; ++bucket) {
    const bool upper = bucket >= low;
    if (counts[0][bucket] > seed_limit) host::fail(name + ": grouped seed count exceeds its bucket");
    for (uint32_t slot = 0; slot < counts[0][bucket]; ++slot) {
      const uint32_t index =
          c30_group_index(upper ? bucket - low : bucket, slot, seed_limit, tile_shift, upper ? high : low);
      if (index >= (upper ? high : low) * seed_limit) host::fail(name + ": grouped slot outside its arena");
      const sycl::uint2 edge = upper ? first.edges[offset + index] : seeded[index];
      graph[bucket].push_back(pack(edge.x(), edge.y()));
    }
    std::sort(graph[bucket].begin(), graph[bucket].end());
  }
  if (graph != reference.rounds[0]) host::fail(name + ", seed: a bucket's edges differ from the reference");
  c30_trim(queue, high_edges, counts[0].data(), seed_limit, counts[1].data(), drain_limit,
           reinterpret_cast<HighEdge*>(first.edges.data()), &overflow, tile_shift, tile_shift);
  // The high group's records are spent: mark their slots unwritten again for the arena's final check.
  std::memset(static_cast<void*>(first.edges.data() + offset), 0xa5, size_t{high} * seed_limit * sizeof(sycl::uint2));
  c30_trim(queue, low_edges, counts[0].data(), seed_limit, counts[1].data(), output_limit,
           reinterpret_cast<LowEdge*>(first.edges.data()), &overflow, tile_shift, tile_shift);
  check_zeroed(name + ", round 0", counts[0]);
  check(name + ", round 0", first, counts[1], 1, reference.rounds[1]);
  c30_trim(queue, first.edges.data(), counts[1].data(), output_limit, counts[0].data(), second.layout.limit,
           second.edges.data(), &overflow, tile_shift, tile_shift);
  check(name + ", round 1", second, counts[0], 1, reference.rounds[2]);
  if (overflow) host::fail(name + ": overflow flagged");
}
#endif
} // namespace

int main() {
  alarm(300); // a lane that skips a barrier would otherwise hang the suite
  Reference reference;
  reference.rounds[0] = reference_seed();
  reference.rounds[1] = reference_trim(reference.rounds[0]);
  reference.rounds[2] = reference_trim(reference.rounds[1]);
#if defined(MOM_C30_INTEL_LARGE_GRF)
  // The Intel worker spaces the counters for real (c30_counter); the walk itself is the default build's to cover.
  // Both device classes seed with c30_seed_registers, trim into tiles of 2^10 below an odd slot limit and leave their
  // last dense round bucket-major at an odd pitch, with their counters 4 words apart: Battlemage seeds bucket-major
  // at an odd pitch, Alchemist in tiles of 2^10.
  const Case cases[] = {
      {"bucket-major, full, counters 4 apart", full, full, full, 4, Seed::shared},
      {"Battlemage", odd, odd_tiles10, odd, 4, Seed::registers},
      {"Alchemist", tiles10, odd_tiles10, odd, 4, Seed::registers},
  };
  const Seed overflow_seed = Seed::shared;
#elif defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  // The NVIDIA shape (tiles of 2^6 everywhere) and edge cases of room from the staggered seed, and the shared seed it
  // falls back to.
  const Case cases[] = {
      {"NVIDIA, staggered seed", tiles6, tiles6, tiles6, 1, Seed::staggered},
      {"bucket-major, full, staggered seed", full, full, full, 1, Seed::staggered},
      {"bucket-major, one free slot, staggered seed", one_free, one_free, one_free, 1, Seed::staggered},
      {"tiled 2^8, odd limits, staggered seed", tiles8, odd_tiles8, odd, 1, Seed::staggered},
      {"NVIDIA, shared seed", tiles6, tiles6, tiles6, 1, Seed::shared},
  };
  const Seed overflow_seed = Seed::staggered;
#else
  // Tiled cases follow the solver's device classes: AMD seeds in tiles of 2^8, trims into tiles below an odd slot
  // limit and leaves its last dense round bucket-major at an odd pitch; Alchemist tiles everything in 2^10 slots.
  // Other workers ignore a counter spacing.
  const Case cases[] = {
      {"bucket-major, full", full, full, full, 1, Seed::shared},
      {"bucket-major, one free slot", one_free, one_free, one_free, 1, Seed::shared},
      {"bucket-major, a work group less one free", group_less_one, group_less_one, group_less_one, 1, Seed::shared},
      {"bucket-major, roomy", roomy, roomy, roomy, 1, Seed::shared},
      {"bucket-major, odd pitch, counters 4 apart", odd, odd, odd, 4, Seed::shared},
      {"tiled 2^8, odd limits", tiles8, odd_tiles8, odd, 1, Seed::shared},
      {"tiled 2^10, counters 4 apart", tiles10, tiles10, tiles10, 4, Seed::shared},
  };
  const Seed overflow_seed = Seed::shared;
#endif
  for (const Case& test : cases) {
    run<sycl::uint2>(test, reference, "8-byte edges");
    run<C30PackedEdge>(test, reference, "6-byte edges");
    run<sycl::uint2, C30PackedEdge>(test, reference, "8-byte seed, 6-byte trims");
  }
  check_seed_overflow(reference.rounds[0], overflow_seed);
  // The multiplier 1 folds 2^9 endpoints together. The solver's first multiplier leaves far fewer edges.
  for (const uint32_t fold : {1u, 0x9e3779b1u + 4u * 16u * 0x7feb352du})
    run<sycl::uint2>({"folded round 1", full, full, full, 1, Seed::shared}, reference,
                     "multiplier " + std::to_string(fold), fold);
  check_trim_spill();
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  for (const uint32_t tile_shift : {6u, 10u}) check_grouped(reference, tile_shift);
#endif
  std::puts("C30 seed and dense trim rounds: PASS");
}
