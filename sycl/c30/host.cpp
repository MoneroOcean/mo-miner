// Host-side Cortex c30 graph, proof, and solution-hash implementation.
#include "host.h"
#include "../c29/cycle.h"
#include "../siphash.h"

#include "crypto/randomx/blake2/blake2.h"
#include "base/crypto/keccak.h"

#include <algorithm>
#include <array>
#include <vector>

namespace mom_c30::host {
namespace {

constexpr std::uint32_t kEdgeMask = (1u << kEdgeBits) - 1u, kEdgeBlockMask = 63u;

#include "../little-endian.inc"

std::uint64_t rotate_left(const std::uint64_t value, const unsigned bits) {
  return (value << bits) | (value >> (64 - bits));
}

} // namespace

// Derive the graph key from the 32-byte header and little-endian nonce using BLAKE2b-256.
SipKey graph_key(const std::array<std::uint8_t, 32>& header, const std::uint64_t nonce) {
  std::array<std::uint8_t, 40> header_nonce{};
  std::copy(header.begin(), header.end(), header_nonce.begin());
  for (unsigned i = 0; i < sizeof(nonce); ++i) header_nonce[32 + i] = static_cast<std::uint8_t>(nonce >> (i * 8));

  std::array<std::uint8_t, 32> digest{};
  if (rx_blake2b_default(digest.data(), digest.size(), header_nonce.data(), header_nonce.size()) != 0) return {};
  return {load64_le_dev(digest.data()), load64_le_dev(digest.data() + 8), load64_le_dev(digest.data() + 16),
          load64_le_dev(digest.data() + 24)};
}

Endpoints edge(const SipKey& key, const std::uint32_t nonce) {
  // Cortex's SipHash block is stateful: one state walks all 64 nonces, and every value except the
  // last is XORed with that block's final value.  It is not equivalent to two independent hashes.
  const std::uint32_t target = nonce & kEdgeBlockMask;
  const std::uint64_t first = static_cast<std::uint64_t>(nonce & ~kEdgeBlockMask);
  mom::SipHash<rotate_left> state{key.k0, key.k1, key.k2, key.k3};
  std::uint64_t selected = 0, last = 0;
  for (std::uint32_t i = 0; i <= kEdgeBlockMask; ++i) {
    last = state.hash<4, 8>(first + i);
    if (i == target) selected = last;
  }
  const std::uint64_t value = target == kEdgeBlockMask ? last : selected ^ last;
  return {static_cast<std::uint32_t>(value) & kEdgeMask, static_cast<std::uint32_t>(value >> 32) & kEdgeMask};
}

// Regenerate sorted in-range nonces and require one unbranched 42-edge bipartite cycle.
bool verify(const SipKey& key, const std::array<std::uint32_t, kProofSize>& edges) {
  std::array<std::uint32_t, 2 * kProofSize> endpoints{};
  std::uint32_t xor_u = 0, xor_v = 0;

  for (unsigned i = 0; i < kProofSize; ++i) {
    if (edges[i] > kEdgeMask || (i && edges[i] <= edges[i - 1])) return false;
    const Endpoints pair = edge(key, edges[i]);
    endpoints[2 * i] = pair.u;
    endpoints[2 * i + 1] = pair.v;
    xor_u ^= pair.u;
    xor_v ^= pair.v;
  }
  if (xor_u || xor_v) return false;

  unsigned length = 0, current = 0;
  do {
    unsigned match = current;
    for (unsigned i = current; (i = (i + 2) % (2 * kProofSize)) != current;) {
      if (endpoints[i] == endpoints[current]) {
        if (match != current) return false;
        match = i;
      }
    }
    if (match == current) return false;
    current = match ^ 1;
    ++length;
  } while (current != 0);
  return length == kProofSize;
}

// Hash the sorted proof's big-endian 32-bit nonces with Cortex's Keccak encoding.
std::array<std::uint8_t, 32> solution_hash(const std::array<std::uint32_t, kProofSize>& edges) {
  std::array<std::uint8_t, kProofSize * sizeof(std::uint32_t)> bytes{};
  for (unsigned i = 0; i < kProofSize; ++i) {
    for (unsigned byte = 0; byte < sizeof(std::uint32_t); ++byte)
      bytes[4 * i + byte] = static_cast<std::uint8_t>(edges[i] >> (8 * (3 - byte)));
  }
  std::array<std::uint8_t, 32> digest{};
  xmrig::keccak(bytes.data(), bytes.size(), digest.data(), digest.size());
  return digest;
}

// Return the first 42-edge cycle within the bounded host handoff: the cycle that the earliest edge closes with the
// forest of the edges before it, as the bipartite-forest walk with path reversal found it. A union-find over dense
// per-side vertex ids builds that forest in one pass; then only the few edges that join a tree to itself are followed,
// each by a search of the forest from one end for the other, bounded at the 41 edges a 42-cycle leaves. The trimmed
// graphs are long paths (Arc A770, 256 trim rounds: about 70 k edges, 70 k vertices, a handful of cycles), where the
// forest walk ran the paths again for every edge (the card idled 17-19 ms per graph).
//
// The search runs on the 2-core (mom_c29::peel_to_core), in the handoff's order: a tree hanging from the core meets it
// at one vertex, so it never joins two vertices of the core, lies on no forest path between them and closes no cycle.
// The result is that of the whole handoff, whatever number of trim rounds came before it.
std::optional<std::array<Endpoints, kProofSize>> find_cycle(const std::vector<Endpoints>& trimmed_edges) {
  if (trimmed_edges.size() > (1u << 22)) return std::nullopt;
  // One per worker thread: fresh pages for a million edges cost more than the peel itself (see PeelScratch).
  thread_local mom_c29::PeelScratch scratch;
  const std::vector<Endpoints> edges = mom_c29::peel_to_core(trimmed_edges, scratch);
  // Open addressing on one word per slot: (side<<31 | value) + 1 in the high half (zero marks an empty slot), the
  // dense id in the low half; at most a quarter full.
  std::size_t slots = 64;
  unsigned shift = 58; // 64 - log2(slots)
  while (slots < 4 * edges.size()) {
    slots <<= 1;
    --shift;
  }
  std::vector<std::uint64_t> table(slots);
  std::vector<std::uint32_t> raw;
  raw.reserve(2 * edges.size());
  const auto intern = [&](const std::uint64_t side, const std::uint32_t value) {
    const std::uint64_t key = (side << 31 | value) + 1;
    std::size_t slot = static_cast<std::size_t>((key * 0x9e3779b97f4a7c15ull) >> shift);
    while (table[slot] && table[slot] >> 32 != key) slot = (slot + 1) & (slots - 1);
    if (!table[slot]) {
      table[slot] = key << 32 | raw.size();
      raw.push_back(value);
    }
    return static_cast<std::uint32_t>(table[slot]);
  };
  std::vector<std::array<std::uint32_t, 2>> dense(edges.size());
  for (std::size_t i = 0; i < edges.size(); ++i) dense[i] = {intern(0, edges[i].u), intern(1, edges[i].v)};

  const std::uint32_t vertices = static_cast<std::uint32_t>(raw.size());
  std::vector<std::uint32_t> root(vertices);
  for (std::uint32_t i = 0; i < vertices; ++i) root[i] = i;
  const auto find = [&](std::uint32_t x) {
    while (root[x] != x) x = root[x] = root[root[x]];
    return x;
  };
  std::vector<std::uint8_t> in_forest(edges.size());
  std::vector<std::uint32_t> start(vertices + 1), closing;
  for (std::size_t e = 0; e < edges.size(); ++e) {
    const std::uint32_t a = find(dense[e][0]), b = find(dense[e][1]);
    if (a == b) {
      closing.push_back(static_cast<std::uint32_t>(e));
      continue;
    }
    root[a] = b;
    in_forest[e] = 1;
    ++start[dense[e][0] + 1];
    ++start[dense[e][1] + 1];
  }
  if (closing.empty()) return std::nullopt;
  // The forest's adjacency lists.
  for (std::uint32_t i = 0; i < vertices; ++i) start[i + 1] += start[i];
  std::vector<std::uint32_t> fill(start.begin(), start.end() - 1), adjacent(start[vertices]);
  for (std::size_t e = 0; e < edges.size(); ++e) {
    if (!in_forest[e]) continue;
    adjacent[fill[dense[e][0]]++] = dense[e][1];
    adjacent[fill[dense[e][1]]++] = dense[e][0];
  }
  // A forest path is unique, so a breadth-first search from u finds v at exactly its distance.
  constexpr std::uint32_t kNone = ~0u;
  std::vector<std::uint32_t> from(vertices, kNone), frontier, following, touched;
  for (const std::uint32_t e : closing) {
    const std::uint32_t u = dense[e][0], v = dense[e][1];
    for (const std::uint32_t x : touched) from[x] = kNone;
    touched.assign(1, u);
    from[u] = u;
    frontier.assign(1, u);
    unsigned distance = 0;
    while (from[v] == kNone && !frontier.empty() && distance < kProofSize - 1) {
      following.clear();
      for (const std::uint32_t x : frontier)
        for (std::uint32_t i = start[x]; i < start[x + 1]; ++i) {
          const std::uint32_t y = adjacent[i];
          if (from[y] != kNone) continue;
          from[y] = x;
          touched.push_back(y);
          following.push_back(y);
        }
      frontier.swap(following);
      ++distance;
    }
    if (from[v] == kNone || distance != kProofSize - 1) continue;
    // The closing edge, then the path back from v (v's side) to u, each edge as (u side, v side).
    std::array<Endpoints, kProofSize> cycle{};
    cycle[0] = edges[e];
    for (std::uint32_t i = 1, x = v; i < kProofSize; x = from[x], ++i)
      cycle[i] = i & 1u ? Endpoints{raw[from[x]], raw[x]} : Endpoints{raw[x], raw[from[x]]};
    return cycle;
  }
  return std::nullopt;
}

} // namespace mom_c30::host
