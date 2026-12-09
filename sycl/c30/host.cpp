// Host-side Cortex c30 graph, proof, and solution-hash implementation.
#include "host.h"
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

constexpr std::uint32_t kNoParent = ~0u;

// Follow the forest's parent links from `start` (dense vertex ids) with a bounded walk.
void create_path(const std::vector<std::uint32_t>& parent, const std::uint32_t start, std::vector<std::uint32_t>& path) {
  path.clear();
  path.push_back(start);
  while (path.size() < 8192 && parent[path.back()] != kNoParent) path.push_back(parent[path.back()]);
}

// Reverse a nonempty forest path so its first vertex becomes the root.
void reverse_path(std::vector<std::uint32_t>& parent, const std::vector<std::uint32_t>& path) {
  for (std::size_t i = path.size() - 1; i > 0; --i) {
    parent[path[i - 1]] = kNoParent;
    parent[path[i]] = path[i - 1];
  }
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

// Maintain a bipartite forest and return the first 42-edge cycle within the bounded host handoff. The forest runs on
// dense per-side vertex ids (one hashing pass) instead of hash-map lookups on every path step: the host search used to
// keep the GPU idle for 10-20 ms per graph.
std::optional<std::array<Endpoints, kProofSize>> find_cycle(const std::vector<Endpoints>& edges) {
  if (edges.size() > (1u << 22)) return std::nullopt;
  // Open addressing over side<<32|raw keys, stored +1 so that zero marks an empty slot; at most half full.
  std::size_t slots = 64;
  unsigned shift = 58; // 64 - log2(slots)
  while (slots < 4 * edges.size()) {
    slots <<= 1;
    --shift;
  }
  std::vector<std::uint64_t> keys(slots);
  std::vector<std::uint32_t> ids(slots), raw;
  raw.reserve(2 * edges.size());
  const auto intern = [&](const std::uint64_t side, const std::uint32_t value) {
    const std::uint64_t key = (side << 32 | value) + 1;
    std::size_t slot = static_cast<std::size_t>((key * 0x9e3779b97f4a7c15ull) >> shift);
    while (keys[slot] && keys[slot] != key) slot = (slot + 1) & (slots - 1);
    if (!keys[slot]) {
      keys[slot] = key;
      ids[slot] = static_cast<std::uint32_t>(raw.size());
      raw.push_back(value);
    }
    return ids[slot];
  };
  std::vector<std::array<std::uint32_t, 2>> dense(edges.size());
  for (std::size_t i = 0; i < edges.size(); ++i) dense[i] = {intern(0, edges[i].u), intern(1, edges[i].v)};

  std::vector<std::uint32_t> parent(raw.size(), kNoParent), path_u, path_v;
  path_u.reserve(64);
  path_v.reserve(64);
  for (std::size_t e = 0; e < edges.size(); ++e) {
    const std::uint32_t u = dense[e][0], v = dense[e][1];
    if (parent[u] == v || parent[v] == u) continue;
    create_path(parent, u, path_u);
    create_path(parent, v, path_v);
    // Paths into one tree meet at their first common vertex, which sits at opposite parities of the two paths.
    std::size_t join_u = path_u.size(), join_v = path_v.size();
    for (std::size_t i = 0; i < path_u.size() && join_u == path_u.size(); ++i)
      for (std::size_t j = 1u - (i & 1u); j < path_v.size(); j += 2u)
        if (path_v[j] == path_u[i]) {
          join_u = i;
          join_v = j;
          break;
        }
    if (join_u != path_u.size()) {
      if (1 + join_u + join_v != kProofSize) continue;
      std::array<Endpoints, kProofSize> cycle{};
      std::size_t output = 0;
      cycle[output++] = edges[e];
      for (std::size_t i = 0; i < join_u; ++i)
        cycle[output++] = i & 1u ? Endpoints{raw[path_u[i + 1]], raw[path_u[i]]} : Endpoints{raw[path_u[i]], raw[path_u[i + 1]]};
      for (std::size_t i = 0; i < join_v; ++i)
        cycle[output++] = i & 1u ? Endpoints{raw[path_v[i]], raw[path_v[i + 1]]} : Endpoints{raw[path_v[i + 1]], raw[path_v[i]]};
      return cycle;
    }
    if (path_u.size() > path_v.size()) {
      reverse_path(parent, path_v);
      parent[v] = u;
    } else {
      reverse_path(parent, path_u);
      parent[u] = v;
    }
  }
  return std::nullopt;
}

} // namespace mom_c30::host
