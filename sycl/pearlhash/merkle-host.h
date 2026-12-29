// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#pragma once

// Host-only BLAKE3 Merkle parent-layer builder and MatrixMerkleProof bincode serializer shared
// by PearlHash V3 (host.inc) and V4 (v4-host.inc). Requires pearlhash_b3 (blake3.inc).

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace pearlhash_merkle {

using Hash32 = std::array<uint8_t, 32>;
using Layers = std::vector<std::vector<Hash32>>;

inline void append_bytes(std::vector<uint8_t>& out, const uint8_t* const data, const size_t len) {
  out.insert(out.end(), data, data + len);
}

inline void append_le(std::vector<uint8_t>& out, const uint64_t value, const int bytes = 8) {
  for (int i = 0; i < bytes; ++i) out.push_back(static_cast<uint8_t>(value >> (8 * i)));
}

// Complete a nonempty leaf or device prefix up to its one- or two-node top.
inline void append_parents(Layers& layers, const uint8_t* key) {
  if (layers.empty() || layers.back().empty()) throw std::string("PearlHash Merkle plane is empty");
  while (layers.back().size() > 2) {
    const auto& prev = layers.back();
    std::vector<Hash32> next;
    next.reserve(prev.size() / 2 + prev.size() % 2);
    for (size_t i = 1; i < prev.size(); i += 2) {
      Hash32 parent;
      pearlhash_b3::parent_cv(prev[i - 1].data(), prev[i].data(), key, false, parent.data());
      next.push_back(parent);
    }
    if (prev.size() % 2) next.push_back(prev.back());
    layers.push_back(std::move(next));
  }
}

inline Layers build_parent_layers(std::vector<Hash32> leaves, const uint8_t* const key) {
  Layers layers;
  layers.push_back(std::move(leaves));
  append_parents(layers, key);
  return layers;
}

// A single leaf is returned verbatim. V4 finalizes it with ROOT when the plane is hashed.
inline Hash32 root(const Layers& layers, const uint8_t* key) {
  const auto& top = layers.back();
  if (top.size() == 1) return top.front();
  Hash32 result;
  pearlhash_b3::parent_cv(top[0].data(), top[1].data(), key, true, result.data());
  return result;
}

// Serialize one MatrixMerkleProof in fixint bincode: leaf chunks (1024 B each), leaf indices,
// total leaves, 32-byte root, sibling hashes, and opened row indices.
template <typename LeafAt, typename RowAt, typename FillChunk>
inline void append_matrix_proof(std::vector<uint8_t>& out, const size_t leaf_count, LeafAt&& leaf_at,
                                const size_t total_leaves, const uint8_t root[32], const std::vector<Hash32>& siblings,
                                const size_t row_count, RowAt&& row_at, FillChunk&& fill_chunk) {
  append_le(out, leaf_count);
  uint8_t chunk[1024];
  for (size_t i = 0; i < leaf_count; ++i) {
    fill_chunk(static_cast<size_t>(leaf_at(i)), chunk);
    append_le(out, 1024);
    append_bytes(out, chunk, 1024);
  }
  append_le(out, leaf_count);
  for (size_t i = 0; i < leaf_count; ++i) append_le(out, static_cast<uint64_t>(leaf_at(i)));
  append_le(out, static_cast<uint64_t>(total_leaves));
  append_bytes(out, root, 32);
  append_le(out, siblings.size());
  for (const auto& sibling : siblings) append_bytes(out, sibling.data(), 32);
  append_le(out, row_count);
  for (size_t i = 0; i < row_count; ++i) append_le(out, static_cast<uint64_t>(row_at(i)));
}

} // namespace pearlhash_merkle
