// Copyright GNU GPLv3 (c) 2025-2026 MoneroOcean <support@moneroocean.stream>

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mom_c29 {

constexpr uint32_t kNoParent = std::numeric_limits<uint32_t>::max();

constexpr uint32_t kEdgeBits = 29, kNumEdges = (1u << kEdgeBits);
// Recovery uses kNumEdges as its unresolved marker; every legal nonce sorts below it in signed
// and unsigned min implementations. The parent-forest sentinel above has a separate domain.
static_assert(kNumEdges < static_cast<uint32_t>(std::numeric_limits<int32_t>::max()));

constexpr bool is_valid_nonce(const uint32_t nonce) { return nonce < kNumEdges; }

// Trim pairs of a graph by the number of host cycle searches still running behind the newest one (see c29.cpp). The
// device trims shallowly while the host keeps up, which leaves the host millions of edges to peel, and deepens one step
// per search behind until the host's share of a graph fits the graph period again. Where a kernel, not a copy engine,
// publishes the handoff (see trim.inc), its PCIe writes cost more than the late rounds they replace, so the ladder
// starts at 42 pairs: on an RX 9060 XT the kernel wrote 1.08 M edges (20 pairs) in 4.85 ms, pairs 12-79 take 8 ms.
constexpr uint32_t trim_pairs(const size_t searches_behind, const bool publish_by_copies) {
  constexpr uint32_t depths[] = {12, 20, 42, 80};
  const size_t step = searches_behind + (publish_by_copies ? 0 : 2);
  return depths[step < 3 ? step : 3];
}
// Host handoff capacity in edges: 12 pairs leave about 2.5 M (20 MiB).
constexpr uint32_t kHandoffEdges = 4u << 20;

struct DenseEdge {
  uint32_t first, second;
};

// Dense side-specific IDs avoid repeated hash lookups during parent traversal; CPU cycle search
// overlaps GPU graphs, so host savings need not raise hashrate.
inline void create_path(const std::vector<uint32_t>& parent, const uint32_t start, std::vector<uint32_t>& path,
                        const uint32_t max_path_length = 8192) {
  path.clear();
  path.push_back(start);
  while (path.size() < max_path_length) {
    const uint32_t next = parent[path.back()];
    if (next == kNoParent) break;
    path.push_back(next);
  }
}

inline void reverse_path(std::vector<uint32_t>& parent, const std::vector<uint32_t>& path) {
  for (int32_t i = static_cast<int32_t>(path.size()) - 2; i >= 0; --i) {
    parent[path[static_cast<size_t>(i)]] = kNoParent;
    parent[path[static_cast<size_t>(i + 1)]] = path[static_cast<size_t>(i)];
  }
}

// Remove every edge that has an endpoint of degree one, repeatedly, until none is left: what remains is the 2-core,
// which holds every cycle. The GPU trimmer does the same one leaf layer per round; here it takes time linear in the
// edge count whatever the depth of the trees, so the cycle search below it sees a few hundred edges.
//
// Each side's vertices live in an open-addressing table whose 12-byte entry carries the vertex's degree, the XOR of
// its incident edge indices and the XOR of the slots of those edges' other ends: a vertex of degree one names its only
// edge and that edge's other end without adjacency lists. The trimmer hands its edges over grouped by the low 12 or 14
// bits of the first id, so the first side's slot follows those bits and one group's vertices stay within a few
// kilobytes of the table; any other order is as correct, only slower. Everything else is a random access into tables
// that outgrow the cache: the degree count requests each second-side line a fixed number of edges ahead, and the peel
// runs several leaf chains in turn, so the line of a chain's next vertex arrives while the other chains move. Degrees
// saturate at 255 and a saturated vertex is never peeled (keeping an edge is always safe). Inputs of 2^24 edges or
// more are returned unpeeled.
#if defined(__GNUC__) || defined(__clang__)
#define MOM_C29_PREFETCH(address) __builtin_prefetch((address), 1)
#else
#define MOM_C29_PREFETCH(address) static_cast<void>(address)
#endif
// Working memory of peel_to_core(), reused by later calls: fresh pages for a few million edges cost a quarter more
// than the peel itself.
struct PeelScratch {
  struct Vertex {
    // state: degree << 24 | XOR of incident edge indices (0 = free slot, or a vertex whose every edge is gone);
    // others: XOR of the slots of its edges' other ends.
    uint32_t id, state, others;
  };
  std::unique_ptr<Vertex[]> table;
  std::unique_ptr<uint64_t[]> dead;
  size_t table_capacity = 0, dead_capacity = 0;
};

template <typename Edge> std::vector<Edge> peel_to_core(const std::vector<Edge>& edges, PeelScratch& scratch) {
  using Vertex = PeelScratch::Vertex;
  const size_t edge_count = edges.size();
  if (edge_count < 2 || edge_count >= (size_t{1} << 24)) return edges;
  constexpr uint32_t xor_mask = 0x00ffffffu, one = 1u << 24, saturated = 0xff000000u;
  constexpr size_t ahead = 24;
  constexpr uint32_t chains = 24;
  const uint32_t slots = static_cast<uint32_t>(edge_count + edge_count / 2 + 16);
  const size_t table_size = 2 * static_cast<size_t>(slots), dead_words = (edge_count + 63) / 64;
  if (scratch.table_capacity < table_size) {
    scratch.table.reset(new Vertex[table_size]);
    scratch.table_capacity = table_size;
  }
  if (scratch.dead_capacity < dead_words) {
    scratch.dead.reset(new uint64_t[dead_words]);
    scratch.dead_capacity = dead_words;
  }
  Vertex* const table[2] = {scratch.table.get(), scratch.table.get() + slots};
  uint64_t* const dead = scratch.dead.get();
  std::memset(static_cast<void*>(table[0]), 0, table_size * sizeof(Vertex));
  std::memset(dead, 0, dead_words * sizeof(uint64_t));
  const auto home = [slots](const uint32_t side, const uint32_t id) {
    uint32_t key;
    if (side == 0) {
      // Low 12 bits, then bits 12-13, then a hash of the rest: both bucket widths map a group to adjacent slots.
      key = (id >> 14) * 0x9e3779b1u;
      key = (id & 0xfffu) << 20 | ((id >> 12) & 3u) << 18 | key >> 14;
    } else {
      key = id;
      key ^= key >> 16;
      key *= 0x7feb352du;
      key ^= key >> 15;
      key *= 0x846ca68bu;
      key ^= key >> 16;
    }
    return static_cast<uint32_t>((static_cast<uint64_t>(key) * slots) >> 32);
  };
  const auto claim = [&](const uint32_t side, uint32_t slot, const uint32_t id) {
    while (table[side][slot].state != 0 && table[side][slot].id != id)
      if (++slot == slots) slot = 0;
    return slot;
  };
  // Count degrees.
  uint32_t homes[ahead];
  for (size_t index = 0; index < ahead && index < edge_count; ++index) {
    homes[index] = home(1, edges[index].y());
    MOM_C29_PREFETCH(&table[1][homes[index]]);
  }
  for (size_t index = 0; index < edge_count; ++index) {
    const uint32_t home_b = homes[index % ahead];
    if (index + ahead < edge_count) {
      homes[index % ahead] = home(1, edges[index + ahead].y());
      MOM_C29_PREFETCH(&table[1][homes[index % ahead]]);
    }
    const uint32_t id_a = edges[index].x(), id_b = edges[index].y();
    const uint32_t slot_a = claim(0, home(0, id_a), id_a), slot_b = claim(1, home_b, id_b);
    Vertex& a = table[0][slot_a];
    Vertex& b = table[1][slot_b];
    a.id = id_a;
    b.id = id_b;
    if (a.state < saturated) a.state = (a.state + one) ^ static_cast<uint32_t>(index);
    if (b.state < saturated) b.state = (b.state + one) ^ static_cast<uint32_t>(index);
    a.others ^= slot_b;
    b.others ^= slot_a;
  }
  // Peel. Removing a leaf's edge takes one from the edge's other end; when that makes it a leaf, the chain goes on
  // there. A scan of the tables starts the chains; every later leaf is made by a chain, which takes it at once. A step
  // may find its vertex already empty: both ends of its edge were leaves and the scan took the other one too.
  struct Step {
    uint32_t side, slot, edge, from; // take `edge` (other end at slot `from`) from vertex `slot` of `side`
  };
  Step ring[chains];
  uint32_t scan_side = 0, scan_slot = 0;
  const auto take_leaf = [&](Vertex& leaf, const uint32_t side, const uint32_t slot, Step& step) {
    const uint32_t edge = leaf.state & xor_mask;
    leaf.state = 0;
    dead[edge >> 6] |= uint64_t{1} << (edge & 63u);
    step = {side ^ 1u, leaf.others, edge, slot};
    MOM_C29_PREFETCH(&table[step.side][step.slot]);
  };
  // Start a chain at the scan's next leaf; false once both tables are scanned.
  const auto start = [&](Step& step) {
    for (; scan_side < 2; ++scan_side, scan_slot = 0) {
      for (; scan_slot < slots; ++scan_slot) {
        Vertex& leaf = table[scan_side][scan_slot];
        if ((leaf.state & saturated) != one) continue;
        take_leaf(leaf, scan_side, scan_slot++, step);
        return true;
      }
    }
    return false;
  };
  uint32_t running = 0;
  while (running < chains && start(ring[running])) ++running;
  for (uint32_t turn = 0; running != 0; turn = turn + 1 < running ? turn + 1 : 0) {
    Step& step = ring[turn];
    Vertex& vertex = table[step.side][step.slot];
    if (vertex.state >= one && vertex.state < saturated) {
      vertex.state = (vertex.state - one) ^ step.edge;
      vertex.others ^= step.from;
      if ((vertex.state & saturated) == one) {
        take_leaf(vertex, step.side, step.slot, step);
        continue;
      }
    }
    if (!start(step)) { // no leaf left to start from: this chain ends
      step = ring[--running];
      if (turn >= running) turn = static_cast<uint32_t>(-1);
    }
  }
  std::vector<Edge> core;
  for (size_t word = 0; word < dead_words; ++word) {
    const uint64_t alive = ~dead[word];
    if (alive == 0) continue;
    for (size_t index = word * 64; index < edge_count && index < word * 64 + 64; ++index)
      if ((alive >> (index & 63u)) & 1u) core.push_back(edges[index]);
  }
  return core;
}
#undef MOM_C29_PREFETCH

template <typename Edge> std::vector<Edge> peel_to_core(const std::vector<Edge>& edges) {
  PeelScratch scratch;
  return peel_to_core(edges, scratch);
}

// Find cycles with a dense parent forest while retaining baseline insertion and output order.
template <typename Edge>
std::vector<std::vector<Edge>> find_cycles(const std::vector<Edge>& trimmed_edges, const uint32_t target_cycle_length) {
  const uint32_t edge_count = static_cast<uint32_t>(trimmed_edges.size());
  std::vector<DenseEdge> dense_edges;
  dense_edges.reserve(edge_count);
  std::vector<uint32_t> raw_id_by_dense;
  raw_id_by_dense.reserve(static_cast<size_t>(edge_count) * 2);

  // The dictionary is needed only while assigning each side's raw IDs a dense identity.
  {
    std::unordered_map<uint64_t, uint32_t> vertex_dictionary;
    vertex_dictionary.reserve(static_cast<size_t>(edge_count) * 2);
    const auto intern = [&](const uint32_t side, const uint32_t raw_id) {
      const uint64_t key = (uint64_t{side} << 32) | raw_id;
      const auto found = vertex_dictionary.find(key);
      if (found != vertex_dictionary.end()) return found->second;
      const uint32_t dense = static_cast<uint32_t>(raw_id_by_dense.size());
      vertex_dictionary.emplace(key, dense);
      raw_id_by_dense.push_back(raw_id);
      return dense;
    };

    for (const Edge& edge : trimmed_edges) dense_edges.push_back({intern(0, edge.x()), intern(1, edge.y())});
  }

  std::vector<uint32_t> parent(raw_id_by_dense.size(), kNoParent);
  std::vector<std::vector<Edge>> solutions;
  std::vector<uint32_t> path_from_first;
  std::vector<uint32_t> path_from_second;
  path_from_first.reserve(64);
  path_from_second.reserve(64);

  for (uint32_t edge_idx = 0; edge_idx < edge_count; ++edge_idx) {
    const uint32_t node_first = dense_edges[edge_idx].first, node_second = dense_edges[edge_idx].second;
    if (parent[node_first] == node_second || parent[node_second] == node_first) continue;

    create_path(parent, node_first, path_from_first);
    create_path(parent, node_second, path_from_second);
    int64_t join_first = -1, join_second = -1;
    if (path_from_first.size() < 8192 && path_from_second.size() < 8192) {
      int64_t first = static_cast<int64_t>(path_from_first.size()) - 1;
      int64_t second = static_cast<int64_t>(path_from_second.size()) - 1;
      while (first >= 0 && second >= 0 &&
             path_from_first[static_cast<size_t>(first)] == path_from_second[static_cast<size_t>(second)]) {
        join_first = first;
        join_second = second;
        --first;
        --second;
      }
    } else {
      // Capped paths retain the baseline's first-match traversal order exactly.
      for (uint32_t first = 0; first < path_from_first.size() && join_first < 0; ++first) {
        for (uint32_t second = 0; second < path_from_second.size(); ++second) {
          if ((first & 1) != (second & 1) && path_from_first[first] == path_from_second[second]) {
            join_first = first;
            join_second = second;
            break;
          }
        }
      }
    }

    if (join_first >= 0) {
      const int64_t cycle_length = 1 + join_first + join_second;
      if (cycle_length == target_cycle_length) {
        std::vector<Edge> cycle_edges;
        cycle_edges.reserve(target_cycle_length);
        cycle_edges.push_back({raw_id_by_dense[node_first], raw_id_by_dense[node_second]});
        const auto append_path = [&](const std::vector<uint32_t>& path, const int64_t path_edge_count,
                                     const bool starts_in_first) {
          bool current_in_first = starts_in_first;
          for (int64_t i = 0; i < path_edge_count; ++i) {
            const uint32_t from = path[static_cast<size_t>(i)];
            const uint32_t to = path[static_cast<size_t>(i + 1)];
            if (current_in_first) cycle_edges.push_back({raw_id_by_dense[from], raw_id_by_dense[to]});
            else cycle_edges.push_back({raw_id_by_dense[to], raw_id_by_dense[from]});
            current_in_first = !current_in_first;
          }
        };
        append_path(path_from_first, join_first, true);
        append_path(path_from_second, join_second, false);
        solutions.push_back(std::move(cycle_edges));
      }
      // Keep the same spanning forest when a connected edge has another length.
      continue;
    }
    if (path_from_first.size() > path_from_second.size()) {
      reverse_path(parent, path_from_second);
      parent[node_second] = node_first;
    } else {
      reverse_path(parent, path_from_first);
      parent[node_first] = node_second;
    }
  }
  return solutions;
}

} // namespace mom_c29
