#include "../../sycl/c29/cycle.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <random>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

struct Edge {
  uint32_t u, v;

  uint32_t x() const { return u; }

  uint32_t y() const { return v; }
};

std::set<uint64_t> canonical_edge_set(const std::vector<Edge>& edges) {
  std::set<uint64_t> result;
  for (const Edge& edge : edges) result.insert(static_cast<uint64_t>(edge.u) << 32 | edge.v);
  return result;
}

void assert_ordered_cycle(const std::vector<Edge>& actual, const std::vector<Edge>& expected) {
  assert(actual.size() == expected.size());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    assert(actual[index].u == expected[index].u);
    assert(actual[index].v == expected[index].v);
  }
}

std::vector<Edge> make_ring(const uint32_t half, const uint32_t offset = 0) {
  std::vector<Edge> edges;
  edges.reserve(static_cast<std::size_t>(half) * 2);
  for (uint32_t index = 0; index < half; ++index) {
    edges.push_back({offset + index, offset + index});
    edges.push_back({offset + ((index + 1) % half), offset + index});
  }
  return edges;
}

void assert_single_ring(const std::vector<Edge>& edges, const uint32_t target, const std::set<uint64_t>& expected) {
  const auto cycles = mom_c29::find_cycles(edges, target);
  assert(cycles.size() == 1);
  assert(cycles.front().size() == target);
  assert(canonical_edge_set(cycles.front()) == expected);
}

void assert_valid_ring_cycles(const std::vector<std::vector<Edge>>& cycles, const uint32_t target,
                              const std::set<uint64_t>& expected) {
  assert(!cycles.empty());
  for (const auto& cycle : cycles) {
    assert(cycle.size() == target);
    assert(canonical_edge_set(cycle) == expected);
  }
}

void test_ring_length(const uint32_t half) {
  const uint32_t target = half * 2;
  const std::vector<Edge> canonical = make_ring(half);
  const std::set<uint64_t> expected = canonical_edge_set(canonical);
  assert(canonical.size() == target);

  assert_single_ring(canonical, target, expected);

  std::vector<Edge> reversed = canonical;
  std::reverse(reversed.begin(), reversed.end());
  assert_single_ring(reversed, target, expected);

  std::mt19937 rng(0xc29d2026U);
  for (uint32_t shuffle_index = 0; shuffle_index < 16; ++shuffle_index) {
    std::vector<Edge> shuffled = canonical;
    std::shuffle(shuffled.begin(), shuffled.end(), rng);
    assert_single_ring(shuffled, target, expected);
  }

  const std::vector<Edge> second_ring = make_ring(half, 1000);
  std::vector<Edge> disconnected = canonical;
  disconnected.insert(disconnected.end(), second_ring.begin(), second_ring.end());
  const auto disconnected_cycles = mom_c29::find_cycles(disconnected, target);
  assert(disconnected_cycles.size() == 2);
  std::set<std::set<uint64_t>> actual_sets;
  for (const auto& cycle : disconnected_cycles) {
    assert(cycle.size() == target);
    actual_sets.insert(canonical_edge_set(cycle));
  }
  assert(actual_sets.size() == 2);
  assert(actual_sets.count(expected) == 1);
  assert(actual_sets.count(canonical_edge_set(second_ring)) == 1);

  const auto wrong_target_cycles = mom_c29::find_cycles(canonical, target - 2);
  assert(wrong_target_cycles.empty());

  std::vector<Edge> duplicates = canonical;
  duplicates.insert(duplicates.end(), canonical.begin(), canonical.end());
  // A closing edge is not inserted into the forest, so repeating it may emit the cycle again.
  const auto duplicate_cycles = mom_c29::find_cycles(duplicates, target);
  assert_valid_ring_cycles(duplicate_cycles, target, expected);
}

// The 2-core by definition: drop every edge with an endpoint of degree one until none is left.
std::vector<Edge> reference_core(std::vector<Edge> edges) {
  for (bool changed = true; changed;) {
    changed = false;
    std::vector<Edge> kept;
    for (const Edge& edge : edges) {
      std::size_t degree_u = 0, degree_v = 0;
      for (const Edge& other : edges) {
        degree_u += other.u == edge.u;
        degree_v += other.v == edge.v;
      }
      if (degree_u > 1 && degree_v > 1) kept.push_back(edge);
      else changed = true;
    }
    edges.swap(kept);
  }
  return edges;
}

void assert_same_edges(const std::vector<Edge>& actual, const std::vector<Edge>& expected) {
  assert(actual.size() == expected.size());
  for (std::size_t index = 0; index < expected.size(); ++index)
    assert(actual[index].u == expected[index].u && actual[index].v == expected[index].v);
}

// The 2-core of a larger graph through adjacency lists, in linear time, for graphs too big for reference_core.
std::vector<Edge> reference_core_linear(const std::vector<Edge>& edges) {
  std::unordered_map<uint32_t, std::vector<std::size_t>> incident[2];
  for (std::size_t index = 0; index < edges.size(); ++index) {
    incident[0][edges[index].u].push_back(index);
    incident[1][edges[index].v].push_back(index);
  }
  std::unordered_map<uint32_t, std::size_t> degree[2];
  std::vector<std::pair<uint32_t, uint32_t>> leaves;
  for (uint32_t side = 0; side < 2; ++side)
    for (const auto& vertex : incident[side]) {
      degree[side][vertex.first] = vertex.second.size();
      if (vertex.second.size() == 1) leaves.push_back({side, vertex.first});
    }
  std::vector<bool> removed(edges.size());
  while (!leaves.empty()) {
    const auto [side, id] = leaves.back();
    leaves.pop_back();
    if (degree[side][id] != 1) continue;
    for (const std::size_t index : incident[side][id]) {
      if (removed[index]) continue;
      removed[index] = true;
      degree[side][id] = 0;
      const uint32_t other = side ? edges[index].u : edges[index].v;
      if (--degree[side ^ 1u][other] == 1) leaves.push_back({side ^ 1u, other});
    }
  }
  std::vector<Edge> core;
  for (std::size_t index = 0; index < edges.size(); ++index)
    if (!removed[index]) core.push_back(edges[index]);
  return core;
}

// The peel keeps exactly the 2-core, in the order the edges came in, so the search finds what it found before.
void test_peel() {
  assert(mom_c29::peel_to_core(std::vector<Edge>{}).empty());
  assert(mom_c29::peel_to_core(std::vector<Edge>{{3, 3}}).size() == 1); // too small to bother: returned as it is

  // A ring with a chain hanging off it, a separate tree, and a separate two-edge path.
  std::vector<Edge> graph = make_ring(21);
  const std::vector<Edge> ring = graph;
  for (uint32_t index = 0; index < 40; ++index) {
    graph.push_back({index ? 5000 + index - 1 : 3, 5000 + index}); // hangs off ring vertex u = 3
    graph.push_back({5000 + index, 5000 + index});
  }
  for (uint32_t index = 0; index < 30; ++index) graph.push_back({9000 + index / 2, 9001 + index});
  graph.push_back({1u << 30, 7});
  graph.push_back({1u << 30, 0xffffffffu});
  std::mt19937 rng(0xc29d2027U);
  for (uint32_t shuffle_index = 0; shuffle_index < 8; ++shuffle_index) {
    assert_same_edges(mom_c29::peel_to_core(graph), reference_core(graph));
    assert(canonical_edge_set(mom_c29::peel_to_core(graph)) == canonical_edge_set(ring));
    const auto cycles = mom_c29::find_cycles(mom_c29::peel_to_core(graph), 42);
    assert(cycles.size() == 1 && canonical_edge_set(cycles.front()) == canonical_edge_set(ring));
    std::shuffle(graph.begin(), graph.end(), rng);
  }

  // Equal ids on opposite sides are different vertices, and a repeated edge is a cycle of two that stays.
  const std::vector<Edge> sides = {{1, 2}, {2, 1}, {2, 2}, {1, 1}, {7, 7}, {8, 8}, {8, 8}, {1, 9}};
  assert_same_edges(mom_c29::peel_to_core(sides), reference_core(sides));
  assert(mom_c29::peel_to_core(sides).size() == 6);

  // Random sparse graphs near the cycle threshold, with ids that share their low bits and ids that do not.
  for (uint32_t round = 0; round < 60; ++round) {
    const uint32_t vertices = 40 + round * 7, spread = round % 3 == 0 ? 1 : round % 3 == 1 ? 1u << 14 : 0x9e3779b1u;
    std::vector<Edge> random_graph;
    const auto vertex = [&] { return static_cast<uint32_t>(rng() % vertices) * spread; };
    for (uint32_t index = 0; index < vertices + round; ++index)
      random_graph.push_back({vertex(), vertex() + (round & 1u)});
    const std::vector<Edge> core = mom_c29::peel_to_core(random_graph);
    assert_same_edges(core, reference_core(random_graph));
    for (const uint32_t length : {2u, 4u, 6u, 8u}) {
      const auto before = mom_c29::find_cycles(random_graph, length), after = mom_c29::find_cycles(core, length);
      // The same cycles in the same order; a cycle may start its walk at another vertex, as the forest's roots differ.
      assert(before.size() == after.size());
      for (std::size_t index = 0; index < before.size(); ++index)
        assert(canonical_edge_set(after[index]) == canonical_edge_set(before[index]));
    }
  }

  // A vertex of degree 255 or more is never peeled, and its edges go only when their other end is a leaf... which
  // every edge of a star is: the whole star is peeled from the leaves, and a hub on a ring keeps the ring.
  std::vector<Edge> star;
  for (uint32_t index = 0; index < 600; ++index) star.push_back({42, index});
  assert(mom_c29::peel_to_core(star).empty());
  std::vector<Edge> hub = make_ring(16);
  for (uint32_t index = 0; index < 600; ++index) hub.push_back({0, 100 + index});
  assert(canonical_edge_set(mom_c29::peel_to_core(hub)) == canonical_edge_set(make_ring(16)));
  // Two hubs joined by 300 two-edge paths: nothing is a leaf, everything stays.
  std::vector<Edge> hubs;
  for (uint32_t index = 0; index < 300; ++index) {
    hubs.push_back({1, index});
    hubs.push_back({2, index});
  }
  assert(mom_c29::peel_to_core(hubs).size() == hubs.size());

  // Larger graphs near the threshold where trees hang off a small core, as a shallow trimmer hands them over, with one
  // working memory reused across calls of growing and shrinking size (each call starts from clean tables).
  mom_c29::PeelScratch scratch;
  for (const uint32_t edge_count : {60000u, 3000u, 120000u, 500u, 60000u}) {
    std::vector<Edge> big;
    const uint32_t vertices = edge_count - edge_count / 3;
    for (uint32_t index = 0; index < edge_count; ++index)
      big.push_back({static_cast<uint32_t>(rng() % vertices) << 3, static_cast<uint32_t>(rng() % vertices) * 7u});
    const std::vector<Edge> core = mom_c29::peel_to_core(big, scratch);
    assert(!core.empty() && core.size() < big.size());
    assert_same_edges(core, reference_core_linear(big));
    assert_same_edges(mom_c29::peel_to_core(big), core);
  }
  assert_same_edges(mom_c29::peel_to_core(graph, scratch), reference_core(graph));
}

} // namespace

int main() {
  test_peel();
  // Equal numeric IDs on opposite bipartite sides must not be treated as a path intersection.
  const std::vector<Edge> edges = {
      {7, 6}, {4, 5}, {5, 7}, {4, 4}, {5, 5}, {6, 6}, {4, 6}, {5, 4},
  };
  const auto cycles = mom_c29::find_cycles(edges, 4);
  assert(cycles.size() == 1);
  assert(cycles.front().size() == 4);
  const std::set<uint64_t> expected = {
      (uint64_t{4} << 32) | 4,
      (uint64_t{4} << 32) | 5,
      (uint64_t{5} << 32) | 4,
      (uint64_t{5} << 32) | 5,
  };
  assert(canonical_edge_set(cycles.front()) == expected);
  const std::vector<Edge> expected_order = {
      {5, 4},
      {4, 4},
      {4, 5},
      {5, 5},
  };
  assert_ordered_cycle(cycles.front(), expected_order);

  std::vector<Edge> repeated_edges = edges;
  repeated_edges.push_back(edges.back());
  const auto repeated_cycles = mom_c29::find_cycles(repeated_edges, 4);
  assert(repeated_cycles.size() == 2);
  for (const auto& cycle : repeated_cycles) assert_ordered_cycle(cycle, expected_order);

  // Closing a non-target cycle must not replace an edge in the spanning forest and hide a later
  // target-length cycle in the same component.
  const std::vector<Edge> mixed_cycles = {
      {1, 1}, {6, 3}, {1, 3}, {2, 8}, {6, 8}, {2, 1}, {7, 8}, {7, 3},
  };
  const auto target_cycles = mom_c29::find_cycles(mixed_cycles, 4);
  assert(target_cycles.size() == 1);
  const std::set<uint64_t> expected_target = {
      (uint64_t{6} << 32) | 3,
      (uint64_t{6} << 32) | 8,
      (uint64_t{7} << 32) | 3,
      (uint64_t{7} << 32) | 8,
  };
  assert(canonical_edge_set(target_cycles.front()) == expected_target);
  const std::vector<Edge> expected_target_order = {
      {7, 3},
      {7, 8},
      {6, 8},
      {6, 3},
  };
  assert_ordered_cycle(target_cycles.front(), expected_target_order);

  std::vector<Edge> repeated_mixed_cycles = mixed_cycles;
  repeated_mixed_cycles.push_back(mixed_cycles.back());
  const auto repeated_target_cycles = mom_c29::find_cycles(repeated_mixed_cycles, 4);
  assert(repeated_target_cycles.size() == 2);
  for (const auto& cycle : repeated_target_cycles) assert_ordered_cycle(cycle, expected_target_order);

  test_ring_length(16);
  test_ring_length(21);
  return 0;
}
