#include <array>
#include <cstdint>
#include <cstdio>

namespace sycl {
struct uint2 {
  std::uint32_t low, high;
  std::uint32_t x() const { return low; }
  std::uint32_t y() const { return high; }
};
} // namespace sycl

namespace {
#ifndef MOM_C30_TEST_BUCKET_BITS
#define MOM_C30_TEST_BUCKET_BITS 13
#endif
constexpr std::uint32_t C30_BUCKET_BITS = MOM_C30_TEST_BUCKET_BITS, C30_BUCKET_COUNT = 1u << C30_BUCKET_BITS;
constexpr std::uint32_t C30_EDGE_MASK = (1u << 30u) - 1u;

#include "../../sycl/c30/edge-layout.inc"

bool check_layout(const std::uint32_t u, const std::uint32_t v) {
  const std::uint32_t bucket = u & (C30_BUCKET_COUNT - 1u);
  sycl::uint2 wide{};
  c30_edge_write(&wide, 0, u, v);
  if (c30_edge_u(wide, bucket) != u || c30_edge_v(wide) != v) return false;

  C30PackedEdge packed{};
  c30_edge_write(&packed, 0, u, v);
  if (c30_edge_u(packed, bucket) != u || c30_edge_v(packed) != v) return false;

  C30PackedEdge reversed{};
  c30_edge_write(&reversed, 0, v, u);
  if (c30_edge_u(reversed, v & (C30_BUCKET_COUNT - 1u)) != v || c30_edge_v(reversed) != u) return false;

  // Split records at both slot parities, between neighbours whose bytes must survive.
  for (std::uint32_t k = 1; k <= 2; ++k) {
    alignas(4) C30SplitEdge split[4] = {};
    c30_edge_write(split, k - 1u, C30_EDGE_MASK, C30_EDGE_MASK);
    c30_edge_write(split, k + 1u, C30_EDGE_MASK, C30_EDGE_MASK);
    c30_edge_write(split, k, u, v);
    const C30SplitRecord record = c30_edge_at(static_cast<const C30SplitEdge*>(split), k);
    if (c30_edge_u(record, bucket) != u || c30_edge_v(record) != v || c30_edge_u_at(split, k, bucket) != u)
      return false;
    const C30SplitRecord left = c30_edge_at(static_cast<const C30SplitEdge*>(split), k - 1u);
    const C30SplitRecord right = c30_edge_at(static_cast<const C30SplitEdge*>(split), k + 1u);
    if (c30_edge_v(left) != C30_EDGE_MASK || c30_edge_v(right) != C30_EDGE_MASK ||
        c30_edge_u(left, C30_BUCKET_COUNT - 1u) != C30_EDGE_MASK ||
        c30_edge_u(right, C30_BUCKET_COUNT - 1u) != C30_EDGE_MASK)
      return false;
  }
  return true;
}
} // namespace

int main() {
  constexpr std::uint32_t bucket_boundary = C30_BUCKET_COUNT;
  constexpr std::array<std::uint32_t, 12> endpoints = {0u,
                                                       1u,
                                                       0xffffu,
                                                       0x10000u,
                                                       bucket_boundary - 1u,
                                                       bucket_boundary,
                                                       bucket_boundary + 1u,
                                                       (1u << 16u) - 1u,
                                                       1u << 16u,
                                                       C30_EDGE_MASK - C30_BUCKET_COUNT,
                                                       C30_EDGE_MASK - 1u,
                                                       C30_EDGE_MASK};
  for (const std::uint32_t u : endpoints)
    for (const std::uint32_t v : endpoints)
      if (!check_layout(u, v)) {
        std::fprintf(stderr, "c30 edge layout mismatch: %u, %u\n", u, v);
        return 1;
      }
  std::puts("Cortex c30 edge layout test: PASS");
  return 0;
}
