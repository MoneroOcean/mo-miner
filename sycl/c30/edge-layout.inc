struct C30PackedEdge {
  std::uint16_t u_low, v_low, high;
};
static_assert(sizeof(C30PackedEdge) == 6);

// The bucket stores the omitted low U bits; keep them separate from the high bits in the record.
inline C30PackedEdge c30_pack_edge(const std::uint32_t u, const std::uint32_t v) {
  const std::uint32_t u_high = u >> C30_BUCKET_BITS;
  return {static_cast<std::uint16_t>(u_high), static_cast<std::uint16_t>(v),
          static_cast<std::uint16_t>((v >> 16u) | ((u_high >> 16u) << 14u))};
}

inline std::uint32_t c30_edge_u(const C30PackedEdge edge, const std::uint32_t bucket) {
  const std::uint32_t high = edge.u_low | (static_cast<std::uint32_t>(edge.high >> 14u) << 16u);
  return (high << C30_BUCKET_BITS) | bucket;
}

inline std::uint32_t c30_edge_v(const C30PackedEdge edge) {
  return edge.v_low | (static_cast<std::uint32_t>(edge.high & 0x3fffu) << 16u);
}

inline std::uint32_t c30_edge_u(const sycl::uint2 edge, const std::uint32_t) {
  return edge.x();
}

inline std::uint32_t c30_edge_v(const sycl::uint2 edge) {
  return edge.y();
}

inline void c30_edge_write(sycl::uint2* edges, const std::uint32_t index, const std::uint32_t u,
                           const std::uint32_t v) {
  edges[index] = sycl::uint2{u, v};
}

inline void c30_edge_write(C30PackedEdge* edges, const std::uint32_t index,
                           const std::uint32_t u, const std::uint32_t v) {
  edges[index] = c30_pack_edge(u, v);
}
