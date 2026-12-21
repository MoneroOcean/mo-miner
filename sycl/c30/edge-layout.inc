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

inline std::uint32_t c30_edge_u(const sycl::uint2 edge, const std::uint32_t) { return edge.x(); }

inline std::uint32_t c30_edge_v(const sycl::uint2 edge) { return edge.y(); }

inline void c30_edge_write(sycl::uint2* edges, const std::uint32_t index, const std::uint32_t u,
                           const std::uint32_t v) {
  edges[index] = sycl::uint2{u, v};
}

inline void c30_edge_write(C30PackedEdge* edges, const std::uint32_t index, const std::uint32_t u,
                           const std::uint32_t v) {
  edges[index] = c30_pack_edge(u, v);
}

// An edge of the one round that takes 8-byte seed records into 6-byte arenas: read as the seed's two 32-bit words,
// written as a C30PackedEdge. Both of that round's arenas are passed as pointers to this type.
struct C30WideEdge {
  std::uint32_t u, v;
};
static_assert(sizeof(C30WideEdge) == 8);

inline std::uint32_t c30_edge_u(const C30WideEdge edge, const std::uint32_t) { return edge.u; }

inline std::uint32_t c30_edge_v(const C30WideEdge edge) { return edge.v; }

inline void c30_edge_write(C30WideEdge* edges, const std::uint32_t index, const std::uint32_t u,
                           const std::uint32_t v) {
  c30_edge_write(reinterpret_cast<C30PackedEdge*>(edges), index, u, v);
}

// The low-memory layout's records on CUDA: the same 6-byte pitch and bits as C30PackedEdge, but stored as one
// aligned 32-bit word (the high U bits above the bucket and the low V bits) and one 16-bit half (the remaining high V
// bits), the word first in even slots and last in odd ones, so both stay naturally aligned. NVIDIA issues one memory
// request per store or load, and the slots of a warp's records lie in different buckets: C30PackedEdge's three 16-bit
// accesses cost three requests where an 8-byte record costs one, and the degree count reads the word alone.
constexpr std::uint32_t C30_SPLIT_U_BITS = 30u - C30_BUCKET_BITS, C30_SPLIT_V_LOW_BITS = 32u - C30_SPLIT_U_BITS;
struct C30SplitEdge {
  std::uint16_t halves[3];
};
static_assert(sizeof(C30SplitEdge) == 6);

// A split record read into registers.
struct C30SplitRecord {
  std::uint32_t word, half;
};

// 16-bit index of slot k's half and 32-bit index of its word, counted from the 4-byte-aligned arena start.
inline std::uint32_t c30_split_half_index(const std::uint32_t k) { return 3u * k + ((k & 1u) ? 0u : 2u); }
inline std::uint32_t c30_split_word_index(const std::uint32_t k) { return (3u * k + (k & 1u)) >> 1u; }

inline std::uint32_t c30_split_word(const C30SplitEdge* edges, const std::uint32_t k) {
  return reinterpret_cast<const std::uint32_t*>(edges)[c30_split_word_index(k)];
}

// Any slot's record, by index: a C30SplitRecord for the split layout, the stored record for every other one.
template <typename Edge> inline Edge c30_edge_at(const Edge* edges, const std::uint32_t k) { return edges[k]; }

inline C30SplitRecord c30_edge_at(const C30SplitEdge* edges, const std::uint32_t k) {
  return {c30_split_word(edges, k), reinterpret_cast<const std::uint16_t*>(edges)[c30_split_half_index(k)]};
}

inline std::uint32_t c30_edge_u(const C30SplitRecord edge, const std::uint32_t bucket) {
  return ((edge.word & ((1u << C30_SPLIT_U_BITS) - 1u)) << C30_BUCKET_BITS) | bucket;
}

inline std::uint32_t c30_edge_v(const C30SplitRecord edge) {
  return (edge.word >> C30_SPLIT_U_BITS) | (edge.half << C30_SPLIT_V_LOW_BITS);
}

// A slot's U endpoint alone: the split layout loads only the word.
template <typename Edge>
inline std::uint32_t c30_edge_u_at(const Edge* edges, const std::uint32_t k, const std::uint32_t bucket) {
  return c30_edge_u(edges[k], bucket);
}

inline std::uint32_t c30_edge_u_at(const C30SplitEdge* edges, const std::uint32_t k, const std::uint32_t bucket) {
  return c30_edge_u(C30SplitRecord{c30_split_word(edges, k), 0u}, bucket);
}

inline void c30_edge_write(C30SplitEdge* edges, const std::uint32_t k, const std::uint32_t u, const std::uint32_t v) {
  reinterpret_cast<std::uint32_t*>(edges)[c30_split_word_index(k)] = (u >> C30_BUCKET_BITS) | (v << C30_SPLIT_U_BITS);
  reinterpret_cast<std::uint16_t*>(edges)[c30_split_half_index(k)] =
      static_cast<std::uint16_t>(v >> C30_SPLIT_V_LOW_BITS);
}

// The round that turns split records into 8-byte ones (kWideSeedArenaStride in c30.cpp): its input is read as
// C30SplitEdge, its output written as sycl::uint2, in arenas of the same bytes.
struct C30SplitToWideEdge {
  std::uint16_t halves[3];
};

inline C30SplitRecord c30_edge_at(const C30SplitToWideEdge* edges, const std::uint32_t k) {
  return c30_edge_at(reinterpret_cast<const C30SplitEdge*>(edges), k);
}

inline std::uint32_t c30_edge_u_at(const C30SplitToWideEdge* edges, const std::uint32_t k, const std::uint32_t bucket) {
  return c30_edge_u_at(reinterpret_cast<const C30SplitEdge*>(edges), k, bucket);
}

inline void c30_edge_write(C30SplitToWideEdge* edges, const std::uint32_t k, const std::uint32_t u,
                           const std::uint32_t v) {
  c30_edge_write(reinterpret_cast<sycl::uint2*>(edges), k, u, v);
}

// The 8-byte seed records of buckets [First, First + Count) in NVIDIA's grouped low-memory layout
// (DeviceMemory::grouped_seed in c30.cpp): each group's arena tiles only its own buckets, and round 0 reads one group
// per launch and writes sycl::uint2 records. Aligned as sycl::uint2, so each record takes one 8-byte access.
template <std::uint32_t First, std::uint32_t Count> struct alignas(8) C30GroupEdge {
  std::uint32_t u, v;
};

template <std::uint32_t First, std::uint32_t Count>
inline std::uint32_t c30_edge_u(const C30GroupEdge<First, Count> edge, const std::uint32_t) {
  return edge.u;
}

template <std::uint32_t First, std::uint32_t Count>
inline std::uint32_t c30_edge_v(const C30GroupEdge<First, Count> edge) {
  return edge.v;
}

template <std::uint32_t First, std::uint32_t Count>
inline void c30_edge_write(C30GroupEdge<First, Count>* edges, const std::uint32_t index, const std::uint32_t u,
                           const std::uint32_t v) {
  edges[index] = {u, v};
}
