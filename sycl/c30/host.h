// Host-side Cortex c30 primitives shared by the SYCL pipeline and CPU validation.
#pragma once

#include "types.h"

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace mom_c30::host {

struct SipKey {
  std::uint64_t k0, k1, k2;
  std::uint64_t k3;
};

struct Endpoints {
  std::uint32_t u, v;
  // The edge accessors of mom_c29::peel_to_core.
  std::uint32_t x() const { return u; }
  std::uint32_t y() const { return v; }
};

SipKey graph_key(const std::array<std::uint8_t, 32>& header, std::uint64_t nonce);
// Endpoints of graph edge `nonce` from Cortex's stateful 64-nonce SipHash-4-8 block.
Endpoints edge(const SipKey& key, std::uint32_t nonce);

bool verify(const SipKey& key, const std::array<std::uint32_t, kProofSize>& edges);
std::array<std::uint8_t, 32> solution_hash(const std::array<std::uint32_t, kProofSize>& edges);

// Finds one simple 42-cycle in a trimmed endpoint graph of at most 2^22 edges. Nonces are recovered separately
// because retaining endpoint pairs avoids repeating the stateful SipHash chain during every trim round.
std::optional<std::array<Endpoints, kProofSize>> find_cycle(const std::vector<Endpoints>& trimmed_edges);

} // namespace mom_c30::host
