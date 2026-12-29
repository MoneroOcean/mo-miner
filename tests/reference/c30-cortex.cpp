// CPU-only Cortex c30 oracle. Vector: official block 0xee4093 (hash
// 8a533ecead09281b20c05caa2d575994cfe3ba0f518167601ecbd170af98dea1). Consensus sources:
// https://github.com/CortexFoundation/CortexTheseus/blob/master/consensus/cuckoo/consensus.go
// https://github.com/CortexFoundation/solution/blob/master/src/cuckoo.cc

#include "vector-bytes.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "../common/rest-hash.h"
#include "../../xmrig/base/crypto/keccak.h"
#include "../../xmrig/crypto/randomx/blake2/blake2.h"

void (*rx_blake2b_compress)(blake2b_state* state, const std::uint8_t* block) = rx_blake2b_compress_integer;
int (*rx_blake2b)(void* out, std::size_t outlen, const void* in, std::size_t inlen) = rx_blake2b_default;

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr u32 kProofSize = 42, kEdgeBits = 30, kEdgeMask = (1u << kEdgeBits) - 1, kEdgeBlockMask = 63;
constexpr u64 kNonce = 0x1e000000d90820d4ULL;

constexpr auto kSealHash = reference::from_hex<32>("8bbb8897a7967634e15bae662ee23e16e8c85669f3ca0a9e6584f8f4aa41f220");

constexpr std::array<u32, kProofSize> kSolution = {
    20556923,  49328084,  66386344,  128738901,  132651276,  149372831, 181150355, 187948573, 212976704,
    230374362, 238671778, 262353442, 322221503,  373413741,  375602693, 477881229, 482331279, 513034595,
    547999576, 554241182, 559490951, 565679447,  614213668,  760389481, 821628732, 858636160, 863402811,
    866207996, 875109483, 881247921, 884674238,  896486016,  909490614, 914020222, 915733019, 926780695,
    959049446, 979837634, 989118169, 1000739073, 1028175605, 1045923045};

constexpr auto kGraphKey = reference::from_hex<32>("0014b9447c5d273a93d8039095e1be26ee916885786aeb549a7f9a94af121365");

constexpr auto kSolutionHash = reference::from_hex<32>("2028e22aa12ab3b07ec6f0c574b28298565d47d8b02625fbfb85b37da0e9b4e4");

using reference::load_le64;
using reference::SipHashState;

u64 sipblock(SipHashState state, u32 edge) {
  const u32 first = edge & ~kEdgeBlockMask;
  u64 selected = 0;
  for (u32 offset = 0; offset <= kEdgeBlockMask; ++offset) {
    state.absorb(first + offset, 4, 8);
    if (first + offset == edge) selected = state.value();
  }
  return edge == first + kEdgeBlockMask ? selected : selected ^ state.value();
}

bool verify_graph(const SipHashState& keys) {
  std::array<u32, 2 * kProofSize> endpoints{};
  u32 xor_u = 0, xor_v = 0;

  for (u32 i = 0; i < kProofSize; ++i) {
    if (kSolution[i] > kEdgeMask || (i && kSolution[i] <= kSolution[i - 1])) return false;
    const u64 edge = sipblock(keys, kSolution[i]);
    endpoints[2 * i] = static_cast<u32>(edge) & kEdgeMask;
    endpoints[2 * i + 1] = static_cast<u32>(edge >> 32) & kEdgeMask;
    xor_u ^= endpoints[2 * i];
    xor_v ^= endpoints[2 * i + 1];
  }
  if (xor_u || xor_v) return false;

  u32 length = 0, current = 0;
  do {
    u32 match = current;
    for (u32 i = current; (i = (i + 2) % (2 * kProofSize)) != current;) {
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

} // namespace

int main() {
  std::array<std::uint8_t, 40> header_nonce{};
  std::copy(kSealHash.begin(), kSealHash.end(), header_nonce.begin());
  reference::store_le(header_nonce.data() + kSealHash.size(), kNonce);

  std::array<std::uint8_t, 32> graph_key{};
  if (rx_blake2b_default(graph_key.data(), graph_key.size(), header_nonce.data(), header_nonce.size()) != 0 ||
      graph_key != kGraphKey) {
    std::fprintf(stderr, "c30 graph key mismatch\n");
    return 1;
  }

  const SipHashState keys = {load_le64(graph_key.data()), load_le64(graph_key.data() + 8), load_le64(graph_key.data() + 16),
                             load_le64(graph_key.data() + 24)};
  if (!verify_graph(keys)) {
    std::fprintf(stderr, "c30 graph proof mismatch\n");
    return 1;
  }

  std::array<std::uint8_t, kProofSize * sizeof(u32)> solution_bytes{};
  for (u32 i = 0; i < kProofSize; ++i) {
    for (unsigned byte = 0; byte < sizeof(u32); ++byte)
      solution_bytes[4 * i + byte] = static_cast<std::uint8_t>(kSolution[i] >> (8 * (3 - byte)));
  }
  std::array<std::uint8_t, 32> solution_hash{};
  xmrig::keccak(solution_bytes.data(), solution_bytes.size(), solution_hash.data(), solution_hash.size());
  if (solution_hash != kSolutionHash) {
    std::fprintf(stderr, "c30 solution hash mismatch\n");
    return 1;
  }

  std::puts("Cortex c30 vector: PASS (official block 0xee4093)");
  return 0;
}
