// Check the synthetic CPU geometry against a scalar Ethash reference using sycl/etchash/ethash.cpp.
// This is not a consensus-size vector; physical GPU checks retain their recorded share gold.
#include "../../sycl/etchash/ethash.h"
#include "base/crypto/sha3.h"

#include <cstdio>
#include <cstring>
#include <vector>

#include "vector-bytes.h"

namespace {
constexpr uint32_t FNV_PRIME = 0x01000193u;
constexpr uint32_t NODE_WORDS = 16u;
constexpr uint32_t MIX_WORDS = ETHASH_MIX_BYTES / sizeof(uint32_t);
constexpr uint32_t MIX_NODES = ETHASH_MIX_BYTES / ETHASH_HASH_BYTES;

union Node {
  uint8_t bytes[ETHASH_HASH_BYTES];
  uint32_t words[NODE_WORDS];
};

inline uint32_t fnv(uint32_t x, uint32_t y) { return x * FNV_PRIME ^ y; }

void keccak256(void* out, const void* in, unsigned bytes) {
  sha3_HashBuffer(256, SHA3_FLAGS_KECCAK, in, bytes, out, 32);
}

void keccak512(void* out, const void* in, unsigned bytes) {
  sha3_HashBuffer(512, SHA3_FLAGS_KECCAK, in, bytes, out, 64);
}

Node calc_dag_item(uint32_t node_index, const Node* cache, uint32_t num_parents) {
  Node ret = cache[node_index % num_parents];
  ret.words[0] ^= node_index;
  keccak512(ret.bytes, ret.bytes, sizeof(ret));
  for (uint32_t i = 0; i < ETHASH_DATASET_PARENTS; ++i) {
    const Node& p = cache[fnv(node_index ^ i, ret.words[i % NODE_WORDS]) % num_parents];
    for (uint32_t w = 0; w < NODE_WORDS; ++w) ret.words[w] = fnv(ret.words[w], p.words[w]);
  }
  keccak512(ret.bytes, ret.bytes, sizeof(ret));
  return ret;
}

} // namespace

int main() {
  constexpr uint64_t cache_bytes = 16u * 1024u, full_bytes = 80u * 1024u;
  constexpr uint32_t cache_nodes = cache_bytes / ETHASH_HASH_BYTES;
  constexpr uint32_t num_pages = full_bytes / ETHASH_MIX_BYTES;
  const ethash_h256_t seed{};
  std::vector<Node> cache(cache_nodes);
  if (!ethash_compute_cache_nodes(cache.data(), cache_bytes, &seed)) return 1;

  uint8_t header[32];
  for (unsigned i = 0; i < 32; ++i) header[i] = static_cast<uint8_t>(i);
  const uint64_t nonce = 1;

  Node s_mix[MIX_NODES + 1]{};
  std::memcpy(s_mix[0].bytes, header, 32);
  std::memcpy(s_mix[0].bytes + 32, &nonce, 8);
  keccak512(s_mix[0].bytes, s_mix[0].bytes, 40);

  Node* const mix = s_mix + 1;
  for (uint32_t w = 0; w < MIX_WORDS; ++w) mix[w / NODE_WORDS].words[w % NODE_WORDS] = s_mix[0].words[w % NODE_WORDS];
  for (uint32_t i = 0; i < ETHASH_ACCESSES; ++i) {
    const uint32_t idx = fnv(s_mix[0].words[0] ^ i, mix[(i % MIX_WORDS) / NODE_WORDS].words[i % NODE_WORDS]) % num_pages;
    for (uint32_t n = 0; n < MIX_NODES; ++n) {
      const Node dag = calc_dag_item(idx * MIX_NODES + n, cache.data(), cache_nodes);
      for (uint32_t w = 0; w < NODE_WORDS; ++w) mix[n].words[w] = fnv(mix[n].words[w], dag.words[w]);
    }
  }
  uint32_t cmix[8];
  for (uint32_t w = 0; w < MIX_WORDS; w += 4) {
    const auto word = [&](uint32_t k) { return mix[k / NODE_WORDS].words[k % NODE_WORDS]; };
    cmix[w / 4] = fnv(fnv(fnv(word(w), word(w + 1)), word(w + 2)), word(w + 3));
  }
  uint8_t final_in[64 + 32], final_hash[32];
  std::memcpy(final_in, s_mix[0].bytes, 64);
  std::memcpy(final_in + 64, cmix, 32);
  keccak256(final_hash, final_in, sizeof(final_in));

  const auto hash = reference::to_hex(final_hash, sizeof(final_hash));
  const auto mix_hex = reference::to_hex(reinterpret_cast<const uint8_t*>(cmix), sizeof(cmix));
  if (hash != "a57562c7a275ab2bae0b3a6afd5b6b425d9dc3b5f6e3d106adfc5401b687b424" ||
      mix_hex != "c854bad41b003055e79a241a6e071341021b972d0a0090064210b95bb60db98a") {
    std::fprintf(stderr, "Etchash compact reference mismatch: %s %s\n", hash.c_str(), mix_hex.c_str());
    return 1;
  }
  std::puts("etchash-small-reference:passed");
  return 0;
}
