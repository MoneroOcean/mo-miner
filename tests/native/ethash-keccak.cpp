// Compile both production lane representations against an independent legacy Keccak implementation.
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "../../xmrig/base/crypto/keccak.h"

#include "../../sycl/little-endian.inc"
#include "../../sycl/ethash-keccak.inc"
#include "../../sycl/keccak-f1600-pair.inc"

int main() {
  std::array<uint8_t, 97> bytes{};
  for (unsigned sample = 0; sample < 256; ++sample) {
    for (unsigned i = 0; i < bytes.size(); ++i)
      bytes[i] = static_cast<uint8_t>((sample + 3) * (i + 5) + (i ^ sample));
    // Offset the header by one byte so accidental aligned loads are exercised too.
    const auto* input = bytes.data() + 1;
    uint8_t reference[64];
    uint32_t seed[16], node[16], mix[8];
    keccak512Header(input, load64_le_dev(input + 32), seed);
    xmrig::keccak(input, 40, reference, 64);
    for (unsigned i = 0; i < 16; ++i) {
      assert(seed[i] == load32_le_dev(reference + i * 4));
      node[i] = seed[i] = load32_le_dev(input + i * 4);
    }
    keccak_512_words_dev(node);
    xmrig::keccak(input, 64, reference, 64);
    for (unsigned i = 0; i < 16; ++i)
      assert(node[i] == load32_le_dev(reference + i * 4));
    for (unsigned i = 0; i < 8; ++i)
      mix[i] = load32_le_dev(input + 64 + i * 4);
    uint8_t digest[32];
    keccak256SeedMix(seed, mix, digest);
    xmrig::keccak(input, 96, reference, 32);
    assert(std::memcmp(digest, reference, sizeof(digest)) == 0);
  }
  std::puts("Ethash Keccak header, DAG node and seal match 256 reference vectors");
}
