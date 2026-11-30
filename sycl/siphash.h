// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#pragma once

#include <cstdint>

namespace mom {

// These PoWs supply four already-keyed lanes. GPU paths select the portable SYCL rotate;
// the host verifier can use ordinary integer shifts without importing a device runtime.
template <auto Rotate> struct SipHash {
  std::uint64_t v0, v1, v2, v3;

  [[gnu::always_inline]] void round() {
    v0 += v1;
    v2 += v3;
    v1 = Rotate(v1, 13) ^ v0;
    v3 = Rotate(v3, 16) ^ v2;
    v0 = Rotate(v0, 32);
    v2 += v1;
    v0 += v3;
    v1 = Rotate(v1, 17) ^ v2;
    v3 = Rotate(v3, 21) ^ v0;
    v2 = Rotate(v2, 32);
  }

  std::uint64_t value() const { return (v0 ^ v1) ^ (v2 ^ v3); }

  // Advance the live state by one nonce. Cuckoo edge blocks keep these lanes for the next nonce.
  template <unsigned Compress, unsigned Finalize>
  [[gnu::always_inline]] std::uint64_t hash(std::uint64_t nonce) {
    v3 ^= nonce;
    for (unsigned i = 0; i < Compress; ++i)
      round();
    v0 ^= nonce;
    v2 ^= 0xff;
    for (unsigned i = 0; i < Finalize; ++i)
      round();
    return value();
  }
};

} // namespace mom
