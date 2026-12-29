// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#include "xmrig/base/tools/Chrono.h"
#include "../sycl/sha256.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace xmrig {

double Chrono::highResolutionMSecs() {
  using namespace std::chrono;

  // Pick high_resolution_clock only when it is steady, else steady_clock, so the
  // result stays monotonic (mirrors Chrono::steadyMSecs).
  using Clock = std::conditional_t<high_resolution_clock::is_steady, high_resolution_clock, steady_clock>;
  return duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}

} // namespace xmrig

// Yespower (Panthera) only calls one-shot SHA-256, HMAC-SHA-256, and PBKDF2-HMAC-SHA-256.
// Route them through the shared mom_sha256::Sha256 instead of keeping a separate C implementation.
namespace {
struct HmacSha256 {
  mom_sha256::Sha256 inner, outer;

  HmacSha256(const void* const key_ptr, size_t key_len) {
    uint8_t key_hash[32], pad[64];
    const auto* key = static_cast<const uint8_t*>(key_ptr);
    if (key_len > 64) {
      mom_sha256::hash(key, key_len, key_hash);
      key = key_hash;
      key_len = 32;
    }
    for (size_t i = 0; i < 64; ++i) pad[i] = static_cast<uint8_t>(0x36u ^ (i < key_len ? key[i] : 0u));
    inner.update(pad, 64);
    for (size_t i = 0; i < 64; ++i) pad[i] = static_cast<uint8_t>(0x5cu ^ (i < key_len ? key[i] : 0u));
    outer.update(pad, 64);
  }

  void finish(uint8_t digest[32]) {
    uint8_t inner_digest[32];
    inner.finish(inner_digest);
    outer.update(inner_digest, 32);
    outer.finish(digest);
  }
};
} // namespace

extern "C" {
void panthera_sha256_buf(const void* const in, const size_t len, uint8_t digest[32]) {
  mom_sha256::hash(static_cast<const uint8_t*>(in), len, digest);
}

void panthera_hmac_sha256_buf(const void* const key, const size_t key_len, const void* const in, const size_t len,
                              uint8_t digest[32]) {
  HmacSha256 ctx(key, key_len);
  ctx.inner.update(static_cast<const uint8_t*>(in), len);
  ctx.finish(digest);
}

void panthera_pbkdf2_sha256(const uint8_t* const passwd, const size_t passwd_len, const uint8_t* const salt,
                            const size_t salt_len, const uint64_t iterations, uint8_t* const out, const size_t dk_len) {
  const HmacSha256 base(passwd, passwd_len);
  HmacSha256 salted = base;
  salted.inner.update(salt, salt_len);
  for (size_t offset = 0, block = 1; offset < dk_len; offset += 32, ++block) {
    const uint8_t counter[4] = {static_cast<uint8_t>(block >> 24), static_cast<uint8_t>(block >> 16),
                                static_cast<uint8_t>(block >> 8), static_cast<uint8_t>(block)};
    HmacSha256 ctx = salted;
    ctx.inner.update(counter, 4);
    uint8_t u[32], t[32];
    ctx.finish(t);
    std::memcpy(u, t, 32);
    for (uint64_t iter = 2; iter <= iterations; ++iter) {
      HmacSha256 round = base;
      round.inner.update(u, 32);
      round.finish(u);
      for (int i = 0; i < 32; ++i) t[i] ^= u[i];
    }
    std::memcpy(out + offset, t, std::min<size_t>(32, dk_len - offset));
  }
}
}
