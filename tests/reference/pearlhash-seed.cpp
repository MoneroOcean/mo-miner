// CPU-only PearlHash certificate V3 seed-derivation reference. Expected values are pinned by pearl-research-labs/pearl
// seed.rs at commit b713614301c42bfc3ea7c35e92917b7f4b161d8b.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>

#include "vector-bytes.h"

#include "../../sycl/blake3-device.inc"
#include "../../sycl/pearlhash/blake3.inc"
#include "../../sycl/pearlhash/claim.h"
#include "../../sycl/pearlhash/seed.inc"

namespace {

using Hash = std::array<std::uint8_t, 32>;

constexpr Hash repeated(const std::uint8_t value) {
  Hash result{};
  for (std::size_t i = 0; i < result.size(); ++i) result[i] = value;
  return result;
}

constexpr auto SALTED_B = reference::from_hex<32>("60ed9b73c5a9599b200b6cd563e7f0d5d9a67d2402d85fd4ef966c580080d0e5");
constexpr auto SALTED_A = reference::from_hex<32>("301784168005ec833ab0aa60006f7fe7faaa95307d8c1fc6819b2ffdd717eccf");

void check(const bool condition) {
  if (!condition) std::abort();
}

struct Seeds {
  Hash b, a;
};

Seeds derive(std::uint32_t m, std::uint32_t n) {
  Seeds seeds{};
  const auto key = repeated(0x11), raw_a = repeated(0xaa), raw_b = repeated(0xbb);
  mom_pearlhash::pearlhash_commitment_seeds(key.data(), raw_a.data(), raw_b.data(), m, n, seeds.b.data(), seeds.a.data());
  return seeds;
}

void test_salts() {
  const auto check_salt = [](const char* context, const std::uint8_t* expected) {
    Hash salt{};
    pearlhash_b3::b3(reinterpret_cast<const std::uint8_t*>(context), std::strlen(context), nullptr, salt.data());
    check(std::memcmp(salt.data(), expected, salt.size()) == 0);
  };
  check_salt("pearl/cert-v3/noise-seed/A", mom_pearlhash::PEARLHASH_SEED_SALT_A);
  check_salt("pearl/cert-v3/noise-seed/B", mom_pearlhash::PEARLHASH_SEED_SALT_B);
}

void test_v3_vector() {
  const auto base = derive(192, 320), changed_m = derive(193, 320), changed_n = derive(192, 321);
  check(base.b == SALTED_B);
  check(base.a == SALTED_A);
  check(base.b == changed_m.b);
  check(base.a != changed_m.a);
  check(base.b != changed_n.b);
  check(base.a != changed_n.a);
}

} // namespace

int main() {
  uint32_t factor = 0;
  const auto expect_factor = [&](uint32_t m, uint32_t n, uint32_t k, uint32_t rank, uint32_t expected) {
    check(mom_pearlhash::pearlhash_adjustment_factor(m, n, k, rank, &factor));
    check(factor == expected);
  };
  expect_factor(16, 16, 4096, 256, 524288);
  expect_factor(16, 16, 8192, 128, 2097152);
  expect_factor(16, 16, 2048, 256, 262144);
  expect_factor(4, 8, 2048, 128, 65536);
  check(!mom_pearlhash::pearlhash_adjustment_factor(0, 16, 4096, 256, &factor));
  check(!mom_pearlhash::pearlhash_adjustment_factor(UINT32_MAX, UINT32_MAX, 4096, 256, &factor));
  test_salts();
  test_v3_vector();
  return 0;
}
