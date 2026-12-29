// CPU-only scalar reference for the bounded Verthash test fixture.
//
// This intentionally does not include the SYCL implementation: it derives the expected result from the same
// header/seed/search operation order with a compact deterministic dataset. The production implementation must still
// exercise its SeedKernel and SearchKernel against this result.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "keccak-reference.h"

namespace {

struct Uint2 {
  std::uint32_t x, y;
};

constexpr std::uint32_t TEST_MDIV = 4093;
constexpr std::size_t TEST_DATA_ELEMENTS = static_cast<std::size_t>(TEST_MDIV) * 2 + 2;

std::uint32_t test_data_word(const std::uint64_t index, const std::uint64_t seed) {
  std::uint64_t value = index + seed;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  value ^= value >> 31;
  return static_cast<std::uint32_t>(value ^ (value >> 32));
}

Uint2 test_data_item(const std::size_t index) {
  return {test_data_word(index, 0x243f6a8885a308d3ULL), test_data_word(index, 0x13198a2e03707344ULL)};
}

using reference::keccak;
using reference::load_le32;

std::uint32_t fnv1a(const std::uint32_t a, const std::uint32_t b) { return (a ^ b) * 0x01000193u; }

std::uint32_t rotate32(const std::uint32_t value, const unsigned shift) {
  return (value << shift) | (value >> (32 - shift));
}

auto hash_one(std::array<std::uint8_t, 80> bytes, const std::uint32_t nonce) {
  reference::store_le(bytes.data() + 76, nonce);
  const auto seed = keccak<32>(bytes, 0x06);
  Uint2 values[4];
  for (unsigned lane = 0; lane < 4; ++lane) {
    const auto* pair = seed.data() + lane * 8;
    values[lane] = {load_le32(pair), load_le32(pair + 4)};
  }

  std::uint32_t combined[128]{};
  for (unsigned pass = 0; pass < 8; ++pass) {
    // Only the low byte changes, with no carry into the rest of the header.
    ++bytes[0];
    const auto digest = keccak<64>(bytes, 0x06);
    for (unsigned i = 0; i < 16; ++i) combined[pass * 16 + i] = load_le32(digest.data() + 4 * i);
  }

  std::uint32_t accumulator[4] = {0x811c9dc5u, 0x811c9dc5u, 0x811c9dc5u, 0x811c9dc5u};
  for (unsigned i = 0; i < 4096; ++i) {
    const std::uint32_t word = combined[i & 127u];
    const unsigned shift = i >> 7;
    const std::uint32_t seek = shift ? rotate32(word, shift) : word;
    Uint2 items[4];
    for (unsigned lane = 0; lane < 4; ++lane) {
      const std::size_t index = (fnv1a(seek, accumulator[lane]) % TEST_MDIV) * 2 + lane;
      items[lane] = test_data_item(index);
      values[lane].x = fnv1a(values[lane].x, items[lane].x);
      values[lane].y = fnv1a(values[lane].y, items[lane].y);
    }
    for (unsigned lane = 0; lane < 4; ++lane)
      for (unsigned other = 0; other < 4; ++other) {
        accumulator[lane] = fnv1a(accumulator[lane], items[other].x);
        accumulator[lane] = fnv1a(accumulator[lane], items[other].y);
      }
  }

  std::array<std::uint8_t, 32> result{};
  for (unsigned lane = 0; lane < 4; ++lane) {
    reference::store_le(result.data() + lane * 8, values[lane].x);
    reference::store_le(result.data() + lane * 8 + 4, values[lane].y);
  }
  return result;
}

} // namespace

int main() {
  std::array<std::uint8_t, 80> header{};
  for (unsigned i = 0; i < 76; ++i) header[i] = static_cast<std::uint8_t>(i);
  const auto result = hash_one(header, 0);
  constexpr auto expected = reference::from_hex<32>("24e6b892aaf2511e232a7552c2528af1b3fb7cdcae8a5a552a8b26c240fe20d6");
  if (result != expected) std::abort();
  std::puts("verthash-small-reference:passed");
}
