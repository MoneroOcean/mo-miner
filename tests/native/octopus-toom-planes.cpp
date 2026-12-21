// Every Octopus field value through the native GEMM's five Toom-3 planes (matrix-search.inc): the planes decode back to
// the value, stay in their int8 ranges, and the weighted plane products fold to the field product.
#include <cmath>
#include <cstdint>
#include <iostream>
#include <iterator>

#include "field.inc"
#include "toom.inc"
#include "gfx11.inc"

static bool verify_gfx11_carry() {
  static_assert(gfx11::PLANES == NativeProducts && gfx11::MOD == MOD);
  constexpr int half = MOD / 2;
  constexpr int max_abs[NativeProducts] = {64, 94, 127, 128, 126};
  for (unsigned slot = 0; slot < gfx11::PLANES; ++slot) {
    const unsigned plane = gfx11::plane_of(slot);
    if (gfx11::WEIGHT[plane] != native_weight(plane)) return false;
    const int magnitude = max_abs[plane];
    const int bound = gfx11::K * magnitude * magnitude + (slot ? half : 0);
    for (int x = -bound; x <= bound; ++x) {
      const int expected = ((int64_t{x} * gfx11::CARRY[slot] + half) % MOD + MOD) % MOD - half;
      if (gfx11::fold_carry(x, gfx11::CARRY[slot], gfx11::CARRY_SCALE[slot]) != expected) {
        std::cerr << "gfx11 carry at slot " << slot << " failed for " << x << "\n";
        return false;
      }
    }
  }
  return true;
}

int main() {
  static_assert(NativeProducts == 5);
  constexpr int lowest[NativeProducts] = {-64, -94, -127, -128, -126}, highest[NativeProducts] = {63, 94, 126, 127, 126};
  int seen_low[NativeProducts] = {}, seen_high[NativeProducts] = {};
  // The second factors of the folds: a small value, the largest residues of both signs and the centring boundary.
  constexpr uint32_t partners[] = {1, 2, MOD / 2, MOD / 2 + 1, MOD - 1, 12345};
  int8_t partner_planes[std::size(partners)][NativeProducts];
  for (size_t i = 0; i < std::size(partners); ++i) native_split_field(partners[i], partner_planes[i]);
  uint32_t packed[NativeProducts] = {};
  for (uint32_t value = 0; value < MOD; ++value) {
    int8_t planes[NativeProducts];
    native_split_field(value, planes);
    int gfx11_planes[3];
    gfx11::split_toom(value, gfx11_planes);
    for (unsigned p = 0; p < 3; ++p)
      if (gfx11_planes[p] != planes[p]) {
        std::cerr << "gfx11 LDS plane " << p << " differs for " << value << "\n";
        return 1;
      }
    for (unsigned p = 0; p < NativeProducts; ++p)
      packed[p] = (packed[p] << 8) | static_cast<uint8_t>(planes[p]);
    if (static_cast<uint32_t>(gfx11::toom_plane(packed[0], packed[1], packed[2])) != packed[3] ||
        static_cast<uint32_t>(gfx11::toom_plane(packed[2], packed[1], packed[0])) != packed[4]) {
      std::cerr << "gfx11 packed evaluations differ for " << value << "\n";
      return 1;
    }
    for (unsigned p = 0; p < NativeProducts; ++p) {
      if (planes[p] < lowest[p] || planes[p] > highest[p]) {
        std::cerr << "plane " << p << " of " << value << " is " << int{planes[p]} << "\n";
        return 1;
      }
      seen_low[p] = planes[p] < seen_low[p] ? planes[p] : seen_low[p];
      seen_high[p] = planes[p] > seen_high[p] ? planes[p] : seen_high[p];
    }
    const int64_t a = planes[0], c = planes[1], minus = planes[3];
    const int64_t twice_b = planes[2] - minus, b = twice_b / 2;
    const int64_t decoded = ((a + 128 * b + 16384 * c) % MOD + MOD) % MOD;
    if (twice_b % 2 || planes[2] != a + b + c || planes[4] != a + 2 * b + 4 * c || decoded != value) {
      std::cerr << "planes of " << value << " do not decode\n";
      return 1;
    }
    for (size_t i = 0; i < std::size(partners); ++i) {
      int64_t total = 0;
      for (unsigned p = 0; p < NativeProducts; ++p) total += int64_t{planes[p]} * partner_planes[i][p] * native_weight(p);
      if (((total % MOD) + MOD) % MOD != static_cast<int64_t>(uint64_t{value} * partners[i] % MOD)) {
        std::cerr << "weighted planes of " << value << " x " << partners[i] << " do not fold\n";
        return 1;
      }
    }
  }
  for (unsigned p = 0; p < NativeProducts; ++p)
    if (seen_low[p] != lowest[p] || seen_high[p] != highest[p]) {
      std::cerr << "plane " << p << " spans [" << seen_low[p] << ", " << seen_high[p] << "]\n";
      return 1;
    }
  if (!verify_gfx11_carry()) return 1;
  std::cout << "Octopus Toom planes and gfx11 carry: " << MOD << " values exact\n";
  return 0;
}
