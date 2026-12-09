// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#include "../../sycl/nvidia-features.h"

#include <cassert>
#include <climits>

int main() {
  using namespace mom::nvidia;
  static_assert(is_gtx_1660_ti_or_super("NVIDIA GeForce GTX 1660 SUPER"));
  static_assert(is_gtx_1660_ti_or_super("GeForce GTX 1660 SUPER"));
  static_assert(!is_gtx_1660_ti_or_super("NVIDIA GeForce RTX 2060 SUPER"));
  static_assert(!is_gtx_1660_ti_or_super("NVIDIA GeForce RTX 2060"));
  static_assert(is_gtx_1660_ti_or_super("NVIDIA GeForce GTX 1660 Ti"));
  static_assert(is_gtx_1660_ti_or_super("GeForce GTX 1660 Ti"));
  static_assert(!is_gtx_1660_ti_or_super("NVIDIA GeForce GTX 1660"));

  static_assert(!pearlhash_shared_panels(50) && !pearlhash_shared_panels(60) && !pearlhash_shared_panels(62));
#if defined(__linux__)
  static_assert(pearlhash_shared_panels(61));
#else
  static_assert(!pearlhash_shared_panels(61));
#endif
  static_assert(pearlhash_shared_panels(70) && pearlhash_shared_panels(75) && pearlhash_shared_panels(80));

  constexpr int devices[] = {0, 30, 35, 50, 52, 60, 61, 62, 69, 70, 72, 74, 75, 79, 80, 86, 89, 90, 100, 120};
  for (const int sm : devices) {
    assert(has_dp4a(sm) == (sm >= 61));
    assert(has_f16_mma_8x8x4(sm) == (sm >= 70));
    assert(has_int8_mma(sm) == (sm >= 75));
    assert(has_int8_async_matrix(sm) == (sm >= 80));
    if (sm) assert(compute_capability(sm / 10, sm % 10) == sm);
  }
  // P100 has FP64 and V100 has Tensor Cores, but neither fact implies Ampere's int8/async ISA.
  assert(!has_dp4a(60));
  assert(has_dp4a(70));
  assert(!has_int8_async_matrix(70));
  assert(!has_int8_async_matrix(75));
  assert(has_int8_async_matrix(80));
  assert(has_int8_async_matrix(120));
  assert(!has_f16_mma_8x8x4(0));
  assert(!has_int8_mma(0));
  assert(!has_f16_mma_8x8x4(-1));
  assert(!has_int8_mma(-1));
  assert(!has_f16_mma_8x8x4(69));
  assert(has_f16_mma_8x8x4(70));
  assert(!has_int8_mma(74));
  assert(has_int8_mma(75));
  assert(!has_dp4a(-1));
  assert(!has_int8_async_matrix(-1));
  assert(compute_capability(0, 0) == 0);
  assert(compute_capability(-1, 0) == 0);
  assert(compute_capability(7, -1) == 0);
  assert(compute_capability(7, 10) == 0);
  assert(compute_capability(INT_MAX, 0) == 0);
  assert(compute_capability(INT_MAX / 10, 7) == INT_MAX);
  assert(compute_capability(INT_MAX / 10, 8) == 0);
  assert(compute_capability((INT_MAX - 9) / 10, 9) > 0);
}
