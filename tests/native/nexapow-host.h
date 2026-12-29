#pragma once

#include "test-common.h"

#include "fixture-random.h"
#include "../../sycl/sha256.h"

namespace mom_nexapow {
#include "../../sycl/nexapow/device.inc"

// Fixed independently of the device split. Both GLV tests use it for their directed scalars.
inline constexpr U256 kLambda{
    {0x1b23bd72u, 0xdf02967cu, 0x20816678u, 0x122e22eau, 0x8812645au, 0xa5261c02u, 0xc05c30e0u, 0x5363ad4cu}};

// Draw eight limbs in storage order from the fixture's own 32- or 64-bit stream.
template <typename State> U256 sampleValue(State& state) {
  U256 value{};
  for (auto& word : value.w) word = nextWord(state);
  return value;
}
} // namespace mom_nexapow
