#pragma once

#include <cstdint>
#include <string>

// Shared stand-in for the captured winner in sycl/pearlhash/state.inc.
struct PearlHashClaim {
  int row, col;
  std::uint8_t jackpot[32];
  std::uint32_t adjustment_factor;
  std::string proof;
};
