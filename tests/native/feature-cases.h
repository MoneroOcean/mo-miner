#pragma once

#include "test-common.h"

// Keep the supported devices and the negative controls together. The NVIDIA matrix is checked at compile time.
template <typename Device>
constexpr bool feature_cases(bool (*feature)(Device), std::initializer_list<Device> supported,
                             std::initializer_list<Device> unsupported) {
  for (auto device : supported)
    if (!feature(device)) return false;
  for (auto device : unsupported)
    if (feature(device)) return false;
  return true;
}
