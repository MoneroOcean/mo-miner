// Copyright GNU GPLv3 (c) 2026 MoneroOcean
#include "test-common.h"
#include "hip-shape.inc"

int main() {
  constexpr int accepted[][4] = {{256, 128, 2048, 128},       {131072, 131072, 2048, 128}, {524288, 131072, 2048, 128},
                                 {262144, 262144, 2048, 128}, {131072, 131072, 4096, 128}, {131072, 131072, 4096, 256},
                                 {131072, 131072, 8192, 128}, {128, 4194304, 2048, 128},   {524288, 524288, 2048, 128},
                                 {524288, 262144, 2048, 128}};
  for (const auto& [m, n, k, rank] : accepted)
    if (!supports_shape(m, n, k, rank)) return 1;
  constexpr int rejected[][4] = {{0, 128, 2048, 128},  {256, -128, 2048, 128}, {64, 64, 2048, 128}, {256, 128, 2048, 0},
                                 {256, 128, 2048, 16}, {256, 128, 4096, 0},    {256, 128, 3072, 48}};
  for (const auto& [m, n, k, rank] : rejected)
    if (supports_shape(m, n, k, rank)) return 2;
  std::puts("PearlHash HIP shape admission supports bounded row slices");
}
