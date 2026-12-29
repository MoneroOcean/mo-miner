#pragma once

#include "fixture-random.h"
#include "test-check.h"
#include "proof-axis.h"

using mom_pearlhash::kAmdLaneCols;
using mom_pearlhash::kAmdLaneRows;
using test::require;
static_assert(kAmdLaneRows.length[1] == PEARLHASH_ER && kAmdLaneCols.length[0] == PEARLHASH_EC,
              "kernel tiles must match the host's lane openings");

constexpr int group_rows = PEARLHASH_ER * 16, group_cols = PEARLHASH_EC * 16;
constexpr int checkpoints = PEARLHASH_K / PEARLHASH_RANK;

// Both kernel models produce cumulative cells independently. Fold a canonical host opening just as the verifier does.
static std::array<uint32_t, 16> opening_transcript(const std::vector<uint32_t>& cells, int m, int n, uint32_t row,
                                                   uint32_t col, unsigned* covered = nullptr) {
  std::array<uint32_t, 16> words{};
  for (int t = 0; t < checkpoints; ++t) {
    uint32_t tile = 0;
    for (uint32_t r = 0; r < kAmdLaneRows.count(); ++r)
      for (uint32_t c = 0; c < kAmdLaneCols.count(); ++c) {
        const size_t index = size_t(row + kAmdLaneRows.component(r)) * n + col + kAmdLaneCols.component(c);
        tile ^= cells.at(size_t(t) * m * n + index);
        if (covered && !t) ++covered[index];
      }
    auto& word = words[t % 16];
    word = ((word << 13) | (word >> 19)) ^ tile;
  }
  return words;
}
