// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
//
// Interface of the PearlHash certificate V4 (FP8) search translation unit (v4-search.cpp), shared with pearlhash.cpp.
#pragma once

#include <sycl/sycl.hpp>
#include <cstdint>
#include "v4.h"

namespace pearlhash_v4 {

constexpr uint32_t kSearchTile = 16, kMaxWinners = 1024; // winners recorded per attempt (count keeps going)

struct SearchResult {
  uint32_t count;                      // winning tiles, also past kMaxWinners
  uint32_t tiles[kMaxWinners][2];      // (tile_row, tile_col) of the first winners
  uint8_t jackpots[kMaxWinners][32];   // their little-endian jackpots
};

// Whether this worker carries the sm_120a search image.
bool search_built();

// The noisy quantizer of operand `side` with operand pattern `pattern` (v4-search.inc): rows a multiple of 16, k
// of 256. Codes go into the search's panels of `panel_rows` rows (v4.h): kPanelRowsA for A, kPanelRowsB for B.
sycl::event quantize(sycl::queue& q, const uint8_t* magnitudes, uint32_t k, uint32_t seed, uint32_t side,
                     uint32_t rows, const RowParams row, const uint8_t* e, const uint8_t* f, uint8_t* out,
                     uint32_t* bad, uint32_t pattern, uint32_t panel_rows);

// Enqueue the search of every 16x16 tile of A' (m x k) against B' (n x k), E4M3 device buffers packed in panels
// (v4.h): persistent, one work-group on each of `ctas` SMs. Needs m % 256 == 0 and n % 192 == 0. `bound` (32 bytes
// LE, device-readable) is target * h * w * k; the count of `result` must be zeroed.
sycl::event search_panels(sycl::queue& q, const uint8_t* a, const uint8_t* b, uint32_t m, uint32_t n, uint32_t k,
                          const uint8_t* jackpot_key, const uint8_t* bound, SearchResult* result, uint32_t ctas);

} // namespace pearlhash_v4
