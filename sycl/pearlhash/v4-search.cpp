// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
//
// PearlHash certificate V4 (FP8) search translation unit. The combined DPC++ worker builds it for sm_120a alone and
// device-links it on its own (scripts/cxx-combined.sh): the old offload model links every NVIDIA translation unit
// into one image per triple, which would push the block-scaled MMA into the sm_80 image. Each kernel lives in
// exactly one image, so the INT7 kernels keep their sm_80 image byte for byte. Without an sm_120a toolchain the
// wrapper defines MOM_PEARLHASH_V4_NO_SEARCH and the worker reports V4 unsupported.
#include "v4-search.h"

#if !defined(MOM_PEARLHASH_V4_NO_SEARCH)
// Unrolled rounds keep the jackpot message schedule in registers (no local-memory lookups).
#define MOM_BLAKE3_UNROLL _Pragma("unroll")
#include "../blake3-device.inc"
#include "blake3.inc"
#include "v4.h"
#include "v4-search.inc"
#endif

namespace pearlhash_v4 {

#if defined(MOM_PEARLHASH_V4_NO_SEARCH)
bool search_built() { return false; }
sycl::event search_panels(sycl::queue&, const uint8_t*, const uint8_t*, uint32_t, uint32_t, uint32_t,
                          const uint8_t*, const uint8_t*, SearchResult*, uint32_t) {
  throw std::string("PearlHash V4 unsupported: this worker has no sm_120a FP8 search");
}
sycl::event quantize(sycl::queue&, const uint8_t*, uint32_t, uint32_t, uint32_t, uint32_t, const RowParams,
                     const uint8_t*, const uint8_t*, uint8_t*, uint32_t*, uint32_t, uint32_t) {
  throw std::string("PearlHash V4 unsupported: this worker has no sm_120a FP8 search");
}
#else
bool search_built() { return true; }
sycl::event quantize(sycl::queue& q, const uint8_t* magnitudes, uint32_t k, uint32_t seed, uint32_t side,
                     uint32_t rows, const RowParams row, const uint8_t* e, const uint8_t* f, uint8_t* out,
                     uint32_t* bad, uint32_t pattern, uint32_t panel_rows) {
  return quantize_rows(q, magnitudes, k, seed, side, rows, row, e, f, out, bad, pattern, panel_rows);
}
sycl::event search_panels(sycl::queue& q, const uint8_t* a, const uint8_t* b, uint32_t m, uint32_t n, uint32_t k,
                          const uint8_t* jackpot_key, const uint8_t* bound, SearchResult* result, uint32_t ctas) {
  return panel_search(q, a, b, m, n, k, jackpot_key, bound, result, ctas);
}
#endif

} // namespace pearlhash_v4
