// The NVPTX field forms of sycl/qpow/poseidon2.h as stand-alone functions, compiled to PTX for the interpreter of
// tests/native/qpow-field.cpp: clang -x cuda --cuda-device-only --cuda-gpu-arch=sm_80 -nocudainc -nocudalib -O2 -S.
#include <cstdint>

#pragma clang force_cuda_host_device begin
inline uint64_t mom_mul_wide_u32(const uint32_t a, const uint32_t b) { return static_cast<uint64_t>(a) * b; }
inline uint64_t mom_mul_hi_u64(const uint64_t a, const uint64_t b) {
  return static_cast<uint64_t>(static_cast<unsigned __int128>(a) * b >> 64);
}
#include "../../sycl/qpow/poseidon2.h"

using namespace mom_qpow;
extern "C" {
uint64_t f_neg_square(const uint64_t x) { return neg_square(x); }
uint64_t f_neg_mul(const uint64_t a, const uint64_t b) { return neg_mul(a, b); }
// An internal row with its constants as operands, uv = u + 2^32 v and wz = w + 2^32 z: one form per kind of row.
static uint64_t row(const uint64_t x, const uint64_t uv, const uint64_t wz, const uint64_t lo, const uint32_t hi,
                    const bool neg0, const bool neg1, const bool wide) {
  const DiagRow k{static_cast<uint32_t>(uv),
                  static_cast<uint32_t>(uv >> 32),
                  static_cast<uint32_t>(wz),
                  static_cast<uint32_t>(wz >> 32),
                  neg0,
                  neg1,
                  wide};
  return diag_row(x, k, row_sums(Acc{lo, hi}));
}
uint64_t f_diag_plain(const uint64_t x, const uint64_t uv, const uint64_t wz, const uint64_t lo, const uint32_t hi) {
  return row(x, uv, wz, lo, hi, false, false, false);
}
uint64_t f_diag_wide(const uint64_t x, const uint64_t uv, const uint64_t wz, const uint64_t lo, const uint32_t hi) {
  return row(x, uv, wz, lo, hi, false, false, true);
}
uint64_t f_diag_neg0(const uint64_t x, const uint64_t uv, const uint64_t wz, const uint64_t lo, const uint32_t hi) {
  return row(x, uv, wz, lo, hi, true, false, true);
}
uint64_t f_diag_neg1(const uint64_t x, const uint64_t uv, const uint64_t wz, const uint64_t lo, const uint32_t hi) {
  return row(x, uv, wz, lo, hi, false, true, true);
}
uint64_t f_fold(const uint64_t lo, const uint32_t hi, const uint64_t x) { return fold(acc_add(Acc{lo, hi}, x)); }
uint64_t f_add_rc(const uint64_t lo, const uint32_t hi, const uint64_t x, const uint64_t k) {
  return add_rc(acc_add(acc_shl<2>(Acc{lo, hi}), x), k);
}
}
#pragma clang force_cuda_host_device end
